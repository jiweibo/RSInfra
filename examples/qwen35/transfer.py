"""RFC 0018. One host owner per endpoint. Only canonical bytes cross the transport."""

import hashlib
import json
import secrets
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import pairwise

import state_boundary as boundary
import torch
from executor import lower
from hf_import import REVISION
from iree.compiler import ir
from lora import NUMERIC, AdapterStore
from packed_model import Frame, check_slots, require
from paged import Image
from prefix_spec import History
from rules import MLIR
from safetensors.torch import load, save
from state_boundary import names as slot_names
from state_ir import View

WIRE = "qwen35.logical@1"
STEPS = (
    ("freeze", "prefill", "freeze.writer"),
    ("prepare", "decode", "write.private"),
    ("grant", "prefill", "cede.writer"),
    ("install", "decode", "publish.snapshot"),
    ("retire", "prefill", "release.source"),
)


def digest(data):
    return hashlib.sha256(data).digest()


def content_digest(tensors):
    content = hashlib.sha256()
    for tensor in tensors:
        content.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return content.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Route:
    """Verify the fixed protocol, then resolve calls by their MLIR placement and SSA inputs."""

    wire = WIRE

    def __init__(self, text=None):
        self.text = (MLIR / "transfer.mlir").read_text() if text is None else text
        self.endpoints = None
        with ir.Context():
            module = ir.Module.parse(self.text)
            module.operation.verify()
            table = ir.SymbolTable(module.operation)
            fn = table["handoff"]
            attrs = fn.attributes
            require(
                attrs["rsi.contract"].value == "state.transfer@1"
                and attrs["rsi.wire"].value == self.wire
                and str(fn.type) == "(index) -> index"
                and len(fn.body.blocks) == 1,
                "invalid transfer ABI",
            )
            self.layouts = {}
            for role in ("prefill", "decode"):
                rows = attrs[f"rsi.{role}_rows"]
                order = attrs[f"rsi.{role}_order"].value
                valid = 1 <= rows.value <= 64 and order in ("kv", "vk")
                if self.wire == "qwen35.image@1" and role == "prefill":
                    valid = rows.value == 0 and order == "contiguous"
                require(str(rows.type) == "i64" and valid, "layout")
                self.layouts[role] = (rows.value, order)
            *ops, ret = fn.entry_block.operations
            ticket = fn.arguments[0]
            adapters = {}
            for op, (site, role, effect) in zip(ops, STEPS, strict=True):
                decl = table[site]
                require(
                    op.operation.name == "func.call"
                    and op.attributes["callee"].value == site
                    and op.attributes["rsi.site"].value == site
                    and op.attributes["rsi.effect"].value == effect
                    and op.attributes["rsi.placement"].value == role
                    and list(op.operands) == [ticket]
                    and str(decl.type) == "(index) -> index"
                    and decl.is_external
                    and "rsi.native" in decl.attributes
                    and decl.attributes["rsi.contract"].value == f"transfer.{site}@1"
                    and decl.attributes["rsi.impl"].value == "pd." + site,
                    f"bad transfer dependency at {site}",
                )
                ticket = op.result
                adapters["pd." + site] = partial(self._call, op.attributes["rsi.placement"].value, site)
            require(
                ret.operation.name == "func.return" and list(ret.operands) == [ticket], "missing receipt"
            )
            self._run = lower(module, "handoff", adapters)

    def _call(self, role, site, message):
        return getattr(self.endpoints[role], site)(message)

    def move(self, seq, sender, receiver):
        require(self.endpoints is None and sender.db.route is self, "foreign or busy route")
        self.endpoints = {"prefill": sender, "decode": receiver}
        try:
            return self._run(seq)
        finally:
            self.endpoints = None


def storage(layout):
    """Specialize the existing scatter/gather program, including its page address calculation."""
    rows, order = layout
    with ir.Context():
        module = ir.Module.parse((MLIR / "storage.mlir").read_text())
        fn = ir.SymbolTable(module.operation)["page_rows"]
        fn.attributes["rsi.bank_order"] = ir.StringAttr.get(order)
        constant, _ = fn.entry_block.operations
        constant.attributes["value"] = ir.IntegerAttr.get(ir.IndexType.get(), rows)
        module.operation.verify()
        return str(module)


class Placement:
    """Local allocation and write fences. One logical sequence name per handoff lifetime."""

    def __init__(self, model, pages, route, role):
        require(role in route.layouts, "unknown placement")
        super().__init__(model, pages, text=storage(route.layouts[role]))
        self.route, self.role = route, role
        self.instance = secrets.token_hex(16)
        self.frozen, self.retired, self.reserved = set(), set(), set()
        self.inbox, self.arrivals = {}, {}
        # The Program digest alone does not identify actual weight bytes.
        self.base_digest = content_digest(model.weights)
        # Local allocation identity never goes on the wire. Equal strides and page numbers
        # cannot establish that the bytes prepared before a grant are still there.
        self._allocation = (self.pool, self.pool.data_ptr())

    def validate_layout(self):
        super().validate_layout()
        pool, address = self._allocation
        require(self.pool is pool and pool.data_ptr() == address, "placement pool changed")


class PlacedStore(Placement, AdapterStore):
    def __init__(self, model, pages, route, role):
        require(route.wire == WIRE, "wrong text protocol")
        super().__init__(model, pages, route, role)

    def open(self, seq, **options):
        require(
            seq not in self.reserved and seq not in self.retired and seq not in self.arrivals,
            "reserved or retired name",
        )
        return super().open(seq, **options)

    def acquire(self, views, frame):
        # Before executing the first Decode step, bind its actual input to the single output claim.
        for view, (l, r) in zip(views, pairwise(frame.segments), strict=True):
            arrival = self.arrivals.get(view.seq)
            if arrival and view.version == arrival.history.view.version:
                require(
                    arrival.claimed
                    and view.epoch == arrival.history.view.epoch + 1
                    and frame.tokens[l:r] == (arrival.history.prediction,),
                    "missing claim or wrong first decode input",
                )
        return super().acquire(views, frame)

    def cancel(self, view):
        require(view.seq not in self.frozen, "frozen writer")
        return super().cancel(view)


def identity(session, adapter, peer):
    db, model = session.store, session.model
    # A changed global precision must not relabel history computed under the prior binding.
    session.identity()
    require(type(peer) is str and len(peer) == 32 and peer != db.instance, "invalid peer")
    db._weight(adapter)
    require(
        not db._poisoned and db.route.layouts[db.role] == (db.page_rows, db.bank_order), "stale placement"
    )
    return {
        "wire": WIRE,
        "route": dict(db.route.layouts),
        "executors": [db.instance, peer] if db.role == "prefill" else [peer, db.instance],
        "revision": REVISION,
        "program": model.digest,
        "generation": model.generation,
        "weights": db.base_digest,
        "adapter": None if adapter is None else asdict(adapter),
        "entry": model.contract,
        "bound": session.plan.bound.digest,
        "position": "text.zero-based.causal",
        "state": "qwen35.stage@1",
        "numeric": [NUMERIC, "segmented-rms@1", "bf16-gdn-fp32", session.precision],
        "backend": [model.device.type, torch.__version__],
        "sampling": "greedy.first-index.source@1",
    }


def checkpoint(binding, history):
    # Route and endpoint incarnations fence GRANT, but do not identify a logical prefix.
    semantic = {k: v for k, v in binding.items() if k not in ("route", "layouts", "executors")}
    identity = (canonical(semantic),)
    if binding["wire"] == WIRE:
        return boundary.text(history, identity)
    require(binding["wire"] == "qwen35.image@1", "unknown state wire")
    require(getattr(history.view.cursor, "pending", None) is None, "partial image transfer")
    return boundary.image(history.view, identity, history.prediction)


def check_history(h, model):
    v = h.view
    require(
        type(v.seq) is str
        and v.seq
        and type(v.epoch) is int
        and 1 <= v.epoch < 2**63 - 1
        and type(v.version) is int
        and 0 <= v.version < 2**63
        and type(v.length) is int
        and 0 < v.length == len(h.tokens) < model.c.max_position_embeddings
        and all(type(n) is int and n > 0 for n in h.cuts)
        and sum(h.cuts) == v.length
        and type(h.prediction) is int
        and 0 <= h.prediction < model.c.vocab_size,
        "incomplete committed history",
    )
    Frame.pack([h.tokens + (h.prediction,)], [0], []).validate(model.c)


def pack(header, tensors):
    meta = canonical(header)
    require(len(meta) <= 8 << 20, "oversize manifest")
    payload = len(meta).to_bytes(4, "big") + meta + save(tensors)
    return digest(payload) + payload


def unpack(packet):
    require(type(packet) is bytes and len(packet) > 36 and digest(packet[32:]) == packet[:32], "bad packet")
    size = int.from_bytes(packet[32:36], "big")
    require(0 < size <= 8 << 20 and 36 + size < len(packet), "manifest framing")
    raw = packet[36 : 36 + size]
    header = json.loads(raw)
    require(canonical(header) == raw, "noncanonical manifest")
    return header, load(packet[36 + size :])


class Sender:
    def __init__(self, session, destination):
        self.s, self.db, self.peer = session, session.store, destination
        require(self.db.role == "prefill", "wrong source placement")
        self.phase = "idle"

    def _history(self, seq):
        s = self.s
        require(not s.scheduler.running and not s.scheduler.waiting and s.pending is None, "queued work")
        h = s.current(seq)
        check_history(h, s.model)
        self.adapter = self.db.adapter(h.view)
        return h

    def _binding(self):
        require(self.db.adapter(self.history.view) is self.adapter, "stale source adapter")
        return identity(self.s, self.adapter, self.peer)

    def freeze(self, seq):
        db, s = self.db, self.s
        if self.phase in ("frozen", "granted") and seq == self.history.view.seq:
            return self.packet
        require(self.phase == "idle" and seq not in db._busy, "busy source")
        h = self.history = self._history(seq)
        self.permit = secrets.token_bytes(32)
        self.binding = self._binding()
        db._busy.add(seq)
        db.frozen.add(seq)
        try:
            values = db.snapshot(h.view)
            db.synchronize()
            check_slots(s.model.c, s.model.device, values, 1, h.view.length)
            self.saved = checkpoint(self.binding, h)
            self.saved.check(db.slots, h.view.length, ready=not db._poisoned, need_prediction=True)
            tensors = {k: t.cpu().contiguous() for k, t in zip(slot_names(s.model), values, strict=True)}
            header = {"identity": self.binding, "history": asdict(h), "grant": digest(self.permit).hex()}
            self.packet = pack(header, tensors)
        except BaseException:
            db.frozen.remove(seq)
            db._busy.remove(seq)
            raise
        self.key, self.phase = self.packet[:32], "frozen"
        return self.packet

    def grant(self, ready):
        require(self.phase in ("frozen", "granted") and ready == b"READY" + self.key, "invalid ready")
        seq = self.history.view.seq
        require(
            self.s.current(seq) is self.history and seq in self.db.frozen and self._binding() == self.binding,
            "stale source",
        )
        checkpoint(self.binding, self.history).check(
            self.db.slots,
            self.history.view.length,
            expected=self.saved,
            ready=not self.db._poisoned,
            need_prediction=True,
        )
        self.phase = "granted"
        return b"GRANT" + self.key + self.permit

    def cancel(self):
        if self.phase == "cancelled":
            return b"ABORT" + self.key
        require(self.phase == "frozen", "cannot revoke grant")
        seq = self.history.view.seq
        self.db.frozen.remove(seq)
        self.db._busy.remove(seq)
        self.db.cancel(self.history.view)
        self.phase, self.packet = "cancelled", None
        return b"ABORT" + self.key

    def retire(self, ack):
        require(self.phase in ("granted", "retired") and ack == b"ACK" + self.key, "invalid ack")
        if self.phase == "granted":
            db, view = self.db, self.history.view
            db.retired.add(view.seq)
            db._busy.remove(view.seq)
            try:
                db.close(view)
            except BaseException:
                db._busy.add(view.seq)
                raise
            db.frozen.remove(view.seq)
            self.phase, self.packet = "retired", None
        return ack


@dataclass
class Incoming:
    history: History
    saved: boundary.Boundary
    origin: View
    adapter: object
    binding: dict
    proof: str
    checksum: str
    image: Image | None
    published: bool = False
    claimed: bool = False


class Receiver:
    def __init__(self, session, adapter, origin):
        self.s, self.db, self.adapter, self.peer = session, session.store, adapter, origin
        require(self.db.role == "decode", "wrong target placement")

    def _verify_image(self, image, length, checksum):
        db = self.db
        values = list(image.fixed)
        for i in db.kv:
            values[i] = db._empty[i].new_empty((length, *db._empty[i].shape[1:]))
        try:
            db._transfer(image.table, 0, length, values)
        finally:
            try:
                db.synchronize()
            except BaseException:
                db._poisoned = True
                db._quarantine = (image, values)
                raise
        check_slots(db.model.c, db.model.device, values, 1, length)
        require(content_digest(values) == checksum, "restore mismatch")

    def _restore(self, values, length, checksum):
        db = self.db
        pages = db._alloc(db.cost(0, length), interval=(0, length))
        local = image = None
        try:
            local = tuple(t.to(device=db.model.device, copy=True) for t in values)
            db._transfer(pages, 0, length, local, private=pages)
            fixed = tuple(None if i in db.kv else t for i, t in enumerate(local))
            image = Image(pages, fixed)
            self._verify_image(image, length, checksum)
            return image
        except BaseException:
            if db._poisoned:
                raise
            try:
                db.synchronize()
            except BaseException:
                db._poisoned = True
                db._quarantine = (pages, local, image)
                raise
            db._ref(pages, -1)
            raise

    def _binding(self):
        return identity(self.s, self.adapter, self.peer)

    def _history(self, h):
        require(
            type(h) is dict
            and set(h) == {"view", "tokens", "cuts", "prediction"}
            and type(h["view"]) is dict
            and set(h["view"]) == {"seq", "epoch", "version", "length"}
            and type(h["tokens"]) is list
            and type(h["cuts"]) is list,
            "invalid history schema",
        )
        view = View(**h["view"])
        history = History(view, tuple(h["tokens"]), tuple(h["cuts"]), h["prediction"])
        check_history(history, self.db.model)
        return history

    def prepare(self, packet):
        db = self.db
        meta, tensors = unpack(packet)
        key = packet[:32]
        if key in db.inbox:
            require(db.inbox[key] is not None, "cancelled transfer")
            require(db.inbox[key].adapter is self.adapter, "adapter mismatch on retry")
            require(db.inbox[key].binding["executors"] == [self.peer, db.instance], "foreign retry")
            return b"READY" + key
        binding = self._binding()
        require(
            type(meta) is dict
            and set(meta) == {"identity", "history", "grant"}
            and canonical(meta["identity"]) == canonical(binding)
            and type(meta["grant"]) is str
            and len(meta["grant"]) == 64,
            "incompatible placement, model, numeric policy or adapter",
        )
        history = self._history(meta["history"])
        view = history.view
        seq = view.seq
        require(
            seq not in db._current
            and seq not in db._epochs
            and seq not in db.reserved
            and seq not in self.s.ledger
            and seq not in db._busy,
            "target sequence already used",
        )
        names = slot_names(db.model)
        require(len(names) == len(tensors) and set(tensors) == set(names), "incomplete snapshot")
        values = tuple(tensors[name] for name in names)
        check_slots(db.model.c, torch.device("cpu"), values, 1, view.length)
        require(all(torch.isfinite(t).all().item() for t in values), "nonfinite state")
        checksum = content_digest(values)
        saved = checkpoint(binding, history)
        saved.check(db.slots, view.length, ready=not db._poisoned, need_prediction=True)
        image = self._restore(values, view.length, checksum)
        db.reserved.add(seq)
        db._readers[key] = self.adapter
        db.inbox[key] = Incoming(history, saved, view, self.adapter, binding, meta["grant"], checksum, image)
        return b"READY" + key

    def abort(self, message):
        require(type(message) is bytes and len(message) == 37 and message.startswith(b"ABORT"), "bad abort")
        key = message[5:]
        db = self.db
        item = db.inbox.get(key)
        if item is not None:
            require(not item.published, "already published")
            require(item.binding["executors"] == [self.peer, db.instance], "foreign cancellation")
            db._ref(item.image.table, -1)
            db.reserved.remove(item.history.view.seq)
            del db._readers[key]
        db.inbox[key] = None  # Tombstone also covers abort-before-prepare.
        return b"ABORTED" + key

    def install(self, grant):
        require(type(grant) is bytes and len(grant) == 69 and grant.startswith(b"GRANT"), "bad grant")
        db, key = self.db, grant[5:37]
        item = db.inbox.get(key)
        require(item is not None and digest(grant[37:]).hex() == item.proof, "unknown or invalid grant")
        require(item.adapter is self.adapter, "foreign destination adapter")
        require(item.binding["executors"] == [self.peer, db.instance], "foreign grant")
        if item.published:
            return b"ACK" + key
        old = item.history.view
        seq = old.seq
        require(
            old is item.origin
            and key in db._readers
            and db._readers[key] is self.adapter
            and seq in db.reserved
            and seq not in db._current
            and seq not in self.s.ledger
            and item.binding == self._binding()
            and all(db.refs[db._validate(p)] == 1 for p in item.image.table),
            "stale destination",
        )
        # A grant may arrive long after READY. Revalidate the physical bytes at publication.
        self._verify_image(item.image, old.length, item.checksum)
        checkpoint(item.binding, item.history).check(
            db.slots,
            old.length,
            expected=item.saved,
            ready=db._complete_image(item.image, old.length),
            need_prediction=True,
        )
        # Single host owner. All fallible validation and device work precede visibility.
        view = replace(old, epoch=old.epoch + 1)
        history = replace(item.history, view=view)
        db.arrivals[seq] = item
        db._owners[seq] = item.adapter
        db._current[seq] = (view, item.image)
        self.s.ledger[seq] = history
        db.reserved.remove(seq)
        del db._readers[key]
        item.published, item.image = True, None
        db.events.append(("install", seq, view.epoch, view.length))
        return b"ACK" + key

    def claim(self, ack):
        """Only Decode may deliver the pending greedy token. Never re-sample the prompt."""
        require(type(ack) is bytes and len(ack) == 35 and ack.startswith(b"ACK"), "invalid ack")
        item = self.db.inbox.get(ack[3:])
        require(item is not None and item.published and not item.claimed, "missing or claimed output")
        old = item.origin
        require(old.seq in self.s.ledger, "cancelled output")
        h = self.s.current(old.seq)
        require(
            item.adapter is self.adapter
            and item.binding == self._binding()
            and h.view.epoch == old.epoch + 1
            and h.view.version == old.version
            and self.db.adapter(h.view) is item.adapter
            and h.prediction == item.history.prediction,
            "stale output",
        )
        checkpoint(item.binding, h).check(
            self.db.slots,
            h.view.length,
            expected=item.saved,
            ready=not self.db._poisoned,
            need_prediction=True,
        )
        item.claimed = True
        return h.prediction
