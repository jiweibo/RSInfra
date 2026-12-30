"""RFC 0008. Verify and lower a host MLIR step with invocation-local resource tickets."""

import hashlib
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import acceptance
import model_input as inputs
import model_ir
import torch
from executor import lower
from iree.compiler import ir
from packed_model import Frame, require
from state_ir import Store, View

STREAMS = "engine.streams@1"
PROGRAM = Path(__file__).resolve().parents[1] / "mlir" / "engine-step.mlir"
ROWS = inputs.BASE[3].type
FRAME = inputs.frame_type()
SCORES = "tensor<?x?xbf16>"


@dataclass(frozen=True)
class Work:
    view: View
    tokens: tuple[int, ...]
    ticket: acceptance.Ticket | None = None


def host_family(frame_type):
    return {
        FRAME: "engine",
        inputs.frame_type(images=True): "image",
        inputs.frame_type(memory=True): "memory",
    }[frame_type]


def verify_step(module, contract=model_ir.PACKED, scores_type=SCORES, frame_type=FRAME):
    """Restrict tickets to their intended consumers before resolving any host imports."""
    module.operation.verify()
    table = ir.SymbolTable(module.operation)
    step = table["step"]
    abi = step.attributes["rsi.contract"].value
    streams = abi == STREAMS
    lanes = {}
    require(
        str(step.type) == f"(index, {ROWS}) -> index"
        and len(step.body.blocks) == 1
        and abi in ("engine.step@1", STREAMS),
        "invalid step ABI",
    )
    ops = iter(step.entry_block.operations)

    def check(name, args, results, effect=None):
        op = next(ops, None)
        require(
            op is not None
            and op.operation.name == "func.call"
            and op.attributes["callee"].value == name
            and op.attributes["rsi.site"].value == name
            and list(op.operands) == args
            and [str(v.type) for v in op.results] == results,
            f"invalid ticket flow at {name}",
        )
        device = streams and effect and name != "await"
        if streams and effect:
            require(
                "rsi.effect" in op.attributes and op.attributes["rsi.effect"].value == effect,
                f"wrong stream effect at {name}",
            )
        if device:
            require("rsi.stream" in op.attributes, "missing stream")
            lanes[name] = op.attributes["rsi.stream"].value
            require(lanes[name] in ("s0", "s1"), "unknown stream")
        elif streams:
            require("rsi.stream" not in op.attributes, "host operation on device")
        fn = table[name]
        allowed = {"host." + name}
        if name == "finish":
            allowed.add("host.discard")
        family = host_family(frame_type) if name != "stage" else "engine"
        require(
            fn.is_external
            and "rsi.native" in fn.attributes
            and fn.attributes["rsi.contract"].value == f"{family}.{name}@{2 if device else 1}"
            and fn.attributes["rsi.impl"].value in allowed,
            f"invalid host import {name}",
        )
        return list(op.results)

    work, rows = step.arguments
    (frame,) = check("pack", [work, rows], [frame_type])
    event = ["index"] if streams else []
    lease, *read = check("acquire", [work, frame], ["index", *event], "read.view")
    scores, writes, *done = check(
        "invoke", [frame, lease, *read], [scores_type, "index", *event], "produce.updates"
    )
    invoke = table["invoke"].attributes
    require(
        invoke["rsi.entry"].value == "extend" and invoke["rsi.model"].value == contract,
        "incompatible model entry",
    )
    ready, *stored = check("stage", [writes, *done], ["index", *event], "write.private")
    if streams:
        (ready,) = check("await", [ready, *stored], ["index"], "wait.host")
    (result,) = check("finish", [work, frame, scores, ready], ["index"])
    ret = next(ops, None)
    require(
        ret is not None and ret.operation.name == "func.return" and list(ret.operands) == [result],
        "expected exactly one resolution",
    )
    return lanes


class Engine:
    """One compiled step and one immutable model binding. One host step at a time."""

    frame_type = FRAME

    def __init__(self, model, program=None, *, store=None):
        self.model = model
        require(
            model.entry.contract == model.contract
            and model.entry.symbol == "extend"
            and self.frame_type
            == inputs.frame_type(
                images=model.entry.fusion == "inject", memory=model.entry.fusion == "memory"
            ),
            "incompatible model entry",
        )
        self.store = Store(model) if store is None else store
        require(self.store.model is model, "foreign store binding")
        self.history = []
        self._scope = None
        self._authorized = None
        scores = f"tensor<?x?x{model.score_type}>"
        if program is None:
            program = PROGRAM.read_text().replace(model_ir.PACKED, model.contract).replace(SCORES, scores)
            if self.frame_type != FRAME:
                program = program.replace("tuple<!ids, !ids, !rows, !rows, !ids>", self.frame_type)
                for name in ("pack", "acquire", "invoke", "finish"):
                    program = program.replace(
                        f"engine.{name}@1", f"{host_family(self.frame_type)}.{name}@1"
                    )
        self.text = program
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()
        adapters = {
            "host.pack": self._pack,
            "host.acquire": self._acquire,
            "host.invoke": self._invoke,
            "host.stage": self._stage,
            "host.finish": self._finish,
            "host.discard": self._discard,
        }
        with ir.Context():
            module = ir.Module.parse(self.text)
            lanes = verify_step(module, model.contract, scores, self.frame_type)
            if lanes:
                from streams import StreamStep

                self._run = StreamStep(module, self, lanes, adapters)
            else:
                self._run = lower(module, "step", adapters)

    def _put(self, value):
        ticket = len(self._objects)
        self._objects.append(value)
        return ticket

    def _pack(self, work, rows):
        items = self._objects[work]
        frame = Frame.pack([item.tokens for item in items], [item.view.length for item in items], rows)
        frame.validate(self.model.c)
        self._record["frame"] = asdict(frame)
        return frame

    def _acquire(self, work, frame):
        views = [item.view for item in self._objects[work]]
        batch = self._scope.enter_context(self.store.acquire(views, frame))
        batch.workspace = self._workspace
        batch.lowered_stage = self._lowered_stage
        return self._put(batch)

    def _trace(self, site, inputs, result):
        value = result[0] if isinstance(result, tuple) else result
        self._record["sites"].append((site, tuple(inputs[0].shape), tuple(value.shape)))

    def _invoke(self, frame, lease):
        batch = self._objects[lease]
        require(batch.frame is frame, "wrong frame for lease")
        scores, pending = batch.extend(trace=self._trace, execute=self._bound)
        return scores, self._put((batch, pending))

    def _stage(self, writes):
        batch, pending = self._objects[writes]
        self._record["updates"] = [tuple(t.shape) for t in pending]
        return self._put((batch, batch.stage(pending)))

    def _discard(self, work, frame, scores, ready):
        return self._finish(work, frame, scores, ready, discard=True)

    def _finish(self, work, frame, scores, ready, *, discard=False):
        batch, deltas = self._objects[ready]
        items = self._objects[work]
        choices = []
        for item, (l, r), delta in zip(items, pairwise(frame.segments), deltas, strict=True):
            rows = [i for i, row in enumerate(frame.readouts) if l <= row < r]
            selected = scores[rows]
            end = item.view.length + r - l
            keep = None if discard else end
            if item.ticket is not None:
                require(not discard and self._decide is not None, "missing trial verifier")
                expected = (r - 1,) if item.ticket.replay else tuple(range(l, r))
                require(tuple(frame.readouts[i] for i in rows) == expected, "wrong trial readout rows")
                proposal = self._decide(item, selected.clone())
                keep = acceptance.verify(
                    item.ticket, item, selected, proposal, self.store.view(item.view.seq) is not item.view
                )
                if proposal.accepted:
                    # Only the committed root may supply a zero-acceptance correction.
                    # A readout inside a longer trial is not a proof for the shorter cut.
                    target = item.view.length + proposal.accepted
                    exact, retry, resolved = batch.recovery(
                        item.view, delta, target, readout=target == end, replay=item.ticket.can_replay
                    )
                    require(
                        (exact, retry, resolved) == (proposal.publish, bool(proposal.replay), proposal.end),
                        "trial recovery mismatch",
                    )
            elif not discard and self._decide is not None:
                keep = self._decide(item, selected.clone())
            require(
                keep is None or type(keep) is int and keep == end,
                "missing exact prefix, discard and replay",
            )
            choices.append((item.view, keep, selected))
        # Check every decision and finish routing before exposing any state.
        for view, keep, _ in choices:
            if keep is not None:
                require(self.store.view(view.seq) is view, "stale decision")
        self.store.synchronize()
        for (view, keep, _), delta in zip(choices, deltas, strict=True):
            batch.validate(view, delta, keep)
        outputs = {}
        for (view, keep, selected), delta in zip(choices, deltas, strict=True):
            updated = batch.finish(view, delta, keep)
            self._record["published"][view.seq] = asdict(updated) if updated else None
            if updated:
                outputs[view.seq] = selected
        return self._put(outputs)

    @torch.inference_mode()
    def step(self, work, readouts, *, decide=None, _bound=None, _workspace=None, _stage=None):
        """Return logits per published sequence in its readout order. None from decide means discard."""
        require(self._scope is None, "reentrant step")
        items = tuple(work)
        require(items and all(type(x.tokens) is tuple and x.tokens for x in items), "empty work")
        require(all(x.ticket is self._authorized for x in items), "unauthorized speculative dispatch")
        first = self.model.calls
        self._record = {
            "model": self.model.digest,
            "engine": self.digest,
            "views": [asdict(x.view) for x in items],
            "sites": [],
            "published": {},
            "ops": [],
        }
        self.history.append(self._record)
        self._objects = []
        self._decide = decide
        self._bound, self._workspace, self._lowered_stage = _bound, _workspace, _stage
        try:
            with ExitStack() as scope:
                self._scope = scope
                result = self._run(
                    self._put(items),
                    tuple(readouts),
                    trace=lambda name, args, out: self._record["ops"].append(name),
                )
                return self._objects[result]
        finally:
            self._record["calls"] = self.model.calls - first
            self._objects.clear()
            self._scope = self._decide = self._bound = self._workspace = self._lowered_stage = None
