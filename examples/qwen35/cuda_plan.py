"""RFC 0020. A concrete single-row lowering of a verified packed Plan."""

from dataclasses import dataclass
from functools import partial
from time import perf_counter_ns

import model_ir
import native
import torch
from executor import lower
from iree.compiler import ir
from lora import AdapterStore
from packed_binding import CATALOG, artifact_id, sha
from packed_model import require
from paged import PagedStore
from plan import Plan
from rules import MLIR


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def dispatch(site, ticket):
    getattr(ticket, site)()
    return ticket


def decode_recipe(db, *, image_capacity=None):
    """Specialize a local recipe. A page table or a capture never crosses a placement boundary."""
    with ir.Context():
        module = ir.Module.parse((MLIR / "cuda-plan.mlir").read_text())
        attrs = ir.SymbolTable(module.operation)["prepare"].attributes
        attrs["rsi.page_rows"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), db.page_rows)
        attrs["rsi.bank_order"] = ir.StringAttr.get(db.bank_order)
        if image_capacity is not None:
            attrs["rsi.model"] = ir.StringAttr.get(model_ir.IMAGE_ENTRY)
            attrs["rsi.capacity"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), image_capacity)
        module.operation.verify()
        return str(module)


class Recipe:
    """Bind the prepare/submit chains. No device call may skip its immediate producer."""

    def __init__(self, bridges, text=None, *, image=False):
        self.text = (MLIR / "cuda-plan.mlir").read_text() if text is None else text
        self.digest = sha(self.text)
        prepare = ("allocate", "warm", "capture", "seal")
        steps = ["update"]
        for i, layer in enumerate(bridges):
            steps.extend((f"segment.{i}", f"context.{layer}"))
        steps.extend((f"segment.{len(bridges)}", "record", "wait"))
        with ir.Context():
            module = ir.Module.parse(self.text)
            module.operation.verify()
            table = ir.SymbolTable(module.operation)
            attrs = table["prepare"].attributes
            if image:
                require("rsi.model" in attrs and attrs["rsi.model"].value == model_ir.IMAGE_ENTRY,
                        "image graph ABI")
            else:
                require("rsi.model" not in attrs, "unexpected graph model")
            for attr, high in [("capacity", 128 if image else 64), ("warmup", 16), ("page_rows", 64)]:
                value = attrs["rsi." + attr]
                require(str(value.type) == "i64" and 1 <= value.value <= high, "invalid " + attr)
                setattr(self, attr, value.value)
            order = attrs["rsi.bank_order"].value
            require(order in ("kv", "vk"), "invalid bank order")
            self.layout = (self.page_rows, order)
            for name, sites in (("prepare", prepare), ("submit", steps)):
                fn = table[name]
                require(
                    str(fn.type) == "(index) -> index"
                    and len(fn.body.blocks) == 1
                    and fn.attributes["rsi.contract"].value == f"graph.{name}@1",
                    "graph ABI",
                )
                *ops, ret = fn.entry_block.operations
                require(len(ops) == len(sites), "missing graph effect")
                token, imports = fn.arguments[0], {}
                for op, site in zip(ops, sites, strict=True):
                    symbol = site.split(".")[0]
                    decl = table[symbol]
                    require(
                        op.operation.name == "func.call"
                        and op.attributes["callee"].value == symbol
                        and op.attributes["rsi.site"].value == site
                        and list(op.operands) == [token]
                        and decl.is_external
                        and str(decl.type) == "(index) -> index"
                        and "rsi.native" in decl.attributes
                        and decl.attributes["rsi.impl"].value == "cuda." + symbol
                        and decl.attributes["rsi.contract"].value == f"graph.{symbol}@1",
                        "graph dependency at " + site,
                    )
                    imports["cuda." + symbol] = partial(dispatch, symbol)
                    token = op.result
                require(
                    ret.operation.name == "func.return" and list(ret.operands) == [token], "missing fence"
                )
                setattr(self, name, lower(module, name, imports))


def stamp(tensor):
    return (
        id(tensor),
        tensor.data_ptr(),
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tensor.stride(),
    )


def adapter(store, view):
    return store.adapter(view) if store.model.lora else None


class Image:
    """Own every direct graph argument and bridge until the last consumer is fenced."""

    def __init__(self, plan, view):
        self.plan, self.model, self.db = plan, plan.model, plan.store
        self.recipe, self.generation = plan.recipe, plan.generation
        self.owner = adapter(self.db, view)
        self.view = view
        self.capacity = self.recipe.capacity
        self.graphs, self.links, self.sites = [], [], []
        self.recording = self.ready = False
        self.cost = {}

    def allocate(self):
        start = perf_counter_ns()
        model, db = self.model, self.db
        device = model.device
        self.pool = db.pool
        self.ids = torch.zeros(1, dtype=torch.int64, device=device)
        self.position = torch.zeros_like(self.ids)
        self.extra = ()
        if model.contract == model_ir.IMAGE_ENTRY:
            # The captured @extend still has @inject and @mrope. Only the causal
            # position indexes K/V. The three rotary coordinates have their own storage.
            self.extra = (
                self.ids.new_zeros((3, 1)),
                self.ids.new_empty((0,)),
                model.weights[0].new_empty((0, model.c.hidden_size)),
            )
        self.rows = torch.zeros(self.capacity, dtype=torch.int64, device=device)
        self.segments = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
        self.readout = torch.zeros(1, dtype=torch.int32, device=device)
        # The host branch in mix is fixed at capture. Every admitted replay has a
        # positive past. The changing attention length comes from stage and bridge.
        require(self.view.length > 0, "decode graph requires history")
        self.splits = torch.tensor([0, self.view.length], dtype=torch.int64, device="cpu")
        self.fixed = {i: torch.zeros_like(t) for i, t in enumerate(db._empty) if i not in db.kv}
        self.params = db.parameters((self.view,)) if model.lora else ()
        self.weights = model.weights
        bound = self.plan.bound
        selected = self.plan.selected.id
        fn = CATALOG[selected]
        require(artifact_id(fn) == bound.artifact and sha(bound.text) == bound.digest, "stale artifact")
        self.implementation = fn
        # Use the actual specialized @extend. Change only the storage and context part of attention.
        imports = dict(model.adapters)
        imports["torch.full_attention"] = self.attention
        with ir.Context():
            module = ir.Module.parse(bound.text)
            module.operation.verify()
            self.expected_sites = [
                op.attributes["rsi.site"].value
                for op in ir.SymbolTable(module.operation)["extend"].entry_block.operations
                if op.operation.name == "func.call"
            ]
            self.execute = lower(module, "extend", imports, overrides={"mlp_selected": (selected, fn)})
        self.db.synchronize()
        self.cost["allocate_ms"] = elapsed(start)

    def attention(self, x, segments, splits, first, second, cos, sin, *weights):
        history = [t.transpose(0, 1).unsqueeze(0).contiguous() for t in (first, second)]
        out, k, v = native.attention(
            self.model.c, x[None], *history, cos, sin, *weights, slot=self.position, core=self.bridge
        )
        # State ABI returns only the appended row, independently allocated for each bank.
        return (out[0], *(t.index_select(2, self.position)[0].transpose(0, 1) for t in (k, v)))

    def forward(self, pool):
        db = self.db
        # Captured indirection. Every element is a validated physical row number, including padding.
        banks = pool.view(len(db.kv), -1, db.width).index_select(1, self.rows)
        state = dict(self.fixed)
        for i, bank in zip(db.kv, banks.unbind(0), strict=True):
            state[i] = bank.view(self.capacity, *db._empty[i].shape[1:])
        return self.execute(
            self.ids,
            self.position,
            self.segments,
            self.readout,
            self.splits,
            *self.extra,
            *self.weights,
            *(state[i] for i in range(len(state))),
            *self.params,
            trace=self.observe if self.recording else None,
        )

    def observe(self, name, args, value):
        self.sites.append(name)

    def warm(self):
        start = perf_counter_ns()
        # No user rows or state writes during warmup. Capture records reads but does not execute them.
        dummy = self.pool.new_zeros((len(self.db.kv), 1, 1, self.db.width))
        self.valid = 1
        for _ in range(self.recipe.warmup):
            self.forward(dummy)
        self.db.synchronize()
        self.cost["warm_ms"] = elapsed(start)

    def begin(self):
        graph = torch.cuda.CUDAGraph()
        self.graphs.append(graph)
        graph.capture_begin()

    def bridge(self, q, k, v):
        if not self.recording:
            return native.attention_context(q, k[:, :, : self.valid], v[:, :, : self.valid])
        self.graphs[-1].capture_end()
        output = torch.empty_like(q, memory_format=torch.contiguous_format)
        self.links.append((q, k, v, output))
        self.begin()
        return output

    def capture(self):
        start = perf_counter_ns()
        self.recording = True
        try:
            self.begin()
            self.outputs = self.forward(self.pool)
        finally:
            if torch.cuda.is_current_stream_capturing():
                self.graphs[-1].capture_end()
            self.recording = False
        self.cost["capture_ms"] = elapsed(start)

    def direct(self):
        return (
            self.pool,
            self.ids,
            self.position,
            *self.extra,
            self.rows,
            self.readout,
            *self.fixed.values(),
            *self.params,
            *self.weights,
            *(x for link in self.links for x in link),
            *self.outputs,
        )

    def seal(self):
        self.db.synchronize()
        require(
            len(self.graphs) == 1 + len(self.plan.bridges)
            and len(self.links) == len(self.plan.bridges)
            and self.sites == self.expected_sites
            and len(set(self.sites)) == len(self.sites)
            and len(self.outputs) == 1 + len(self.model.schema),
            "incomplete capture",
        )
        self.pins = self.direct()
        self.addresses = tuple(map(stamp, self.pins))
        self.handles = tuple(self.graphs)
        self.view = self.execute = None
        self.ready = True

    def stable(self):
        return (
            self.pool is self.db.pool
            and tuple(self.graphs) == self.handles
            and tuple(map(stamp, self.direct())) == self.addresses
        )

    def stage(self, view, tokens, positions, state, extra=()):
        db = self.db
        db._check_view(view)
        require(len(extra) == len(self.extra), "wrong graph frame arity")
        if self.extra:
            db.check_inputs(view, tokens, positions, *extra)
            self.extra[0].copy_(extra[0])
        table = db.describe(view)
        require(
            len({n for n, _ in table}) == len(table) == (view.length + db.page_rows - 1) // db.page_rows,
            "invalid table",
        )
        self.valid = view.length + 1
        require(1 < self.valid <= self.capacity, "graph capacity")
        self.splits[1] = view.length
        ids = [table[i // db.page_rows][0] * db.page_rows + i % db.page_rows for i in range(view.length)]
        ids.extend([ids[0]] * (self.capacity - view.length))
        self.rows.copy_(torch.tensor(ids, device=self.model.device, dtype=torch.int64))
        self.ids.copy_(tokens)
        self.position.copy_(positions)
        self.readout.zero_()
        for i, t in self.fixed.items():
            t.copy_(state[i])
        return table


@dataclass(eq=False)
class Launch:
    image: Image
    view: object
    serial: int
    trace: dict
    inputs: tuple = ()
    event: object = None
    complete: bool = False

    def update(self):
        image, view = self.image, self.view
        db = image.db
        require(view.seq in db._busy and image.ready and image.stable(), "unleased or moved graph")
        args = self.inputs
        end = 5 + len(image.extra)
        start = end + len(image.weights)
        if image.model.lora:
            db.check_parameters((view,), *image.params)
        self.trace["pages"] = image.stage(
            view, args[0], args[1], args[start : start + len(image.model.schema)], args[5:end]
        )

    def segment(self):
        i = self.trace["submitted"]
        require(i == self.trace["contexts"] and not self.event, "wrong segment order")
        self.image.graphs[i].replay()
        self.trace["submitted"] += 1

    def context(self):
        i = self.trace["contexts"]
        require(i + 1 == self.trace["submitted"], "missing segment")
        q, k, v, output = self.image.links[i]
        output.copy_(self.image.bridge(q, k, v))
        self.trace["contexts"] += 1

    def record(self):
        require(
            self.trace["submitted"] == len(self.image.graphs)
            and self.trace["contexts"] == len(self.image.links)
            and self.event is None,
            "incomplete replay",
        )
        self.event = torch.cuda.current_stream(self.image.model.device).record_event()
        self.image.plan.fence = (self, self.serial, self.event)

    def wait(self):
        plan = self.image.plan
        require(
            not self.complete
            and self.event is not None
            and plan.fence == (self, self.serial, self.event)
            and self.serial == plan.serial,
            "stale completion",
        )
        self.event.synchronize()
        require(self.event.query(), "unconfirmed replay")
        plan.fence = None
        self.complete = True

    def invoke(self, *values, trace):
        require(not self.inputs, "duplicate graph launch")
        self.inputs = values
        self.image.recipe.submit(self, trace=lambda site, *_: self.trace["effects"].append(site))
        require(self.complete, "missing graph completion")
        return self.image.outputs


class CudaPlan(Plan):
    """Opt-in backend. Only admission may select eager. No retry after entering Engine.step."""

    def __init__(self, engine, *, recipe=None, **options):
        super().__init__(engine, **options)
        self.recipe = Recipe(self.bridges, recipe, image=self.image_cursor)
        self.image = self.active = self.fence = None
        self.generation = self.serial = 0
        self.preparation = None
        self._recipe = (
            self.recipe,
            self.recipe.digest,
            self.recipe.capacity,
            self.recipe.warmup,
            self.recipe.layout,
            self.recipe.prepare,
            self.recipe.submit,
        )

    def validate(self):
        super().validate()
        r = self.recipe
        require(
            (r, r.digest, r.capacity, r.warmup, r.layout, r.prepare, r.submit) == self._recipe
            and sha(r.text) == r.digest,
            "changed graph recipe",
        )

    def release(self):
        require(
            self.active is None
            and self.fence is None
            and self.engine._scope is None
            and not self.store._busy
            and not self.store._poisoned,
            "graph still in use",
        )
        if self.image:
            self.store.synchronize()
            self.image.ready = False
            self.image = None

    def supports_placement(self, view):
        db = self.store
        if type(db) in (PagedStore, AdapterStore):
            return True
        from transfer import PlacedStore

        if type(db) is not PlacedStore or db.role != "decode":
            return False
        arrival = db.arrivals.get(view.seq)
        # No imported executable or address is valid here. Only a locally claimed
        # destination may prepare an image. PlacedStore.acquire still checks the token.
        return bool(
            arrival
            and arrival.published
            and arrival.claimed
            and view.epoch == arrival.history.view.epoch + 1
            and db.adapter(view) is arrival.adapter
        )

    @torch.inference_mode()
    def prepare(self, view):
        self.validate()
        self.store._check_view(view)
        self.store._check_pool()
        require(self.image is None and self.engine._scope is None and not self.store._busy, "busy capture")
        require(self.supports_placement(view), "unsupported placement")
        require(self.store.layout[:2] == self.recipe.layout, "unsupported capture layout")
        require(0 < view.length < self.recipe.capacity, "decode graph requires history and room")
        require(self._match(1) == self.selected, "implementation changed")
        if self.model.device.type != "cuda":
            return None
        start = perf_counter_ns()
        self.generation += 1
        device = self.model.device
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        image = Image(self, view)
        stages = []
        with torch.cuda.stream(side):
            try:
                self.recipe.prepare(image, trace=lambda site, *_: stages.append(site))
                require(image.ready, "unsealed capture")
            finally:
                try:
                    side.synchronize()
                except RuntimeError:
                    self.store._poisoned = True
                    self.store._quarantine = (side, image)
                    raise
        self.image = image
        self.preparation = {
            **image.cost,
            "total_ms": elapsed(start),
            "effects": stages,
            "warmup": self.recipe.warmup,
            "captured": len(image.graphs),
            "sites": len(image.sites),
            "generation": self.generation,
            "direct_tensors": len(image.pins),
            "bound": self.bound.digest,
        }
        return self.generation

    def admit(self, work, readouts, generation):
        self.validate()
        db = self.store
        require(work and not self.active and self.engine._scope is None, "busy graph owner")
        for item in work:
            db._check_view(item.view)
            require(item.view.seq not in db._busy, "busy writer")
        t, b, r = sum(len(item.tokens) for item in work), len(work), len(readouts)
        require(self._match(t) == self.selected, "implementation changed")
        view = work[0].view
        end = view.length + t
        if not self.supports_placement(view):
            return "placement"
        if db.layout[:2] != self.recipe.layout:
            return "graph-layout"
        if t != 1 or b != 1 or readouts != (0,) or not view.length or end > self.recipe.capacity:
            return "shape-or-capacity"
        image = self.image
        if (
            not image
            or not image.ready
            or (generation is not None and (type(generation) is not int or generation != self.generation))
        ):
            return "not-captured"
        if image.plan.bound.digest != self.bound.digest:
            return "implementation"
        if image.plan is not self or image.recipe is not self.recipe or image.generation != self.generation:
            return "foreign-capture"
        require(image.implementation is CATALOG[self.selected.id], "stale graph implementation")
        if image.owner is not adapter(db, view):
            return "adapter-version"
        if not image.stable():
            return "address-changed"
        if not self.rules.guard(t, b, r, end, True, True, True):
            return "plan-guard"
        return "graph"

    def step(self, work, readouts, *, decide=None, generation=None):
        self.last_execution = None
        items, rows = tuple(work), tuple(readouts)
        mode = self.admit(items, rows, generation)
        if mode != "graph":
            start = len(self.traces)
            try:
                return super().step(items, rows, decide=decide)
            finally:
                if len(self.traces) > start:
                    self.traces[start].update(graph_guard=mode, submitted=0)
        self.store._check_pool()
        image = self.image
        self.serial += 1
        trace = {
            "backend": "cuda-graph",
            "graph_guard": mode,
            "generation": self.generation,
            "serial": self.serial,
            "bound": self.bound.digest,
            "impl": self.selected.id,
            "effects": [],
            "submitted": 0,
            "contexts": 0,
            "published": False,
        }
        self.traces.append(trace)
        self.active = launch = Launch(image, items[0].view, self.serial, trace)
        before = self.model.calls

        def resolve(item, scores):
            result = item.view.length + 1 if decide is None else decide(item, scores)
            self.validate()
            require(
                self.image is image
                and image.ready
                and image.stable()
                and launch.complete
                and image.generation == self.generation
                and image.owner is adapter(self.store, item.view),
                "capture invalidated before publish",
            )
            return result

        try:
            out = self._dispatch(trace, items, rows, resolve, launch.invoke)
            trace["published"] = bool(out)
            return out
        except BaseException:
            # ExitStack/StreamStep drain or quarantine every submitted operation before unwind.
            image.ready = False
            trace["abort"] = True
            if self.store._poisoned:
                self.store._graph_quarantine = launch
            else:
                self.fence = None
            raise
        finally:
            trace["calls"] = self.model.calls - before
            self.active = None
