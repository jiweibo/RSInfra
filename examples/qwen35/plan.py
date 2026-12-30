"""RFC 0011. Plan binding and Graph trace validation. Real model launches are always eager."""

from dataclasses import dataclass
from functools import partial

import resources
import torch
from engine_ir import Engine
from framework import Registry, Request
from iree.compiler import ir
from lowering import lower_stage, specialize_plan
from packed_binding import CATALOG, DEFAULT, ROUTED, SEGMENTED, build, catalog
from packed_model import require
from rules import LIMIT, Rules

GUARD = {"guard": ("plan.guard@1", "(index, index, index, index, i1, i1, i1) -> i1")}
EVENTS = (
    ("reserve", "acquire.lease"),
    ("gather", "read.view"),
    ("dispatch", "produce.updates"),
    ("scatter", "write.private"),
    ("complete", "wait.stream"),
    ("resolve", "consume.delta"),
)


def verify_memory(regions):
    required = {"input": (0, 3), "hidden": (1, 4), "staging": (3, 5)}
    live, slots = [], {}
    for record in regions:
        name, space = record["name"].value, record["space"].value
        fields = [record[key] for key in ("offset", "bytes", "begin", "end")]
        require(all(isinstance(v, ir.IntegerAttr) and str(v.type) == "i64" for v in fields), "scratch ABI")
        start, size, lo, hi = [v.value for v in fields]
        require(
            space == "device"
            and name in required
            and size >= 8192
            and start >= 0
            and start % 256 == 0
            and start + size <= LIMIT
            and 0 <= lo < hi <= 6,
            "invalid scratch binding",
        )
        first, last = required.pop(name)
        require(lo <= first and last <= hi, "premature release")
        for a, b, c, d in live:
            require(hi <= c or d <= lo or b <= start or start + size <= a, "live buffer overlap")
        live.append((start, start + size, lo, hi))
        slots[name] = (start, size)
    require(not required, "missing scratch")
    return slots


def bind_plan(text, model, registry: Registry | None = None):
    with ir.Context():
        module = ir.Module.parse(text)
        module.operation.verify()
        table = ir.SymbolTable(module.operation)
        fn = table["plan"]
        attrs = fn.attributes
        require(
            attrs["rsi.contract"].value == "plan.step@1"
            and attrs["rsi.target"].value == "torch"
            and attrs["rsi.layout"].value == "storage.scatter@1"
            and len(fn.body.blocks) == 1
            and str(fn.type) == "(index) -> index"
            and table["event"].is_external
            and table["event"].attributes["rsi.contract"].value == "plan.event@1",
            "plan ABI mismatch",
        )
        scratch = verify_memory(attrs["rsi.scratch"])
        bridges = tuple(attrs["rsi.segments"])
        require(
            bridges == tuple(i for i, k in enumerate(model.c.layer_types) if k == "full_attention"),
            "invalid attention bridges",
        )
        *ops, ret = fn.entry_block.operations
        token = fn.arguments[0]
        require(len(ops) == len(EVENTS), "missing effect")
        for op, (name, effect) in zip(ops, EVENTS, strict=True):
            require(
                op.operation.name == "func.call"
                and op.attributes["callee"].value == "event"
                and op.attributes["rsi.site"].value == name
                and op.attributes["rsi.effect"].value == effect
                and list(op.operands) == [token]
                and len(list(op.result.uses)) == 1,
                f"missing dependency at {name}",
            )
            token = op.result
        require(
            ret.operation.name == "func.return" and list(ret.operands) == [token], "wrong completion token"
        )
        dispatch = ops[2].attributes
        site, symbol, contract, impl = [
            dispatch["rsi." + k].value for k in ("bind", "symbol", "operator", "impl")
        ]
        program = ir.Module.parse(model.text)
        symbols = ir.SymbolTable(program.operation)
        matches = [
            o
            for o in symbols["extend"].entry_block.operations
            if "rsi.site" in o.attributes and o.attributes["rsi.site"].value == site
        ]
        require(len(matches) == 1 and matches[0].attributes["callee"].value == symbol, "unknown model site")
        decl = symbols[symbol]
        image = model.contract == "qwen35.image_extend@1"
        require(
            decl.attributes["rsi.contract"].value == contract
            and decl.attributes["rsi.impl"].value == (SEGMENTED if image else ROUTED if model.lora else DEFAULT)
            and image == (impl == SEGMENTED)
            and model.lora == (impl == ROUTED)
            and impl in CATALOG,
            "model binding mismatch",
        )
        target = "torch-" + model.device.type
        if registry is None:
            registry = catalog(model)
        return (
            registry,
            (contract, site, symbol, target, impl),
            bridges,
            scratch,
            tuple(op.attributes["rsi.site"].value for op in ops),
        )


@dataclass(frozen=True)
class Capture:
    bases: tuple
    generation: int
    ready: bool


class Plan:
    """Guard a reusable trace, then run the actual Engine exactly once without a retry handler."""

    image_cursor = False

    def __init__(
        self, engine, *, text=None, registry=None, workspace_bytes=None, state=None, implementation=None
    ):
        if isinstance(engine, Engine):
            require((engine.model.contract == "qwen35.image_extend@1") == self.image_cursor,
                    "image plan unsupported")
        require(isinstance(engine, Engine) and hasattr(engine.store, "pool"), "expected paged Engine")
        self.engine, self.model, self.store = engine, engine.model, engine.store
        if self.model.lora:
            require(hasattr(self.store, "parameters"), "missing adapter store")
        self.stage = lower_stage(engine, state)
        require(text is None or implementation is None, "ambiguous plan binding")
        if text is None:
            text = specialize_plan(self.model, implementation)
        self.rules = Rules("plan.mlir", GUARD, text=text)
        self.registry, self.binding, self.bridges, slots, self.events = bind_plan(
            self.rules.text, self.model, registry
        )
        self.scratch_bytes = max(offset + size for offset, size in slots.values())
        require(
            workspace_bytes is None
            or type(workspace_bytes) is int
            and self.scratch_bytes <= workspace_bytes <= LIMIT,
            "insufficient workspace",
        )
        self._slots = slots
        self._serial, self._inflight = 0, None
        entry = self.registry.items.get(self.binding[-1])
        require(entry is not None, "unavailable implementation")
        rows = min(entry.rows) if entry.rows else 1
        self.selected = self._match(rows)
        self.bound = build(self.model, self.selected, rows)
        self._scratch = torch.empty(self.scratch_bytes, dtype=torch.uint8, device=self.model.device)
        self._base = (self._scratch, self._scratch.data_ptr())
        self.last_execution = None
        self.precision = torch.get_float32_matmul_precision()
        self.version = self._version()
        self.capture = None
        self.traces = []

    def _reserve(self):
        # The single Engine owner reserves the slab across the entire step. The stream ABI
        # orders input consumption before staging, even with invoke and stage on different lanes.
        require(
            self._inflight is None and not self.store._poisoned, "unavailable workspace, busy or quarantined"
        )
        slab, address = self._base
        require(
            self._scratch is slab and slab.data_ptr() == address and slab.numel() == self.scratch_bytes,
            "workspace allocation changed",
        )
        resources.fresh((slab,), self.store._protected(), "workspace alias")
        self._serial += 1
        self._inflight = serial = self._serial
        used = set()

        def workspace(name, tensors):
            require(self._inflight == serial and not self.store._poisoned, "stale workspace submission")
            require(
                name in ("input", "staging") and not (name == "input" and "staging" in used),
                "invalid workspace phase",
            )
            offset, capacity = self._slots[name]
            size = sum(t.nbytes for t in tensors)
            # This small plan only owns one tile per phase. Other results use ordinary fresh tensors.
            if name in used or not size or size > capacity:
                return None
            resources.permit(
                "workspace",
                serial,
                self._serial,
                offset,
                offset + size,
                slab.numel(),
                write=True,
                exclusive=True,
            )
            used.add(name)
            t = tensors[0]
            out = slab.narrow(0, offset, size).view(t.dtype).view(-1, *t.shape[1:])
            resources.fresh((out,), tensors, "workspace input alias")
            return out

        return workspace

    def _match(self, t):
        contract, site, symbol, target, impl = self.binding
        request = Request(contract, site, symbol, t, target, resources.effects(self.model, site))
        candidates = [
            x
            for x in self.registry.matching(request, [])
            if x.id == impl and x.symbol == symbol and x.kind == "native"
        ]
        require(len(candidates) == 1, "unavailable implementation")
        return candidates[0]

    def _version(self):
        return (
            self.model.digest,
            self.model.text,
            self.model.adapters,
            self.engine.digest,
            self.engine.text,
            self.stage,
            self.precision,
            self.rules.text,
            self.rules.guard,
            self.store.rules.text,
            self.store.rules.lowered,
            self.store.rules.gather,
            self.store.rules.scatter,
            self.store.rules.reserve,
            self.rules.digest,
            self.store.rules.digest,
            self.model._execute,
            self.engine._run,
            self.model.device,
            self.model.generation,
            self.store.layout,
            tuple(sorted(self._slots.items())),
            self.binding,
            self.bound,
            self.selected,
        )

    def _bases(self):
        return (self.store.pool.data_ptr(), *(w.data_ptr() for w in self.model.weights))

    def capture_trace(self, table_base, workspace_base, *, generation=1, ready=True):
        require(not self.model.lora and not self.image_cursor, "dynamic parameter capture unsupported")
        require(not self.store._busy and not self.engine._scope, "capture while in flight")
        require(
            all(type(v) is int and 0 < v <= LIMIT for v in (table_base, workspace_base, generation))
            and table_base != workspace_base,
            "invalid capture bases",
        )
        self.capture = Capture((table_base, workspace_base, *self._bases()), generation, ready)

    def validate(self):
        self.model.check_identity()
        self.store.validate_layout()
        require(torch.get_float32_matmul_precision() == self.precision, "stale numeric policy")
        require(
            self.model is self.store.model is self.store._issuer
            and self.engine.model is self.model
            and self.engine.store is self.store
            and self._version() == self.version
            and self.registry.items.get(self.selected.id) == self.selected,
            "stale plan, rebind before dispatch",
        )

    def choose(self, t, b, r, end, *, table_base=1, workspace_base=2, generation=1, layout_ok=True):
        self.validate()
        require(self._match(t) == self.selected, "implementation changed")
        if self.model.lora:
            return "dynamic-parameters"
        handle = self.capture
        stable = handle is not None and handle.bases == (table_base, workspace_base, *self._bases())
        ready = handle is not None and handle.ready and handle.generation == generation
        replay = self.rules.guard(t, b, r, end, stable, ready, layout_ok)
        require(
            not replay or (t == b == r == 1 and end <= 64 and stable and ready and layout_ok),
            "unsafe replay",
        )
        if replay:
            return "trace-replay"
        if not ready:
            return "not-captured"
        if not stable:
            return "address-changed"
        if not layout_ok:
            return "graph-layout"
        return "shape-or-capacity"

    def _dispatch(self, trace, items, rows, decide, bound, workspace=None):
        """Both backends enter this boundary once. Keep partial evidence on unwind."""
        start = len(self.engine.history)
        writes = []

        def stage(*args):
            return self.stage.execute(*args, trace=lambda site, *_: writes.append(site))

        try:
            return self.engine.step(
                items, rows, decide=decide, _bound=bound, _workspace=workspace, _stage=stage
            )
        finally:
            if len(self.engine.history) == start + 1:
                self.last_execution = trace, self.engine.history[start], writes

    def step(self, work, readouts, *, decide=None, **guards):
        self.last_execution = None
        work, readouts = tuple(work), tuple(readouts)
        require(work, "empty dispatch")
        t = sum(len(x.tokens) for x in work)
        mode = self.choose(
            t, len(work), len(readouts), max(x.view.length + len(x.tokens) for x in work), **guards
        )
        self.store._check_pool()
        trace = {
            "guard": mode,
            "backend": "torch-eager",
            "impl": self.selected.id,
            "bound": self.bound.digest,
            "returns": [],
            "events": [],
            "graph_trace": [],
        }
        self.traces.append(trace)
        if mode == "trace-replay":
            for i, layer in enumerate(self.bridges):
                trace["graph_trace"].extend((f"segment.{i}", f"context.{layer}"))
            trace["graph_trace"].append(f"segment.{len(self.bridges)}")
        # The trace describes the plan. Engine.step owns the actual effects and completion fence.
        before = self.model.calls
        start = len(self.engine.history)

        def checked_decision(item, scores):
            result = item.view.length + len(item.tokens) if decide is None else decide(item, scores)
            # A callback may invalidate a binding after scatter. No stale publish or implicit retry.
            self.validate()
            return result

        workspace = self._reserve()
        try:
            output = self._dispatch(
                trace, work, readouts, checked_decision, partial(self.bound.execute, trace["returns"]), workspace
            )
        except Exception:
            trace["events"].append("abort")
            raise
        finally:
            # Engine exits only after its batch fence, stream drain or quarantine.
            if not self.store._poisoned:
                self._inflight = None
            trace["calls"] = self.model.calls - before
            if len(self.engine.history) > start:
                actual = self.engine.history[start]
                if "dependencies" in actual:
                    trace["submission"] = actual["generation"]
                    trace["dependencies"] = tuple(actual["dependencies"])
        trace["events"].extend(self.events)
        return output
