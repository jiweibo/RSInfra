"""RFC 0032. Link the packed update ABI to a verified, executable private-write chain."""

from dataclasses import dataclass
from functools import partial

from engine_ir import verify_step
from executor import lower
from iree.compiler import ir
from iree.compiler.dialects import func
from packed_binding import SITE, sha
from packed_model import require
from rules import MLIR
from state_ir import stage_module


def specialize_plan(model, implementation):
    """Keep the RFC 0011 event chain. Derive dispatch from the semantic call, not a family switch."""
    with ir.Context():
        program = ir.Module.parse(model.text)
        table = ir.SymbolTable(program.operation)
        (site,) = [
            op
            for op in table["extend"].entry_block.operations
            if "rsi.site" in op.attributes and op.attributes["rsi.site"].value == SITE
        ]
        symbol = site.attributes["callee"].value
        decl = table[symbol].attributes
        source = (MLIR / "plan.mlir").read_text()
        template = ir.Module.parse(source)
        fn = ir.SymbolTable(template.operation)["plan"]
        (dispatch,) = [op for op in fn.entry_block.operations if "rsi.bind" in op.attributes]
        before = str(template)
        fn.attributes["rsi.segments"] = ir.DenseI64ArrayAttr.get(
            [s.layer for s in model.schema if s.role == "k"]
        )
        dispatch.attributes["rsi.symbol"] = ir.StringAttr.get(symbol)
        dispatch.attributes["rsi.operator"] = decl["rsi.contract"]
        dispatch.attributes["rsi.impl"] = (
            decl["rsi.impl"] if implementation is None else ir.StringAttr.get(implementation)
        )
        template.operation.verify()
        # Preserve the previous descriptor bytes and digest when no edit was needed.
        return source if str(template) == before else str(template)


@dataclass(frozen=True)
class PrivateStage:
    source: str
    text: str
    execute: object


def write(mode, emit, segments, first, second):
    # The host ticket never leaves the owning Batch. It has no publish operation.
    emit(mode, segments, first, second)
    return emit


def lower_stage(engine, source=None):
    """Check Model → State → Engine before binding any native implementation."""
    model, store = engine.model, engine.store
    model.check_identity()
    dense = model.c.kv_dtype == "f32"
    if not dense:
        store.validate_layout()
    else:
        require(not hasattr(store, "pool") and store.model is model, "expected dense KV store")
    require(sha(engine.text) == engine.digest and sha(model.text) == model.digest, "stale semantic IR")
    expected = stage_module(model.c, generic=True)
    if source is None:
        source = expected
    with ir.Context() as ctx, ir.Location.unknown():
        step = ir.Module.parse(engine.text)
        verify_step(step, model.contract, f"tensor<?x?x{model.score_type}>", engine.frame_type)
        program = ir.Module.parse(model.text)
        program.operation.verify()
        extend = ir.SymbolTable(program.operation)["extend"]
        require(model.entry.verify(extend) == model.uses, "changed model consumers")
        # The wheel lacks RSI ODS. Accept only the exact generated, typed SSA form
        # (including view/lease operands, result uses and order) in this scope.
        ctx.allow_unregistered_dialects = True
        state = ir.Module.parse(source)
        state.operation.verify()
        contract = "state.kv@1" if dense else "state.packed@1"
        require(str(state) == str(ir.Module.parse(expected)), f"{contract} signature or wiring")
        ctx.allow_unregistered_dialects = False
        stage = ir.SymbolTable(state.operation)["stage"]
        *pairs, _ = stage.entry_block.operations
        updates = list(extend.type.results)[1:]
        require(len(updates) == 2 * len(pairs) == len(model.schema), "incomplete packed state")
        # A contiguous FP32 store needs no page layout. Bind each ODS pair to the
        # matching @extend result numbers and interpret the checked order on the host.
        if dense:
            offsets = {}
            for k, ty in enumerate(updates):
                arg = 1 + 4 * (k // 2) + k % 2
                result = extend.res_attrs[k + 1]
                require(
                    stage.arg_attrs[arg]["rsi.state"] == result["rsi.state"]
                    and result["rsi.update"].value == "append"
                    and stage.arguments[arg].type == ty,
                    "incompatible dense KV update",
                )
                offsets[stage.arguments[arg]] = k
            groups = tuple((offsets[op.operands[1]], offsets[op.operands[2]]) for op in pairs)

            def execute(ticket, ranges, *values, trace=None):
                for i, (key, value) in enumerate(groups):
                    ticket = write("append", ticket, ranges, values[key], values[value])
                    if trace is not None:
                        trace(f"layer{i}")
                return ticket

            return PrivateStage(source, str(state), execute)
        index = ir.IndexType.get()
        segments = stage.arguments[0].type
        out = ir.Module.create()
        attrs = [ir.DictAttr.get({}), ir.DictAttr.get({})]
        with ir.InsertionPoint(out.body):
            fn = func.FuncOp("stage_private", ([index, segments, *updates], [index]))
            fn.attributes["rsi.contract"] = ir.StringAttr.get("plan.stage@1")
            fn.attributes["rsi.bank_order"] = ir.StringAttr.get(store.bank_order)
        block = fn.add_entry_block()
        ticket, ranges, *values = block.arguments
        banks = []
        for i, pair in enumerate(pairs):
            group = f"layer{i}"
            mode = "append" if str(pair.attributes["update"]) == '#rsi.update<"append">' else "replace"
            offsets = [2 * i, 2 * i + 1]
            physical = []
            for j, k in enumerate(offsets):
                name = stage.arg_attrs[1 + 4 * i + j]["rsi.state"]
                result = extend.res_attrs[1 + k]
                require(
                    name == result["rsi.state"]
                    and result["rsi.update"].value == mode
                    and pair.operands[1 + j].type == updates[k],
                    f"@extend result {1 + k} does not match @stage {group}",
                )
                attrs.append(ir.DictAttr.get({"rsi.state": name}))
                physical.append(len(banks) + (j ^ (store.bank_order == "vk")) if mode == "append" else -1)
            if mode == "append":
                banks.extend(offsets if store.bank_order == "kv" else offsets[::-1])
            args = [ticket, ranges, *(values[k] for k in offsets)]
            with ir.InsertionPoint(out.body):
                decl = func.FuncOp(
                    "write_" + group, ([v.type for v in args], [index]), visibility="private"
                )
                decl.attributes["rsi.contract"] = ir.StringAttr.get(f"state.{mode}@1")
                decl.attributes["rsi.native"] = ir.UnitAttr.get()
                decl.attributes["rsi.impl"] = ir.StringAttr.get("host." + mode)
            with ir.InsertionPoint(block):
                op = func.CallOp(decl, args)
                op.attributes["rsi.site"] = ir.StringAttr.get(group)
                op.attributes["rsi.effect"] = ir.StringAttr.get("write.private")
                op.attributes["rsi.results"] = ir.DenseI64ArrayAttr.get([k + 1 for k in offsets])
                op.attributes["rsi.banks"] = ir.DenseI64ArrayAttr.get(physical)
                ticket = op.result
        require(tuple(banks) == store.kv, "incompatible physical bank order")
        fn.arg_attrs = ir.ArrayAttr.get(attrs)
        with ir.InsertionPoint(block):
            func.ReturnOp([ticket])
        out.operation.verify()
        adapters = {"host." + mode: partial(write, mode) for mode in ("append", "replace")}
        return PrivateStage(source, str(out), lower(out, "stage_private", adapters))
