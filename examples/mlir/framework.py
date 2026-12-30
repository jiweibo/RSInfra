"""Resolve a closed tensor region in MLIR. Python stores choices, never a second graph."""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from check import EXAMPLES, find_ops, read_module
from iree.compiler import ir
from iree.compiler.dialects import func
from iree.compiler.dialects.transform import interpreter

BASE_PLAN = "example/qwen2.5-7b-tp1-bf16/model-baseline"
BASE = "base/original_silu_mul@1"
GATE = "nn.silu_mul@1"
SITE = "decoder.layers[*].mlp.gate_mul"
CPU = "llvm-cpu"
SMALL = frozenset((1, 2, 4, 8, 16))
# Trusted fixture ABI, independent of the candidate's claims.
GATE_ABI = {
    "input": {"dtype": "bf16", "shape": ["P", 37888], "layout": "contiguous_gate_then_up"},
    "output": {"dtype": "bf16", "shape": ["P", 18944], "alias": "fresh"},
    "numeric_profile": "fp32_silu_fp32_mul_round_output_bf16",
    "effects": [],
    "tp_size": 1,
}
SIGNATURES = {
    GATE: "(tensor<?x37888xbf16>) -> tensor<?x18944xbf16>",
    "nn.silu_f32@1": "(tensor<?x18944xbf16>) -> tensor<?x18944xf32>",
    "nn.mul_up@1": "(tensor<?x18944xf32>, tensor<?x18944xbf16>) -> tensor<?x18944xbf16>",
}
# Only approved tensor operations can cross the IREE boundary. In particular,
# no unknown op, indirect call, buffer, state operation or external import.
ALLOWED = frozenset(
    [
        "builtin.module",
        "func.func",
        "func.call",
        "func.return",
        "tensor.dim",
        "tensor.empty",
        "tensor.extract_slice",
        "tensor.insert_slice",
        "linalg.generic",
        "linalg.yield",
        "arith.constant",
        "arith.extf",
        "arith.truncf",
        "arith.addf",
        "arith.divf",
        "arith.mulf",
        "arith.negf",
        "math.exp",
        "affine.apply",
        "scf.for",
        "scf.yield",
    ]
)


@dataclass(frozen=True)
class Request:
    contract: str
    site: str
    symbol: str
    rows: int
    target: str = CPU
    effects: tuple = ()


@dataclass(frozen=True)
class Implementation:
    id: str
    contract: str
    site: str
    symbol: str
    source: str
    kind: str = "mlir"
    target: str = CPU
    rows: frozenset[int] | None = None
    schedule: str | None = None
    entry: str | None = None
    effects: tuple = ()

    def mismatch(self, req):
        for field in ("contract", "site", "symbol", "target", "effects"):
            if getattr(self, field) != getattr(req, field):
                return f"{field} mismatch (requires {getattr(self, field)})"
        if self.rows is not None and req.rows not in self.rows:
            return f"P={req.rows} outside {sorted(self.rows)}"
        return None


class Registry:
    def __init__(self, *items, signatures=None):
        self.signatures = SIGNATURES if signatures is None else signatures
        self.items = {}
        self.rejected = []
        for item in items:
            self.register(item)

    def register(self, impl):
        if not isinstance(impl.id, str) or not impl.id or " + " in impl.id or impl.id in self.items:
            raise ValueError(f"invalid or duplicate implementation id {impl.id!r}")
        if impl.kind not in ("mlir", "decompose", "native"):
            raise ValueError(f"unknown implementation kind {impl.kind}")
        if (impl.schedule is None) != (impl.entry is None):
            raise ValueError("a schedule and entry must be provided together")
        self.items[impl.id] = impl

    def matching(self, req, log):
        for impl in self.items.values():
            reason = impl.mismatch(req)
            if reason is None:
                yield impl
            elif impl.contract == req.contract or impl.site == req.site:
                log.append(f"{impl.id}: {reason}")


def source(name):
    path = (EXAMPLES / name).resolve()
    if not path.is_relative_to(EXAMPLES / "mlir") or path.suffix != ".mlir":
        raise ValueError("expected an examples/mlir fixture")
    return path.read_text()


def from_manifest(data):
    if data["format"] != "rsinfra.candidate.example.v1" or data["base_plan"] != BASE_PLAN:
        raise ValueError("format or base_plan mismatch")
    patch, body = data["replace"], data["implementation"]
    if set(patch) != {"contract", "region", "requires", "cases"} or set(body) != {
        "id",
        "kind",
        "implements",
        "target",
        "symbol",
        "source_ref",
        "transform_ref",
        "transform_entry",
    }:
        raise ValueError("unexpected or missing candidate fields")
    if body["kind"] != "mlir" or patch["contract"] != body["implements"] or patch["contract"] != GATE:
        raise ValueError("implementation contract or kind mismatch")
    # JSON equality also distinguishes true from 1 in a TP or shape guard.
    if json.dumps(patch["requires"], sort_keys=True) != json.dumps(GATE_ABI, sort_keys=True):
        raise ValueError("requires mismatch (shape/layout/dtype/alias/numeric/effects/TP)")
    case, fallback = patch["cases"]
    rows = case["when"]["physical_rows_in"]
    if (
        not isinstance(rows, list)
        or not rows
        or any(type(n) is not int or n <= 0 for n in rows)
        or case != {"when": {"physical_rows_in": rows}, "use": body["id"]}
        or fallback != {"otherwise": BASE}
    ):
        raise ValueError("invalid shape guard or fallback")
    return Implementation(
        body["id"],
        body["implements"],
        patch["region"],
        body["symbol"],
        source(body["source_ref"]),
        target=body["target"],
        rows=frozenset(rows),
        schedule=source(body["transform_ref"]),
        entry=body["transform_entry"],
    )


def default_registry(manifest=EXAMPLES / "gate-candidate.json"):
    registry = Registry(Implementation(BASE, GATE, SITE, "silu_mul", source("mlir/silu-mul.mlir")))
    try:
        parts = source("mlir/gate-parts.mlir")
        registry.register(
            Implementation(
                "split@1", GATE, SITE, "silu_mul", source("mlir/split-silu.mlir"), "decompose", rows=SMALL
            )
        )
        registry.register(Implementation("silu@1", "nn.silu_f32@1", SITE + ".silu", "silu_f32", parts))
        registry.register(Implementation("mul@1", "nn.mul_up@1", SITE + ".mul", "mul_up", parts))
    except (ValueError, OSError) as exc:
        registry.rejected.append(f"split rejected: {exc}")
    try:
        registry.register(from_manifest(json.loads(Path(manifest).read_text())))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        registry.rejected.append(f"manifest rejected: {exc}")
    return registry


def tagged_request(module, call, prefix, rows, target, signatures=SIGNATURES):
    symbol = call.attributes["callee"].value
    decl = ir.SymbolTable(module.operation)[symbol]
    contract = ir.StringAttr(decl.attributes["rsi.contract"]).value
    site = ir.StringAttr(call.attributes["rsi.site"]).value
    if not site or not decl.is_external or contract not in signatures:
        raise ValueError(f"expected a tagged, supported declaration for @{symbol}")
    if decl.type != ir.Type.parse(signatures[contract]):
        raise ValueError(f"declaration signature mismatch for {contract}")
    users = [c for c in find_ops(module, "func.call") if c.attributes["callee"].value == symbol]
    if len(users) != 1:
        raise ValueError(f"@{symbol} is shared, specialize before binding")
    return Request(contract, f"{prefix}.{site}" if prefix else site, symbol, rows, target)


def replay(module, impl):
    if impl.schedule != source("mlir/tile-silu.mlir") or impl.entry != "__transform_main":
        raise ValueError("unapproved Transform recipe or entry")
    if len(find_ops(module, "linalg.generic")) != 1 or find_ops(module, "scf.for"):
        raise ValueError("expected a single untiled linalg.generic")
    schedule = ir.Module.parse(impl.schedule)
    entry = ir.SymbolTable(schedule.operation)[impl.entry]
    interpreter.apply_named_sequence(module.operation, entry.operation, schedule.operation)
    module.operation.verify()
    loops = find_ops(module, "scf.for")
    if len(loops) != 1 or len(find_ops(loops[0], "linalg.generic")) != 1:
        raise ValueError("Transform did not tile the selected operation")


def materialize(impl, req, signatures=SIGNATURES):
    payload = ir.Module.parse(impl.source)
    root = ir.SymbolTable(payload.operation)[req.symbol]
    if (
        not isinstance(root, func.FuncOp)
        or root.is_external != (impl.kind == "native")
        or root.type != ir.Type.parse(signatures[req.contract])
    ):
        raise ValueError(f"body signature mismatch for @{req.symbol}")
    if (
        "rsi.contract" in root.attributes
        and ir.StringAttr(root.attributes["rsi.contract"]).value != req.contract
    ):
        raise ValueError("body contract mismatch")
    # Import only the requested symbol and, for a decomposition, its declarations.
    isolated = ir.Module.create()
    isolated.body.append(root.operation.clone())
    root = ir.SymbolTable(isolated.operation)[req.symbol]
    root.attributes["rsi.impl"] = ir.StringAttr.get(impl.id)
    root.attributes["rsi.contract"] = ir.StringAttr.get(req.contract)
    root.attributes["sym_visibility"] = ir.StringAttr.get("private")
    calls = find_ops(root, "func.call")
    if impl.kind == "native":
        if impl.schedule is not None:
            raise ValueError("cannot transform an opaque native import")
        root.attributes["rsi.native"] = ir.UnitAttr.get()
    elif impl.kind == "decompose":
        if not calls or impl.schedule is not None:
            raise ValueError("expected an unscheduled decomposition with child calls")
        for fn in payload.body.operations:
            if isinstance(fn, func.FuncOp) and fn.is_external:
                isolated.body.append(fn.operation.clone())
    elif calls:
        raise ValueError("leaf implementation may not import callees")
    isolated.operation.verify()
    if impl.schedule is not None:
        replay(isolated, impl)
    return isolated


def link(parent, symbol, body):
    # Copy first. A failed replacement must never change a sibling or the model.
    result = parent.operation.clone().opview
    table = ir.SymbolTable(result.operation)
    decl = table[symbol]
    fn = ir.SymbolTable(body.operation)[symbol]
    if (
        not decl.is_external
        or (fn.is_external and "rsi.native" not in fn.attributes)
        or decl.type != fn.type
        or decl.attributes["rsi.contract"] != fn.attributes["rsi.contract"]
    ):
        raise ValueError(f"incompatible binding for @{symbol}")
    decl.operation.erase()
    for definition in body.body.operations:
        result.body.append(definition.operation.clone())
    result.operation.verify()
    return result


def resolve(registry, req, log, stack=()):
    if req.contract in stack or len(stack) >= 8:
        raise ValueError(f"cycle or depth limit: {' -> '.join((*stack, req.contract))}")
    variants = []
    for impl in registry.matching(req, log):
        try:
            module = materialize(impl, req, registry.signatures)
            partial = [module]
            seen = set()
            for call in find_ops(module, "func.call"):
                child = tagged_request(module, call, req.site, req.rows, req.target, registry.signatures)
                if child.site in seen:
                    raise ValueError(f"duplicate site {child.site}")
                seen.add(child.site)
                options = resolve(registry, child, log, (*stack, req.contract))
                if not options:
                    raise ValueError(f"no matching child for {child.site}")
                if len(partial) * len(options) > 16:
                    raise ValueError("too many child combinations")
                partial = [link(p, child.symbol, opt) for p in partial for opt in options]
            variants.extend(partial)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, ir.MLIRError) as exc:
            log.append(f"{impl.id}: {exc}")
    return variants


@dataclass(frozen=True)
class Plan:
    request: Request
    bindings: tuple[str, ...]
    model: str
    export: str
    executable: str

    @property
    def name(self):
        return " + ".join(self.bindings)


def export_plan(layer, req, body, rsi_opt):
    bound = link(layer, req.symbol, body)
    # Project the bound call and its transitive definitions out of the structural
    # decoder. Do not send unbound attention/linear declarations to IREE.
    module = ir.Module.create()
    symbols = ir.SymbolTable(bound.operation)
    bindings = []
    for child in body.body.operations:
        definition = symbols[child.name.value]
        if definition.is_external:
            raise ValueError(f"unresolved symbol {child.name}")
        bindings.append(definition.attributes["rsi.impl"].value)
        module.body.append(definition.operation.clone())
    root = ir.SymbolTable(module.operation)[req.symbol]
    with ir.InsertionPoint(module.body):
        entry = func.FuncOp("run", root.type)
    with ir.InsertionPoint(entry.add_entry_block()):
        call = func.CallOp(root, list(entry.arguments))
        call.attributes["rsi.site"] = ir.StringAttr.get(req.site)
        func.ReturnOp(call.results)
    module.operation.verify()
    annotated = str(module)
    if rsi_opt is not None:
        result = subprocess.run(
            [rsi_opt, "--rsi-verify-program"], input=annotated, text=True, capture_output=True, check=False
        )
        if result.returncode:
            raise ValueError(f"rsi-opt rejected export: {result.stderr}")

    def legalize(op):
        if op.name not in ALLOWED:
            raise ValueError(f"illegal tensor export operation {op.name}")
        for key in ("rsi.site", "rsi.contract", "rsi.impl"):
            if key in op.attributes:
                del op.attributes[key]
        return ir.WalkResult.ADVANCE

    module.operation.walk(legalize)
    module.operation.verify()
    return Plan(req, tuple(bindings), str(bound), annotated, str(module))


def build_plans(registry, rows, target=CPU, rsi_opt=None):
    if type(rows) is not int or rows <= 0:
        raise ValueError("physical rows must be positive")
    log = list(registry.rejected)
    plans = []
    with ir.Context(), ir.Location.unknown():
        layer = read_module("mlir/decoder-layer.mlir")
        calls = [
            c
            for c in find_ops(layer, "func.call")
            if "rsi.site" in c.attributes and c.attributes["rsi.site"].value == "mlp.gate_mul"
        ]
        if len(calls) != 1:
            raise ValueError("expected exactly one mlp.gate_mul site")
        req = tagged_request(layer, calls[0], "decoder.layers[*]", rows, target)
        for body in resolve(registry, req, log):
            try:
                plans.append(export_plan(layer, req, body, rsi_opt))
            except (ValueError, KeyError, RuntimeError, ir.MLIRError) as exc:
                log.append(f"{body.body.operations[0].attributes['rsi.impl']}: {exc}")
    return plans, log
