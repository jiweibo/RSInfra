"""Specialize one shared MLP declaration on a Plan copy. The native catalog is trusted code."""

import hashlib
import inspect
from dataclasses import dataclass

import model_ir
import native
import resources
from executor import lower
from framework import Implementation, Registry, Request, materialize
from iree.compiler import ir
from lora import lora_mlp, project
from packed_model import require, segment_mlp, verify_model
from torch.nn import functional as F

SITE = "decoder.layers[0].mlp"
CONTRACT = "qwen35.packed.mlp@1"
DEFAULT = "torch.mlp"
ROUTED = "torch.lora_mlp"
SEGMENTED = "torch.segment_mlp"
UP_FIRST = "torch.mlp.up_first@1"


def up_first(x, gate, up, down):
    # Preserve the BF16 SiLU rounding point, changing the order of the independent projections.
    projected = F.linear(x, up)
    activated = F.silu(F.linear(x, gate))
    return F.linear(activated * projected, down)


CATALOG = {DEFAULT: native.mlp, UP_FIRST: up_first, ROUTED: lora_mlp, SEGMENTED: segment_mlp}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def artifact_id(fn):
    return sha(inspect.getsource(fn) + (inspect.getsource(project) if fn is lora_mlp else ""))


def generate(model, name, rows=None):
    """Use a closed native import and encode its complete supported shape domain."""
    require(name in CATALOG, "unknown packed binding")
    require(
        rows is None
        or (type(rows) is frozenset and rows and all(type(t) is int and 0 < t < 2**31 for t in rows)),
        "invalid implementation row domain",
    )
    target = "torch-" + model.device.type
    require(target in ("torch-cpu", "torch-cuda"), "unsupported packed target")
    require(model.lora == (name == ROUTED), "incompatible parameter binding")
    images = model.contract == model_ir.IMAGE_ENTRY
    require(images == (name == SEGMENTED), "incompatible image binding")
    symbol = "segment_mlp" if images else "lora_mlp" if model.lora else "mlp"
    with ir.Context():
        program = ir.Module.parse(model.text)
        decl = ir.SymbolTable(program.operation)[symbol]
        contract = decl.attributes["rsi.contract"].value
        decl.attributes["rsi.impl"] = ir.StringAttr.get(name)
        decl.attributes["rsi.target"] = ir.StringAttr.get(target)
        decl.attributes["rsi.selected_site"] = ir.StringAttr.get(SITE)
        decl.attributes["rsi.artifact"] = ir.StringAttr.get(artifact_id(CATALOG[name]))
        decl.attributes["rsi.rows"] = ir.DenseI64ArrayAttr.get(sorted(rows or ()))
        text = "module {\n" + str(decl) + "\n}"
    # The closed native ABI is independent of the requesting program's claims.
    effects = tuple((i, "weight", "read") for i in (1, 2, 3))
    if name == ROUTED:
        effects += ((6, "adapter", "read"),)
    return Implementation(
        name, contract, SITE, symbol, text, kind="native", target=target, rows=rows, effects=effects
    )


def catalog(model, rows=frozenset({1, 2, 3, 4})):
    if model.contract == model_ir.IMAGE_ENTRY:
        return Registry(generate(model, SEGMENTED, frozenset({1})))
    if model.lora:
        return Registry(generate(model, ROUTED))
    return Registry(generate(model, DEFAULT), generate(model, UP_FIRST, rows))


@dataclass(frozen=True)
class Binding:
    implementation: Implementation
    text: str
    execute: object
    artifact: str
    digest: str


def build(model, choice, rows):
    require(choice == generate(model, choice.id, choice.rows), "unapproved implementation source or ABI")
    with ir.Context(), ir.Location.unknown():
        program = ir.Module.parse(model.text)
        if model.contract == model_ir.IMAGE_ENTRY:
            program.operation.verify()
            require(str(program) == model_ir.program(model.c, packed=True, images=True), "image entry wiring")
        else:
            verify_model(model.c, program, lora=model.lora)
        table = ir.SymbolTable(program.operation)
        req = Request(
            choice.contract, SITE, choice.symbol, rows, choice.target, resources.effects(model, SITE)
        )
        require(choice.mismatch(req) is None, "unsupported binding domain")
        body = materialize(choice, req, {choice.contract: str(table[choice.symbol].type)})
        decl = ir.SymbolTable(body.operation)[choice.symbol]
        callable_ = CATALOG[choice.id]
        artifact = decl.attributes["rsi.artifact"].value
        require(artifact == artifact_id(callable_), "artifact changed")
        decl.attributes["sym_name"] = ir.StringAttr.get("mlp_selected")
        program.body.append(decl.operation.clone())
        (site,) = [
            op
            for op in table["extend"].entry_block.operations
            if "rsi.site" in op.attributes and op.attributes["rsi.site"].value == SITE
        ]
        site.attributes["callee"] = ir.FlatSymbolRefAttr.get("mlp_selected")
        program.operation.verify()
        require(model.entry.verify(table["extend"]) == model.uses, "changed model input consumers")
        text = str(program)
        adapters = dict(model.adapters)

        # The selected declaration has a distinct symbol even when it names the baseline adapter.
        def observed(x, gate, up, down, *dynamic):
            require(choice.rows is None or x.shape[0] in choice.rows, "dispatch outside domain")
            value = callable_(x, gate, up, down, *dynamic)
            require(
                value.shape == x.shape and value.dtype == x.dtype and value.device == x.device,
                "invalid native return",
            )
            resources.fresh((value,), (x, gate, up, down, *dynamic), "invalid native return alias")
            returned.append((choice.id, artifact, x.shape[0], value))
            return value

        # Resolve by the specialized callee. Other @mlp sites continue to use the original import.
        execute = lower(program, "extend", adapters, overrides={"mlp_selected": (choice.id, observed)})
    returned = []

    def invoke(evidence, *values, trace):
        require(not returned, "in-flight binding")

        def observe(site, args, result):
            if site == SITE:
                require(len(returned) == 1 and returned[0][3] is result, "missing actual MLP return")
                impl, source, t, _ = returned[0]
                evidence.append(
                    {"site": site, "impl": impl, "artifact": source, "rows": t, "returned": True}
                )
            if trace is not None:
                trace(site, args, result)

        try:
            result = execute(*values, trace=observe)
            require(len(returned) == len(evidence) == 1, "missing or duplicate binding")
            return result
        finally:
            returned.clear()

    return Binding(choice, text, invoke, artifact, sha(text))
