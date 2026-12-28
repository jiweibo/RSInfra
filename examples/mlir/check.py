# /// script
# requires-python = ">=3.12"
# dependencies = ["iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Check the MLIR fixtures, then compare the two isolated bodies on CPU."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
from iree import runtime
from iree.compiler import ir, tools
from iree.compiler.dialects.transform import interpreter

EXAMPLES = Path(__file__).resolve().parent.parent


def read_module(filename):
    module = ir.Module.parse((EXAMPLES / filename).read_text())
    module.operation.verify()
    return module


def find_ops(root, name):
    matches = []

    def visit(op):
        if op.name == name:
            matches.append(op)
        return ir.WalkResult.ADVANCE

    root.operation.walk(visit)
    return matches


def bind(layer, payload, candidate):
    # This fixture uses a single call site and one shared layer definition.
    body, patch = candidate["implementation"], candidate["replace"]
    name = body["symbol"]
    calls = [op for op in find_ops(layer, "func.call") if op.attributes["callee"].value == name]
    if len(calls) != 1 or "rsi.site" not in calls[0].attributes:
        raise ValueError(f"expected one tagged call to @{name}")
    if patch["region"] != "decoder.layers[*]." + calls[0].attributes["rsi.site"].value:
        raise ValueError(f"@{name} site mismatch")
    decl = ir.SymbolTable(layer.operation)[name]
    impl = ir.SymbolTable(payload.operation)[name]
    if not (decl.attributes["rsi.contract"].value == body["implements"] == patch["contract"]):
        raise ValueError(f"@{name} contract mismatch")
    if decl.attributes["function_type"] != impl.attributes["function_type"]:
        raise ValueError(f"@{name} signature mismatch")
    bound = impl.operation.clone()
    bound.attributes["sym_visibility"] = ir.StringAttr.get("private")
    bound.attributes["rsi.contract"] = decl.attributes["rsi.contract"]
    decl.operation.erase()
    layer.body.append(bound)
    layer.operation.verify()


def build_variants():
    candidate = json.loads((EXAMPLES / "gate-candidate.json").read_text())
    body = candidate["implementation"]
    with ir.Context():
        layer = read_module("mlir/decoder-layer.mlir")
        payload = read_module(body["source_ref"])
        schedule = read_module(body["transform_ref"])
        if len(find_ops(payload, "linalg.generic")) != 1 or find_ops(payload, "scf.for"):
            raise ValueError("expected one untiled linalg.generic")
        original = str(payload)
        entry = ir.SymbolTable(schedule.operation)[body["transform_entry"]]
        interpreter.apply_named_sequence(
            payload.operation, entry.operation, schedule.operation
        )
        payload.operation.verify()
        loops = find_ops(payload, "scf.for")
        if len(loops) != 1 or len(find_ops(loops[0], "linalg.generic")) != 1:
            raise ValueError("tiling did not produce a loop around the payload")
        bind(layer, payload, candidate)
        return original, str(payload)


def compile_cpu(source):
    binary = tools.compile_str(
        source, target_backends=["llvm-cpu"], extra_args=["--iree-llvmcpu-target-cpu=host"]
    )
    return runtime.load_vm_flatbuffer(binary, driver="local-sync")


def main():
    original, tiled = map(compile_cpu, build_variants())
    rng = np.random.default_rng(42)
    # Deliberately test the raw body outside the example dispatch buckets too.
    for rows in (1, 7, 8, 16, 17):
        x = rng.uniform(-4, 4, (rows, 37888)).astype(ml_dtypes.bfloat16)
        gate, up = np.split(x.astype(np.float32), 2, axis=1)
        expected = gate / (1 + np.exp(-gate)) * up
        a = original.silu_mul(x).to_host().astype(np.float32)
        b = tiled.silu_mul(x).to_host().astype(np.float32)
        np.testing.assert_allclose(a, expected, rtol=0.008, atol=1e-5)
        np.testing.assert_array_equal(a, b)
        print(f"PASS rows={rows}: BF16 output agrees with reference and tiled body")


if __name__ == "__main__":
    main()
