"""Bounded CPU proposal space and deterministic acceptance rule for the GDN site."""

import hashlib
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import median

import fusion
import torch
from check import find_ops
from hf_import import FILES, MODEL, REVISION
from iree.compiler import ir
from iree.compiler.dialects import arith
from iree.compiler.dialects.transform import interpreter

HERE = Path(__file__).resolve().parent
LIMIT = 256 * 1024
POLICY = {
    "version": 1,
    "operator_min_gain": 0.05,
    "step_min_gain": 0.03,
    "min_paired_wins": 0.75,
    "steps": 96,
    "threads": 4,
    "max_trials": 3,
}
CONTRACT = {
    "id": fusion.CONTRACT,
    "site": fusion.SITE,
    "signature": fusion.SIGNATURE,
    "device": "cpu",
    "mode": "eager",
    "rows": next(iter(fusion.DECODE_ROWS)),
    "dtype": "float32",
    "alignment": 64,
    "layout": "contiguous",
    "outputs": "fresh",
    "equality": "torch.equal",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(path)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON keys")
        return obj

    if not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError(f"missing or oversized file: {path}")
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        if type(obj) is not dict:
            raise ValueError("expected JSON object")
        canonical(obj)  # Reject NaN and infinity, including overflow in numeric fields.
        return obj
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc


def environment():
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif Path("/proc/cpuinfo").is_file():
        cpu = next(
            (s for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")), cpu
        )
    files = [
        "rsi_agent.py",
        "rsi_policy.py",
        "fusion.py",
        "verify_fusion.py",
        "executor.py",
        "native.py",
        "model_ir.py",
        "hf_import.py",
        "generate.py",
        "reference.py",
        "verify.py",
        "verify_decode.py",
        "decay_ir.py",
        "../mlir/framework.py",
        "bench_decode.py",
    ]
    return {
        "model": MODEL,
        "revision": REVISION,
        "files": FILES,
        "platform": platform.platform(),
        "cpu": cpu,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "packages": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "iree-base-compiler",
                "iree-base-runtime",
                "numpy",
            )
        },
        "sources": {f: digest((HERE / f).read_bytes()) for f in files},
        "parent": fusion.FUSED,
        "payload": digest(fusion.PAYLOAD.read_bytes()),
        "baseline": fusion.SPLIT,
        "contract": CONTRACT,
        "policy": POLICY,
    }


def observations(folder):
    previous = read(folder / "confirmed/result.json")
    failure = read(folder / "rounding.json")
    candidate = previous["candidate"]
    if (
        previous["model"] != MODEL
        or previous["revision"] != REVISION
        or candidate["id"] != fusion.FUSED
        or candidate["baseline"] != fusion.SPLIT
        or candidate["site"] != fusion.SITE
        or candidate["contract"] != fusion.CONTRACT
        or candidate["target"] != "cpu"
        or candidate["payload_sha256"] != digest(fusion.PAYLOAD.read_bytes())
        or previous["selection"]["selected"] != fusion.FUSED
        or failure["rejection"]["selected"] != fusion.SPLIT
    ):
        raise ValueError("incompatible fusion history")
    pair = previous["timings"]["operator_batch18_ms"]
    return {
        "split_ms": median(pair[fusion.SPLIT]["raw_ms"]),
        "fused_ms": median(pair[fusion.FUSED]["raw_ms"]),
        "state_mismatches": sum(row[0]["mismatch"] for row in failure["layers"]),
        "timing_digest": digest(canonical(previous)),
        "failure_digest": digest(canonical(failure)),
    }


def proposal(axis, tile):
    return {
        "format": "rsinfra.proposal.v1",
        "contract": CONTRACT,
        "parent": fusion.FUSED,
        "payload": digest(fusion.PAYLOAD.read_bytes()),
        "axis": axis,
        "tile": tile,
    }


def check_proposal(obj):
    if not isinstance(obj, dict) or type(obj.get("axis")) is not str or type(obj.get("tile")) is not int:
        raise ValueError("expected an axis and an integer tile")
    axis, size = obj["axis"], obj["tile"]
    allowed = {"counterexample": (0,), "key": (16, 32, 64), "head": (2, 4, 8)}
    if size not in allowed.get(axis, ()) or canonical(obj) != canonical(proposal(axis, size)):
        raise ValueError("unsupported transform, unknown field or contract mismatch")
    return f"rsi.update_readout.{axis}{size}@1"


def propose(history, attempts):
    """Observed failure supplies a negative control. Retry a fragmented tile on contiguous heads."""
    if not attempts:
        if history["state_mismatches"]:
            return proposal("counterexample", 0), "recheck the recorded contraction failure"
        return proposal("head", 8), "strict head tile without a recorded contraction failure"
    last = attempts[-1]
    if len(attempts) >= POLICY["max_trials"]:
        return None, "trial budget reached"
    if last["proposal"]["axis"] == "counterexample":
        if last["status"] != "rejected_numeric":
            return None, "negative control was not rejected by the numeric gate"
        if history["fused_ms"] <= history["split_ms"]:
            return None, "no prior slowdown to investigate"
        return proposal(
            "key", 32
        ), "keep FP32 rounding and reduce a tile to one quarter of the original output"
    if last["status"] == "rejected_structure" and last["proposal"]["axis"] == "key":
        tile = last["proposal"]["tile"] * 16 // 128
        return proposal(
            "head", tile
        ), "keep tile volume but switch to contiguous heads after extra dispatch definitions"
    return None, "stop after a measured decision or an unsupported failure"


def generate(obj):
    """Only a local payload and the approved named Transform sequence may be compiled."""
    check_proposal(obj)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(fusion.PAYLOAD.read_text())
        schedule = None
        (fma,) = find_ops(module, "math.fma")
        if obj["axis"] == "counterexample":
            with ir.InsertionPoint(fma):
                outer = arith.MulFOp(fma.operands[0], fma.operands[1])
            fma.results[0].replace_all_uses_with(outer.result)
            fma.erase()
        else:
            sizes = [0, 0, 0, 0]
            sizes[1 if obj["axis"] == "head" else 2] = obj["tile"]
            schedule = f"""module attributes {{transform.with_named_sequence}} {{
  transform.named_sequence @__transform_main(%root: !transform.any_op {{transform.readonly}}) {{
    %op = transform.structured.match ops{{["linalg.generic"]}} in %root
        : (!transform.any_op) -> !transform.any_op
    %tiled, %loop = transform.structured.tile_using_for %op tile_sizes {sizes}
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }}
}}
"""
            library = ir.Module.parse(schedule)
            entry = ir.SymbolTable(library.operation)["__transform_main"]
            interpreter.apply_named_sequence(module.operation, entry.operation, library.operation)
            (loop,) = find_ops(module, "scf.for")
            if len(find_ops(loop, "linalg.generic")) != 1 or len(find_ops(loop, "math.fma")) != 1:
                raise ValueError("transform missed its strict target")
        module.operation.verify()
        return str(module), schedule


def verdict(timings, candidate):
    """Require both independent latency gates. No rank or preference is inferred from names."""
    gates = {}
    for label, n, threshold in (
        ("operator_batch18_ms", 32, POLICY["operator_min_gain"]),
        ("eager", 12, POLICY["step_min_gain"]),
    ):
        result = timings[label]
        base, trial = (result[name]["raw_ms"] for name in (fusion.SPLIT, candidate))
        if any(
            type(x) is not list
            or len(x) != n
            or any(type(v) not in (int, float) or v <= 0 or not math.isfinite(v) for v in x)
            for x in (base, trial)
        ):
            raise ValueError("incomplete or invalid paired samples")
        gain = 1 - median(trial) / median(base)
        wins = sum(y < x for x, y in zip(base, trial, strict=True))
        gates[label] = {
            "baseline_ms": median(base),
            "candidate_ms": median(trial),
            "gain": gain,
            "wins": wins,
            "n": n,
            "pass": median(trial) <= median(base) * (1 - threshold)
            and wins >= n * POLICY["min_paired_wins"],
        }
    return {"gates": gates, "accept": all(g["pass"] for g in gates.values())}
