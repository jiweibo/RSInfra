# /// script
# requires-python = ">=3.12"
# dependencies = ["iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Offline CPU experiment. Validate each exported MLIR closure before timing it."""

import argparse
import json
import math
import platform
from dataclasses import asdict, dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import ml_dtypes
import numpy as np
from check import compile_cpu
from framework import BASE, CPU, EXAMPLES, Plan, build_plans, default_registry


def inputs(rows, seed=42):
    x = np.random.default_rng(seed).uniform(-4, 4, (rows, 37888)).astype(ml_dtypes.bfloat16)
    gate, up = np.split(x.astype(np.float32), 2, axis=1)
    return x, gate / (1 + np.exp(-gate)) * up


def validate(x, actual, expected):
    if actual.dtype != ml_dtypes.bfloat16 or actual.shape != expected.shape or np.shares_memory(x, actual):
        raise ValueError("wrong output dtype, shape or alias")
    out = actual.astype(np.float32)
    if not np.isfinite(out).all() or not np.allclose(out, expected, rtol=0.008, atol=1e-5):
        raise ValueError("failed NumPy FP32 reference")
    return float(np.max(np.abs(out - expected)))


def choose(samples, baseline=BASE):
    """Only complete, comparable samples enter this deterministic decision."""
    if not samples.get(baseline):
        raise ValueError("no validated baseline")
    if any(
        len(times) != len(samples[baseline]) or not all(math.isfinite(t) and t > 0 for t in times)
        for times in samples.values()
    ):
        raise ValueError("invalid or incomplete timing samples")
    winner = min(samples, key=lambda name: (median(samples[name]), name != baseline, name))
    if len(samples) == 1:
        return winner, "no other eligible candidate"
    if winner == baseline:
        return winner, "no lower median than baseline (ties keep baseline)"
    return winner, "lowest measured median"


@dataclass
class Selection:
    plan: Plan
    module: object
    samples_ns: dict[str, list[int]]
    max_abs_error: dict[str, float]
    reason: str
    rejected: list[str]

    def run(self, x):
        if (
            x.shape != (self.plan.request.rows, 37888)
            or x.dtype != ml_dtypes.bfloat16
            or not x.flags.c_contiguous
        ):
            raise ValueError("dispatch guard failed, select the matching bucket first")
        return self.module.run(x).to_host()


def tune(plans, log, *, warmup=3, repeat=15, compiler=compile_cpu, clock=perf_counter_ns):
    if warmup < 1 or repeat < 2:
        raise ValueError("require warmup >= 1 and repeat >= 2")
    by_name = {p.name: p for p in plans}
    if BASE not in by_name:
        raise ValueError(f"no compatible baseline: {' | '.join(log)}")
    req = by_name[BASE].request
    if req.target != CPU or len(by_name) != len(plans) or any(p.request != req for p in plans):
        raise ValueError("expected unique plans for a single CPU request")
    x, expected = inputs(req.rows)
    rejected = list(log)
    modules, runners, errors = {}, {}, {}
    # No timed call until every surviving candidate has passed the same oracle.
    for name in [BASE, *(key for key in by_name if key != BASE)]:
        try:
            module = compiler(by_name[name].executable)
            run = module.run
            actual = run(x).to_host()
            errors[name] = validate(x, actual, expected)
            if name == BASE:
                original = actual.copy()
            elif not np.array_equal(original, actual):
                raise ValueError("BF16 mismatch vs validated baseline")
            modules[name], runners[name] = module, run
        except Exception as exc:
            if name == BASE:
                raise RuntimeError(f"baseline build/validation failed: {exc}") from exc
            rejected.append(f"{name}: build/validation failed: {exc}")

    samples = {name: [] for name in runners}
    for i in range(-warmup, repeat):
        # Rotate the first runner each round. local-sync + to_host() includes
        # host call/transfer and completion, excluding compilation and oracle.
        order = list(runners)
        offset = i % len(order)
        for name in order[offset:] + order[:offset]:
            run = runners[name]
            try:
                if i < 0:
                    run(x).to_host()
                    continue
                start = clock()
                run(x).to_host()
                elapsed = clock() - start
                if elapsed <= 0:
                    raise ValueError("invalid elapsed time")
                samples[name].append(elapsed)
            except Exception as exc:
                if name == BASE:
                    raise RuntimeError(f"baseline measurement failed: {exc}") from exc
                rejected.append(f"{name}: measurement failed: {exc}")
                del runners[name], samples[name]
    winner, reason = choose(samples)
    return Selection(by_name[winner], modules[winner], samples, errors, reason, rejected)


def dump(directory, plans, result, warmup, repeat):
    directory.mkdir(parents=True, exist_ok=True)
    for i, plan in enumerate(plans):
        for stage in ("model", "export", "executable"):
            (directory / f"{i}-{stage}.mlir").write_text(getattr(plan, stage))
    record = {
        "request": asdict(result.plan.request),
        "plans": [p.bindings for p in plans],
        "winner": result.plan.name,
        "reason": result.reason,
        "rejected": result.rejected,
        "max_abs_error": result.max_abs_error,
        "samples_ns": result.samples_ns,
        "warmup": warmup,
        "repeat": repeat,
        "host": platform.platform(),
        "compiler": version("iree-base-compiler"),
        "runtime": version("iree-base-runtime"),
        "cpu": "host",
        "driver": "local-sync",
        "seed": 42,
    }
    (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 7, 8, 16, 17])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--manifest", type=Path, default=EXAMPLES / "gate-candidate.json")
    parser.add_argument("--rsi-opt", type=Path, help="also verify each annotated export with rsi-opt")
    parser.add_argument("--dump-dir", type=Path)
    args = parser.parse_args()
    registry = default_registry(args.manifest)
    compiler = cache(compile_cpu)  # Per run, identical dynamic modules share one binary.
    print(
        f"llvm-cpu/host local-sync warmup={args.warmup} repeat={args.repeat} "
        f"rsi-opt={args.rsi_opt or 'off'}"
    )
    for rows in args.rows:
        plans, log = build_plans(registry, rows, rsi_opt=args.rsi_opt)
        result = tune(plans, log, warmup=args.warmup, repeat=args.repeat, compiler=compiler)
        x, expected = inputs(rows, seed=43)
        validate(x, result.run(x), expected)
        print(f"P={rows}")
        for name, times in result.samples_ns.items():
            print(
                f"  PASS {name} median={median(times) / 1000:.2f} us "
                f"max_abs_error={result.max_abs_error[name]:.6g}"
            )
        for reason in result.rejected:
            print(f"  SKIP {reason}")
        print(f"  SELECT {result.plan.name} ({result.reason})")
        if args.dump_dir:
            dump(args.dump_dir / f"P{rows}", plans, result, args.warmup, args.repeat)


if __name__ == "__main__":
    main()
