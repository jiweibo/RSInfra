"""Read an nsys SQLite export. Restrict metrics to our NVTX steps and process."""

import argparse
import itertools
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from statistics import mean


def merged(intervals):
    result = []
    for left, right in sorted(intervals):
        if left >= right:
            continue
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def duration(intervals):
    return sum(end - start for start, end in merged(intervals)) / 1000


def inside(spans, left, right):
    return [(max(left, x[0]), min(right, x[1])) for x in spans if x[0] < right and x[1] > left]


def analyze(db):
    marks = db.execute("""SELECT n.start, n.end, n.globalTid, coalesce(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
        WHERE n.end > n.start AND coalesce(n.text,s.value) LIKE 'rsi.%' ORDER BY n.start""").fetchall()
    steps = [r for r in marks if r[3].startswith("rsi.decode.")]
    if not steps or len({r[2] for r in steps}) != 1:
        raise ValueError("expected one RSInfra decode thread")
    tid = steps[0][2]
    pid = tid & ~0xFFFFFF  # Nsight globalTid packs the native TID into its low 24 bits.
    apis = db.execute(
        """SELECT a.start,a.end,a.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME a
        JOIN StringIds s ON s.id=a.nameId WHERE a.globalTid=? ORDER BY a.start""",
        (tid,),
    ).fetchall()
    kernels = db.execute(
        """SELECT k.start,k.end,k.correlationId,s.value,k.graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.globalPid=? ORDER BY k.start""",
        (pid,),
    ).fetchall()
    if not kernels or not apis:
        raise ValueError("missing CUDA trace for RSInfra process")
    mem = []
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            mem.extend(db.execute(f"SELECT start,end FROM {table} WHERE globalPid=?", (pid,)))
    op_marks = [(a, b, label) for a, b, t, label in marks if t == tid and label.startswith("rsi.op.")]
    op_starts = [r[0] for r in op_marks]
    names = Counter()
    costs = Counter()
    op_wall = Counter()
    op_gpu = Counter()
    op_calls = Counter()
    kernel_cost = Counter()
    results = []
    for start, end, _, label in steps:
        runtime = [(a, b, c, re.sub(r"_v\d+$", "", name)) for a, b, c, name in apis if start <= a < end]
        jobs = [k for k in kernels if start <= k[0] < end]
        # Sampling takes the ID back to the host, so a complete step should contain
        # the tail of every launch. Clip intervals even if collection is truncated.
        kspans = inside(kernels, start, end)
        copies = inside(mem, start, end)
        gpu = merged(kspans + copies)
        calls = inside(runtime, start, end)
        launches = [(a, b) for a, b, _, name in runtime if "LaunchKernel" in name or "GraphLaunch" in name]
        syncs = [(a, b) for a, b, _, name in runtime if "Synchronize" in name]
        graph = [(a, b) for a, b, _, name in runtime if "GraphLaunch" in name]
        graph_spans = inside([k for k in jobs if k[4]], start, end)
        context = [
            (a, b)
            for a, b, t, n in marks
            if t == tid and n == "rsi.dynamic_context" and start <= a < b <= end
        ]
        row = {
            "step_us": (end - start) / 1000,
            "dynamic_context_calls": len(context),
            "dynamic_context_host_us": duration(context),
            "dynamic_context_without_gpu_us": duration(context + gpu) - duration(gpu),
            "graph_kernel_union_us": duration(graph_spans),
            "kernels": len(jobs),
            "graph_kernels": sum(bool(k[4]) for k in jobs),
            "kernel_union_us": duration(kspans),
            "mem_ops": len(copies),
            "gpu_union_us": duration(gpu),
            "gpu_gap_us": (end - start) / 1000 - duration(gpu),
            "api_calls": len(runtime),
            "api_us": duration(calls),
            "launch_calls": len(launches),
            "launch_us": duration(launches),
            "graph_launches": len(graph),
            "sync_calls": len(syncs),
            "sync_us": duration(syncs),
            "launch_without_gpu_us": duration(launches + gpu) - duration(gpu),
            "sync_without_gpu_us": duration(syncs + gpu) - duration(gpu),
        }
        for phase in ("prepare", "model", "sample"):
            pairs = [
                (a, b) for a, b, t, n in marks if t == tid and start <= a < b <= end and n == "rsi." + phase
            ]
            if len(pairs) != 1:
                raise ValueError(f"incomplete {label} {phase}")
            left, right = pairs[0]
            row[phase + "_us"] = (right - left) / 1000
            row[phase + "_without_gpu_us"] = (right - left) / 1000 - duration(inside(gpu, left, right))
            row[phase + "_without_gpu_or_api_us"] = (right - left) / 1000 - duration(
                inside(gpu + calls, left, right)
            )
        for a, b, _, name in runtime:
            names[name] += 1
            costs[name] += (b - a) / 1000
        for a, b, name in op_marks:
            if start <= a < b <= end:
                op_wall[name] += (b - a) / 1000
        corr = {c: a for a, b, c, name in runtime}
        for a, b, c, name, graph_id in jobs:
            kernel_cost[name] += (b - a) / 1000
            # Graph launches do not have per-op Python ranges. Attribute only
            # eager kernels with a matching launch inside an actual op range.
            if not graph_id and c in corr:
                index = bisect_right(op_starts, corr[c]) - 1
                if index >= 0 and corr[c] < op_marks[index][1]:
                    category = op_marks[index][2]
                    op_gpu[category] += (b - a) / 1000
                    op_calls[category] += 1
        results.append(row)
    if not all(row["kernels"] and row["sync_calls"] for row in results):
        raise ValueError("trace lacks device kernels or per-step token synchronization")
    avg = {key: mean(row[key] for row in results) for key in results[0]}
    avg["gpu_gap_fraction"] = avg["gpu_gap_us"] / avg["step_us"]
    avg["prepare_exposed_fraction"] = avg["prepare_without_gpu_us"] / avg["prepare_us"]
    avg["prepare_exposed_of_wall"] = avg["prepare_without_gpu_us"] / avg["step_us"]
    avg["prepare_exposed_of_gap"] = (
        avg["prepare_without_gpu_us"] / avg["gpu_gap_us"] if avg["gpu_gap_us"] else 0
    )
    n = len(steps)
    return {
        "steps": results,
        "mean": avg,
        "inter_step_us": [(b[0] - a[1]) / 1000 for a, b in itertools.pairwise(steps)],
        "api_per_step": {k: {"calls": names[k] / n, "us": v / n} for k, v in costs.most_common()},
        "eager_op_per_step": {
            k: {"host_us": v / n, "kernel_us": op_gpu[k] / n, "kernels": op_calls[k] / n}
            for k, v in op_wall.most_common()
        },
        "kernel_us_per_step": {k: v / n for k, v in kernel_cost.most_common()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        summary = analyze(db)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["mean"], indent=2))
