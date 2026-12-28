"""Fail a full GPU acceptance run if a requested backend only fell back.

The individual runners check numerical equivalence before producing measurements.
This standalone audit cross-checks their JSON evidence and the actual dispatch counts.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

BACKENDS = ("torch", "triton", "cuda", "iree")
BODIES = ("split.update_readout@1", "fused.update_readout@1")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def samples(values, count):
    require(
        len(values) == count and all(math.isfinite(v) and v > 0 for v in values),
        f"expected {count} positive finite timing samples",
    )
    return median(values)


def audit(backends, original, graph, fusion):
    require(len({r["device"]["uuid"] for r in (backends, original, graph, fusion)}) == 1, "mixed devices")
    require(
        len({(r["model"], r["revision"]) for r in (backends, original, fusion)}) == 1, "mixed snapshots"
    )
    tokens = [case["hf_tokens"] for case in original["cases"]]
    require([len(t) for t in tokens] == [3, 16, 9], "unexpected greedy fixture")
    require([len(c["input_ids"]) for c in original["cases"]] == [22, 37, 80], "unexpected input shapes")
    for result in (original, graph, fusion):
        require([c["tokens"] for c in result["cases"]] == tokens, "greedy tokens differ from HF")
    require([c["replays"] for c in graph["cases"]] == [2, 15, 8], "incomplete graph execution")
    require(
        graph["long_run"]["counts"] == {"replay": 106, "fallback_capacity": 4}, "capacity guard mismatch"
    )
    require(backends["candidates"]["iree"].get("hal_exit") == 0, "missing independent IREE HAL check")
    for mode in ("eager", "graph"):
        medians = {}
        timing = backends["latencies"][mode]
        require(timing["tokens"] == tokens[1] and timing["rows"] == 37, "benchmark fixture mismatch")
        for name in BACKENDS:
            record = backends["candidates"][name]
            checks = backends["validation"][mode][name]
            require("rejected" not in checks, f"{mode}/{name} rejected: {checks.get('rejected')}")
            for stage in ("registered", "built", "exact", "stream_ok", "replay_ok"):
                require(record.get(stage) is True, f"{name} did not pass {stage}")
            medians[name] = samples(record[mode + "_us"], 32)
            require([c["tokens"] for c in checks["cases"]] == tokens, f"{mode}/{name} token mismatch")
            require(
                all(
                    c["exact_logits_and_mixers"] == len(c["tokens"])
                    and c["exact_final_state_tensors"] == 48
                    for c in checks["cases"]
                ),
                f"{mode}/{name} incomplete state comparison",
            )
            if mode == "graph":
                require(
                    checks["continuous"] == {"replay": 96}
                    and [c["replays"] for c in checks["cases"]] == [2, 15, 8],
                    f"{name} graph fallback",
                )
                # Two buckets, three warmups and one capture, each visiting all 18 GDN layers.
                require(checks["segments"] == {"64": 7, "128": 7}, f"{name} incomplete graph capture")
                require(checks["calls"] == {name: 144}, f"{name} graph captured another binding")
            else:
                require(checks["calls"] == {name: 450}, f"{name} eager binding changed")
            row = timing["samples"][name]
            for field, count in (("step", 180), ("generation", 12)):
                require(
                    samples(row[field + "_ms"], count) == row[field]["median"], f"{mode}/{name} bad median"
                )
        chosen = backends[mode + "_auto"]
        winner = min(BACKENDS, key=lambda name: (medians[name], name != "torch", name))
        require(chosen["selected"] == winner and chosen["medians_us"] == medians, f"{mode} invalid choice")
        require(chosen["generation"]["tokens"] == tokens[1], f"{mode} auto generation mismatch")
        if mode == "graph":
            require(chosen["generation"]["decode"] == {"replay": 15}, "auto graph fallback")
        else:
            require(chosen["generation"]["calls"] == {winner: 270}, "auto eager fallback")
        print(f"PASS {mode} all four backends, auto selected {winner}")
    require(
        fusion["candidate"]["target"] == "cuda" and fusion["selection"]["selected"] == BODIES[1],
        "fused CUDA candidate fell back",
    )
    require(fusion["continuous"]["replays_per_variant"] == 96, "missing long fusion replay")
    require(fusion["segments"] == {name: {"64": 7, "128": 7} for name in BODIES}, "fusion capture mismatch")
    require([c["calls_per_variant"] for c in fusion["cases"]] == [36, 270, 144], "wrong fusion bindings")
    require([c["graph_steps_per_variant"] for c in fusion["cases"]] == [2, 15, 8], "fusion graph fallback")
    for mode, count in (
        ("operator_batch18_ms", 32),
        ("operator_graph_batch18_ms", 32),
        ("eager", 180),
        ("graph", 180),
        ("eager_generation", 12),
        ("graph_generation", 12),
    ):
        for name in BODIES:
            row = fusion["timings"][mode][name]
            require(samples(row["raw_ms"], count) == row["median"], f"{mode}/{name} bad median")
    print("PASS fusion, graph coverage and explicit capacity fallback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("backends", "original", "graph", "fusion"):
        parser.add_argument(label, type=Path)
    try:
        audit(**{key: json.loads(p.read_text()) for key, p in vars(parser.parse_args()).items()})
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
