"""Offline consistency check for the fixed Multi-LoRA verification workload (no model required)."""

import argparse
import hashlib
import json
import subprocess
from itertools import accumulate
from pathlib import Path

from check_flow import expected_sites, require
from hf_import import REVISION


def audit(path, opt=None):
    data = json.loads((path / "lora.json").read_text())
    require(data["revision"] == REVISION and data["free_pages"] == 32, "checkpoint or page leak")
    for name in ("model", "bound", "engine", "plan"):
        f = path / (name + ".mlir")
        if name in ("model", "bound"):
            require(hashlib.sha256(f.read_bytes()).hexdigest() == data[name], "wrong module identity")
        if opt:
            subprocess.run([opt, str(f), "--rsi-verify-program", "-o", "/dev/null"], check=True)
    resources = {}
    for digest, item in data["adapters"].items():
        require(
            item["digest"] == digest
            and item["target"] == "layers.0.mlp.up_proj.weight"
            and item["weight_delta"]["different"] > 0,
            "invalid adapter identity",
        )
        resources[item["name"], item["version"]] = digest
    require(len(resources) == len(data["adapters"]) == 3, "missing adapter")
    red, blue, v2 = [resources[key] for key in (("red", 1), ("blue", 1), ("red", 2))]
    for digest, spec in ((red, (17, 2, 1.0)), (blue, (29, 4, 0.5)), (v2, (31, 2, 1.0))):
        item = data["adapters"][digest]
        require((item["seed"], item["rank"], item["scale"]) == spec, "wrong factors")
    cases = [
        ("mixed", "ABN", [3, 3, 3]),
        ("reorder-cancel", "NBA", [1, 1, 1]),
        ("resume", "BFN", [1, 1, 1]),
        ("next", "BAN", [1, 1, 1]),
        ("rebuild", "A", [3]),
    ]
    require(len(data["steps"]) == data["calls"] == len(cases), "expected one model entry per step")
    owners = {"A": red, "B": blue, "F": red, "N": None}
    history = {seq: (1, 0, 3 if seq == "F" else 0) for seq in owners}
    for step, (label, names, lengths) in zip(data["steps"], cases, strict=True):
        if label == "rebuild":
            owners["A"] = v2
            history["A"] = (2, 0, 0)
        expected_table = [v2] if label == "rebuild" else [red, blue]
        route = step["routing"]
        require(
            step["name"] == label and route["sequence"] == list(names) and route["table"] == expected_table,
            "wrong routing table",
        )
        record = step["execution"]
        frame = record["frame"]
        require(
            record["calls"] == 1
            and record["model"] == data["model"]
            and record["ops"] == ["pack", "acquire", "invoke", "stage", "finish"],
            "incorrect dispatch",
        )
        require(
            frame["segments"] == list(accumulate(lengths, initial=0))
            and frame["readouts"] == [r - 1 for r in frame["segments"][1:]],
            "invalid rows",
        )
        if label in ("mixed", "rebuild"):
            require(frame["tokens"] == [248045, 846, 198] * len(names), "different control prompt")
        require(
            record["sites"] == expected_sites(sum(lengths), len(names))
            and step["functions"] == {"mlp": 23, "lora_mlp": 1},
            "missing shared model calls",
        )
        require(step["segment_norms"] == 49, "missing segmented normalization")
        plan = step["plan"]
        require(
            plan["bound"] == data["bound"]
            and plan["backend"] == "torch-eager"
            and plan["guard"] == "dynamic-parameters"
            and not plan["graph_trace"],
            "wrong plan",
        )
        (hit,) = plan["returns"]
        require(
            hit["site"] == "decoder.layers[0].mlp"
            and hit["impl"] == plan["impl"] == "torch.lora_mlp"
            and hit["returned"] is True
            and hit["rows"] == sum(lengths),
            "missing routed site",
        )
        for seq, n, selector, actual, view in zip(
            names, lengths, route["ids"], step["actual"], record["views"], strict=True
        ):
            require(type(selector) is int and 0 <= selector <= len(expected_table), "index out of bounds")
            effective = expected_table[selector - 1] if selector else None
            require(
                owners[seq] == effective == actual["adapter"]
                and actual["rows"] == n
                and actual["seq"] == seq,
                "wrong effective weights",
            )
            epoch, version, c = history[seq]
            require(view == {"seq": seq, "epoch": epoch, "version": version, "length": c}, "stale history")
            if label == "mixed":
                require(
                    (actual["up_vs_base"]["different"] > 0) == (effective is not None),
                    "label without effect",
                )
            if label == "reorder-cancel" and seq == "B":
                require(
                    record["published"][seq] is None and actual["discarded"] and "token" not in actual,
                    "cancelled output escaped",
                )
                history[seq] = (epoch + 1, version, c)
            else:
                require(
                    record["published"][seq]
                    == {"seq": seq, "epoch": epoch, "version": version + 1, "length": c + n},
                    "wrong commit",
                )
                require(
                    actual["slots"] == 48 and actual["max_abs"] == 0 and 0 <= actual["token"] < 248320,
                    "reference mismatch",
                )
                history[seq] = (epoch, version + 1, c + n)
    for name in ("A-N", "B-N", "A-B", "red-v2-v1"):
        delta = data["changes"][name]
        require(delta["logits"]["max_abs"] > 0 and delta["logits"]["different"] > 0, "missing logit change")
        if name != "red-v2-v1":
            require(delta["slots"] == list(range(2, 48)), "unexpected state coverage")
    return {
        "calls": data["calls"],
        "model": data["model"],
        "free_pages": data["free_pages"],
        "tokens": [s["token"] for s in data["steps"][0]["actual"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rsi-opt")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.rsi_opt)))
