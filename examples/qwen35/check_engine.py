"""Check the saved RFC 0008 run without importing torch or consulting a checkpoint."""

import argparse
import hashlib
import json
import math
import subprocess
from itertools import accumulate, pairwise
from pathlib import Path

from hf_import import REVISION


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(directory, opt=None):
    data = json.loads((directory / "results.json").read_text())
    require(data["revision"] == REVISION, "wrong checkpoint")
    for name in ("engine", "model", "state"):
        path = directory / f"{name}.mlir"
        if name != "state":
            require(hashlib.sha256(path.read_bytes()).hexdigest() == data[name], f"wrong {name} digest")
        else:
            require(path.read_text().count("rsi.stage_pair") == 24, "incomplete typed staging boundary")
        if opt:
            subprocess.run([opt, str(path), "--rsi-verify-program", "-o", "/dev/null"], check=True)
    cases = {r["name"]: r for r in data["steps"]}
    require(len(cases) == len(data["steps"]) == data["calls"] == 36, "unexpected suite size")
    for name, splits, rows in [
        ("prefill", [0, 11], [10]),
        ("decode", [0, 1], [0]),
        ("chunk-first", [0, 8], []),
        ("mixed-new", [0, 5, 6], [4, 5]),
        ("mixed", [0, 3, 4], [2, 3]),
        ("reorder", [0, 1, 4], [3, 0]),
        ("repeat", [0, 3, 4], [3, 2, 2, 0]),
        ("empty", [0, 3, 4], []),
        ("cancel", [0, 3, 4], [2, 3]),
        ("cancel-next", [0, 1, 2], [0, 1]),
        ("replay-two", [0, 2], [1]),
        ("resume", [0, 1, 2], [0, 1]),
    ]:
        f = cases[name]["frame"]
        require(f["segments"] == splits and f["readouts"] == rows, name + " workload")
    require(cases["mixed"]["frame"]["positions"] == [8, 9, 10, 32], "mixed positions")
    require(cases["cancel-next"]["frame"]["positions"] == [11, 32], "wrong restart")
    # The same inputs and histories are required to interpret a comparison between cuts.
    full = cases["prefill"]["frame"]["tokens"]
    first = cases["chunk-first"]["frame"]["tokens"]
    rest = cases["chunk-rest"]["frame"]["tokens"]
    require(
        first + rest == full
        and cases["replay-two"]["frame"]["tokens"] == cases["trial-four"]["frame"]["tokens"][:2],
        "wrong cut inputs",
    )
    cut = data["cross_cut"]
    require(
        cut["tokens"]
        == [
            cases["prefill"]["checks"]["full"]["tokens"][0],
            cases["chunk-rest"]["checks"]["chunk"]["tokens"][0],
        ],
        "wrong cross-cut predictions",
    )
    require(
        cases["chunk-next"]["frame"]["tokens"] == cases["decode"]["frame"]["tokens"] == cut["tokens"][:1],
        "next input changed",
    )
    for diff in (cut["logits"], cut["next"], *cut["slots"].values()):
        require(
            math.isfinite(diff["max_abs"])
            and diff["max_abs"] >= 0
            and diff["different"] >= 0
            and (diff["max_abs"] == 0) == (diff["different"] == 0),
            "invalid cross-cut measurement",
        )
    for variant in ("reorder", "repeat", "empty", "cancel"):
        expected = cases["mixed"]["frame"]["tokens"]
        require(
            cases[variant]["frame"]["tokens"]
            == (expected[-1:] + expected[:-1] if variant == "reorder" else expected),
            variant + " changed inputs",
        )
    for suffix in ("-A", "-B"):
        require(
            cases["reorder"]["checks"]["reorder" + suffix] == cases["mixed"]["checks"]["mixed" + suffix],
            "reorder changed outputs",
        )
    rejected = {
        "failure": "injected failure",
        "stale": "stale decision",
        "trial-four": "missing exact prefix",
    }
    current = {}
    commits = discarded = reads = 0
    for name, run in cases.items():
        require(run["rejected"] == rejected.get(name), name + " failure path")
        require(run["model"] == data["model"] and run["engine"] == data["engine"], name + " program")
        ops = ["pack", "acquire", "invoke", "stage"] + ([] if name in rejected else ["finish"])
        require(run["ops"] == ops and run["calls"] == 1, name + " dispatch")
        frame = run["frame"]
        total, count = len(frame["tokens"]), len(frame["readouts"])
        sites = {site: (x, y) for site, x, y in run["sites"]}
        require(len(sites) == len(run["sites"]) == 101, name + " missing or duplicate site")
        for i in range(24):
            mixer = "full_attention" if i % 4 == 3 else "linear_attention"
            for role in ("input_norm", mixer, "post_norm", "mlp"):
                require(
                    sites[f"decoder.layers[{i}].{role}"] == ([total, 1024], [total, 1024]), name + " layer"
                )
        require(sites["tied_head"] == ([count, 1024], [count, 248320]), name + " head")
        batch = len(run["views"])
        seqs = {v["seq"] for v in run["views"]}
        require(
            len(seqs) == batch
            and seqs == set(run["checks"])
            and set(run["published"]) == (set() if name in rejected else seqs),
            name + " wrong sequence set",
        )
        require(
            frame["segments"][0] == 0
            and frame["segments"][-1] == total
            and len(frame["positions"]) == total
            and all(a < b for a, b in pairwise(frame["segments"]))
            and all(0 <= row < total for row in frame["readouts"]),
            name + " invalid frame",
        )
        shapes = [[batch, 6144, 4], [batch, 16, 128, 128]] * 3 + [[total, 2, 256]] * 2
        require(run["updates"] == shapes * 6, name + " slot shapes")
        require(
            frame["past_splits"] == list(accumulate((v["length"] for v in run["views"]), initial=0)),
            name + " wrong history",
        )
        for view, (l, r) in zip(run["views"], pairwise(frame["segments"]), strict=True):
            seq = view["seq"]
            old = current.get(seq, {"seq": seq, "length": 0, "epoch": 1, "version": 0})
            require(
                view == old
                and frame["positions"][l:r] == list(range(old["length"], old["length"] + r - l)),
                name + " stale input",
            )
            check = run["checks"][seq]
            if name in rejected or (name == "cancel" and seq == "cancel-B"):
                discarded += 1
                require(
                    check["unchanged_slots"] == 48 and run["published"].get(seq) is None, name + " discard"
                )
                current[seq] = {
                    **old,
                    "epoch": old["epoch"] + int(seq in ("cancel-B", "Y") and name in ("cancel", "stale")),
                }
                require(check["view"] == current[seq], name + " lost prefix")
                continue
            commits += 1
            rows = [i - l for i in frame["readouts"] if l <= i < r]
            reads += len(rows)
            current[seq] = {**old, "length": old["length"] + r - l, "version": old["version"] + 1}
            require(
                run["published"][seq] == current[seq] and check["length"] == current[seq]["length"],
                name + " commit",
            )
            zero = {"max_abs": 0, "different": 0}
            require(
                check["slots"] == 48
                and check["rows"] == rows
                and len(check["tokens"]) == len(rows)
                and check["single_last"] == zero
                and check["selected"] == (zero if rows else None),
                name + " numeric check",
            )
    require((commits, discarded, reads) == (45, 6, 38), "coverage")
    return {
        "calls": data["calls"],
        "commits": commits,
        "discarded": discarded,
        "readouts": reads,
        "model": data["model"],
        "engine": data["engine"],
        "cross_cut": data["cross_cut"]["logits"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rsi-opt")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.rsi_opt)))
