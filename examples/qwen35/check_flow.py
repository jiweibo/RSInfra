"""Replay the invariants of an RFC 0012 evidence directory without torch or model weights."""

import argparse
import hashlib
import json
import subprocess
from itertools import accumulate, pairwise
from pathlib import Path

from hf_import import REVISION

ROOT = Path(__file__).resolve().parents[1] / "mlir"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(path, opt=None):
    data = json.loads((path / "flow.json").read_text())
    require(data["revision"] == REVISION and data["max_abs"] == 0, "reference mismatch")
    for name in ("storage", "schedule", "plan", "prefix-spec", "model", "engine-step"):
        f = (ROOT if name == "engine-step" else path) / (name + ".mlir")
        if name in ("model", "engine-step"):
            require(
                hashlib.sha256(f.read_bytes()).hexdigest() == data[name.split("-")[0]], "program changed"
            )
        else:
            require(f.read_bytes() == (ROOT / f.name).read_bytes(), "rule version mismatch")
        if opt:
            subprocess.run([opt, str(f), "--rsi-verify-program", "-o", "/dev/null"], check=True)
    rounds = data["timeline"]
    require(len(rounds) == data["rounds"] == 18 and data["read_only_probes"] == 1, "incomplete schedule")
    require([x["charged"] for x in rounds] == [4, 3] + [4] * 9 + [1, 0, 0, 4, 2, 1, 1], "wrong charges")
    require(
        [x["free_after"] for x in rounds] == [*range(12, 2, -1), 2, 1, 1, 9, 9, 8, 8, 7]
        and data["released"] == 13,
        "page accounting",
    )
    require(
        rounds[12]["grants"][0][-1] == "pages" and rounds[13]["grants"][0][-1] == "row-limit",
        "wrong deferral",
    )
    require(
        rounds[10]["frame"]["positions"] == [7, 8, 9, 32] and rounds[10]["frame"]["readouts"] == [2, 3],
        "wrong mixed step",
    )
    require(
        rounds[14]["frame"]["tokens"] == data["draft"]
        and data["accepted"] == 2
        and rounds[15]["frame"]["tokens"] == data["draft"][:2]
        and rounds[16]["frame"]["tokens"] == [data["correction"]],
        "speculative input",
    )
    require(
        data["events"][20:30]
        == [
            ["stage", "A", 7, 10, [10, 11]],
            ["stage", "B", 32, 33, [12]],
            ["commit", "A", 10],
            ["discard", "B", None],
            ["stage", "C", 10, 11, [1]],
            ["commit", "C", 11],
            ["stage", "C", 11, 15, [2, 3]],
            ["discard", "C", None],
            ["stage", "C", 11, 13, [2, 3]],
            ["commit", "C", 13],
        ],
        "wrong physical updates",
    )
    require(
        len(data["execution"]) == data["steps"] == 16 and len(data["checks"]) == data["committed"] == 15,
        "incomplete execution",
    )
    current = {"A": (0, 0), "B": (0, 0), "C": (10, 0)}
    checked = iter(data["checks"])
    events = ["reserve", "gather", "dispatch", "scatter", "complete", "resolve"]
    for turn, record, trace in zip(
        (x for x in rounds if x["event"] == "step"), data["execution"], data["traces"], strict=True
    ):
        require(
            record["calls"] == trace["calls"] == 1
            and record["model"] == data["model"]
            and record["engine"] == data["engine"],
            "unexpected dispatch",
        )
        require(
            trace["backend"] == "torch-eager"
            and trace["events"] == events
            and trace["impl"] == "torch.mlp",
            "invalid plan",
        )
        replay = turn["round"] in (12, 17, 18)
        require(
            trace["guard"] == ("trace-replay" if replay else "shape-or-capacity")
            and len(trace["graph_trace"]) == (13 if replay else 0),
            "unexpected Graph evidence",
        )
        frame = turn["frame"]
        require(
            frame == record["frame"] and turn["published"] == record["published"], "frame or result changed"
        )
        require(
            len(frame["tokens"]) == turn["charged"] <= turn["limit"] <= 4
            and sum(g[4] for g in turn["grants"]) <= turn["free"],
            "over budget",
        )
        require(
            frame["segments"] == list(accumulate((g[3] for g in turn["grants"]), initial=0))
            and frame["past_splits"] == list(accumulate((v["length"] for v in record["views"]), initial=0)),
            "bad boundaries",
        )
        require(len(record["sites"]) == 101 and len(record["updates"]) == 48, "missing model evidence")
        for view, (l, r) in zip(record["views"], pairwise(frame["segments"]), strict=True):
            seq = view["seq"]
            c, v = current[seq]
            require(
                (view["length"], view["version"]) == (c, v)
                and frame["positions"][l:r] == list(range(c, c + r - l)),
                "stale or mixed state",
            )
            new = record["published"][seq]
            if new is None:
                require((turn["round"], seq) in ((11, "B"), (15, "C")), "unexpected discard")
                continue
            current[seq] = (c + r - l, v + 1)
            require(
                (new["length"], new["version"]) == current[seq] and new["seq"] == seq, "incorrect commit"
            )
            result = next(checked)
            rows = [i - l for i in frame["readouts"] if l <= i < r]
            zero = {"max_abs": 0, "different": 0}
            require(
                (result["seq"], result["length"], result["slots"]) == (seq, c + r - l, 48)
                and result["rows"] == rows
                and len(result["tokens"]) == len(rows)
                and result["single_last"] == zero
                and result["selected"] == (zero if rows else None),
                "wrong numeric result",
            )
    require(next(checked, None) is None, "extra result")
    return {
        k: v for k, v in data.items() if k not in ("timeline", "execution", "traces", "events", "checks")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--rsi-opt")
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.rsi_opt)))
