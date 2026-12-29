"""Replay the invariants of an RFC 0012 evidence directory without torch or model weights."""

import argparse
import ast
import hashlib
import json
import subprocess
from itertools import accumulate, pairwise
from pathlib import Path

from hf_import import REVISION

VOCAB = 248320  # Pinned tied head, also checked against the model program below.
ROOT = Path(__file__).resolve().parents[1] / "mlir"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(source):
    return hashlib.sha256(source.encode()).hexdigest()


def actual_source(directory, name):
    code = (ROOT.parent / "qwen35" / directory).read_text()
    (fn,) = [
        node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return fingerprint(ast.get_source_segment(code, fn) + "\n")


def verify_binding(path, data):
    # The test workload is pinned to RFC 0008. Recomputing a hash does not change that expectation.
    require(
        data["model"] == "4280a2653039643747783ef617b8720b6cd9c5cf46789eeaee87767bdda6aae3",
        "wrong model program",
    )
    require(data.get("format") == "rsinfra.flow.v2", "unverified legacy flow, rerun with v2")
    name = data["implementation"]
    require(
        name in ("torch.mlp", "torch.mlp.up_first@1")
        and data["device"] in ("cpu", "cuda")
        and data["generation"] == 1,
        "unknown implementation or generation",
    )
    base = name == "torch.mlp"
    artifact = actual_source("native.py", "mlp") if base else actual_source("packed_binding.py", "up_first")
    model = (path / "model.mlir").read_text()
    (declaration,) = [
        line.strip().split(" attributes ")[0]
        for line in model.splitlines()
        if "func.func private @mlp(" in line
    ]
    rows = "array<i64>" if base else "array<i64: 1, 2, 3, 4>"
    decl = (
        declaration
        + f' attributes {{rsi.artifact = "{artifact}", rsi.contract = "qwen35.packed.mlp@1", rsi.impl = "{name}", rsi.native, rsi.rows = {rows}, rsi.selected_site = "decoder.layers[0].mlp", rsi.target = "torch-{data["device"]}"}}'
    )
    expected = (
        model.replace("call @mlp(", "call @mlp_selected(", 1).removesuffix("}\n")
        + "  "
        + decl.replace("@mlp(", "@mlp_selected(")
        + "\n}\n"
    )
    require(
        (path / "binding.mlir").read_text() == "module {\n" + decl + "\n}" and data["artifact"] == artifact,
        "unverified candidate artifact",
    )
    require(
        (path / "bound.mlir").read_text() == expected and fingerprint(expected) == data["bound"],
        "bound program mismatch",
    )
    expected_counts = {"torch.mlp": 24} if base else {"torch.mlp": 23, name: 1}
    require(data["observed_returns"] == [expected_counts] * 16, "wrong observed return counts")
    return name


def expected_sites(t, r):
    sites = [["embedding", [t], [t, 1024]], ["text_positions", [t], [t, 64]]]
    for i in range(24):
        mixer = "full_attention" if i % 4 == 3 else "linear_attention"
        for role in ("input_norm", mixer, "post_norm", "mlp"):
            sites.append([f"decoder.layers[{i}].{role}", [t, 1024], [t, 1024]])
    return [
        *sites,
        ["final_norm", [t, 1024], [t, 1024]],
        ["readout", [t, 1024], [r, 1024]],
        ["tied_head", [r, 1024], [r, VOCAB]],
    ]


def valid_ids(values):
    return type(values) is list and all(type(x) is int and 0 <= x < VOCAB for x in values)


def verify_predictions(data, steps):
    """Join observed predictions to their consumers by committed view, never by token value."""
    draft, accepted, correction = data.get("draft"), data.get("accepted"), data.get("correction")
    require(
        valid_ids(draft) and type(accepted) is int and 0 < accepted < len(draft)
        and valid_ids([correction]),
        "invalid speculative summary",
    )
    last = {}
    trial = replay = None
    consumed = False
    for kind, view, tokens, published, prediction in steps:
        seq = view["seq"]
        # A new prefix branch can start with a caller-supplied continuation. Ordinary
        # prefill chunks do not have to consume a previous greedy prediction either.
        if kind == "decode" and seq in last:
            prior, token = last[seq]
            require(view == prior and tokens == [token], "decode did not consume the last prediction")
        if kind == "trial":
            require(
                trial is None and published is None and tokens == draft and last.get(seq) == (view, draft[0]),
                "wrong trial origin or first prediction",
            )
            trial = view
        elif kind == "replay":
            require(
                view == trial and replay is None and tokens == draft[:accepted]
                and published is not None and prediction == correction,
                "wrong accepted replay or correction prediction",
            )
            replay = published
        elif view == replay:
            require(
                kind == "decode" and tokens == [correction] and published is not None,
                "missing correction consumption",
            )
            consumed = True
        if published is not None:
            last[seq] = published, prediction
    require(consumed, "missing trial, replay or correction consumer")


def audit(path, opt=None):
    data = json.loads((path / "flow.json").read_text())
    require(data["revision"] == REVISION and data["max_abs"] == 0, "reference mismatch")
    selected = verify_binding(path, data)
    for name in ("storage", "schedule", "plan", "prefix-spec", "model", "engine-step"):
        f = (ROOT if name == "engine-step" else path) / (name + ".mlir")
        if name in ("model", "engine-step"):
            require(
                hashlib.sha256(f.read_bytes()).hexdigest() == data[name.split("-")[0]], "program changed"
            )
        else:
            expected = (ROOT / f.name).read_text()
            if name == "plan":
                expected = expected.replace('rsi.impl = "torch.mlp"', f'rsi.impl = "{selected}"')
            require(f.read_text() == expected, "rule version mismatch")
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
    require([turn["round"] for turn in rounds] == list(range(1, len(rounds) + 1)), "wrong round order")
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
    predictions = []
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
            and trace["impl"] == selected
            and trace["bound"] == data["bound"]
            and trace["returns"]
            == [
                {
                    "impl": selected,
                    "site": "decoder.layers[0].mlp",
                    "rows": turn["charged"],
                    "returned": True,
                    "artifact": data["artifact"],
                }
            ],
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
            valid_ids(frame.get("tokens")) and valid_ids(record["frame"].get("tokens"))
            and type(frame.get("readouts")) is list
            and frame == record["frame"] and turn["published"] == record["published"],
            "frame or result changed",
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
        require(
            record["sites"] == expected_sites(len(frame["tokens"]), len(frame["readouts"])),
            "wrong site or result shape",
        )
        require(record["ops"] == ["pack", "acquire", "invoke", "stage", "finish"], "wrong Engine sequence")
        require([v["seq"] for v in record["views"]] == turn["queue"], "wrong view order")
        b, t = len(record["views"]), len(frame["tokens"])
        require(
            record["updates"] == ([[b, 6144, 4], [b, 16, 128, 128]] * 3 + [[t, 2, 256]] * 2) * 6,
            "missing model evidence",
        )
        # This workload requests every trial row and the final row of each completed
        # ordinary chunk. Reconstruct the readouts independently of the recorded frame.
        expected = []
        for grant, (l, r) in zip(turn["grants"], pairwise(frame["segments"]), strict=True):
            _, kind, left, count, *_ = grant
            require(
                kind in ("prefill", "decode", "trial", "replay")
                and type(count) is int and type(left) is int and 0 < count == r - l <= left
                and (kind == "prefill" or count == left),
                "wrong granted rows",
            )
            if kind == "trial":
                expected.extend(range(l, r))
            elif count == left:
                expected.append(r - 1)
        for actual in (frame, record["frame"]):
            require(
                actual.get("readouts") == expected and all(type(i) is int for i in actual["readouts"]),
                "wrong readout order",
            )
        require(set(record["published"]) == set(turn["queue"]), "wrong publication owners")
        for view, grant, (l, r) in zip(
            record["views"], turn["grants"], pairwise(frame["segments"]), strict=True
        ):
            seq, kind = grant[:2]
            require(view["seq"] == seq and seq in current, "wrong grant owner")
            require(type(view["epoch"]) is int and view["epoch"] == 1, "wrong view epoch")
            c, v = current[seq]
            require(
                type(view["version"]) is int and type(view["length"]) is int
                and (view["length"], view["version"]) == (c, v)
                and frame["positions"][l:r] == list(range(c, c + r - l)),
                "stale or mixed state",
            )
            new = record["published"][seq]
            if new is None:
                require((turn["round"], seq) in ((11, "B"), (15, "C")), "unexpected discard")
                predictions.append((kind, view, frame["tokens"][l:r], None, None))
                continue
            current[seq] = (c + r - l, v + 1)
            require(
                all(
                    type(p.get(k)) is int
                    for p in (new, turn["published"][seq]) for k in ("epoch", "version", "length")
                )
                and (new["length"], new["version"]) == current[seq]
                and new["seq"] == seq
                and new["epoch"] == view["epoch"],
                "incorrect commit",
            )
            result = next(checked, None)
            require(
                type(result) is dict
                and set(result) == {"seq", "length", "rows", "tokens", "slots", "single_last", "selected"},
                "missing or unexpected prediction fields",
            )
            rows = [i - l for i in expected if l <= i < r]
            zero = {"max_abs": 0, "different": 0}
            require(
                result["seq"] == seq and type(result["length"]) is int
                and result["length"] == new["length"] and result["slots"] == 48
                and result["rows"] == rows and all(type(i) is int for i in result["rows"])
                and valid_ids(result["tokens"]) and len(result["tokens"]) == len(rows)
                and result["single_last"] == zero
                and result["selected"] == (zero if rows else None),
                "wrong numeric result or prediction identity",
            )
            prediction = result["tokens"][-1] if rows else None
            predictions.append((kind, view, frame["tokens"][l:r], new, prediction))
    require(next(checked, None) is None, "extra result")
    verify_predictions(data, predictions)
    return {
        k: v
        for k, v in data.items()
        if k not in ("timeline", "execution", "traces", "events", "checks", "observed_returns")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--rsi-opt")
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.rsi_opt)))
