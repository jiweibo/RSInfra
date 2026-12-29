# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Run negative controls on copies of a real packed run and/or offline experiment."""

import argparse
import json
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

from check_flow import VOCAB, audit, fingerprint


def reject(label, fn):
    try:
        fn()
    except ValueError as exc:
        print("REJECT", label, exc)
    else:
        raise AssertionError(f"accepted {label}")


def flow_controls(source):
    audit(source)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "flow"
        shutil.copytree(source, folder)
        file = folder / "flow.json"
        original = json.loads(file.read_text())
        turns = [turn for turn in original["timeline"] if turn["event"] == "step"]
        replay, = [i for i, turn in enumerate(turns) if turn["grants"][0][1] == "replay"]
        owner = turns[replay]["grants"][0][0]
        end = turns[replay]["published"][owner]
        result, = [
            i for i, row in enumerate(original["checks"])
            if row["seq"] == owner and row["length"] == end["length"]
        ]
        prediction, = original["checks"][result]["tokens"]
        wrong = (prediction + 1) % VOCAB

        def reject_flow(label, data):
            # Simulate a valid transport checksum. The v2 checker must still verify semantics.
            payload = json.dumps(data)
            checksum = fingerprint(payload)
            file.write_text(payload)
            if fingerprint(file.read_text()) != checksum:
                raise AssertionError("corrupted test input")
            reject(label, lambda: audit(folder))

        for label, path, value in [
            ("wrong replay prediction", ("checks", result, "tokens"), [wrong]),
            ("missing prediction", ("checks", result, "tokens"), []),
            ("non-integer prediction", ("checks", result, "tokens"), [float(prediction)]),
            ("out-of-vocabulary prediction", ("checks", -1, "tokens"), [VOCAB]),
            ("wrong replay owner", ("checks", result, "seq"), "other"),
            ("wrong replay readout", ("checks", result, "rows"), [0]),
            ("wrong correction", ("correction",), wrong),
            ("wrong MLP site", ("execution", 10, "sites", 5, 0), "decoder.layers[24].mlp"),
            ("wrong B epoch", ("execution", 10, "views", 1, "epoch"), 123),
            ("wrong result epoch", ("execution", 10, "published", "A", "epoch"), 123),
            ("missing return", ("traces", 10, "returns"), []),
            ("wrong implementation", ("traces", 10, "returns", 0, "impl"), "other"),
            ("wrong artifact", ("traces", 10, "returns", 0, "artifact"), "0" * 64),
            ("stale generation", ("generation",), 2),
            ("trace presented as CUDA graph", ("traces", 11, "backend"), "cuda-graph"),
            (
                "fallback as candidate",
                ("observed_returns", 10),
                {"torch.mlp": 24} if original["implementation"] != "torch.mlp" else {"torch.mlp": 23},
            ),
        ]:
            data = deepcopy(original)
            obj = data
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            reject_flow(label, data)
        # Keep the duplicated execution and timeline fields in agreement.
        for label in ("checks order", "readout order", "wrong version", "wrong consumption",
                      "only consumer changed", "missing field", "missing record"):
            data = deepcopy(original)
            rows = data["checks"]
            steps = [turn for turn in data["timeline"] if turn["event"] == "step"]
            if label == "checks order":
                rows[result - 1], rows[result] = rows[result], rows[result - 1]
            elif label == "missing field":
                del rows[result]["tokens"]
            elif label == "missing record":
                del rows[result]
            elif label == "readout order":
                for record in (steps[replay - 1], data["execution"][replay - 1]):
                    record["frame"]["readouts"].reverse()
            elif label == "wrong version":
                for record in (steps[replay], data["execution"][replay]):
                    record["published"][owner]["version"] += 1
            else:
                for record in (steps[replay + 1], data["execution"][replay + 1]):
                    record["frame"]["tokens"] = [wrong]
                if label == "wrong consumption":
                    data["correction"] = wrong
            reject_flow(label, data)
        bound = folder / "bound.mlir"
        changed = bound.read_text().replace("@mlp_selected(", "@mlp(", 1)
        bound.write_text(changed)
        file.write_text(json.dumps({**original, "bound": fingerprint(changed)}))
        reject("rehashed wrong binding", lambda: audit(folder))


def agent_controls(source):
    import torch
    from rsi_agent import audit as review
    from rsi_agent import finalize
    from rsi_policy import POLICY, environment

    torch.set_num_threads(POLICY["threads"])
    context = environment()
    original = review(source / "experiment.json", context)
    index = next(i for i, r in enumerate(original["attempts"]) if r["status"] == "measured")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "copy"
        shutil.copytree(source, root)
        path = root / "experiment.json"

        def check():
            review(path, context)

        for name, key, value in [
            ("trial", "site", "wrong.site"),
            ("trial", "selected", "split.update_readout@1"),
            ("witness", "wrapper_returns", 0),
            ("witness", "layers", ["duplicate"] * 18),
            ("witness", "actual", {"split.update_readout@1": 18}),
            ("witness", "slots", 47),
        ]:
            data = deepcopy(original)
            data["attempts"][index][name][key] = value
            finalize(path, data)
            reject("rehashed " + name + "." + key, check)
        finalize(path, original)
        vmfb = root / f"trial-{index + 1}" / "update_readout.vmfb"
        vmfb.write_bytes(vmfb.read_bytes() + b"changed")
        reject("same candidate ID with different VMFB", check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path)
    parser.add_argument("--agent", type=Path)
    args = parser.parse_args()
    if not (args.flow or args.agent):
        parser.error("specify at least one evidence directory")
    if args.flow:
        flow_controls(args.flow)
    if args.agent:
        agent_controls(args.agent)
