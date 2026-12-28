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

from check_flow import audit, fingerprint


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
        for label, path, value in [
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
            file.write_text(json.dumps(data))
            reject(label, lambda: audit(folder))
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
