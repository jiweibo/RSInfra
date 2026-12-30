# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Verify real packed Pythia against independent single-sequence HF caches and top-2 against scalar math."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35"))
from engine_ir import Engine, Work
from import_model import FILES, MODEL, REVISION, import_model, require
from moe import MoE, fixture
from state_ir import stage_module


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)
    require(torch.isfinite(actual).all().item(), "nonfinite result")
    return (actual - expected).abs().max().item()


@torch.inference_mode()
def dense(path, device, out):
    model = import_model(path, device)
    require(model.contract == "neox.packed_extend@1" and len(model.weights) == 76, "expected pinned Pythia")
    engine = Engine(model)
    reference = (
        transformers.GPTNeoXForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager", dtype=torch.float32
        )
        .eval()
        .to(device)
    )
    require(
        reference.get_input_embeddings().weight.data_ptr()
        != reference.get_output_embeddings().weight.data_ptr(),
        "HF head alias",
    )
    calls = []
    hooks = [
        layer.register_forward_hook(lambda layer, args, result, i=i: calls.append(i))
        for i, layer in enumerate(reference.gpt_neox.layers)
    ]
    store = engine.store
    past, next_id, steps = {}, {}, []
    for name in ("A", "B"):
        store.open(name)
    for row in (
        {"A": (0, 3, 7), "B": (17,)},
        {"B": (4, 9), "A": None},
        {"B": None},
        {"A": (11, 15, 2, 6), "B": None},
        {"A": None},
    ):
        work = [Work(store.view(key), chunk or (next_id[key],)) for key, chunk in row.items()]
        readouts = list(range(sum(len(item.tokens) for item in work)))
        actual = engine.step(work, readouts)
        trace = engine.history[-1]
        sites = [name for name, *_ in trace["sites"]]
        require(
            trace["calls"] == 1 and len(set(sites)) == len(sites) == 29 and len(trace["updates"]) == 12,
            "incomplete packed execution",
        )
        checks = {}
        for item in work:
            key = item.view.seq
            calls.clear()
            ref = reference(
                torch.tensor([item.tokens], device=device), past_key_values=past.get(key), use_cache=True
            )
            require(calls == list(range(6)), "incomplete HF execution")
            past[key] = ref.past_key_values
            logits = compare(actual[key], ref.logits[0])
            predictions = actual[key].argmax(-1).tolist()
            require(predictions == ref.logits[0].argmax(-1).tolist(), "greedy mismatch")
            next_id[key] = predictions[-1]
            view = store.view(key)
            require(view.length == past[key].get_seq_length(), "wrong visible length")
            snapshot = store.snapshot(view)
            expected = [
                t[0].transpose(0, 1) for layer in past[key].layers for t in (layer.keys, layer.values)
            ]
            require(len(snapshot) == len(expected) == 12, "missing KV")
            errors = [compare(a, b) for a, b in zip(snapshot, expected, strict=True)]
            checks[key] = {
                "input": item.tokens,
                "predictions": predictions,
                "logits_max_abs": logits,
                "slot_max_abs": errors,
                "hf_layers": list(calls),
            }
        steps.append({"trace": trace, "checks": checks})
    # Continue a committed pure-KV checkpoint in an independent owner. The original
    # five packed steps above remain the baseline and have their own call count.
    packed_calls = model.calls
    parent = store.view("A")
    saved = store.snapshot(parent)
    prefix = store.checkpoint(parent)
    child = store.open("branch", branch=parent)
    require(store.checkpoint(child) == prefix and child.version == 0, "branch lineage")
    ids = (next_id["A"],)
    result = engine.step([Work(child, ids)], [0])["branch"]
    ref = reference(torch.tensor([ids], device=device), past_key_values=past["A"], use_cache=True)
    live = store.view("branch")
    current = store.checkpoint(live)
    require(
        current.tokens == prefix.tokens + ids
        and current.cuts == prefix.cuts + (1,)
        and current.position == (parent.length + 1,)
        and live.version == 1,
        "branch history",
    )
    require(
        store.view("A") is parent
        and all(torch.equal(x, y) for x, y in zip(store.snapshot(parent), saved, strict=True)),
        "branch changed parent",
    )
    expected = [
        t[0].transpose(0, 1) for layer in ref.past_key_values.layers for t in (layer.keys, layer.values)
    ]
    branch = {
        "calls": model.calls - packed_calls,
        "cuts": current.cuts,
        "position": current.position,
        "input": ids,
        "prediction": result.argmax().item(),
        "logits_max_abs": compare(result, ref.logits[0]),
        "slot_max_abs": [compare(x, y) for x, y in zip(store.snapshot(live), expected, strict=True)],
    }
    require(branch["prediction"] == ref.logits.argmax().item(), "branch prediction")
    for hook in hooks:
        hook.remove()
    for name, text in (("neox", model.text), ("step", engine.text), ("stage", stage_module(model.c))):
        (out / (name + ".mlir")).write_text(text)
    return {
        "model": MODEL,
        "revision": REVISION,
        "files": FILES,
        "program": model.digest,
        "weights": len(model.weights),
        "calls": packed_calls,
        "steps": steps,
        "branch": branch,
    }


def scalar(x, gate, up, down):
    def mv(m, vector):
        return [math.sumprod(row, vector) for row in m]

    logits = mv(gate, x)
    picks = sorted(range(3), key=lambda i: (-logits[i], i))[:2]
    denom = sum(math.exp(logits[i]) for i in picks)
    masses = [math.exp(logits[i]) / denom for i in picks]
    result = [0.0] * 4
    for i, p in zip(picks, masses, strict=True):
        hidden = [v * (1 + math.erf(v / math.sqrt(2))) / 2 for v in mv(up[i], x)]
        result = [a + p * b for a, b in zip(result, mv(down[i], hidden), strict=True)]
    return result, picks, masses


def routed(device):
    block, weights = MoE(), fixture(device)
    records = []
    for rows in (
        [[0, 0, 0, 2]],
        [[1, 0, 3, 2], [1, 4, 0, -1], [-2, 2, 3, 1], [4, 4, 4, 0]],
        [[1, 2, 0, 0], [3, 1, -1, 2]],
    ):
        values, ids, mass, splits, order = block(
            torch.tensor(rows, device=device, dtype=torch.float32), weights
        )
        outputs, selected, probs = zip(
            *(scalar(row, *(v.tolist() for v in weights.values())) for row in rows)
        )
        expected = values.new_tensor(outputs)
        torch.testing.assert_close(values, expected, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(mass, mass.new_tensor(probs), atol=1e-7, rtol=1e-6)
        assignments = [i for pair in selected for i in pair]
        counts = [assignments.count(i) for i in range(3)]
        require(
            ids.tolist() == list(selected) and splits.tolist() == [sum(counts[:i]) for i in range(4)],
            "wrong top-2 or splits",
        )
        require(
            order.tolist() == sorted(range(len(assignments)), key=assignments.__getitem__),
            "permutation mismatch",
        )
        require(
            block.calls == [(i, n) for i, n in enumerate(counts) if n]
            and block.sites == ["route", "partition", "experts", "combine"],
            "wrong expert execution",
        )
        records.append(
            {
                "rows": rows,
                "ids": selected,
                "probabilities": mass.tolist(),
                "splits": splits.tolist(),
                "order": order.tolist(),
                "calls": block.calls,
                "sites": block.sites,
                "output": values.tolist(),
                "max_abs": (values - expected).abs().max().item(),
            }
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "device": args.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dense": dense(args.model, args.device, args.output),
        "moe": routed(args.device),
    }
    (args.output / "models.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    checks = [c for row in result["dense"]["steps"] for c in row["checks"].values()]
    print(
        "steps",
        result["dense"]["calls"],
        "greedy",
        [c["predictions"] for c in checks],
        "logits",
        max(c["logits_max_abs"] for c in checks),
        "slots",
        max(max(c["slot_max_abs"]) for c in checks),
        "MoE",
        max(c["max_abs"] for c in result["moe"]),
    )
