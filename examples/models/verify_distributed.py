# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Compare each pair of CPU ranks with a separate unpartitioned reference."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from distribution import MLIR, PATTERNS, DistributedPlan, require
from engine_ir import Engine, Work
from import_model import MODEL, REVISION, import_model, shapes
from local_ranks import LocalRanks
from moe import fixture
from rank_ops import Block, pipeline_step
from state_ir import View
from torch.nn import functional as F
from verify_models import compare, scalar


def digest(*tensors):
    """Compare every byte across runs without retaining model outputs or KV."""
    h = hashlib.sha256()
    for t in tensors:
        h.update(f"{t.dtype} {tuple(t.shape)}\n".encode())
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def pure(plan, team, model, hf):
    name = plan.layout.name
    if name == "tp":
        w = dict(zip(shapes(model.c), model.weights, strict=True))
        x = hf.gpt_neox.embed_in(torch.tensor([0, 3, 7]))
        layer = hf.gpt_neox.layers[0]
        x = layer.post_attention_layernorm(x)
        prefix = "gpt_neox.layers.0.mlp."
        block = Block(
            plan.layout,
            x=x,
            up=w[prefix + "dense_h_to_4h.weight"],
            bias=w[prefix + "dense_h_to_4h.bias"],
            down=w[prefix + "dense_4h_to_h.weight"],
            out=w[prefix + "dense_4h_to_h.bias"],
        )
        actual = plan.run(team, View(name), len(x), block)
        return [{"max_abs": compare(actual, layer.mlp(x)), "replicas": 2, "digest": digest(actual)}]
    if name == "cp":
        q, k, v = ((torch.arange(24).reshape(6, 4) * i % 19 - 9).float() / 5 for i in (3, 5, 7))
        block = Block(plan.layout, q=q, k=k, v=v)
        actual = plan.run(team, View(name), len(q), block)
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-6)
        return [{"max_abs": compare(actual, expected), "positions": len(q), "digest": digest(actual)}]
    weights = fixture("cpu")
    gate, up, down = weights.values()
    records = []
    for rows in (
        [[1, 0, 3, 2], [1, 4, 0, -1], [-2, 2, 3, 1], [4, 4, 4, 0]],
        [[0, 0, 0, 2]],
        [[-1, 2, 3, 1], [2, 3, 4, 0], [1, 0, 3, 2]],
    ):
        x = torch.tensor(rows, dtype=torch.float32)
        block = Block(plan.layout, x=x, gate=gate, up=up, down=down)
        actual = plan.run(team, View(name), len(x), block)
        values, ids, mass = zip(*(scalar(row, *(v.tolist() for v in weights.values())) for row in rows))
        expected = x.new_tensor(values)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-6)
        torch.testing.assert_close(block.mass, x.new_tensor(mass), rtol=1e-6, atol=1e-7)
        require(block.ids.reshape(-1, 2).tolist() == list(ids), "top-2 mismatch")
        records.append(
            {
                "max_abs": compare(actual, expected),
                "digest": digest(actual, block.ids, block.mass),
                "ids": ids,
                "counts": [len(slots) for slots in block.assignments.values()],
            }
        )
    return records


def pipeline(plan, team, model, hf):
    engine = Engine(model)
    store = engine.store
    store.open("A")
    cache, records = None, []
    for chunk in ((0, 3, 7), None, (11, 15), None):
        tokens = chunk or (records[-1]["predictions"][-1],)
        base = store.view("A")
        actual = pipeline_step(plan, team, engine, Work(base, tokens))["A"]
        ref = hf(torch.tensor([tokens]), past_key_values=cache, use_cache=True)
        cache = ref.past_key_values
        view = store.view("A")
        require(
            view.version == base.version + 1
            and view.length == cache.get_seq_length()
            and not store._busy
            and engine.history[-1]["calls"] == 1,
            "missing publication",
        )
        expected = [t[0].transpose(0, 1) for layer in cache.layers for t in (layer.keys, layer.values)]
        states = store.snapshot(view)
        require(len(expected) == len(states) == 12, "missing state")
        predictions = actual.argmax(-1).tolist()
        require(predictions == ref.logits[0].argmax(-1).tolist(), "prediction mismatch")
        records.append(
            {
                "digest": digest(actual, *states),
                "tokens": tokens,
                "predictions": predictions,
                "logits_max_abs": compare(actual, ref.logits[0]),
                "slot_max_abs": [compare(a, b) for a, b in zip(states, expected, strict=True)],
                "published": engine.history[-1]["published"],
            }
        )
    return records


@torch.inference_mode()
def verify(path, out, modes):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = import_model(path)
    require(model.contract == "neox.packed_extend@1", "expected fixed Pythia")
    hf = transformers.GPTNeoXForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    result = {
        "model": MODEL,
        "revision": REVISION,
        "program": model.digest,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cpu": {},
    }
    for mode in modes:
        reports = result["cpu"][mode] = {}
        for name in PATTERNS:
            plan = DistributedPlan(name)
            with LocalRanks(plan, simulate=mode == "simulate") as team:
                cases = (pipeline if name == "pp" else pure)(plan, team, model, hf)
            require(
                team.closed
                and all(c.fileno() == -1 for c in team.channels.values())
                and team.exits == ({} if mode == "simulate" else {0: 0, 1: 0}),
                "rank cleanup",
            )
            require(
                len(team.history) == len(cases) and all(h["fenced"] for h in team.history),
                "incomplete rank history",
            )
            reports[name] = {
                "plan": plan.layout.digest,
                "group": plan.layout.group,
                "cuts": plan.layout.cuts,
                "child_processes": len(team.exits),
                "exit_codes": team.exits,
                "history": team.history,
                "cases": cases,
            }
            print(mode, name, "children", len(team.exits), "cases", cases, flush=True)
    if len(modes) == 2:
        for name in PATTERNS:
            a, b = [result["cpu"][mode][name] for mode in modes]
            require(
                a["history"] == b["history"] and a["cases"] == b["cases"],
                "rank replay mismatch",
            )
    out.mkdir(parents=True, exist_ok=False)
    (out / "distributed.mlir").write_text(MLIR.read_text())
    (out / "distributed.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=("simulate", "spawn", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(
        args.model,
        args.output,
        ("simulate", "spawn") if args.mode == "both" else (args.mode,),
    )
