# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Run real Qwen Draft and Target with independent parameters, histories and HF checks."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from engine_ir import Engine
from generate import device_info
from hf_import import REVISION, load
from lora import TARGET, AdapterStore, fixture
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from reference import load_reference
from spec_ir import Cursor, Tree
from speculate import Speculator, masses
from streams import streamed
from verify import check
from verify_engine import compare, compare_slots, hf_slots
from verify_lora import direct, expect_error


@torch.inference_mode()
def run(path, device, output):
    output.mkdir(parents=True, exist_ok=False)
    c, weights = load(path, device)
    target, draft = PackedModel(c, weights), PackedModel(c, weights, lora=True)
    ds = AdapterStore(draft, 8)
    a, b = fixture(c, 17, 2)
    red = ds.install("red", 1, TARGET, 2, 1.0, a, b)
    d = Session(Plan(Engine(draft, store=ds)))
    t = Session(Plan(streamed(target, PagedStore(target, 8))))
    _, hf = load_reference(path, device)
    projection = hf.model.language_model.layers[0].mlp.up_proj.weight
    base = projection.clone()
    other = direct(base, a, b, 1.0)
    compare(ds.resolve(red), other, "draft projection")
    prompt = (248045, 846, 198)

    def step(ids, past=None):
        result = hf(
            input_ids=torch.tensor([ids], device=device),
            past_key_values=past,
            use_cache=True,
            logits_to_keep=0,
        )
        return result.logits[0], result.past_key_values

    prefix, original = step(prompt)
    first = prefix[-1].argmax().item()
    second = step((first,), deepcopy(original))[0][0].argmax().item()
    cases = [
        ("zero", red, {"given": Tree.line(((first + 1) % c.vocab_size,))}),
        ("partial", red, {"given": Tree.line((first, (second + 1) % c.vocab_size))}),
        ("all", red, {"given": Tree.line((first, second))}),
        ("generated", red, {"depth": 2}),
        ("sample", red, {"sample": True}),
        ("sample-same", None, {"sample": True}),
    ]
    evidence = []
    for label, adapter, options in cases:
        start_d, start_t = len(d.history), len(t.history)
        state = Speculator(d, t, prompt, adapter=adapter, seed=7)
        compare(state.logits, prefix[-1], "target root")
        compare_slots(t.store.snapshot(state.base.view), hf_slots(original), "target root")
        result = state.run(0, **options)
        calls = target.calls, draft.calls
        check(
            state.run(0, **options) is result and (target.calls, draft.calls) == calls,
            "lost response replay",
        )
        if "given" not in options:
            projection.copy_(other if adapter else base)
            draft_prefix, past = step(prompt)
            if result.source == "draft":
                x = draft_prefix[-1].argmax().item()
                y = step((x,), past)[0][-1].argmax().item()
                check(result.path == (x, y), "independent HF Draft generation")
            else:
                q = masses(draft_prefix[-1])
                check(state.q == q and result.path == (Cursor(7, 0).token(q, "proposal"),), "HF proposal")
            projection.copy_(base)
        preview, _ = step(result.path, deepcopy(original))
        if result.source != "sample":
            expected = [first, *preview.argmax(-1).tolist()]
            n = next((i for i, x in enumerate(result.path) if x != expected[i]), len(result.path))
            check(n == result.accepted, "longest greedy prefix")
        else:
            cursor = Cursor(7, 0)
            p, x = masses(prefix[-1]), result.path[0]
            n = int(cursor.draw("accept", q[x]) < p.get(x, 0))
            check(n == result.accepted, "rejection decision")
            if not n:
                diff = {i: max(0, w - q.get(i, 0)) for i, w in p.items()}
                check(result.tail == cursor.token(diff, "correction"), "positive residual")
            else:
                check(result.tail == cursor.token(masses(preview[0]), "bonus"), "target bonus")
        past, row = deepcopy(original), prefix[-1]
        if n:
            logits, past = step(result.path[:n], past)
            row = logits[-1]
        if result.source != "sample":
            check(result.tail == row.argmax().item(), "tail after recovery")
        check(state.base.view.version == 1 + int(n > 0), "extra publication")
        compare_slots(t.store.snapshot(state.base.view), hf_slots(past), "accepted prefix")
        actual = state.consume(result)
        expect_error(lambda state=state, result=result: state.consume(result), "consumed")
        logits, past = step((result.tail,), past)
        compare(actual, logits[-1], "after tail")
        compare_slots(t.store.snapshot(state.base.view), hf_slots(past), "after tail")
        check(state.base.tokens == prompt + result.path[:n] + (result.tail,), "tail consumed twice")
        steps = t.history[start_t:]
        check(
            all(s["dependencies"][-1][2] == "complete" and len(s["sites"]) == 101 for s in steps),
            "missing stream completion",
        )
        t.store.close(state.base.view)
        check(ds.free == t.store.free == 8 and not d.ledger and not t.ledger, "leaked branches")
        item = dict(
            label=label,
            **asdict(result),
            cuts=state.base.cuts,
            draft_calls=len(d.history) - start_d,
            target_calls=len(steps),
            readouts=[s["frame"]["readouts"] for s in steps],
            generations=[s["generation"] for s in steps],
            adapter=adapter.digest if adapter else None,
            slots=48,
            next=actual.argmax().item(),
        )
        if result.source == "sample":
            tail_mass = masses(preview[0]) if n else diff
            item["sampling"] = {
                "q": q,
                "p": p,
                "tail_mass": tail_mass,
                "proposal_draw": cursor.draw("proposal", sum(q.values())),
                "accept_draw": cursor.draw("accept", q[x]),
                "tail_draw": cursor.draw(result.kind, sum(tail_mass.values())),
            }
        evidence.append(item)
        print(label, result, item["next"], flush=True)
    check([x["accepted"] for x in evidence[:3]] == [0, 1, 2], "missing greedy outcomes")
    check(evidence[3]["path"][0] != first, "Draft should differ")
    check([x["accepted"] for x in evidence[-2:]] == [0, 1], "missing sample outcomes")
    ds.release(red)
    report = {
        "revision": REVISION,
        "target": target.digest,
        "draft": draft.digest,
        "seed": 7,
        "cases": evidence,
        "hardware": device_info() if device == "cuda" else "cpu",
        "program": state.program.digest,
    }
    (output / "speculate.mlir").write_text(state.program.text)
    (output / "speculate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.device, args.output)
