# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0016. Direct outer products and independent single-sequence Transformers references."""

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import lora
import native
import torch
from engine_ir import Engine, Work
from generate import device_info, encode
from hf_import import REVISION, load
from packed_model import PackedModel, segment_rms
from plan import Plan
from prefix_spec import Session
from reference import PROMPTS, load_reference
from state_ir import Batch
from verify import check
from verify_engine import audit_entry, compare, compare_slots, difference, hf_slots


def direct(base, a, b, scale):
    # A separately accumulated sum of rank-one terms. Dyadic fixtures have exact FP32 products.
    delta = torch.zeros(base.shape, dtype=torch.float32, device="cpu")
    for row, column in zip(a, b.T, strict=True):
        delta.add_(torch.outer(column, row))
    return (base.cpu().float() + delta * scale).bfloat16().to(base.device)


def expect_error(fn, reason):
    try:
        fn()
    except ValueError as error:
        check(reason in str(error), str(error))
        return str(error)
    raise AssertionError(f"accepted {reason}")


@torch.inference_mode()
def run(path, device, output):
    hardware = device_info() if device == "cuda" else "cpu"
    c, w = load(path, device)
    model = PackedModel(c, w, lora=True)
    db = lora.AdapterStore(model, 32)
    engine = Engine(model, store=db)
    plan = Plan(engine)
    session = Session(plan)
    tokenizer, hf = load_reference(path, device)
    target = hf.model.language_model.layers[0].mlp.up_proj.weight
    base = target.clone()
    compare(base, w[lora.TARGET], "base projection")
    prompt = tuple(encode(tokenizer, PROMPTS[1], "cpu")[0, :3].tolist())
    expected = {None: base}
    controls = {}

    def install(name, version, seed, rank, scale):
        a, b = lora.fixture(c, seed, rank)
        handle = db.install(name, version, lora.TARGET, rank, scale, a, b)
        expected[handle] = direct(base, a, b, scale)
        compare(db.resolve(handle), expected[handle], "outer-product reference")
        controls[handle.digest] = {
            **asdict(handle),
            "seed": seed,
            "weight_delta": difference(expected[handle], base),
        }
        return handle

    red = install("red", 1, 17, 2, 1.0)
    blue = install("blue", 1, 29, 4, 0.5)
    assignments = {"A": red, "B": blue, "N": None}
    for seq, h in assignments.items():
        session.open(seq, adapter=h)
    histories = {}
    evidence = []

    def step(label, items, cancel=None):
        work = [Work(db.view(seq), tokens) for seq, tokens in items]
        lengths = [len(item.tokens) for item in work]
        ends = torch.tensor(lengths).cumsum(0).sub(1).tolist()
        saved = db.snapshot(db.view(cancel)) if cancel else None
        old = db.view(cancel) if cancel else None
        hits = []
        functions = Counter()
        norms = []
        workspace = []

        def monitor(frame, event, value):
            if event != "return" or not isinstance(value, torch.Tensor):
                return
            if (
                frame.f_code is Batch._join.__code__
                and value.numel()
                and value.data_ptr() == plan._scratch.data_ptr()
            ):
                workspace.append((frame.f_locals["phase"], value.nbytes))
            if frame.f_code is segment_rms.__code__:
                norms.append((frame.f_locals["x"], frame.f_locals["weight"], value))
            if frame.f_code is lora.project.__code__:
                hits.append((frame.f_locals["weight"], frame.f_locals["x"], value))
            if frame.f_code in (native.mlp.__code__, lora.lora_mlp.__code__):
                functions[frame.f_code.co_name] += 1

        def decide(item, scores):
            if item.view is old:
                db.cancel(old)
                return None
            return item.view.length + len(item.tokens)

        hook = sys.getprofile()
        try:
            sys.setprofile(monitor)
            scores = session.step(work, ends, decide=decide)
        finally:
            sys.setprofile(hook)
        check(plan._inflight is None and not db._writers, "unreleased submission")
        check(workspace and workspace[-1][0] == "staging", "missing workspace staging")
        check(all(n <= 8192 for _, n in workspace), "oversized workspace tile")
        trace = engine.history[-1]
        audit_entry(trace, lengths, ends)
        check(functions == {"mlp": 23, "lora_mlp": 1}, "unexpected MLP fallback")
        check(
            trace["model"] == model.digest and plan.traces[-1]["guard"] == "dynamic-parameters",
            "program changed",
        )
        check(len(hits) == len(work) and len(norms) == 49, "missing projection or norm")
        control = None
        if label == "mixed":
            # Isolate the layer-2 post-normalization using exactly the same input bytes.
            hidden, scale, result = norms[5]
            reference = native.rms(hidden[None, 6:9], scale, c.rms_norm_eps)[0]
            compare(result[6:9], reference, "segment normalization")
            control = difference(native.rms(hidden, scale, c.rms_norm_eps)[6:9], reference)
        results = []
        for item, (weight, hidden, value) in zip(work, hits, strict=True):
            seq = item.view.seq
            h = assignments[seq]
            compare(weight, expected[h], seq + " independent route")
            compare(value, hidden @ expected[h].T, seq + " direct projection")
            check(value.shape == (len(item.tokens), c.intermediate_size), "wrong projection rows")
            # Change only the independent HF instance. Its per-sequence caches never share writes.
            target.copy_(expected[h])
            past = histories.get(seq)
            ref = hf(
                input_ids=torch.tensor([item.tokens], device=device),
                past_key_values=deepcopy(past) if seq == cancel else past,
                use_cache=True,
                logits_to_keep=1,
            )
            delta_up = difference(value, hidden @ base.T)
            if label == "mixed":
                check(
                    (delta_up["different"] > 0) == (h is not None),
                    "adapter label without correct projection",
                )
            row = {
                "seq": seq,
                "rows": len(item.tokens),
                "adapter": None if h is None else h.digest,
                "up_vs_base": delta_up,
            }
            if seq == cancel:
                check(
                    seq not in scores
                    and db.view(seq).epoch == old.epoch + 1
                    and db.view(seq).length == old.length,
                    "cancelled result escaped",
                )
                compare_slots(db.snapshot(db.view(seq)), saved, "cancelled history")
                row["discarded"] = True
            else:
                histories[seq] = ref.past_key_values
                compare(scores[seq], ref.logits[0], seq + " HF logits")
                compare_slots(db.snapshot(db.view(seq)), hf_slots(ref.past_key_values), seq + " HF state")
                check(db.view(seq).length == ref.past_key_values.get_seq_length(), "bad frontier")
                token = scores[seq].argmax().item()
                check(token == ref.logits.argmax().item(), "greedy mismatch")
                row.update(token=token, slots=48, max_abs=difference(scores[seq], ref.logits[0])["max_abs"])
            results.append(row)
        target.copy_(base)
        evidence.append(
            {
                "name": label,
                "actual": results,
                "segment_norms": len(norms),
                "workspace": workspace,
                "flat_rms_control": control,
                "functions": dict(functions),
                "routing": db.bindings[-1],
                "plan": plan.traces[-1],
                "execution": trace,
            }
        )
        print(
            label,
            [(x["seq"], x.get("token")) for x in results],
            "selectors",
            db.bindings[-1]["ids"],
            flush=True,
        )
        return scores

    first = step("mixed", [(seq, prompt) for seq in ("A", "B", "N")])
    initial = {seq: db.snapshot(db.view(seq)) for seq in assignments}
    changes = {}
    for seq, other in (("A", "N"), ("B", "N"), ("A", "B")):
        diff = difference(first[seq], first[other])
        changed = [
            j
            for j, (x, y) in enumerate(zip(initial[seq], initial[other], strict=True))
            if not torch.equal(x, y)
        ]
        check(
            diff["different"] > 0 and changed and min(changed) >= 2,
            "adapter did not change downstream state",
        )
        changes[seq + "-" + other] = {"logits": diff, "slots": changed}
    pin = session.remember("A")
    check(
        session.lookup(prompt, (3,), adapter=blue) is None and session.lookup(prompt, (3,)) is None,
        "cross-adapter cache hit",
    )
    expect_error(lambda: db.open("illegal", pin=pin, adapter=blue), "incompatible prefix")
    fork, remaining = session.branch("F", prompt, (3,), adapter=red)
    check(fork.length == 3 and not remaining, "valid prefix miss")
    histories["F"] = deepcopy(histories["A"])
    assignments["F"] = red
    ids = {seq: (v.argmax().item(),) for seq, v in first.items()}
    step("reorder-cancel", [(name, ids[name]) for name in ("N", "B", "A")], cancel="B")
    step("resume", [("B", ids["B"]), ("F", ids["A"]), ("N", (42,))])
    compare_slots(db.snapshot(db.view("F")), db.snapshot(db.view("A")), "prefix continuation")
    step("next", [("B", (17,)), ("A", (36,)), ("N", (7,))])
    newer = install("red", 2, 31, 2, 1.0)
    check(session.lookup(prompt, (3,), adapter=newer) is None, "revision cache hit")
    expect_error(lambda: db.release(red), "still pinned")
    for seq in ("A", "F"):
        db.close(db.view(seq))
    expect_error(lambda: db.release(red), "still pinned")
    session.clear()
    db.release(red)
    expect_error(lambda: db.resolve(red), "stale or foreign")
    assignments["A"] = newer
    session.open("A", adapter=newer)
    del histories["A"]
    new = step("rebuild", [("A", prompt)])["A"]
    changes["red-v2-v1"] = {"logits": difference(new, first["A"])}
    check(changes["red-v2-v1"]["logits"]["different"] > 0, "unchanged replacement")
    # An in-range but wrong owner must fail before the model is launched.
    original = db.parameters

    def wrong(views):
        indices, table = original(views)
        return indices.flip(0), table

    count = model.calls
    with patch.object(db, "parameters", wrong):
        expect_error(
            lambda: session.step([Work(db.view(n), (2,)) for n in ("A", "B")], [0, 1]),
            "wrong segment owner",
        )
    check(model.calls == count and not db._busy, "bad route launched")
    for seq in ("A", "B", "N"):
        db.close(db.view(seq))
    for handle in (blue, newer):
        db.release(handle)
    compare(w[lora.TARGET], base, "base weight changed")
    check(db.free == 32 and not (db._readers or db._owners or db._table or db._pins), "resource leak")
    summary = {
        "revision": REVISION,
        "hardware": hardware,
        "model": model.digest,
        "bound": plan.bound.digest,
        "calls": model.calls,
        "free_pages": db.free,
        "changes": changes,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, text in (
        ("model", model.text),
        ("bound", plan.bound.text),
        ("engine", engine.text),
        ("plan", plan.rules.text),
    ):
        (output / (name + ".mlir")).write_text(text)
    (output / "lora.json").write_text(
        json.dumps({**summary, "adapters": controls, "steps": evidence}) + "\n"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.device, args.output)
