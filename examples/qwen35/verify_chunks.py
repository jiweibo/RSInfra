# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "torchvision==0.26.0", "pillow==12.2.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0027. Same-cut HF replay and separate, descriptive cross-cut differences."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from chunk_demo import cross_demo
from chunk_schedule import Chunks
from hf_import import REVISION, load
from image_chunks import ChunkModel
from image_model import Prompt
from media_budget import Budget, Cost
from reference import load_reference
from rules import MLIR
from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from verify import check
from verify_engine import compare, compare_slots, difference, hf_slots
from verify_image import prepare, scene
from vision import IMAGE, PROCESSOR, load_vision


def expect_error(action, token, reason):
    try:
        action(token)
    except ValueError as error:
        check(reason in str(error), str(error))
        return
    raise AssertionError("premature feature release")


def cross_cut(whole, cut):
    a, x = whole
    b, y = cut
    errors = [difference(s, t) for s, t in zip(x, y, strict=True)]
    return {
        "logits": difference(a, b),
        "greedy": [a.argmax().item(), b.argmax().item()],
        "changed_slots": sum(bool(e["different"]) for e in errors),
        "max_state": max(e["max_abs"] for e in errors),
        "slots": errors,
    }


def capture(hf, inputs, device):
    # Obtain the complete reference inputs from HF itself. No executor-produced
    # feature, routing, position, history or logits are fed to this oracle.
    data = {}

    def language(module, args, kwargs):
        data["embedding"] = kwargs["inputs_embeds"].clone()

    def rotary(module, args, result):
        data["axes"] = args[1].clone()
        data["trig"] = tuple(t[0].clone() for t in result)

    def vision(module, args, result):
        data["feature"] = result.clone()

    handles = [
        hf.model.language_model.register_forward_pre_hook(language, with_kwargs=True),
        hf.model.language_model.rotary_emb.register_forward_hook(rotary),
        hf.model.visual.merger.register_forward_hook(vision),
    ]
    try:
        hf.model.rope_deltas = None
        data["whole"] = hf(**{k: v.to(device) for k, v in inputs.items()}, use_cache=True, logits_to_keep=1)
        data["delta"] = hf.model.rope_deltas.clone()
        return data
    finally:
        for h in handles:
            h.remove()


def exercise(model, hf, processor, name, parts, ends):
    device = model.device
    prompt, inputs = prepare(processor, name, parts)
    gold = capture(hf, inputs, device)
    n = len(prompt.tokens)
    check(ends[-1] == n, "unexpected processor length")
    axes, embedding = gold["axes"], gold["embedding"]
    targets = [i for i, x in enumerate(inputs["input_ids"][0].tolist()) if x == IMAGE]
    final_position = n + gold["delta"].item()
    limit = Cost(len(inputs["pixel_values"]), gold["feature"].nbytes, n, 192, 512)
    queue = Chunks(model, Budget(limit, 16))
    db = queue.store
    engine = queue.engine
    observed = {}
    trace = engine._trace

    def collect(site, args, out):
        trace(site, args, out)
        if site == "image_injection":
            observed.update(rows=args[1], features=args[2], embedding=out)
        if site == "image_positions":
            observed.update(axes=args[0], trig=out)

    engine._trace = collect
    start = model.encoder.calls
    evidence = []

    def audited(seq, lo, hi, logits, reference, label):
        view = db.view(seq)
        cursor = view.cursor
        positions = tuple(range(lo, hi))
        record = engine.history[-1]
        check(
            record["ops"] == ["pack", "acquire", "invoke", "stage", "finish"] and record["calls"] == 1,
            "missing inner step",
        )
        check(
            record["frame"]["positions"] == positions and record["frame"]["past_splits"] == (0, lo),
            "causal positions",
        )
        check(view.length == reference.past_key_values.get_seq_length() == hi, "visible length")
        check(cursor.readouts[-1] == (hi - 1,) and record["frame"]["readouts"] == (hi - lo - 1,), "readout")
        if hi <= n:
            a = sum(t < lo for t in targets)
            b = sum(t < hi for t in targets)
            check(observed["rows"].tolist() == [t - lo for t in targets[a:b]], "projection destinations")
            compare(observed["features"], gold["feature"][a:b], "projected interval")
            compare(observed["embedding"], embedding[0, lo:hi], "fused inputs")
            compare(observed["axes"], axes[:, 0, lo:hi], "position ids")
            for x, y in zip(observed["trig"], gold["trig"], strict=True):
                compare(x, y[lo:hi], "MRoPE")
            check(cursor.remaining == ((b, len(targets)) if hi < n else (0, 0)), "unconsumed projection")
            check((cursor.feature is not None) == (b < len(targets)), "feature lifetime")
        else:
            check(
                len(observed["features"]) == 0
                and observed["axes"].T.tolist() == [[final_position + lo - n] * 3],
                "decode positions",
            )
        expected = tuple(axes[:, 0, hi].tolist()) if hi < n else (final_position + hi - n,) * 3
        check(cursor.next_axes == expected and cursor.next_position == expected[0], "next rotary coordinates")
        compare(logits, reference.logits[0], f"{label} logits {hi}")
        slots = db.snapshot(view)
        compare_slots(slots, hf_slots(reference.past_key_values), f"{label} state {hi}")
        top = logits.argmax().item()
        check(top == reference.logits.argmax().item(), "greedy")
        evidence.append(
            {
                "path": label,
                "length": hi,
                "next_axes": expected,
                "cuts": cursor.cuts,
                "remaining": cursor.remaining,
                "readouts": cursor.readouts[-1],
                "slots": len(slots),
                "logits": difference(logits, reference.logits[0]),
                "greedy": top,
            }
        )
        print(name, label, hi, expected, cursor.remaining, top, flush=True)
        return logits, slots

    def decode(seq, reference, token, i, label):
        queue.submit(db.view(seq), Prompt((token,)))
        scores = queue.tick()[seq]
        hf.model.rope_deltas = gold["delta"].clone()
        ref = hf(
            input_ids=torch.tensor([[token]], device=device),
            use_cache=True,
            past_key_values=reference.past_key_values,
            logits_to_keep=1,
        )
        return ref, audited(seq, n + i, n + i + 1, scores, ref, label)

    queue.submit(db.open(name), prompt, readouts=[i - 1 for i in ends])
    ref, lo = None, 0
    saved, replay = {}, []
    for hi in ends:
        left = replace(limit, language_rows=hi - lo)
        if lo:
            left = replace(left, patches=0, feature_bytes=0)
        if lo == 34:
            prior = db.view(name)
            ticket = db.save(prior)
            frozen = db.snapshot(prior)

            def cancel(item, scores):
                queue.cancel(item.view)

            # Keep a second branch and a real read alive while the first writer is cancelled.
            branch = db.open("reader", checkpoint=ticket)
            token = branch.cursor.feature
            pool = queue.groups
            a, b = branch.cursor.remaining
            with pool.values.read(pool.owner, token.source, token, rows=(a, b)) as feature:
                compare(feature, gold["feature"][a:b], "retained feature window")
                check(not queue.tick(available=left, decide=cancel), "cancelled scores escaped")
                expect_error(pool.values.release, token, "busy feature")
                expect_error(queue.evict, token, "busy feature")
                compare_slots(db.snapshot(branch), frozen, "read-only branch")
            check(not pool.values._readers and not pool.values._quarantine, "unconfirmed feature copy")
            db.close(branch)
            expect_error(pool.values.release, token, "busy feature")
            print(name, "retained", a, b, "cuda-event" if device.type == "cuda" else "host", flush=True)
            current = db.view(name)
            check(
                current.epoch == prior.epoch + 1 and current.cursor is prior.cursor, "cancel mutated cursor"
            )
            compare_slots(db.snapshot(current), frozen, "cancelled slots")
            queue.resume(current)
        scores = queue.tick(available=left)[name]
        hf.model.rope_deltas = None
        ref = hf(
            inputs_embeds=embedding[:, lo:hi].contiguous(),
            position_ids=axes[:, :, lo:hi].contiguous(),
            past_key_values=None if ref is None else ref.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        saved[hi] = audited(name, lo, hi, scores, ref, "chunks")
        check(
            db.view(name).cursor.cuts == tuple(b - a for a, b in zip((0, *ends), ends) if b <= hi),
            "cut history",
        )
        lo = hi
    check(model.encoder.calls == start + 1, "cold encoding")
    # A different owner starts from zero and can only afford a projection hit.
    fresh = db.open("whole")
    check(fresh.length == 0, "feature hit mistaken for a prefix")
    images = tuple(replace(pic, owner=fresh.seq) for pic in prompt.images)
    queue.submit(fresh, replace(prompt, images=images))
    scores = queue.tick(available=replace(limit, patches=0, feature_bytes=0))[fresh.seq]
    whole_ref = gold.pop("whole")
    full = [audited(fresh.seq, 0, n, scores, whole_ref, "whole")]
    continuation = []
    for i in range(2):
        token = full[-1][0].argmax().item()
        continuation.append(token)
        whole_ref, state = decode(fresh.seq, whole_ref, token, i, "whole")
        full.append(state)
    db.close(db.view(fresh.seq))
    differences = [cross_cut(full[0], saved[n])]
    for i, token in enumerate(continuation):
        ref, saved[n + i + 1] = decode(name, ref, token, i, "chunks")
        differences.append(cross_cut(full[i + 1], saved[n + i + 1]))
    db.close(db.view(name))
    fork = db.open("fork", checkpoint=ticket)
    db.forget(ticket)
    check(fork.length == 34 and fork.cursor.feature is not None, "missing partial hit")
    compare_slots(db.snapshot(fork), frozen, "partial prefix")
    queue.resume(fork)
    lo = fork.length
    for hi in sorted(k for k in saved if k > lo):
        if hi == n + 1:
            queue.evict(fork.cursor.feature)
            check(queue.usage().feature_bytes == 0, "projection not released")
        if hi > n:
            queue.submit(db.view("fork"), Prompt((continuation[hi - n - 1],)))
        scores = queue.tick(available=replace(limit, language_rows=hi - lo, patches=0, feature_bytes=0))[
            "fork"
        ]
        live = db.view("fork")
        compare(scores, saved[hi][0], "restored logits")
        compare_slots(db.snapshot(live), saved[hi][1], "restored state")
        row = next(x for x in evidence if x["path"] == "chunks" and x["length"] == hi)
        check(
            live.length == hi
            and live.cursor.cuts == row["cuts"]
            and live.cursor.next_axes == row["next_axes"]
            and live.cursor.remaining == row["remaining"]
            and live.cursor.readouts[-1] == row["readouts"],
            "restored cursor",
        )
        replay.append(hi)
        lo = hi
    db.close(db.view("fork"))
    check(
        model.encoder.calls == start + 1 and queue.usage() == Cost() and not queue.waiting,
        "leak or repeated encode",
    )
    return {
        "limit": asdict(limit),
        "checks": evidence,
        "rounds": queue.rounds,
        "replayed": replay,
        "same_decode_inputs": continuation,
        "cross_cut": differences,
        "encodes": model.encoder.calls - start,
    }


@torch.inference_mode()
def run(root, config, device, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = ChunkModel(*load(root, device), *load_vision(root, config, device))
    tokenizer, hf = load_reference(root, device)
    pil = Qwen2VLImageProcessorPil.from_dict(json.loads(config.read_text()))
    processor = Qwen3VLProcessor(pil, tokenizer, Qwen3VLVideoProcessor())
    red = scene(256, (255, 0, 0))
    wide = scene(288, (0, 255, 0))
    report = {"device": device, "revision": REVISION, "processor": PROCESSOR, "binding": model.binding}
    for name, parts, ends in [
        ("A", ["A", red, "The main color is"], (1, 10, 34, 58, 67, 71)),
        ("M", ["A", red, "B", wide, "Color?"], (34, 67, 68, 96, 142, 144)),
    ]:
        report[name] = exercise(model, hf, processor, name, parts, ends)
    report["cross"] = cross_demo(device)
    for name in ("media-step.mlir", "media-schedule.mlir"):
        (output / name).write_text((MLIR / name).read_text())
    (output / "chunks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("OK", device, "encodes", model.encoder.calls, "dispatches", model.calls, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.processor, args.device, args.output)
