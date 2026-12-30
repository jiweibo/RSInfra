# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "torchvision==0.26.0", "pillow==12.2.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Differential image and text inference on the same device, without generation helpers."""

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from hf_import import REVISION
from image_model import ImageEngine, Prompt, load_model, prompt, sha
from PIL import Image, ImageDraw
from reference import load_reference
from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from verify import check
from verify_engine import compare, compare_slots, difference, hf_slots
from vision import PROCESSOR


def scene(width, color):
    image = Image.new("RGB", (width, 256), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 48, 95, 207), fill=(255, 255, 255))
    draw.ellipse((128, 64, 223, 159), fill=(0, 0, 0))
    return image


class Observed(ImageEngine):
    def _trace(self, site, inputs, result):
        super()._trace(site, inputs, result)
        if site == "image_injection":
            self.embedding, self.rows, self.features = inputs
            self.fused = result
        elif site == "image_positions":
            self.axes = inputs[0]
            self.trig = result


def prepare(processor, owner, parts):
    planned = prompt(processor.tokenizer, owner, parts)
    raw = "".join(x if isinstance(x, str) else "<|vision_start|><|image_pad|><|vision_end|>" for x in parts)
    images = [x for x in parts if isinstance(x, Image.Image)]
    ref = processor(text=raw, images=images or None, return_tensors="pt")
    check(tuple(ref.input_ids[0].tolist()) == planned.tokens, "processor token expansion")
    check(ref.mm_token_type_ids[0].tolist() == [int(t == 248056) for t in planned.tokens], "modality tags")
    if images:
        check([list(x.span.grid) for x in planned.images] == ref.image_grid_thw.tolist(), "processor grid")
        data = b"".join(i.patches for i in planned.images)
        compare(
            torch.frombuffer(bytearray(data), dtype=torch.float32).view(-1, 1536), ref.pixel_values, "patches"
        )
    return planned, {k: v for k, v in ref.items() if k != "attention_mask"}


@torch.inference_mode()
def run(root, processor_path, device, out, *, media=None):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = load_model(root, processor_path, device)
    e = Observed(model)
    db = e.store
    for name, text in (
        ("vision", model.encoder.text),
        ("extend", model.text),
        ("step", e.text),
        ("layout", model.layout.text),
    ):
        (out / (name + ".mlir")).write_text(text)
    tokenizer, hf = load_reference(root, device)
    pil = Qwen2VLImageProcessorPil.from_dict(json.loads(processor_path.read_text()))
    # Qwen3VLProcessor requires a video component even for a still image. No videos are accepted here.
    processor = Qwen3VLProcessor(pil, tokenizer, Qwen3VLVideoProcessor())
    for special in ("vision_start", "vision_end", "vision_pad", "image_pad", "video_pad"):
        try:
            prompt(tokenizer, "reject", [f"text<|{special}|>"])
        except ValueError as error:
            check("reserved token" in str(error), special)
        else:
            raise AssertionError(f"accepted reserved {special}")
    red = scene(256, (255, 0, 0))
    blue = scene(256, (0, 0, 255))
    wide = scene(288, (0, 255, 0))
    source = {
        "A": ["A", red, "The main color is"],
        "B": ["A", blue, "The main color is"],
        "T": ["Color?"],
        "M": ["A", red, "B", wide, "Color?"],
        "R": ["Z", red, "The main color is"],
    }
    requests = {}
    inputs = {}
    for seq, parts in source.items():
        requests[seq], inputs[seq] = prepare(processor, seq, parts)
        db.open(seq)
    check(
        requests["A"].tokens == requests["B"].tokens
        and requests["A"].images[0].span.grid == requests["B"].images[0].span.grid,
        "pixel-only control",
    )
    hooks = {}

    def visual(module, args, result):
        hooks["features"] = result.clone()

    def before(module, args, kwargs):
        hooks["fused"] = kwargs["inputs_embeds"][0].clone()

    def rotary(module, args, result):
        hooks["axes"] = args[1][:, 0].clone()
        hooks["trig"] = [v[0].clone() for v in result]

    handles = [
        hf.model.visual.merger.register_forward_hook(visual),
        hf.model.language_model.register_forward_pre_hook(before, with_kwargs=True),
        hf.model.language_model.rotary_emb.register_forward_hook(rotary),
    ]
    references = {}
    next_ids = {}
    records = []

    def step(order, initial=False):
        work = []
        rows = []
        read = {}
        offset = 0
        for seq in order:
            chunk = requests[seq] if initial else Prompt((next_ids[seq],))
            work.append((db.view(seq), chunk))
            n = len(chunk.tokens)
            read[seq] = [n - 1, 0, n - 1] if initial else [0]
            rows.extend(offset + i for i in read[seq])
            offset += n
        # Interleave the requests in the readout list independently of packed segment order.
        if initial:
            rows = [
                r for col in zip(*[rows[i : i + 3] for i in range(0, len(rows), 3)], strict=True) for r in col
            ]
        before = model.encoder.calls
        scores = e.step(work, rows)
        delta = model.encoder.calls - before
        trace = e.history[-1]
        check(
            trace["calls"] == 1 and len(trace["sites"]) == 102 and len(trace["updates"]) == 48,
            "incomplete image dispatch",
        )
        check(delta == (3 if initial else 0), "image re-encoded")
        checks = {}
        offset = feature = 0
        for view, chunk in work:
            seq = view.seq
            hooks.clear()
            past, rope = references.get(seq, (None, None))
            # HF keeps a module-level delta. Restore the appropriate independent request here.
            hf.model.rope_deltas = rope
            kwargs = (
                {k: v.to(device) for k, v in inputs[seq].items()}
                if initial
                else {"input_ids": torch.tensor([chunk.tokens], device=device)}
            )
            result = hf(
                **kwargs,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=torch.tensor(read[seq], device=device),
            )
            past = result.past_key_values
            rope = hf.model.rope_deltas
            references[seq] = (past, rope)
            live = db.view(seq)
            span = slice(offset, offset + len(chunk.tokens))
            n = sum(i.span.end - i.span.start for i in chunk.images)
            if n:
                compare(e.features[feature : feature + n], hooks["features"], seq + " vision features")
            else:
                check("features" not in hooks, "unexpected HF image")
            check(
                e.rows[feature : feature + n].tolist()
                == [offset + j for image in chunk.images for j in range(image.span.start, image.span.end)],
                "wrong packed feature destinations",
            )
            compare(e.fused[span], hooks["fused"], seq + " fusion")
            compare(e.axes[:, span], hooks["axes"], seq + " axes")
            for x, y in zip(e.trig, hooks["trig"], strict=True):
                compare(x[span], y, seq + " MRoPE")
            check(
                past.get_seq_length() == live.length
                and live.cursor.next_position == live.length + (0 if rope is None else rope.item()),
                seq + " rotary continuation",
            )
            compare(scores[seq], result.logits[0], seq + " logits")
            actual = db.snapshot(live)
            compare_slots(actual, hf_slots(past), seq + " state")
            tokens = scores[seq].argmax(-1).tolist()
            check(tokens == result.logits[0].argmax(-1).tolist(), "greedy mismatch")
            next_ids[seq] = tokens[0]
            checks[seq] = {
                "input": chunk.tokens,
                "readouts": read[seq],
                "predictions": tokens,
                "length": live.length,
                "next_position": live.cursor.next_position,
                "delta": live.cursor.next_position - live.length,
                "spans": [asdict(i.span) for i in chunk.images],
                "patches": sum(len(i.patches) // (4 * 1536) for i in chunk.images),
                "features": n,
                "feature_error": difference(e.features[feature : feature + n], hooks["features"])
                if n
                else None,
                "embedding_error": difference(e.fused[span], hooks["fused"]),
                "axes_equal": torch.equal(e.axes[:, span], hooks["axes"]),
                "slots": len(actual),
                "state_equal": True,
                "logits": difference(scores[seq], result.logits[0]),
            }
            feature += n
            offset += len(chunk.tokens)
            print(seq, live.length, live.cursor.next_position, tokens, "slots", len(actual), flush=True)
        check(feature == len(e.features) == len(e.rows), "image output cardinality")
        records.append({"execution": trace, "checks": checks, "encodes": delta})
        return scores

    roots = step(("B", "T", "M", "A", "R"), True)
    if media is not None:
        routes = [asdict(r) for r in e.routes]
        expected = {k: db.snapshot(db.view(k)) for k in ("A", "M")}
    a, b = db.view("A"), db.view("B")
    changes = difference(roots["A"][0], roots["B"][0])
    changes["greedy"] = [next_ids[key] for key in ("A", "B")]
    changes["continuations"] = [tokenizer.decode([i]) for i in changes["greedy"]]
    changes["slots"] = sum(not torch.equal(x, y) for x, y in zip(db.snapshot(a), db.snapshot(b), strict=True))
    check(
        changes["different"] > 0
        and changes["slots"] > 0
        and model.hits == 1
        and next_ids["A"] != next_ids["B"],
        "missing visual effect or feature reuse",
    )
    pinned = db.snapshot(a)
    db.remember(a)
    clone = db.open("copy", prompt=prompt(tokenizer, "copy", source["A"]))
    miss = db.open("miss", prompt=prompt(tokenizer, "miss", source["B"]))
    check(
        clone.length == a.length and clone.cursor == a.cursor and miss.length == 0, "wrong prefix ownership"
    )
    compare_slots(db.snapshot(clone), db.snapshot(a), "cached root")
    for order in (("A", "M", "T", "B"), ("T", "B", "A", "M"), ("M", "A", "B", "T")):
        scores = step(order)
        if len(records) == 2:
            first_scores = scores["A"].clone()
            first_state = db.snapshot(db.view("A"))
    compare_slots(db.snapshot(clone), pinned, "cached copy")
    resumed = e.step([(clone, Prompt((changes["greedy"][0],)))], [0])["copy"]
    compare(resumed, first_scores, "cached decode logits")
    compare_slots(db.snapshot(db.view("copy")), first_state, "cached decode state")
    check(
        model.encoder.calls == 3 and db.view("copy").cursor.next_position == a.cursor.next_position + 1,
        "cached decode restarted vision",
    )
    for name in (*source, "copy", "miss"):
        db.close(db.view(name))
    db.clear()
    check(not db._current and not db._prefixes and not db._busy, "prefix leak")
    for handle in handles:
        handle.remove()
    check(
        all(len(h) == 26 and h[-1] == "vision.merger" for h in model.encoder.history), "missing visual block"
    )
    report = {
        "revision": REVISION,
        "processor": PROCESSOR,
        "version": {
            name: version(name)
            for name in ["torch", "torchvision", "pillow", "transformers", "iree-base-compiler"]
        },
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "program": model.digest,
        "vision": sha(model.encoder.text.encode()),
        "parameters": len(model.encoder.weights),
        "vision_calls": model.encoder.history,
        "feature_hits": model.hits,
        "prefix_lengths": [clone.length, miss.length],
        "prefix_decode": {"token": resumed.argmax().item(), "slots": len(first_state), "encodes": 0},
        "steps": records,
        "pixel_control": changes,
    }
    (out / "image.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("OK", device, "vision", model.encoder.calls, "reuse", model.hits, "changed", changes, flush=True)
    if media is not None:
        from media_demo import exercise
        from rules import MLIR

        media.mkdir(parents=True, exist_ok=False)
        (media / "media.mlir").write_text(model.media.text)
        (media / "cross-attention.mlir").write_text((MLIR / "cross-attention.mlir").read_text())
        # Start new owners after disposing of the original live views and prefix entries.
        # Drop the ordinary feature cache after minting so the retry must use its handles.
        before = model.encoder.calls
        ready = []
        for name in ("A", "M"):
            view = db.open(name)
            data = e.precompute(view, requests[name])
            check(all(i.patches is None for i in data.images), "retained patch payload")
            ready.append((view, data))
        model._features.clear()
        supplied = e.step(ready, [70, 214, 0, 71, 70, 214])
        for name in ("A", "M"):
            compare(supplied[name], roots[name], name + " supplied logits")
            compare_slots(db.snapshot(db.view(name)), expected[name], name + " supplied slots")
        handles = [asdict(p.feature) for _, p in ready]
        for _, data in ready:
            model.resources.release(data.feature)
        continuation = e.step([(db.view("A"), Prompt((changes["greedy"][0],)))], [0])["A"]
        compare(continuation, first_scores, "released projection continuation")
        compare_slots(db.snapshot(db.view("A")), first_state, "supplied continuation state")
        check(model.encoder.calls == before and not model.resources._live, "feature recomputation or leak")
        for name in ("A", "M"):
            db.close(db.view(name))
        result = exercise(device)
        result.update(
            routes=routes,
            handles=handles,
            encodes=model.encoder.calls - before,
            resumed=continuation.argmax().item(),
            executions=e.history[-2:],
        )
        (media / "media.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            "media",
            device,
            result["extents"],
            "precomputed A/M + decode",
            result["resumed"],
            "cross error",
            max(max(r["max_abs"].values()) for r in result["cross"]),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--media", type=Path, help="new directory for precomputed and cross-attention evidence")
    args = p.parse_args()
    run(args.model, args.processor, args.device, args.output, media=args.media)
