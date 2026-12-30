# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "torchvision==0.26.0", "pillow==12.2.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy==2.6.0"]
# ///
"""Verify the two real BLIP paths against independent unpadded Transformers calls."""

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import replace
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path

import blip_family as family
import numpy as np
import torch
from blip_runtime import CaptionEngine
from media import fingerprint
from model_input import require
from PIL import Image, ImageDraw
from tokenizers import Tokenizer
from transformers import BlipForConditionalGeneration, BlipProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from import_model import import_model

PROMPT = "a picture of"


def scene(seq):
    image = Image.new("RGB", (320, 256), "white")
    draw = ImageDraw.Draw(image)
    if seq == "A":
        draw.ellipse((55, 23, 265, 233), fill="#e82328")
    else:
        draw.rectangle((55, 23, 265, 233), fill="#154aea")
    return image


def processor(root, image):
    cfg = json.loads(family.checked(root, "preprocessor_config.json"))
    rgb = image.convert("RGB").resize((cfg["size"],) * 2, Image.Resampling.BICUBIC)
    x = (np.asarray(rgb).astype(np.float64) * (1 / 255)).astype(np.float32)
    x = (x - np.asarray(cfg["image_mean"], np.float32)) / np.asarray(cfg["image_std"], np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


def equal(actual, expected, label):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.isfinite(actual).all().item()
        and torch.equal(actual, expected),
        "not exact: " + label,
    )


def slots(cache):
    return tuple(
        x[0].transpose(0, 1).contiguous() for layer in cache.layers for x in (layer.keys, layer.values)
    )


def reference(root, pixels, prompt):
    hf, info = BlipForConditionalGeneration.from_pretrained(
        root,
        local_files_only=True,
        use_safetensors=False,
        attn_implementation="eager",
        output_loading_info=True,
    )
    hf.eval()
    require(not any(info.values()), "incomplete reference load")
    proc = BlipProcessor.from_pretrained(root, local_files_only=True, backend="pil")
    seen, keys, values = [], [], []
    for layer in hf.text_decoder.bert.encoder.layer:
        cross = layer.crossattention
        cross.register_forward_hook(lambda m, args, out: seen.append(out[0][0]))
        cross.self.key.register_forward_hook(lambda m, args, out: keys.append(out.shape[1]))
        cross.self.value.register_forward_hook(lambda m, args, out: values.append(out.shape[1]))
    results = {}
    for name, x in pixels.items():
        feed = proc(images=scene(name), text=PROMPT, return_tensors="pt")
        equal(x, feed.pixel_values, "pixels")
        ids = feed.input_ids[0].tolist()
        require(
            ids[0] == 101
            and ids[-1] == hf.config.text_config.sep_token_id
            and (hf.config.text_config.bos_token_id, *ids[1:-1]) == prompt,
            "different prompt",
        )
        hidden = hf.vision_model(feed.pixel_values).last_hidden_state
        mask = torch.ones(hidden.shape[:2], dtype=torch.long)
        records = {}
        cache, history, chunk = None, (), prompt
        keys.clear()
        values.clear()
        for _ in range(4):
            seen.clear()
            out = hf.text_decoder(
                input_ids=torch.tensor([chunk]),
                encoder_hidden_states=hidden,
                encoder_attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            history += chunk
            cache = out.past_key_values
            require(
                keys == values == [577] * 12
                and len(seen) == 12
                and cache.get_seq_length() == len(history)
                and all(cache.is_updated.get(i) for i in range(12)),
                "reference cache policy",
            )
            token = int(out.logits[0, -1].argmax())
            records[len(history)] = (
                history,
                out.logits[0],
                slots(cache.self_attention_cache),
                tuple(seen),
                token,
            )
            if token == hf.config.text_config.sep_token_id:
                break
            chunk = (token,)
        require(tuple(records) == (4, 5, 6, 7) and token == 102, "unexpected reference termination")
        memory = slots(cache.cross_attention_cache)
        counts = [len(keys), len(values)]
        # A different cut is informative only. Do not use this call as the cached oracle.
        full = hf.text_decoder(
            input_ids=torch.tensor([history]),
            encoder_hidden_states=hidden,
            encoder_attention_mask=mask,
            use_cache=True,
            return_dict=True,
        )
        deviations = [
            (a - b).abs().max().item()
            for a, b in zip(
                slots(cache.self_attention_cache),
                slots(full.past_key_values.self_attention_cache),
                strict=True,
            )
        ]
        split = {
            "last_logits": (full.logits[0, -1] - out.logits[0, -1]).abs().max().item(),
            "changed_self_slots": sum(x > 0 for x in deviations),
            "self_max": max(deviations),
        }
        results[name] = (hidden[0], memory, records, counts, split)
    return results


class Observed(CaptionEngine):
    def _trace(self, site, args, result):
        super()._trace(site, args, result)
        if site.endswith(".cross_attention"):
            self.cross.append(result)
        elif site == "readout":
            self.selected = result


def reject(engine, pixels):
    store = engine.store
    a, b = store.view("A"), store.view("B")
    before = [store.checkpoint(v) for v in (a, b)]
    snapshots = [store.snapshot(v) for v in (a, b)]
    x, y = (engine.work(v, (1037,)) for v in (a, b))
    model = engine.model
    calls = model.calls
    failures = []

    def attempt(case, reason, fn):
        try:
            fn()
        except ValueError as exc:
            require(reason in str(exc), "unexpected failure: " + str(exc))
            failures.append([case, str(exc)])
        else:
            raise AssertionError("accepted " + case)

    attempt("swap", "wrong image grant", lambda: engine.step([y, replace(x, feature=y.feature)], [0, 1]))
    attempt("copy", "wrong image grant", lambda: engine.step([replace(x, feature=replace(x.feature))], [0]))
    attempt("pixels", "image mismatch", lambda: store.open("X", pixels["B"], branch=a, expected=before[0]))
    attempt("cache", "incompatible", lambda: store.open("X", pixels["A"], branch=a, expected=before[1]))
    attempt(
        "position",
        "incompatible",
        lambda: store.open("X", pixels["A"], branch=a, expected=replace(before[0], position=(577,))),
    )
    attempt("past", "context length", lambda: engine.step([replace(x, view=replace(a, length=577))], [0]))
    attempt("stale", "stale", lambda: engine.step([replace(x, view=replace(a))], [0]))
    attempt("duplicate", "overlapping", lambda: engine.step([y, y], [0, 1]))
    attempt("readout", "missing terminal", lambda: engine.step([x, y], [1]))
    require(
        model.calls == calls and len(model.encodings) == 2 and set(store._current) == {"A", "B"},
        "extra dispatch",
    )
    for v, checkpoint, snapshot in zip((a, b), before, snapshots, strict=True):
        require(store.checkpoint(v) == checkpoint, "changed checkpoint")
        for prior, now in zip(snapshot, store.snapshot(v), strict=True):
            equal(now, prior, "rejected state")
    return failures


@torch.inference_mode()
def verify(root, output):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = import_model(root)
    engine = Observed(model)
    store = engine.store
    tokenizer = Tokenizer.from_str(family.checked(root, "tokenizer.json").decode())
    ids = tokenizer.encode(PROMPT).ids
    require(ids[0] == 101 and ids[-1] == 102, "unsupported tokenizer")
    prompt = (30522, *ids[1:-1])
    pixels = {name: processor(root, scene(name)) for name in "AB"}
    refs = reference(root, pixels, prompt)
    images = {}
    for seq in "AB":
        view = store.open(seq, pixels[seq])
        hidden, cross, _, counts, split = refs[seq]
        receipt = model.encodings[-1]
        require(receipt["encoded"] == fingerprint(hidden) and len(cross) == 24, "different encoder output")
        grant = store.lookup(view)
        with model.features.read(grant.owner, grant.feature.source, grant.feature) as value:
            for actual, oracle in zip(value.split(768, dim=1), cross, strict=True):
                equal(actual, oracle.reshape(577, 768), "cross KV")
        images[seq] = {
            **receipt,
            "projections": [fingerprint(x) for x in cross],
            "hf_projection_calls": counts,
            "split": split,
        }
    require(images["A"]["memory"] != images["B"]["memory"], "image-independent memory")
    steps = []

    def advance(order, *, discard=None):
        work = []
        bases = {}
        for seq in order:
            view = store.view(seq)
            chunk = prompt if not view.length else (store.checkpoint(view).prediction,)
            bases[seq] = view
            work.append(engine.work(view, chunk))

        def decide(item, scores):
            if item.view.seq != discard:
                return item.view.length + len(item.tokens)

        rows = tuple(range(sum(len(x.tokens) for x in work)))
        engine.cross = []
        outputs = engine.step(work, rows, decide=decide)
        record = engine.history[-1]
        require(
            record["calls"] == 1
            and record["ops"] == ["pack", "acquire", "invoke", "stage", "finish"]
            and record["private"] == [[f"layer{i}" for i in range(12)] for _ in order]
            and len(engine.cross) == 12
            and len(model.encodings) == 2,
            "incomplete step or re-encode",
        )
        require(set(outputs) == set(order) - {discard}, "wrong publication")
        checked = {}
        lo = 0
        for item, hi in zip(work, accumulate(len(x.tokens) for x in work), strict=True):
            seq = item.view.seq
            source = "A" if seq == "R" else seq
            end = item.view.length + len(item.tokens)
            oracle = refs[source][2]
            history, logits, _, cross, prediction = oracle[end]
            equal(engine.selected[lo:hi], logits, "computed logits")
            for a, b in zip(engine.cross, cross, strict=True):
                equal(a[lo:hi], b, "cross-attention output")
            now = store.view(seq)
            if seq == discard:
                require(now is bases[seq] and record["published"][seq] is None, "discard advanced")
            else:
                equal(outputs[seq], logits, "published logits")
                require(
                    now.length == end
                    and now.version == item.view.version + 1
                    and history[-len(item.tokens) :] == item.tokens,
                    "wrong commit",
                )
            saved = store.checkpoint(now)
            tokens, _, slots_at_commit, _, next_id = oracle[now.length]
            require(
                saved.tokens == tokens
                and saved.cuts == (4,) + (1,) * (now.length - 4)
                and saved.prediction == next_id
                and saved.position == (now.length,)
                and saved.media[1] == images[source]["memory"],
                "wrong boundary",
            )
            actual = store.snapshot(now)
            for a, b in zip(actual, slots_at_commit, strict=True):
                equal(a, b, "committed self KV")
            checked[seq] = {
                "computed": prediction,
                "piece": tokenizer.id_to_token(prediction),
                "score": engine.selected[hi - 1, prediction].item(),
                "logits": fingerprint(engine.selected[lo:hi]),
                "cross": [fingerprint(v[lo:hi]) for v in engine.cross],
                "self": [fingerprint(v) for v in actual],
                "next": saved.prediction,
                "length": now.length,
                "cuts": saved.cuts,
            }
            lo = hi
        steps.append({**record, "checked": checked})
        return outputs

    first = advance("AB")
    difference = (first["A"][-1] - first["B"][-1]).abs().max().item()
    require(difference > 0, "image-independent logits")
    failures = reject(engine, pixels)
    a = store.view("A")
    start = store.checkpoint(a)
    branch = store.open("R", pixels["A"], branch=a, expected=start)
    require(store.lookup(a) is store.lookup(branch) and store.checkpoint(branch) == start, "missed branch")
    advance("BA", discard="B")
    require(store.checkpoint(branch) == start, "branch followed parent")
    advance("ARB")
    require(
        steps[1]["checked"]["A"]["computed"] != steps[2]["checked"]["B"]["computed"], "no token contrast"
    )
    advance("BAR")
    store.close(store.view("A"))
    grant = store.lookup(store.view("R"))
    advance("RB")
    # Damage a private test copy after all valid work. A stale grant cannot enter the next call.
    b = store.view("B")
    stale = engine.work(b, (1037,))
    model.features._live[stale.feature][1][0, 0] += 1
    try:
        engine.step([stale], [0])
    except ValueError as exc:
        require("corrupted feature" in str(exc) and store.view("B") is b, "wrong corruption guard")
        failures.append(["corrupt", str(exc)])
    else:
        raise AssertionError("accepted corrupted memory")
    for seq in "RB":
        store.close(store.view(seq))
    try:
        model.features.check(grant.owner, grant.feature.source, grant.feature)
    except ValueError as exc:
        require("released" in str(exc), "unexpected release failure")
        failures.append(["released", str(exc)])
    else:
        raise AssertionError("last reader retained")
    require(
        not model.features._live and not store._current and model.calls == 5, "leaked feature or extra call"
    )
    programs = {
        "import": model.source,
        "bound": model.text,
        "engine": engine.text,
        "state": engine.stage.source,
    }
    summary = {
        "format": "blip.cpu@1",
        "model": family.MODEL,
        "revision": family.REVISION,
        "files": family.FILES,
        "versions": {
            k: version(k)
            for k in ("torch", "transformers", "pillow", "tokenizers", "numpy", "iree-base-compiler")
        },
        "prompt": PROMPT,
        "tokens": prompt,
        "images": images,
        "steps": steps,
        "rejections": failures,
        "last_logit_delta": difference,
        "ir": programs,
        "digests": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in programs.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, text in programs.items():
        (output / (name + ".mlir")).write_text(text)
    data = json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (output / "example.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(
        json.dumps(
            {
                "digests": summary["digests"],
                "versions": summary["versions"],
                "rejections": failures,
                "prefill_delta": difference,
                "splits": {s: r["split"] for s, r in images.items()},
                "steps": [
                    [
                        (v["seq"], step["checked"][v["seq"]]["piece"], step["checked"][v["seq"]]["length"])
                        for v in step["views"]
                    ]
                    for step in steps
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify(args.snapshot, args.output)
