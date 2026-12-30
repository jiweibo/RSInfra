# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Weight-free RFC 0025 checks. The synthetic 4x4 grid is already patchified."""

import argparse
import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import model_ir
import torch
from cuda_plan import CudaPlan
from engine_ir import Engine
from image_model import (
    Cursor,
    ImageEngine,
    ImageFrame,
    ImageModel,
    ImageView,
    ImageWork,
    Picture,
    Prompt,
    Span,
    inject,
    project,
    prompt,
    sha,
)
from packed_model import Frame, PackedModel
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots
from transfer import PlacedStore, Route
from vision import END, IMAGE, PAD, PROCESSOR, START, VIDEO, Encoder, Vision, specs


def reduced():
    c, weights = tiny()
    c.vocab_size = 248320
    g = torch.Generator().manual_seed(29)

    def weight(shape):
        return (torch.randn(shape, generator=g) / 16).bfloat16()

    weights["embed_tokens.weight"] = weight((c.vocab_size, c.hidden_size))
    v = Vision(
        depth=2,
        hidden_size=32,
        intermediate_size=48,
        num_heads=2,
        num_position_embeddings=16,
        out_hidden_size=c.hidden_size,
    )
    return c, weights, v, {k: weight(shape) for k, shape in specs(v).items()}


def sample(seq, value=1):
    data = torch.full((16, 1536), float(value)).numpy().tobytes()
    span = Span(2, 6, (1, 4, 4), sha(data), PROCESSOR)
    return Prompt((17, START, IMAGE, IMAGE, IMAGE, IMAGE, END, 19), (Picture(seq, 0, span, data),))


def demo(out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    m = ImageModel(*reduced())
    e = ImageEngine(m)
    a, b = e.store.open("A"), e.store.open("B")
    scores = e.step([(a, sample("A")), (b, Prompt((4, 5)))], (9, 7, 0, 7))
    a, b = e.store.view("A"), e.store.view("B")
    first = scores["A"][0].argmax().item()
    e.step([(b, Prompt((2,))), (a, Prompt((first,)))], (1, 0))
    for name, text in [
        ("vision", m.encoder.text),
        ("extend", m.text),
        ("layout", m.layout.text),
        ("step", e.text),
    ]:
        (out / (name + ".mlir")).write_text(text)
    (out / "steps.json").write_text(json.dumps(e.history, indent=2) + "\n")
    print(
        "synthetic",
        e.history[0]["frame"],
        "first",
        first,
        "next positions",
        e.history[1]["frame"]["axes"],
        "encodes",
        m.encoder.calls,
    )


class ImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.args = reduced()

    def setUp(self):
        self.model = ImageModel(*self.args)
        self.e = ImageEngine(self.model)
        self.db = self.e.store
        self.a, self.b = self.db.open("A"), self.db.open("B")
        self.p = sample("A")
        self.i = self.p.images[0]

    def test_layout_and_mixed_reorder(self):
        out = self.e.step([(self.b, Prompt((3, 4))), (self.a, self.p)], (9, 0, 9, 1, 2))
        record = self.e.history[-1]["frame"]
        self.assertEqual(record["image_rows"], (4, 5, 6, 7))
        self.assertEqual(
            record["axes"][2:],
            ((0, 0, 0), (1, 1, 1), (2, 2, 2), (2, 2, 3), (2, 3, 2), (2, 3, 3), (4, 4, 4), (5, 5, 5)),
        )
        self.assertTrue(torch.equal(out["A"][0], out["A"][1]))
        a, b = self.db.view("A"), self.db.view("B")
        self.assertEqual((a.cursor.next_position, a.length), (6, 8))
        self.e.step([(a, Prompt((21,))), (b, Prompt((12,)))], ())
        self.assertEqual(self.e.history[-1]["frame"]["axes"], ((6, 6, 6), (2, 2, 2)))
        self.assertEqual(self.e.history[-1]["frame"]["positions"], (8, 2))
        self.assertEqual(self.model.encoder.calls, 1)

    def test_two_images_and_hot_content_key(self):
        second = replace(sample("A", -1).images[0], ordinal=1)
        second = replace(second, span=replace(second.span, start=10, end=14))
        p = Prompt(self.p.tokens * 2, (self.i, second))
        self.e.step([(self.a, p)], [15])
        a = self.db.view("A")
        self.assertEqual((a.cursor.next_position, len(a.cursor.spans)), (12, 2))
        self.db.remember(a)
        self.assertEqual(self.model.encoder.calls, 1)
        self.e.step([(self.b, sample("B"))], [7])
        self.assertEqual((self.model.encoder.calls, self.model.hits), (2, 0))
        for i, images in enumerate(((self.i, second), (second, self.i))):
            seq = str(i)
            attached = tuple(
                replace(img, owner=seq, ordinal=j, span=replace(img.span, start=2 + 8 * j, end=6 + 8 * j))
                for j, img in enumerate(images)
            )
            hit = self.db.open(seq, prompt=Prompt(p.tokens, attached))
            self.assertEqual(hit.length, 0 if i else 16)
            if not i:
                equal_slots(self.db.snapshot(hit), self.db.snapshot(a))
        with self.assertRaisesRegex(ValueError, "order"):
            self.db.open("missing", prompt=Prompt(p.tokens, tuple(reversed(p.images))))

    def test_content_and_request_isolation(self):
        mixed = self.e.step([(self.b, sample("B", -1)), (self.a, self.p)], [15, 7])
        self.assertFalse(torch.equal(mixed["A"], mixed["B"]))
        for seq, value in (("A", 1), ("B", -1)):
            one = ImageEngine(self.model)
            isolated = one.step([(one.store.open(seq), sample(seq, value))], [7])
            self.assertTrue(torch.equal(isolated[seq], mixed[seq]))
            equal_slots(one.store.snapshot(one.store.view(seq)), self.db.snapshot(self.db.view(seq)))
        self.assertEqual((self.model.encoder.calls, self.model.hits), (2, 2))
        keys = list(self.model._features)
        with (
            patch.dict(self.model._features, {keys[0]: self.model._features[keys[1]]}),
            self.assertRaisesRegex(ValueError, "misplaced"),
        ):
            self.e.step([(self.db.open("X"), sample("X", -1))], [7])
        self.assertFalse(self.db._busy)

    def test_no_partial_image_or_untyped_specials(self):
        for token in (START, END, IMAGE, PAD, VIDEO, True, 2.0, -1, 248320):
            with self.subTest(token=token), self.assertRaises(ValueError):
                self.e.step([(self.a, Prompt((1, token, 4)))], [0])
            with self.assertRaises(ValueError):
                self.db.open("X", prompt=Prompt((1, token, 4)))
            with self.assertRaises(ValueError):
                Frame.pack([(token,)], [0], [0]).validate(self.model.c)
        for i in range(2, 7):
            with self.assertRaisesRegex(ValueError, "interval"):
                self.e.step([(self.a, replace(self.p, tokens=self.p.tokens[:i]))], [0])
        for bad in (
            Prompt(self.p.tokens),
            replace(self.p, tokens=(*self.p.tokens[:3], 7, *self.p.tokens[4:])),
            replace(self.p, images=(self.i, self.i)),
            sample("B"),
        ):
            with self.assertRaises(ValueError):
                self.e.step([(self.a, bad)], [0])
        self.assertEqual(self.model.encoder.calls, 0)
        self.assertIs(self.db.view("A"), self.a)

    def test_grid_spans_source_and_version(self):
        for field, bad in [
            ("grid", (1, 3, 4)),
            ("grid", (1, 4, 0)),
            ("grid", (2, 4, 4)),
            ("grid", (True, 4, 4)),
            ("grid", (1, 4, 6)),
            ("grid", (1, 4)),
            ("grid", (1, 2**60, 8)),
            ("start", -1),
            ("end", 7),
            ("end", 9),
            ("start", True),
            ("content", "wrong"),
            ("processor", "old"),
        ]:
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                image = replace(self.i, span=replace(self.i.span, **{field: bad}))
                self.e.step([(self.a, Prompt(self.p.tokens, (image,)))], [0])
        with self.assertRaisesRegex(ValueError, "patch content"):
            img = replace(self.i, patches=sample("A", -1).images[0].patches)
            self.e.step([(self.a, Prompt(self.p.tokens, (img,)))], [0])
        self.assertEqual(self.model.calls, 0)

    def test_wrong_features_and_encoder_arguments(self):
        x = torch.zeros(5, 32, dtype=torch.bfloat16)
        for z in (x[:2, :31], x[:2].float(), x[:3]):
            with self.assertRaisesRegex(ValueError, "feature ABI"):
                inject(x, torch.tensor([1, 2]), z)
        for pixels in (
            torch.zeros(16, 1535),
            torch.zeros(16, 1536, dtype=torch.float16),
            torch.zeros(12, 1536),
        ):
            with self.assertRaisesRegex(ValueError, "patch tensor"):
                self.model.encoder(pixels, ((1, 4, 4),))
        for bad in (x, torch.zeros(4, 32), torch.zeros(4, 31, dtype=torch.bfloat16)):
            with (
                patch.object(Encoder, "__call__", return_value=bad),
                self.assertRaisesRegex(ValueError, "vision result"),
            ):
                self.e.step([(self.a, self.p)], [7])
        self.assertFalse(self.model._features or self.db._busy)
        self.assertIs(self.db.view("A"), self.a)

    def test_frame_bounds_and_causal_clock(self):
        item = ImageWork(self.a, self.p.tokens, images=self.p.images)
        cursor, axes, rows = project(self.model, self.a, item)
        frame = ImageFrame(
            self.p.tokens, tuple(range(8)), (0, 8), (7,), (0, 0), axes, rows, (item,), (cursor,)
        )
        frame.check(self.model)
        for change in (
            {"rows": (2, 3, 4, 6)},
            {"rows": (2, 3, 3, 5)},
            {"axes": tuple((i,) * 3 for i in range(8))},
            {"segments": (0, 3, 8)},
            {"past_splits": (0, 2)},
            {"readouts": (8,)},
            {"positions": tuple(range(1, 9))},
            {"cursors": (replace(cursor, next_position=8),)},
            {"items": (replace(item, view=self.b),)},
        ):
            with self.subTest(change=change.keys()), self.assertRaises(ValueError):
                replace(frame, **change).check(self.model)
        with self.assertRaisesRegex(ValueError, "wrong image lease"):
            self.db.acquire([self.b], frame)
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.model.extra_inputs(Frame.pack([(1,)], [0], [0]))
        for bad in (None, Cursor("other"), replace(cursor, next_position=8), replace(cursor, spans=())):
            with self.assertRaisesRegex(ValueError, "cursor"):
                project(self.model, ImageView("A", length=8, cursor=bad), Prompt((9,)))

    def test_callback_freeze_cancel_and_resume(self):
        work = [(self.a, self.p), (self.b, Prompt((4, 5)))]
        ids = list(self.p.tokens)
        work[0] = (self.a, Prompt(ids, list(self.p.images)))
        rows = [7, 9, 0, 7]

        def decide(item, scores):
            ids.clear()
            rows.clear()
            work.clear()
            if item.view is self.b:
                self.db.cancel(self.b)
                return None
            return 8

        result = self.e.step(work, iter(rows), decide=decide)
        self.assertEqual(list(result), ["A"])
        a = self.db.view("A")
        self.assertEqual(a.cursor.tokens, self.p.tokens)
        self.assertEqual(result["A"].shape[0], 3)
        self.assertEqual(self.db.view("B").length, 0)
        self.db.remember(a)
        saved = self.db.snapshot(a)

        def revoke(item, _):
            self.db.cancel(a)

        self.assertFalse(self.e.step([(a, Prompt((1,)))], [0], decide=revoke))
        current = self.db.view("A")
        self.assertEqual((current.epoch, current.length, current.cursor), (2, 8, a.cursor))
        equal_slots(saved, self.db.snapshot(current))
        branch = self.db.open("copy", prompt=sample("copy"))
        result = self.e.step([(current, Prompt((3,))), (branch, Prompt((3,)))], [1, 0])
        self.assertTrue(torch.equal(result["A"], result["copy"]))
        self.assertEqual(self.model.encoder.calls, 1)

    def test_decline_unsupported_plans_and_stale_weights(self):
        self.e.step([(self.a, self.p)], [7])
        view = self.db.view("A")
        saved = self.db.snapshot(view)
        self.db.remember(view)
        for fn in (
            lambda: CudaPlan(self.e),
            lambda: PlacedStore(self.model, 8, Route(), "prefill"),
            lambda: model_ir.program(self.model.c, packed=True, lora=True, images=True),
            lambda: self.e.step([(view, self.p)], [0]),
            lambda: self.model.extend(None, (), execute=object()),
        ):
            with self.assertRaises(ValueError):
                fn()
        with patch.object(self.model, "generation", 2), self.assertRaisesRegex(ValueError, "stale"):
            self.db.open("hot", prompt=sample("hot"))
        with (
            patch.object(self.model.encoder, "weights", tuple(x.clone() for x in self.model.encoder.weights)),
            self.assertRaisesRegex(ValueError, "vision binding"),
        ):
            self.db.open("hot", prompt=sample("hot"))
        with self.assertRaisesRegex(ValueError, "processor"):
            self.db.open(
                "bad",
                prompt=Prompt(
                    self.p.tokens, (replace(self.i, owner="bad", span=replace(self.i.span, processor="old")),)
                ),
            )
        self.assertIs(self.db.view("A"), view)
        equal_slots(saved, self.db.snapshot(view))
        self.assertFalse(self.db._busy)

    def test_resource_wiring(self):
        c, w, v, params = self.args
        for broken in (replace(v, out_hidden_size=64), replace(v, spatial_merge_size=1)):
            with self.assertRaisesRegex(ValueError, "width or merge"):
                ImageModel(c, w, broken, params)
        key = next(iter(params))
        for changed in (
            {},
            {**params, "unexpected": params[key]},
            {**params, key: params[key].float()},
            {**params, key: params[key][:1]},
        ):
            with self.assertRaisesRegex(ValueError, "vision parameter"):
                Encoder(v, changed, torch.device("cpu"))
        text = self.model.encoder.text
        for old, new in (
            ("qwen35.image_encode@1", "qwen35.image_encode@2"),
            ("%arg5, %arg6,", "%arg6, %arg5,"),
        ):
            self.assertIn(old, text)
            with self.assertRaisesRegex(ValueError, "wiring"):
                Encoder(v, params, torch.device("cpu"), text=text.replace(old, new, 1))
        verify(text)
        verify(self.model.text)
        verify(self.e.text)
        for old, new, why in (
            ("@inject(%0, %arg6,", "@inject(%0, %arg0,", "injection provenance"),
            ("@segment_rms(%1,", "@segment_rms(%0,", "injection provenance"),
            ("%2#0, %2#1,", "%2#1, %2#0,", "rotary coordinates"),
        ):
            self.assertIn(old, self.model.text)
            changed = self.model.text.replace(old, new, 1)
            verify(changed, why)
            with self.assertRaisesRegex(ValueError, "SSA wiring"):
                ImageModel(c, w, v, params, text=changed)

    def test_original_text_path(self):
        c, w, _, _ = self.args
        ordinary = Engine(PackedModel(c, w))
        from engine_ir import Work

        a = ordinary.store.open("a")
        expected = ordinary.step([Work(a, (5, 6, 7))], [2])["a"]
        actual = self.e.step([(self.a, Prompt((5, 6, 7)))], [2])["A"]
        self.assertTrue(torch.equal(actual, expected))
        equal_slots(self.db.snapshot(self.db.view("A")), ordinary.store.snapshot(ordinary.store.view("a")))
        self.assertEqual(self.model.encoder.calls, 0)

        class Tokenizer:
            def encode(self, *args, **kwargs):
                return [IMAGE]

        with self.assertRaisesRegex(ValueError, "reserved token"):
            prompt(Tokenizer(), "A", ["<|image_pad|>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path)
    args = parser.parse_args()
    if args.demo:
        demo(args.demo)
    else:
        unittest.main(verbosity=2)
