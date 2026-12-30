# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0026. Weight-free failure controls and differential tests of transformed media rules."""

import os
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from cross_attention import Block, CrossAttention
from image_model import ImageEngine, ImageModel, Prompt
from media import Audio, Extent, Grid, Layout, Media, Video
from media_demo import exercise
from rules import LIMIT, MLIR
from test_core import verify
from test_image import reduced, sample
from test_storage import equal_slots

RULES = (MLIR / "media.mlir").read_text()
CROSS = (MLIR / "cross-attention.mlir").read_text()


def transform(text):
    if not (opt := os.getenv("MLIR_OPT")):
        raise unittest.SkipTest("set MLIR_OPT to check transformed programs")
    return subprocess.check_output([opt, "--inline", "--canonicalize", "--cse"], input=text, text=True)


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.layout = Layout()
        self.image = Media("A", 0, "rgb@1", "c" * 64, Grid(16, 16, 2))

    def test_same_media_different_fusion(self):
        self.assertEqual(
            self.layout.measure(7, [self.image], 1024, 2, inject=True), Extent(71, 15, 0, 131072)
        )
        self.assertEqual(
            self.layout.measure(7, [self.image], 1024, 2, inject=False), Extent(7, 7, 64, 131072)
        )
        for name, value in [
            ("owner", ""),
            ("ordinal", False),
            ("ordinal", -1),
            ("processor", ""),
            ("content", "shape"),
            ("layout", Grid(3, 4, 2)),
            ("layout", Grid(4, 4, 0)),
            ("layout", Grid(LIMIT, 2, 1)),
            ("layout", None),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.layout.describe(replace(self.image, **{name: value}))
        with self.assertRaises(ValueError):
            self.layout.measure(7, [self.image], LIMIT, 2, inject=True)

    def test_video_and_audio_are_checked_but_not_dispatched(self):
        video = Video(Grid(4, 6, 2), (0, 40000, 90000), 2)
        audio = Audio(16000, 15680, 16000, 400, 160)
        for data, result in [
            (video, (48, 12, 0)),
            (audio, (15680, 96, 0)),
            (replace(audio, valid=400), (400, 1, 0)),
        ]:
            item = replace(self.image, layout=data)
            self.assertEqual(self.layout.describe(item), result)
            with self.assertRaisesRegex(ValueError, "no executable"):
                self.layout.describe(item, execute=True)
        for change in (
            {"times_us": ()},
            {"times_us": (0, 0)},
            {"times_us": (1, 0)},
            {"times_us": (0, False)},
            {"temporal_patch": 0},
            {"spatial": Grid(4, 5, 2)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.layout.describe(replace(self.image, layout=replace(video, **change)))
        for change in (
            {"rate_hz": 0},
            {"valid": 16001},
            {"valid": 399},
            {"samples": 0},
            {"hop": False},
            {"window": 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.layout.describe(replace(self.image, layout=replace(audio, **change)))

    def test_owner_bounds_and_ordinal(self):
        rule = self.layout
        route, rows = rule.destinations(("T", "A"), 1, self.image, 0, 7, 78, 2, 64)
        self.assertEqual((route.source, route.count, rows), (64, 64, tuple(range(9, 73))))
        for owner, order, stop in ((0, 0, 78), (1, 1, 78), (1, 0, 72)):
            with self.assertRaises(ValueError):
                rule.destinations(("T", "A"), owner, self.image, order, 7, stop, 2, 64)
        self.assertFalse(rule.route(0, 1, 0, 0, 0, 100, 2, 0, 1)[2])
        self.assertFalse(rule.route(0, 0, 0, 1, 0, 100, 2, 0, 1)[2])
        self.assertFalse(rule.route(0, 0, 0, 0, 0, 3, 2, 0, 1)[2])

    def test_mutant_rules_do_not_grant_reads(self):
        for old, new, action in [
            (
                "%source, %i : index",
                "%source, %local : index",
                lambda layout: layout.destinations(("A",), 0, self.image, 0, 0, 71, 2, 0),
            ),
            ("%same, %in : i1", "%in, %in : i1", lambda layout: layout.allows(0, 1, 4, 2, 8)),
            (
                "%text, %extra : index",
                "%text, %delta : index",
                lambda layout: layout.measure(7, [self.image], 4, 4, inject=True),
            ),
        ]:
            self.assertIn(old, RULES)
            with self.assertRaises(ValueError):
                action(Layout(RULES.replace(old, new, 1)))


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model_args = reduced()

    def setUp(self):
        self.model = ImageModel(*self.model_args)
        self.engine = ImageEngine(self.model)
        self.db = self.engine.store
        self.a, self.b = self.db.open("A"), self.db.open("B")
        self.bank = self.model.resources
        self.data = self.engine.precompute(self.a, sample("A"))
        self.token = self.data.feature

    def test_precomputed_only_reordered_and_released(self):
        self.assertIsNone(self.data.images[0].patches)
        self.model._features.clear()
        result = self.engine.step([(self.b, Prompt((1, 2))), (self.a, self.data)], [9, 0, 2, 9])
        self.assertEqual(self.model.encoder.calls, 1)
        self.assertEqual(self.engine.routes[0].target, 4)
        self.bank.release(self.token)
        other = ImageEngine(self.model)
        ref = other.step([(other.store.open("A"), sample("A"))], [7, 0, 7])
        self.assertTrue(torch.equal(result["A"], ref["A"]))
        for e in (self.engine, other):
            e.step([(e.store.view("A"), Prompt((11,)))], [0])
        equal_slots(self.db.snapshot(self.db.view("A")), other.store.snapshot(other.store.view("A")))
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.bank.release(self.token)

    def test_forged_handle_and_wrong_owner(self):
        # Even a byte-for-byte copy of the public description is not a live grant.
        for token in (
            replace(self.token),
            replace(self.token, layout="transposed"),
            replace(self.token, width=33),
            replace(self.token, content="f" * 64),
        ):
            with self.assertRaisesRegex(ValueError, "released feature"):
                self.engine.step([(self.a, replace(self.data, feature=token))], [7])
        other = self.engine.precompute(self.b, sample("B"))
        self.assertEqual(other.feature.content, self.token.content)
        with self.assertRaisesRegex(ValueError, "wrong feature owner"):
            self.engine.step([(self.b, replace(other, feature=self.token))], [7])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.engine.step([(self.a, replace(sample("A"), feature=self.token))], [7])
        self.assertEqual(self.model.calls, 0)
        self.assertIs(self.db.view("A"), self.a)

    def test_controlled_reads_and_payload_corruption(self):
        src = self.token.source
        with self.bank.read(self.a, src, self.token) as private:
            private.zero_()
            with self.assertRaisesRegex(ValueError, "busy"):
                self.bank.release(self.token)
        self.bank.check(self.a, src, self.token)
        owner, t, ver, addr = self.bank._live[self.token]
        for bad in (t.T, t.float(), t[:3], t.clone()):
            with (
                patch.dict(self.bank._live, {self.token: (owner, bad, ver, addr)}),
                self.assertRaises(ValueError),
            ):
                self.bank.check(self.a, src, self.token)
        # Same storage, shape, pointer and version counter. Check actual bytes as well.
        t.data.zero_()
        self.assertEqual(t._version, ver)
        with self.assertRaisesRegex(ValueError, "corrupted"):
            self.engine.step([(self.a, self.data)], [7])
        self.assertFalse(self.db._busy)
        self.assertEqual(self.model.calls, 0)

    def test_stale_source_and_ordinary_cache(self):
        source = self.token.source
        for k, v in (
            ("generation", 2),
            ("generation", True),
            ("projector", "other"),
            ("encoder", "other"),
            ("binding", "stale"),
            ("numeric", "fp16"),
        ):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "producer"):
                self.bank.check(self.a, replace(source, **{k: v}), self.token)
        with patch.object(self.model, "generation", 2), self.assertRaisesRegex(ValueError, "stale"):
            self.engine.step([(self.a, self.data)], [7])
        value = next(iter(self.model._features.values()))[1]
        value.data.zero_()
        with self.assertRaisesRegex(ValueError, "misplaced"):
            self.engine.step([(self.b, sample("B"))], [7])
        self.assertIs(self.db.view("B"), self.b)

    def test_group_order_and_cancel(self):
        second = sample("B", -1).images[0]
        second = replace(second, ordinal=1, span=replace(second.span, start=10, end=14))
        first = sample("B")
        multi = Prompt(first.tokens * 2, (first.images[0], second))
        group = self.engine.precompute(self.b, multi)
        self.assertEqual(group.feature.rows, 8)
        self.assertEqual(self.model.encoder.calls, 2)
        swapped = tuple(
            replace(pic, span=replace(pic.span, content=other.span.content))
            for pic, other in zip(group.images, reversed(group.images), strict=True)
        )
        with self.assertRaisesRegex(ValueError, "wrong feature owner"):
            self.engine.step([(self.b, replace(group, images=swapped))], [15])

        def cancel(item, scores):
            self.db.cancel(self.b)

        self.assertFalse(self.engine.step([(self.b, group)], [15], decide=cancel))
        current = self.db.view("B")
        self.assertEqual((current.length, current.epoch), (0, 2))
        with self.assertRaisesRegex(ValueError, "wrong feature owner"):
            self.engine.step([(current, group)], [15])
        self.bank.release(group.feature)
        self.db.close(current)
        other = self.db.open("B")
        with self.assertRaisesRegex(ValueError, "released feature"):
            self.engine.step([(other, group)], [15])

    def test_legal_transforms_and_unsafe_mapping(self):
        lowered = transform(RULES)
        self.assertNotIn("call @inside", lowered)
        verify(lowered)
        transformed = ImageEngine(ImageModel(*self.model_args, media_text=lowered))
        raw = sample("A")

        def step(e):
            return e.step([(e.store.view("A"), raw)], [7, 0, 7])["A"]

        transformed.store.open("A")
        self.assertTrue(torch.equal(step(self.engine), step(transformed)))
        self.assertEqual(self.engine.routes, transformed.routes)
        equal_slots(
            self.db.snapshot(self.db.view("A")), transformed.store.snapshot(transformed.store.view("A"))
        )
        wrong = RULES.replace("%start, %i : index", "%start, %local : index")
        bad = ImageEngine(ImageModel(*self.model_args, media_text=transform(wrong)))
        a = bad.store.open("A")
        with self.assertRaisesRegex(ValueError, "provenance"):
            step(bad)
        self.assertIs(bad.store.view("A"), a)
        self.assertEqual(bad.model.encoder.calls, 0)


class CrossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.block = CrossAttention()
        self.image = Block(Grid(4, 4, 2), torch.arange(16, dtype=torch.float32).view(4, 4), 1, 3)

    def test_isolation_and_continuation(self):
        r = exercise()
        self.assertEqual(r["cross"][0]["values"]["A"][-1], [1.0, 0.0])
        self.assertEqual(r["cross"][1]["trace"]["positions"], [(0, 7), (1, 7)])
        self.assertEqual(r["cross"][2]["trace"]["positions"], [(0, 7), (1, 8)])
        self.assertNotIn("B", r["cross"][1]["values"])
        self.assertEqual(r, exercise(media_text=transform(RULES), text=transform(CROSS)))

    def test_alias_invalid_memory_and_stale_view(self):
        x = self.image.memory
        for blocks in (
            (self.image, self.image),
            (replace(self.image, memory=x.T),),
            (replace(self.image, memory=x.half()),),
            (replace(self.image, memory=x[:3]),),
            (replace(self.image, memory=x * float("nan")),),
            (replace(self.image, start=3),),
        ):
            with self.assertRaises(ValueError):
                self.block.open("A", blocks)
            self.assertFalse(self.block._current or self.block.features._live)
        a = self.block.open("A", [self.image])
        q = torch.ones(2, 2)
        x.fill_(99.0)
        for rows in ((True,), (-1,), (2,)):
            with self.assertRaisesRegex(ValueError, "readout"):
                self.block.step([(a, q)], rows)
        result = self.block.step([(a, q)], [0, 1])["A"]
        self.assertTrue(torch.equal(result[0], q[0]))
        self.assertLess(result[1, 0].item(), 20)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.block.step([(a, q)], [0])
        live = self.block.view("A")
        self.block.features.release(live.memory)
        with self.assertRaisesRegex(ValueError, "released"):
            self.block.step([(live, q)], [0])
        self.assertIs(self.block.view("A"), live)

    def test_mask_is_required(self):
        verify(CROSS)
        for old, new, reason in [
            ("@context(%p,", "@context(%dot,", "masked memory"),
            ("@select(%residual,", "@select(%q,", "readout"),
            ("return %selected, %p", "return %selected, %dot", "readout"),
            ("cross.masked_softmax_zero@1", "cross.softmax@1", "masked memory"),
        ]:
            self.assertIn(old, CROSS)
            bad = CROSS.replace(old, new)
            with self.assertRaises(ValueError):
                CrossAttention(text=bad)
            verify(bad, reason)
        mutant = RULES.replace("%same, %in : i1", "%in, %in : i1")
        with self.assertRaisesRegex(ValueError, "visibility mismatch"):
            exercise(media_text=mutant)


if __name__ == "__main__":
    unittest.main(verbosity=2)
