# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""No downloaded weights. Use the full BLIP ABI for IR checks and small tensors for execution."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import blip_family as family
import model_input
import torch
from blip_runtime import Blip, CaptionEngine, MemoryFrame
from engine_ir import Engine
from iree.compiler import ir
from lowering import lower_stage
from packed_model import Frame
from state_ir import stage_module
from test_core import verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from import_model import import_model


def fixture():
    c = family.Config(16, 2, 2, 8, 4, 32, 10)
    gen = torch.Generator().manual_seed(28)
    specs = family.manifest(c)
    w = {k: torch.randn(shape, generator=gen) for k, shape in (specs[0] | specs[1]).items()}
    w[family.EMBED + "position_ids"] = torch.arange(c.max_position_embeddings)[None]
    w[family.HEAD + "decoder.weight"] = w[family.WORD].clone()
    w[family.HEAD + "decoder.bias"] = w[family.HEAD + "bias"]
    return c, w


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = family.program(family.BASE)
        cls.bound, cls.uses = family.bind(family.BASE, cls.program)

    def test_manifest(self):
        vision, text = family.manifest(family.BASE)
        self.assertEqual((len(vision), len(text)), (198, 273))
        self.assertFalse(vision.keys() & text.keys())
        self.assertEqual(self.uses["input", "read_only_memory"], (("memory.unpack", 0),))
        self.assertEqual(self.uses["weight", family.WORD], (("embedding", 1), ("tied_head", 7)))
        self.assertNotIn('rsi.impl = "torch.unpack_kv"', self.program)
        self.assertIn('rsi.impl = "torch.unpack_kv"', self.bound)

    def test_file_identity_before_deserialization(self):
        with tempfile.TemporaryDirectory() as d, patch.object(torch, "load") as load:
            p = Path(d)
            (p / "config.json").write_text('{"model_type":"blip"}')
            (p / "pytorch_model.bin").write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "expected Salesforce"):
                import_model(p)
            with self.assertRaisesRegex(ValueError, "expected Salesforce"):
                family.checked(p, "pytorch_model.bin")
            for options in ({"lora": True}, {"device": "cuda"}):
                with self.assertRaisesRegex(ValueError, "requires CPU"):
                    import_model(p, **options)
            load.assert_not_called()

    def test_parameters(self):
        for key, op, why in (
            (family.WORD, lambda t: t.half(), "invalid weight"),
            (family.HEAD + "decoder.weight", lambda t: t + 1, "inconsistent"),
            (family.HEAD + "decoder.bias", lambda t: t + 1, "inconsistent"),
            (family.EMBED + "position_ids", lambda t: t.flip(1), "indices"),
            (family.WORD, lambda t: t.fill_(float("nan")), "invalid weight"),
        ):
            c, w = fixture()
            w[key] = op(w[key])
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, why):
                family.weights(c, w)
        c, w = fixture()
        w[family.EMBED + "LayerNorm.bias"] = w[family.EMBED + "LayerNorm.weight"]
        with self.assertRaisesRegex(ValueError, "alias"):
            family.weights(c, w)
        del w[family.WORD]
        with self.assertRaisesRegex(ValueError, "weight set"):
            family.weights(c, w)

    def test_verifier(self):
        verify(self.program)
        verify(self.bound)
        verify(stage_module(family.BASE), registered_only=True)

    def mutations(self):
        for old, new, why in [
            ('rsi.input = "pixels"', 'rsi.input = "features"', "wrong BLIP pixels"),
            ('rsi.input = "read_only_memory"', 'rsi.input = "features"', "wrong BLIP memory field"),
            ('rsi.impl = "torch.patch"', 'rsi.impl = "torch.project_kv"', "wrong BLIP patch"),
            (
                "@project_kv(%25, %arg17, %arg18, %arg19",
                "@project_kv(%24, %arg19, %arg18, %arg17",
                "projection inputs",
            ),
            ("%26#0, %26#1", "%26#1, %26#0", "memory layout"),
            ("@position(%arg1", "@position(%arg0", "memory or embedding"),
            (
                "@unpack_kv(%arg5) {rsi.site",
                '@unpack_kv(%arg5) {rsi.effect = "write", rsi.site',
                "memory or embedding",
            ),
            ("%arg279, %arg280", "%arg280, %arg279", "self attention"),
            ("%0#0, %0#1, %arg20", "%0#2, %0#3, %arg20", "cross attention"),
            ("%0#0, %0#1, %arg20", "%0#1, %0#0, %arg20", "cross attention"),
            ("@cross_attention(%5#0", "@cross_attention(%4", "cross attention"),
            ("@select(%41, %arg3)", "@select(%41, %arg2)", "wrong BLIP readout"),
            ('rsi.update = "append"', 'rsi.update = "replace"', "state declaration"),
            ("return %42, %5#1, %5#2", "return %42, %5#2, %5#1", "state return"),
        ]:
            self.assertIn(old, self.program)
            yield self.program.replace(old, new, 1), why

    def test_wrong_ssa(self):
        for changed, why in self.mutations():
            with self.subTest(why=why), ir.Context():
                ir.Module.parse(changed).operation.verify()
                with self.assertRaisesRegex(ValueError, "SSA wiring"):
                    family.bind(family.BASE, changed)

    def test_registered_rejections(self):
        for changed, why in self.mutations():
            with self.subTest(why=why):
                verify(changed, why)
        verify(self.bound.replace("torch.unpack_kv", "torch.other"), "memory or embedding")


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.model = Blip(*fixture())
        self.engine = CaptionEngine(self.model)
        self.db = self.engine.store
        self.x = torch.arange(192, dtype=torch.float32).reshape(1, 3, 8, 8) / 192
        self.a = self.db.open("A", self.x)
        self.b = self.db.open("B", -self.x)

    def work(self, view, tokens=(2, 3)):
        return self.engine.work(view, tokens)

    def prefill(self):
        scores = self.engine.step([self.work(self.a), self.work(self.b)], (1, 3))
        self.a, self.b = self.db.view("A"), self.db.view("B")
        return scores

    def test_modes(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            model_input.frame_type(images=True, memory=True)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Engine(self.model)
        self.assertIn('rsi.contract = "memory.acquire@1"', self.engine.text)
        self.assertEqual(self.db.lookup(self.a).feature.rows, 5)
        self.assertEqual(len(self.model.schema), 4)
        self.assertEqual(len(self.model.encodings), 2)

    def test_dense_stage_is_executed(self):
        text = self.engine.stage.source
        self.assertIn('rsi.contract = "state.kv@1"', text)
        with self.assertRaisesRegex(ValueError, "state.kv"):
            lower_stage(self.engine, text.replace("%x1, %y1,", "%y1, %x1,"))
        self.prefill()
        self.assertEqual(self.engine.history[-1]["private"], [["layer0", "layer1"]] * 2)

    def test_reorder_and_discard(self):
        scores = self.prefill()
        self.assertFalse(torch.equal(scores["A"], scores["B"]))
        keep = self.db.snapshot(self.a)
        result = self.engine.step(
            [self.work(self.b, (4,)), self.work(self.a)],
            (2, 0),
            decide=lambda item, _: 3 if item.view is self.b else None,
        )
        self.assertEqual(set(result), {"B"})
        self.assertEqual(self.db.view("B").length, 3)
        for expected, actual in zip(keep, self.db.snapshot(self.a), strict=True):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(len(self.model.encodings), 2)

    def test_correct_hit_and_last_reader(self):
        self.prefill()
        saved = self.db.checkpoint(self.a)
        branch = self.db.open("R", self.x.clone(), branch=self.a, expected=saved)
        feature = self.db.lookup(self.a).feature
        self.assertIs(feature, self.db.lookup(branch).feature)
        self.db.close(self.a)
        self.engine.step([self.work(branch)], (1,))
        self.assertEqual(self.db.checkpoint(self.db.view("R")).cuts, (2, 2))
        self.db.close(self.db.view("R"))
        self.assertNotIn(feature, self.model.features._live)
        self.assertEqual(len(self.model.encodings), 2)

    def test_mismatched_resume(self):
        self.prefill()
        saved = self.db.checkpoint(self.a)
        for other in (
            self.db.checkpoint(self.b),
            replace(saved, prediction=None),
            replace(saved, position=(5,)),
            replace(saved, cuts=(1, 1)),
            replace(saved, tokens=(3, 2)),
            replace(saved, identity=()),
        ):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.db.open("R", self.x, branch=self.a, expected=other)
        with self.assertRaisesRegex(ValueError, "image mismatch"):
            self.db.open("R", -self.x, branch=self.a, expected=saved)
        self.assertNotIn("R", self.db._current)

    def test_wrong_image_grant(self):
        a, b = self.work(self.a), self.work(self.b)
        for other in (b.feature, replace(a.feature)):
            with self.assertRaisesRegex(ValueError, "wrong image"):
                self.engine.step([b, replace(a, feature=other)], (1, 3))
        frame = MemoryFrame(
            **vars(Frame.pack([(2,), (2,)], [0, 0], [0, 1])),
            grants=(self.db.lookup(self.b), self.db.lookup(self.a)),
        )
        with self.assertRaisesRegex(ValueError, "misrouted"):
            self.db.acquire([self.a, self.b], frame)
        self.assertEqual(self.model.calls, 0)

    def test_bad_position_and_missing_readout(self):
        self.prefill()
        with self.assertRaisesRegex(ValueError, "context length"):
            self.engine.step([self.work(self.a, (1,) * 9)], (8,))
        with self.assertRaisesRegex(ValueError, "readout"):
            self.engine.step([self.work(self.b)], (0,))
        self.assertEqual(self.model.calls, 1)

    def test_late_corruption_no_publish(self):
        self.prefill()
        grant = self.db.lookup(self.b)

        def corrupt(item, scores):
            if item.view is self.b:
                self.model.features._live[grant.feature][1].zero_()
            return 4

        with self.assertRaisesRegex(ValueError, "corrupted feature"):
            self.engine.step([self.work(self.a), self.work(self.b)], (1, 3), decide=corrupt)
        self.assertIs(self.a, self.db.view("A"))
        self.assertIs(self.b, self.db.view("B"))
        self.assertFalse(self.db._busy)
        self.assertEqual(self.engine.history[-1]["published"], {})

    def test_generation_and_stale_view(self):
        old = self.work(self.a)
        self.prefill()
        with self.assertRaisesRegex(ValueError, "stale"):
            self.engine.step([old], (1,))
        self.model.encoder_weights[0].add_(1)
        with self.assertRaisesRegex(ValueError, "generation"):
            self.db.checkpoint(self.b)

    def test_invalid_pixels(self):
        for x in (self.x.half(), self.x[:, :, 1:], self.x * float("nan")):
            with self.assertRaises(ValueError):
                self.db.open("X", x)
        self.assertNotIn("X", self.db._current)
        self.assertEqual(len(self.model.encodings), 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
