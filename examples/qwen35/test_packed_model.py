# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0006 import and packed execution tests without a checkpoint."""

import unittest
from dataclasses import replace

import model_ir
import torch
from hf_import import config, specs
from iree.compiler import ir
from packed_model import Frame, PackedModel, slot_specs, verify_model
from test_import import fixture


def tiny_config():
    raw = fixture()
    raw["text_config"].update(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    return config(raw)


def tiny():
    c = tiny_config()
    generator = torch.Generator().manual_seed(42)
    weights = {
        key: (torch.randn(shape, generator=generator) * 0.08).bfloat16() for key, shape in specs(c).items()
    }
    return c, weights


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.c = config(fixture())
        cls.c.max_position_embeddings = 128
        cls.text = model_ir.program(cls.c, packed=True)

    def test_schema(self):
        with ir.Context():
            m = ir.Module.parse(self.text)
            verify_model(self.c, m)
            fn = ir.SymbolTable(m.operation)["extend"]
            self.assertEqual((len(fn.arguments), len(fn.type.results)), (373, 49))
            self.assertEqual(len(model_ir.find_ops(fn, "func.call")), 101)
            self.assertEqual(self.text, str(m))

    def test_roles_and_wiring(self):
        for old, new, why in [
            (model_ir.PACKED, "qwen35.packed_extend@2", "schema"),
            ('rsi.input = "segments"', 'rsi.input = "readouts"', "bad input"),
            ('rsi.update = "replace"', 'rsi.update = "append"', "state declaration"),
            ('rsi.state = "layer3.k"', 'rsi.state = "layer3.v"', "state declaration"),
            ("decoder.layers[1].mlp", "decoder.layers[0].mlp", "bad site"),
            ("torch.select", "torch.embed", "unsupported import"),
            ("%arg2, %arg4, %arg325", "%arg3, %arg4, %arg325", "SSA inputs"),
            ("%arg331, %arg332", "%arg332, %arg331", "SSA inputs"),
            ("%arg9, %arg10", "%arg10, %arg9", "SSA inputs"),
            ("%3#1, %3#2, %9#1", "%9#1, %3#2, %3#1", "return"),
        ]:
            with self.subTest(old=old), ir.Context():
                self.assertIn(old, self.text)
                changed = ir.Module.parse(self.text.replace(old, new, 1))
                changed.operation.verify()
                with self.assertRaisesRegex(ValueError, why):
                    verify_model(self.c, changed)

    def test_frame(self):
        frame = Frame.pack(((1, 2, 3), (4,)), (8, 32), (2, 3))
        frame.validate(self.c)
        self.assertEqual(frame.positions, (8, 9, 10, 32))
        self.assertEqual(frame.past_splits, (0, 8, 40))
        for bad in (
            {"segments": (0, 0, 4)},
            {"positions": (0, 1, 2, 3)},
            {"tokens": (True, 2, 3, 4)},
            {"tokens": (-1,)},
            {"past_splits": (0, 32, 40)},
            {"readouts": (4,)},
            {"readouts": (-1,)},
            {"past_splits": (0, 8, 7)},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(frame, **bad).validate(self.c)

    def test_adapters(self):
        c, weights = tiny()
        model = PackedModel(c, weights)
        frame = Frame.pack(((1, 2, 3), (4,)), (0, 0), (3, 2, 3))
        states = [torch.zeros(shape, dtype=dtype) for shape, dtype in slot_specs(c, 2, 0)]
        scores, first = model.extend(frame, states)
        self.assertEqual(scores.shape, (3, 64))
        self.assertTrue(torch.equal(scores[0], scores[2]))
        empty, second = model.extend(replace(frame, readouts=()), states)
        self.assertEqual(empty.shape, (0, 64))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second, strict=True)))
        with self.assertRaisesRegex(ValueError, "invalid slot"):
            model.extend(frame, [states[1], *states[1:]])
        self.assertEqual(model.calls, 2)
        weights["embed_tokens.weight"] = weights["embed_tokens.weight"].float()
        with self.assertRaisesRegex(ValueError, "weight layout"):
            PackedModel(c, weights)


if __name__ == "__main__":
    unittest.main(verbosity=2)
