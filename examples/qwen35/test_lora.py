# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0016. Weight-free, full-depth routing, lifecycle and independent formula tests."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import lora
import ml_dtypes
import numpy as np
import torch
from check import compile_cpu
from engine_ir import PROGRAM, Engine, Work
from lora import TARGET, AdapterStore, fixture
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.c, self.weights = tiny()
        self.model = PackedModel(self.c, self.weights, lora=True)
        self.db = AdapterStore(self.model, 16)
        self.plan = Plan(Engine(self.model, store=self.db))
        self.session = Session(self.plan)
        self.a, self.b = fixture(self.c, 17, 2)
        self.red = self.db.install("red", 1, TARGET, 2, 1.0, self.a, self.b)
        self.blue = self.db.install("blue", 1, TARGET, 4, 0.5, *fixture(self.c, 29, 4))

    def test_compiled_merge(self):
        text = (MLIR / "lora-merge.mlir").read_text()
        module = compile_cpu(text)
        data = self.weights[TARGET].float().numpy().astype(ml_dtypes.bfloat16)
        for handle, seed in ((self.red, 17), (self.blue, 29)):
            a, b = fixture(self.c, seed, handle.rank)
            y = module.merge(data, a.numpy(), b.numpy(), np.array(handle.scale, dtype=np.float32)).to_host()
            expected = self.db.resolve(handle).float().numpy().astype(ml_dtypes.bfloat16)
            np.testing.assert_array_equal(y, expected, strict=True)
        snapshot = self.db.resolve(self.red)
        self.a.zero_()
        self.db.resolve(self.red).zero_()
        self.assertTrue(torch.equal(self.db.resolve(self.red), snapshot))

    def test_bad_inputs(self):
        for rank, scale, a, b, target in [
            (0, 1.0, self.a, self.b, TARGET),
            (True, 1.0, self.a, self.b, TARGET),
            (3, 1.0, self.a, self.b, TARGET),
            (2, 1.0, self.a, self.b[:-1], TARGET),
            (2, 1.0, self.a, self.b, "layers.1.mlp.up_proj.weight"),
            (2, 1.0, self.a.half(), self.b, TARGET),
            (2, 0.0, self.a, self.b, TARGET),
            (2, float("nan"), self.a, self.b, TARGET),
            (2, 1.0, torch.zeros_like(self.a), self.b, TARGET),
            (2, 1.0, self.a, torch.full_like(self.b, torch.inf), TARGET),
        ]:
            with self.subTest(rank=rank, scale=scale, target=target), self.assertRaises(ValueError):
                self.db.install("bad", 1, target, rank, scale, a, b)
        self.assertEqual(len(self.db._table), 2)
        with self.assertRaisesRegex(ValueError, "new adapter version"):
            self.db.install("red", 1, TARGET, 2, 1.0, self.a, self.b)

    def test_abi(self):
        with self.assertRaisesRegex(ValueError, "incompatible model entry"):
            Engine(self.model, PROGRAM.read_text(), store=self.db)
        with self.assertRaisesRegex(ValueError, "capture unsupported"):
            self.plan.capture_trace(1, 2)
        with self.assertRaisesRegex(ValueError, "model binding mismatch|unknown model site"):
            Plan(self.plan.engine, text=(MLIR / "plan.mlir").read_text())
        self.assertEqual(self.plan.choose(1, 1, 1, 3), "dynamic-parameters")
        self.assertEqual(self.model.calls, 0)

    def test_static_roles(self):
        if not os.getenv("RSI_OPT"):
            self.skipTest("RSI_OPT required")
        verify(self.plan.bound.text)
        verify(self.model.text)
        for old, new, error in [
            ("%arg2, %arg373, %arg374", "%arg3, %arg373, %arg374", "adapter routing"),
            ("%arg2, %arg373, %arg374", "%arg373, %arg2, %arg374", "adapter routing"),
            (
                'rsi.parameter = "model.language_model.layers.0.',
                'rsi.parameter = "model.language_model.layers.1.',
                "weight target",
            ),
            ("qwen35.packed_extend@2", "qwen35.packed_extend@1", "weight target"),
            ("%0, %arg7, %arg2)", "%0, %arg7, %arg3)", "original segments"),
            ("torch.lora_mlp", "torch.mlp", "adapter signature"),
        ]:
            with self.subTest(new=new):
                self.assertIn(old, self.model.text)
                verify(self.model.text.replace(old, new, 1), error)

    def test_wrong_owner_or_table_never_launches(self):
        a, b = [self.session.open(key, adapter=h) for key, h in (("A", self.red), ("B", self.blue))]
        ids, table = self.db.parameters((a, b))
        for changed in (
            (ids.flip(0), table),
            (ids, table.flip(0)),
            (ids.long(), table),
            (ids[:1], table),
            (ids + 2, table),
            (-ids, table),
            (ids, table[:, 1:]),
            (ids, table.float()),
        ):
            with patch.object(self.db, "parameters", return_value=changed), self.assertRaises(ValueError):
                self.session.step([Work(a, (3, 4)), Work(b, (2,))], [1, 2])
            self.assertEqual((self.model.calls, self.db.free), (0, 16))
            self.assertFalse(self.db._busy)

    def test_isolation_and_no_adapter(self):
        base = Engine(PackedModel(self.c, self.weights))
        x = base.store.open("base")
        plain = self.session.open("plain")
        one = self.session.open("one", adapter=self.red)
        two = self.session.open("two", adapter=self.red)
        peer = self.session.open("peer", adapter=self.blue)
        a = self.session.step([Work(one, (2, 5, 7)), Work(plain, (2, 5, 7))], [2, 5])
        b = self.session.step([Work(peer, (8, 9)), Work(two, (2, 5, 7))], [1, 4])
        expected = base.step([Work(x, (2, 5, 7))], [2])["base"]
        self.assertTrue(torch.equal(a["plain"], expected))
        equal_slots(self.db.snapshot(self.db.view("plain")), base.store.snapshot(base.store.view("base")))
        self.assertTrue(torch.equal(a["one"], b["two"]))
        equal_slots(self.db.snapshot(self.db.view("one")), self.db.snapshot(self.db.view("two")))
        self.assertFalse(torch.equal(a["one"], a["plain"]))
        # Preserve labels and selector IDs, but deliberately ignore the effective weight.
        fake = self.session.open("fake", adapter=self.red)
        up = self.weights[TARGET]
        with patch.object(lora, "project", side_effect=lambda rows, weight: rows @ up.T):
            wrong = self.session.step([Work(fake, (2, 5, 7))], [2])["fake"]
        self.assertEqual(self.db.bindings[-1]["ids"], (1,))
        self.assertTrue(torch.equal(wrong, expected))
        self.assertFalse(torch.equal(wrong, a["one"]))
        with self.assertRaisesRegex(AssertionError, "slot"):
            equal_slots(self.db.snapshot(self.db.view("fake")), self.db.snapshot(self.db.view("one")))

    def test_lifecycle_and_cancel(self):
        a = self.session.open("A", adapter=self.red)
        self.session.step([Work(a, (2, 5, 7))], [2])
        old = self.db.view("A")
        saved = self.db.snapshot(old)
        pin = self.session.remember("A")
        with self.assertRaisesRegex(ValueError, "incompatible branch"):
            self.db.open("bad", branch=old, adapter=self.blue)
        with self.assertRaisesRegex(ValueError, "incompatible prefix"):
            self.db.open("bad", pin=pin, adapter=self.blue)
        self.assertIsNone(self.session.lookup((2, 5, 7), (3,), adapter=self.blue))
        self.assertIsNone(self.session.lookup((2, 5, 7), (3,)))

        def cancel(item, scores):
            with self.assertRaisesRegex(ValueError, "still pinned"):
                self.db.release(self.red)
            self.db.cancel(item.view)

        self.assertFalse(self.session.step([Work(old, (3,))], [0], decide=cancel))
        new = self.db.view("A")
        self.assertIs(self.db.adapter(new), self.red)
        equal_slots(saved, self.db.snapshot(new))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.db.adapter(old)
        newer = self.db.install("red", 2, TARGET, 2, 1.0, self.a, self.b)
        self.assertIsNone(self.session.lookup((2, 5, 7), (3,), adapter=newer))
        with self.assertRaisesRegex(ValueError, "invalid sequence"):
            self.session.open("A", adapter=newer)
        self.db.close(new)
        with self.assertRaisesRegex(ValueError, "still pinned"):
            self.db.release(self.red)
        self.session.clear()
        self.db.release(self.red)
        for invalid in (self.red, replace(newer)):
            with self.assertRaisesRegex(ValueError, "stale or foreign"):
                self.session.open("A", adapter=invalid)
        fresh = self.session.open("A", adapter=newer)
        self.assertEqual((fresh.length, fresh.version, fresh.epoch, self.db.free), (0, 0, 3, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
