# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Storage tests use 24 real (reduced-width) layers and 12 physical KV banks."""

import os
import subprocess
import unittest
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from packed_model import PackedModel
from paged import PagedStore
from rules import LIMIT, MLIR
from test_packed_model import tiny


def equal_slots(a, b):
    if len(a) != 48 or len(b) != 48:
        raise AssertionError("incomplete state")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if not torch.equal(x, y) or x.dtype != y.dtype:
            raise AssertionError(f"slot {i}")


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def test_cross_page_cow_and_lowering(self):
        variants = [None]
        if tool := os.getenv("MLIR_OPT"):
            lowered = subprocess.check_output(
                [tool, str(MLIR / "storage.mlir"), "--inline", "--canonicalize"], text=True
            )
            self.assertNotIn("call @offset", lowered)
            variants.append(lowered)
        for code in variants:
            db = PagedStore(self.model, 13, text=code)
            packed = Engine(self.model, store=db)
            dense = Engine(self.model)
            for engine in (packed, dense):
                for seq, length in (("A", 7), ("B", 32)):
                    engine.step([Work(engine.store.open(seq), tuple(range(length)))], [])
            b0 = db.snapshot(db.view("B"))

            def step(e):
                def accept(item, scores):
                    if item.view.seq == "B":
                        e.store.cancel(item.view)
                        return None
                    return 10

                return e.step(
                    [Work(e.store.view("A"), (7, 8, 9)), Work(e.store.view("B"), (5,))],
                    [2, 3],
                    decide=accept,
                )

            self.assertTrue(torch.equal(step(dense)["A"], step(packed)["A"]))
            a = db.view("A")
            self.assertEqual(db.describe(a), [(0, 1), (10, 1), (11, 1)])
            saved = db.snapshot(a)
            equal_slots(saved, dense.store.snapshot(dense.store.view("A")))
            equal_slots(db.snapshot(db.view("B")), b0)
            for bank, idx in enumerate(db.kv):
                self.assertTrue(torch.equal(db.pool[bank, 10, 3], saved[idx][7].flatten()))
                self.assertTrue(torch.equal(db.pool[bank, 11, 0], saved[idx][8].flatten()))
            c = db.open("C", branch=a)
            self.assertEqual(db.describe(c), db.describe(a))
            packed.step([Work(c, (10,))], [0])
            self.assertEqual(db.describe(db.view("C")), [(0, 1), (10, 1), (1, 2)])
            equal_slots(db.snapshot(a), saved)

    def test_rollback_and_reuse(self):
        db = PagedStore(self.model, 2)
        engine = Engine(self.model, store=db)
        a, b = db.open("A"), db.open("B")
        with self.assertRaisesRegex(ValueError, "insufficient pages"):
            engine.step([Work(a, (2,)), Work(b, (3,) * 5)], [])
        self.assertEqual((db.free, engine.history[-1]["calls"]), (2, 0))
        with (
            patch.object(db.rules, "scatter", side_effect=RuntimeError("copy failed")),
            self.assertRaisesRegex(RuntimeError, "copy failed"),
        ):
            engine.step([Work(a, (3,))], [])
        self.assertEqual(db.free, 2)
        self.assertIs(db.view("A"), a)
        engine.step([Work(a, (2, 3))], [])
        current = db.view("A")
        pin = db.pin(current)
        old = db._pins[pin][0].table[0]
        db.close(current)
        self.assertEqual(db.free, 1)
        db.unpin(pin)
        self.assertEqual(db.free, 2)
        engine.step([Work(b, (9,))], [])
        with self.assertRaisesRegex(ValueError, "stale physical"):
            db._validate(old)
        with self.assertRaisesRegex(ValueError, "stale reader"):
            db.unpin(pin)
        self.assertEqual(db.open("A").epoch, 2)

    def test_guard_and_illegal_address(self):
        with self.assertRaisesRegex(ValueError, "pool capacity"):
            PagedStore(self.model, LIMIT)
        db = PagedStore(self.model, 3)
        with self.assertRaisesRegex(ValueError, "overflow"):
            db.rules.reserve(3, LIMIT)
        with self.assertRaisesRegex(ValueError, "outside page table"):
            db._transfer((), 0, 1, ())
        p = db._alloc(1)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            db._transfer(p, 0, 1, (), private=())
        with self.assertRaisesRegex(ValueError, "aliased"):
            db._transfer(p + p, 0, 1, ())
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            PagedStore(self.model, 3, text=db.rules.text.replace("storage.reserve@1", "storage.reserve@2"))
        bad = PagedStore(self.model, 3, text=db.rules.text.replace("%base, %lane", "%base, %page"))
        with self.assertRaisesRegex(ValueError, "illegal page address"):
            Engine(self.model, store=bad).step([Work(bad.open("X"), (3, 4))], [0])
        self.assertEqual(bad.free, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
