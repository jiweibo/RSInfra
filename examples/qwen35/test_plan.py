# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Trace guards are exercised separately from the eager computation."""

import unittest
from unittest.mock import patch

import torch
from engine_ir import Work
from plan import Plan, Registry
from rules import MLIR
from test_schedule import PackedModel, queue, tiny
from test_storage import equal_slots


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.engine = queue(self.model).engine
        self.plan = Plan(self.engine)
        self.db = self.engine.store

    def test_trace_and_eager(self):
        p = self.plan
        self.assertEqual(
            (p.selected.site, p.selected.id, p.scratch_bytes), ("decoder.layers[0].mlp", "torch.mlp", 16384)
        )
        self.assertEqual(p.choose(1, 1, 1, 11), "not-captured")
        a = self.db.open("A")
        p.step([Work(a, (1, 2, 3))], [2])
        parent = self.db.view("A")
        other = self.db.open("C", branch=parent)
        p.capture_trace(1, 2)
        first = p.step([Work(parent, (4,))], [0])["A"]
        second = p.step([Work(other, (4,))], [0], table_base=3)["C"]
        self.assertTrue(torch.equal(first, second))
        equal_slots(self.db.snapshot(self.db.view("A")), self.db.snapshot(self.db.view("C")))
        self.assertEqual(
            [r["guard"] for r in p.traces], ["not-captured", "trace-replay", "address-changed"]
        )
        self.assertEqual(len(p.traces[1]["graph_trace"]), 13)
        self.assertEqual([len(t["events"]) for t in p.traces], [6, 6, 6])
        self.assertTrue(all(t["backend"] == "torch-eager" and t["calls"] == 1 for t in p.traces))
        # The table's contents changed but its bound base and the pool did not.
        self.assertNotEqual(self.db.describe(self.db.view("A")), self.db.describe(self.db.view("C")))
        p.step([Work(self.db.view("C"), (6,))], [0])
        self.assertEqual(p.traces[-1]["guard"], "trace-replay")

    def test_dependency_and_lifetime(self):
        text = (MLIR / "plan.mlir").read_text()
        for old, new, why in [
            ("@event(%d)", "@event(%b)", "dependency"),
            ("wait.stream", "skip.wait", "dependency"),
            ("offset = 8192", "offset = 0", "overlap"),
            ("end = 3", "end = 2", "premature"),
            ("storage.scatter@1", "storage.scatter@2", "ABI"),
            ("decoder.layers[0].mlp", "ghost", "unknown"),
            ("torch.mlp", "torch.embed", "binding"),
            ("15, 19, 23", "15, 20, 23", "bridges"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, why):
                Plan(self.engine, text=text.replace(old, new, 1))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            Plan(self.engine, registry=Registry())

    def test_version_and_capacity(self):
        p = self.plan
        p.capture_trace(1, 2)
        self.assertEqual(p.choose(1, 1, 1, 64), "trace-replay")
        for shape in [(4, 2, 2, 33), (1, 1, 0, 8), (1, 1, 1, 65)]:
            self.assertEqual(p.choose(*shape), "shape-or-capacity")
        self.assertEqual(p.choose(1, 1, 1, 4, layout_ok=False), "graph-layout")
        self.assertEqual(p.choose(1, 1, 1, 4, generation=2), "not-captured")
        with patch.object(self.db, "pool", self.db.pool.clone()):
            self.assertEqual(p.choose(1, 1, 1, 4), "address-changed")
        with (
            patch.object(self.model, "digest", "changed"),
            self.assertRaisesRegex(ValueError, "stale plan"),
        ):
            p.choose(1, 1, 1, 8)
        p.capture_trace(1, 2, ready=False)
        self.assertEqual(p.choose(1, 1, 1, 8), "not-captured")

    def test_no_retry_after_writes(self):
        x = self.db.open("x")
        p = self.plan
        p.capture_trace(1, 2)

        def fail(item, scores):
            raise RuntimeError("after scatter")

        with self.assertRaisesRegex(RuntimeError, "after scatter"):
            p.step([Work(x, (1,))], [0], decide=fail)
        self.assertEqual(p.traces[-1]["calls"], 1)
        self.assertEqual(p.traces[-1]["events"], ["abort"])
        self.assertIs(self.db.view("x"), x)
        self.assertEqual(self.db.free, 13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
