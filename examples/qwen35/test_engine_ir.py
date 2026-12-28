# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Drive a real 24-layer reduced model through the MLIR step without external weights."""

import unittest
from dataclasses import replace

import torch
from engine_ir import PROGRAM, Engine, Work
from packed_model import PackedModel
from run_engine import generate
from test_packed_model import tiny


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.engine = Engine(self.model)
        self.db = self.engine.store
        self.a = self.db.open("A")
        self.b = self.db.open("B")

    def same(self, a, b):
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            self.assertTrue(torch.equal(x, y), f"slot {j}")

    def test_ticket_misuse(self):
        for old, new, why in [
            ("engine.step@1", "engine.step@2", "step ABI"),
            ("qwen35.packed_extend@1", "older", "model entry"),
            ("@stage(%writes)", "@stage(%lease)", "ticket flow"),
            ("%scores, %ready)", "%scores, %work)", "ticket flow"),
            ("return %result", "return %work", "one resolution"),
            ("host.pack", "host.finish", "host import"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, why):
                Engine(self.model, PROGRAM.read_text().replace(old, new))

    def test_changing_only_mlir_changes_publication(self):
        discard = Engine(self.model, PROGRAM.read_text().replace("host.finish", "host.discard"))
        a = discard.store.open("A")
        self.assertFalse(discard.step([Work(a, (3, 5, 7))], [2]))
        self.assertIs(discard.store.view("A"), a)
        self.assertEqual(discard.history[0]["calls"], 1)
        self.assertIn("A", self.engine.step([Work(self.a, (3, 5, 7))], [2]))
        self.assertEqual(self.db.view("A").length, 3)
        self.assertNotEqual(self.engine.digest, discard.digest)

    def test_fail_before_dispatch(self):
        for items, rows, why in [
            ([Work(self.a, (1,)), Work(self.a, (2,))], [1], "overlapping"),
            ([Work(replace(self.a, version=8), (1,))], [0], "stale"),
            ([Work(self.b, (1,))], [-1], "readout"),
        ]:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                self.engine.step(items, rows)
            self.assertEqual(self.engine.history[-1]["calls"], 0)

    def test_mixed_isolation_under_peer_changes(self):
        # Changing B's entire history and token cannot alter A in any layer.
        self.engine.step([Work(self.a, tuple(range(8)))], [])
        self.engine.step([Work(self.b, tuple(range(32)))], [31])
        a = self.db.view("A")
        child = self.db.open("copy", branch=a)
        other = self.db.open("other")
        self.engine.step([Work(other, (13,) * 32)], [])
        one = self.engine.step([Work(a, (1, 2, 3)), Work(self.db.view("B"), (9,))], [2, 3])
        two = self.engine.step([Work(self.db.view("other"), (12,)), Work(child, (1, 2, 3))], [3, 0])
        self.assertTrue(torch.equal(one["A"], two["copy"]))
        self.same(self.db.snapshot(self.db.view("A")), self.db.snapshot(self.db.view("copy")))
        self.assertFalse(torch.equal(one["B"], two["other"]))
        first, second = self.engine.history[-2:]
        self.assertEqual(first["frame"]["segments"], (0, 3, 4))
        self.assertEqual(second["frame"]["positions"], (32, 8, 9, 10))
        for record in (first, second):
            self.assertEqual(record["calls"], 1)
            self.assertEqual(len(record["sites"]), 101)
            self.assertEqual([x for site, x, _ in record["sites"] if site.endswith(".mlp")], [(4, 32)] * 24)
            self.assertEqual(len(record["updates"]), 48)

    def test_failed_decision_and_cancel(self):
        items = [Work(self.a, (3, 4, 5)), Work(self.b, (9,))]

        def decide(item, scores):
            if item.view is self.b:
                self.db.cancel(self.b)
                return None
            return 3

        with self.assertRaisesRegex(ValueError, "exact prefix"):
            self.engine.step(items, [2, 3], decide=lambda item, scores: 2)
        self.assertIs(self.db.view("A"), self.a)
        self.assertIs(self.db.view("B"), self.b)
        result = self.engine.step(items, [2, 3], decide=decide)
        self.assertEqual(list(result), ["A"])
        self.assertEqual((self.db.view("A").length, self.db.view("B").length), (3, 0))
        self.assertEqual(self.db.view("B").epoch, 2)
        self.engine.step([Work(self.db.view("B"), (9,))], [])
        self.assertEqual(self.db.view("B").length, 1)

    def test_greedy_schedule(self):
        inputs = [(1, 2, 3), (4, 5)]
        results = generate(self.engine, inputs, 3, 2, set())
        self.assertEqual(
            [s["frame"]["segments"] for s in self.engine.history],
            [(0, 2), (0, 1), (0, 1, 3), (0, 1, 2), (0, 1)],
        )
        self.assertEqual(self.engine.history[0]["frame"]["readouts"], ())
        for i, ids in enumerate(inputs):
            expected = generate(Engine(self.model), [ids], 3, 2, set())
            self.assertEqual(results[str(i)], expected["0"])
        short = generate(Engine(self.model), inputs, 3, 2, {results["0"][0]})
        self.assertEqual(len(short["0"]), 1)
        self.assertTrue(short["1"])

    def test_reentrant_step_rejected(self):
        def nested(item, scores):
            self.engine.step([Work(self.b, (2,))], [0])

        with self.assertRaisesRegex(ValueError, "reentrant"):
            self.engine.step([Work(self.a, (1,))], [0], decide=nested)
        self.assertIs(self.db.view("A"), self.a)
        self.engine.step([Work(self.a, (1,))], [0])
        self.assertEqual(self.db.view("A").length, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
