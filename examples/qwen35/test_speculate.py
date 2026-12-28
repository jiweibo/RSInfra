# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0019. Independent distribution checks and real tiny-model branch lifetimes."""

import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from spec_ir import Cursor, Program, Tree, mtp, reject
from speculate import Speculator, masses
from streams import streamed
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots
from transfer import PlacedStore, Route

TEXT = (MLIR / "speculate.mlir").read_text()


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = Program()

    def test_exact_mass(self):
        # Enumerate proposal/acceptance elementary outcomes. On rejection integrate over all corrections.
        for p, q in [
            ((1, 2, 5), (5, 3, 0)),
            ((1, 1, 6), (6, 0, 2)),
            ((0, 8, 0), (4, 0, 4)),
            ((2, 0, 6), (2, 0, 6)),
        ]:
            actual = [Fraction()] * 3
            for x in range(3):
                for u in range(q[x]):
                    if self.program.accept(p[x], q[x], u):
                        actual[x] += Fraction(1, 8)
                    else:
                        residual = [self.program.residual(a, b) for a, b in zip(p, q, strict=True)]
                        for i, w in enumerate(residual):
                            actual[i] += Fraction(w, 8 * sum(residual))
            self.assertEqual(actual, [Fraction(w, 8) for w in p])

    def test_distribution_across_seeds(self):
        p, q = {0: 1, 1: 3, 2: 4}, {0: 5, 1: 3, 2: 0}
        # P(accept) = 1/2, P(x) = (1,3,4)/8. A sampler emitting only q fails by 0.5.
        for seed in (0, 7, 93, 2026):
            draws = Counter()
            proposed = Counter()
            accepted = 0
            for i in range(4096):
                cursor = Cursor(seed, i)
                token = cursor.token(q, "proposal")
                take, out = reject(self.program, cursor, p, q, token)
                draws[out] += 1
                proposed[token] += 1
                accepted += int(take)
            print(seed, [draws[i] for i in range(3)], accepted)
            for i, target in enumerate((0.125, 0.375, 0.5)):
                self.assertLess(abs(draws[i] / 4096 - target), 0.035)
            self.assertLess(abs(accepted / 4096 - 0.5), 0.035)
            self.assertEqual(proposed[2], 0)

    def test_bad_provenance_and_tampered_rules(self):
        c = Cursor(42, 1)
        for p, q, x in [
            ({0: 1}, {0: 2}, 0),
            ({1: 1}, {0: 1}, 1),
            ({1: 1}, {0: -1}, 0),
            ({1: 1}, {0: 1.0}, 0),
            ({0: 1}, {0: 1}, False),
        ]:
            with self.assertRaises(ValueError):
                reject(self.program, c, p, q, x)
        for old, new in [("ult, %draw", "uge, %draw"), ("subi %p", "subi %overlap")]:
            with self.assertRaises(ValueError):
                reject(Program(TEXT.replace(old, new)), c, {1: 4}, {0: 4}, 0)
        self.assertEqual(masses(torch.zeros(6)), dict.fromkeys(range(4), 16384))
        with self.assertRaises(ValueError):
            masses(torch.tensor([0.0, float("nan"), 3.0, 4.0]))

    def test_mlir(self):
        verify(TEXT)
        for old, new, message in [
            ("@score(%target,", "@score(%draft,", "round dependency"),
            ("@choose(%tree, %rows)", "@choose(%rows, %tree)", "round dependency"),
            ("return %receipt", "return %choice", "round receipt"),
            ("ancestors+self", "all", "speculation entry"),
        ]:
            bad = TEXT.replace(old, new)
            with self.assertRaises(ValueError):
                Program(bad)
            verify(bad, message)
        limited = Program(TEXT.replace("rsi.max_depth = 4", "rsi.max_depth = 1"))
        with self.assertRaisesRegex(ValueError, "depth"):
            Tree.line((0, 1)).paths(limited, 2)

    def test_tree_provenance(self):
        tree = mtp(((0, 2, 1), (3, 2, 1)))
        self.assertEqual(tree.paths(self.program, 3), ((1, 0), (2, 0)))
        for bad in [
            replace(tree, parents=(-1, -1, 2, 1)),
            replace(tree, masks=(1, 2, 7, 10)),
            replace(tree, masks=(1, 2, 4, 10)),
            replace(tree, tokens=(1, 1, 0, 0)),
            replace(tree, tokens=(1, 3, 0, 0)),
            Tree.line(()),
            Tree.line((True,)),
        ]:
            with self.assertRaises(ValueError):
                bad.paths(self.program, 3)


def pair(model, async_target=False):
    a, b = (PagedStore(model, 8) for _ in range(2))
    return Session(Plan(Engine(model, store=a))), Session(
        Plan(streamed(model, b) if async_target else Engine(model, store=b))
    )


class RoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.d, self.t = pair(self.model, True)
        self.r = Speculator(self.d, self.t, (2, 3, 4))
        self.first = self.r.base.prediction
        self.wrong = (self.first + 1) % 64
        self.db = self.t.store

    def test_zero_partial_all_and_lost_response(self):
        tree = Tree.line((self.wrong, self.first))
        original = self.db.view("A")
        zero = self.r.run(0, given=tree)
        self.assertIs(self.db.view("A"), original)
        self.assertEqual((zero.accepted, zero.tail), (0, self.first))
        calls = self.model.calls
        self.assertIs(self.r.run(0, given=tree), zero)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.r.run(0, given=Tree.line((self.first,)))
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.r.consume(replace(zero))
        self.assertEqual(self.model.calls, calls)
        self.r.consume(zero)
        with self.assertRaisesRegex(ValueError, "consumed"):
            self.r.consume(zero)
        with self.assertRaisesRegex(ValueError, "invalid round"):
            self.r.run(0, given=tree)
        all_ = self.r.run(1, depth=1)
        self.assertEqual((all_.accepted, all_.kind), (1, "bonus"))
        self.r.consume(all_)
        first = self.r.base.prediction
        probe = self.db.open("test", branch=self.r.base.view)
        next_id = self.t.plan.step([Work(probe, (first,))], [0])["test"].argmax().item()
        expected = self.db.snapshot(self.db.view("test"))
        self.db.close(self.db.view("test"))
        part = self.r.run(2, given=Tree.line((first, (next_id + 1) % 64)))
        self.assertEqual((part.accepted, part.tail, part.kind), (1, next_id, "correction"))
        equal_slots(self.db.snapshot(self.db.view("A")), expected)
        self.r.consume(part)
        self.assertEqual(self.r.base.cuts, (3, 1, 1, 1, 1, 1))
        self.assertTrue(all(h["dependencies"][-1][2] == "complete" for h in self.t.engine.history))

    def test_mtp_branches_and_cleanup(self):
        heads = [[0] * 64, [0] * 64]
        heads[0][self.wrong], heads[0][self.first] = 2, 1
        result = self.r.run(0, given=mtp(heads))
        self.assertEqual(result.path, (self.first, 0))
        self.assertGreaterEqual(result.accepted, 1)
        self.r.consume(result)
        self.db.close(self.db.view("A"))
        self.assertEqual((self.db.free, self.d.store.free), (8, 8))
        self.assertFalse(self.t.ledger or self.db._busy)

    def test_reject_stale_and_pd(self):
        with self.assertRaises(ValueError):
            Speculator(self.d, self.d, (1,))
        model = PackedModel(*tiny(), lora=True)
        pd = Session(Plan(Engine(model, store=PlacedStore(model, 4, Route(), "prefill"))))
        with self.assertRaisesRegex(ValueError, "local caches"):
            Speculator(self.d, pd, (1,))
        receipt = self.r.run(0, given=Tree.line((self.first,)))
        self.db.cancel(self.db.view("A"))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.r.consume(receipt)

    def test_generated_sample_recovery(self):
        with self.assertRaisesRegex(ValueError, "generated"):
            self.r.run(0, sample=True, given=Tree.line((self.first,)))
        receipt = self.r.run(0, sample=True)
        self.assertEqual((receipt.accepted, receipt.kind), (1, "bonus"))
        replay = self.r.run(0, sample=True)
        self.assertIs(receipt, replay)
        self.r.consume(receipt)
        self.assertEqual(self.r.base.tokens, (2, 3, 4, *receipt.path, receipt.tail))
        self.assertEqual(self.d.store.free, 8)

    def test_forged_sample_cannot_publish(self):
        before = self.r.base.view
        decide = self.r.choose

        def forge(tree, rows):
            path, take, tail, after = decide(tree, rows)
            return path, take, (tail + 1) % 64, after

        with patch.object(self.r, "choose", forge), self.assertRaisesRegex(ValueError, "wrong sampling"):
            self.r.run(0, sample=True)
        self.assertIs(self.db.view("A"), before)
        self.assertEqual(self.db.free, 7)

    def test_branch_failure_no_retry(self):
        snapshot = self.db.snapshot(self.r.base.view)
        with (
            patch.object(self.t.rules, "compare", return_value=(1, True)),
            self.assertRaisesRegex(ValueError, "greedy decision"),
        ):
            self.r.run(0, given=Tree.line((self.wrong,)))
        equal_slots(snapshot, self.db.snapshot(self.r.base.view))
        self.assertEqual(self.db.free, 7)
        self.assertFalse(self.t.pending or self.t.scheduler.waiting)
        with self.assertRaisesRegex(ValueError, "stale round"):
            self.r.run(0)


if __name__ == "__main__":
    unittest.main()
