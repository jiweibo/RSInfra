# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Exact-prefix and greedy speculative state transitions, including safe negative cases."""

import unittest
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from plan import Plan
from prefix_spec import Session
from test_schedule import PackedModel, queue, tiny
from test_storage import equal_slots, fail_copy


class PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.session = Session(Plan(queue(self.model, 24).engine))
        self.s = self.session.scheduler
        self.db = self.session.store
        self.s.submit(self.session.open("A"), (1, 2, 3))
        self.s.tick()
        self.session.remember("A")
        self.s.submit(self.db.view("A"), (4, 5))
        self.s.tick()
        self.session.remember("A")
        self.a = self.db.view("A")
        self.saved = self.db.snapshot(self.a)

    def test_exact_and_longest(self):
        hit, rest = self.session.branch("C", (1, 2, 3, 4, 5, 6), (3, 2, 1))
        self.assertEqual((hit.length, rest), (5, (6,)))
        short, rest = self.session.branch("S", (1, 2, 3, 7, 8), (3, 2))
        self.assertEqual((short.length, rest), (3, (7, 8)))
        miss, rest = self.session.branch("M", (1, 2, 3, 4, 5), (5,))
        self.assertEqual((miss.length, len(rest)), (0, 5))
        self.session.clear()
        self.s.submit(hit, (6,))
        self.s.tick()
        equal_slots(self.db.snapshot(self.a), self.saved)
        self.assertEqual(self.db.view("C").length, 6)
        self.assertFalse(self.db._pins)

    def test_cold_and_cached_token_domain(self):
        z, db = self.session, self.db
        z.step([Work(z.open("one"), (1,))], [0])
        pin = z.remember("one")
        refs, entries, owners = db.refs.copy(), dict(z.entries), dict(z.ledger)
        snapshot = db.snapshot(db.view("one"))
        for ids in ((True,), (1.0,), (1, False), (1, -1), (1, self.model.c.vocab_size), (1,) * 129):
            cuts = (1,) if len(ids) == 1 else (1, len(ids) - 1)
            with self.subTest(ids=ids):
                cold = Engine(self.model)
                calls = self.model.calls
                with self.assertRaises(ValueError):
                    cold.step([Work(cold.store.open("cold"), ids)], [0])
                with patch.object(z.rules, "compatible", side_effect=AssertionError("lookup too early")):
                    with self.assertRaises(ValueError):
                        z.lookup(ids, cuts)
                    with self.assertRaises(ValueError):
                        z.branch("bad", ids, cuts)
                self.assertEqual(self.model.calls, calls)
                self.assertEqual((db.refs, z.entries, z.ledger), (refs, entries, owners))
                self.assertIs(z.lookup((1,), (1,))[1], pin)
        view, rest = z.branch("reader", iter((1, 2)), (1, 1))
        self.assertEqual((view.length, rest), (1, (2,)))
        equal_slots(db.snapshot(view), snapshot)
        db.close(view)
        self.assertEqual(db.refs, refs)

    def test_reserved_token_after_compatible_prefix(self):
        c, weights = tiny()
        c.blocked_tokens = (6,)
        z = Session(Plan(queue(PackedModel(c, weights)).engine))
        z.step([Work(z.open("P"), (1,))], [0])
        pin = z.remember("P")
        with self.assertRaisesRegex(ValueError, "text tokens"):
            z.branch("bad", (1, 6), (1, 1))
        with self.assertRaisesRegex(ValueError, "text tokens"):
            z.step([Work(z.open("cold"), (1, 6))], [1])
        self.assertIs(z.lookup((1,), (1,))[1], pin)
        self.assertNotIn("bad", z.ledger)
        self.assertEqual(z.current("cold").tokens, ())

    def test_identity_and_kv_only_miss(self):
        identity = self.session.identity()
        for i in range(len(identity)):
            altered = (*identity[:i], object(), *identity[i + 1 :])
            with patch.object(self.session, "identity", return_value=altered):
                self.assertIsNone(self.session.lookup((1, 2, 3), (3,)))
        self.assertFalse(self.session.rules.longer(5, 5, 0, False, True, True))
        self.assertFalse(self.session.rules.longer(5, 5, 0, True, True, False))
        pin, _ = next(iter(self.session.entries.values()))
        image, size = self.db._pins[pin]
        with patch.dict(self.db._pins, {pin: (type(image)(image.table, (None,) * len(image.fixed)), size)}):
            self.assertIsNone(self.session.lookup((1, 2, 3), (3,)))
        with self.assertRaisesRegex(ValueError, "invalid cuts"):
            self.session.lookup((1, 2), (1,))

    def test_reused_work_cannot_rename_a_cached_prefix(self):
        ids, other = (2, 5, 7), (1, 4, 8)
        z = self.session
        work = [Work(z.open("P"), ids)]

        def reuse(item, scores):
            work[0] = Work(item.view, other)
            return 3

        actual = z.step(work, [2], decide=reuse)["P"]
        h = z.current("P")
        self.assertEqual((h.tokens, h.cuts, h.view.length), (ids, (3,), 3))
        z.remember("P")
        self.assertIsNone(z.lookup(other, (3,)))
        child, rest = z.branch("child", ids, (3,))
        self.assertFalse(rest)
        # Independent continuous Store, without Session, prefix lookup or callback.
        ref = Engine(self.model)
        expected = ref.step([Work(ref.store.open("ref"), ids)], [2])["ref"]
        self.assertTrue(torch.equal(actual, expected))
        start = ref.store.snapshot(ref.store.view("ref"))
        equal_slots(self.db.snapshot(child), start)
        actual = z.step([Work(child, (7,))], [0])["child"]
        expected = ref.step([Work(ref.store.view("ref"), (7,))], [0])["ref"]
        self.assertTrue(torch.equal(actual, expected))
        equal_slots(self.db.snapshot(self.db.view("child")), ref.store.snapshot(ref.store.view("ref")))
        equal_slots(self.db.snapshot(h.view), start)

    def test_reused_readouts_cannot_authorize_wrong_draft(self):
        z = self.session
        rows = [0, 2]

        def reorder(item, scores):
            rows.reverse()
            return 3

        scores = z.step([Work(z.open("P"), (2, 5, 7))], rows, decide=reorder)["P"]
        first, last = scores.argmax(-1).tolist()
        self.assertNotEqual(first, last)
        before = z.current("P")
        self.assertEqual(before.prediction, last)
        trial = z.trial("P", (first,))
        self.assertEqual(trial.tick(), "complete")
        self.assertEqual((trial.accepted, trial.next_input), (0, last))
        self.assertIs(z.current("P").view, before.view)

    def test_one_shot_inputs_and_ordered_readouts(self):
        z = self.session
        for i, rows in enumerate(((), (0,), (3, 2, 2, 0), (0, 3, 1, 2))):
            a, b = f"P{i}", f"Q{i}"
            tokens = [2, 5, 7]
            work = [Work(z.open(a), tokens), Work(z.open(b), (8,))]

            def recycle(item, scores, tokens=tokens, work=work):
                tokens.clear()
                work.clear()
                return len(item.tokens)

            out = z.step(iter(work), iter(rows), decide=recycle)
            for name, ids, offset in ((a, (2, 5, 7), 0), (b, (8,), 3)):
                ref = Engine(self.model)
                full = ref.step([Work(ref.store.open(name), ids)], range(len(ids)))[name]
                selected = [r - offset for r in rows if offset <= r < offset + len(ids)]
                self.assertTrue(torch.equal(out[name], full[selected]))
                last = full[-1].argmax().item() if len(ids) - 1 in selected else None
                h = z.current(name)
                self.assertEqual((h.tokens, h.cuts, h.prediction), (ids, (len(ids),), last))
                equal_slots(self.db.snapshot(h.view), ref.store.snapshot(ref.store.view(name)))

    def test_zero_partial_all(self):
        first = self.session.current("A").prediction
        wrong = (first + 1) % 64
        trial = self.session.trial("A", (wrong, first))
        self.assertEqual(trial.tick(), "complete")
        self.assertEqual((trial.accepted, trial.next_input), (0, first))
        self.assertIs(self.db.view("A"), self.a)
        # Get an independent first continuation from a branch without modifying the parent.
        view, _ = self.session.branch("B", (1, 2, 3, 4, 5), (3, 2))
        scores = self.session.step([Work(view, (first,))], [0])
        second = scores["B"].argmax().item()
        trial = self.session.trial("A", (first, (second + 1) % 64, 0, 0))
        self.assertEqual(trial.tick(limit=2), "deferred")
        self.assertEqual(trial.tick(), "replay")
        self.assertIsNone(trial.next_input)
        equal_slots(self.db.snapshot(self.a), self.saved)
        self.assertEqual(trial.tick(), "complete")
        self.assertEqual((trial.accepted, trial.next_input), (1, second))
        equal_slots(self.db.snapshot(self.db.view("A")), self.db.snapshot(self.db.view("B")))
        with self.assertRaisesRegex(ValueError, "consumed trial"):
            trial.tick()
        trial = self.session.trial("A", (second,))
        self.assertEqual(trial.tick(), "complete")
        self.assertEqual(trial.accepted, 1)
        self.assertEqual(self.db.view("A").length, 7)
        self.assertEqual(trial.next_input, trial.scores[-1].argmax().item())

    def test_cancel_and_reject(self):
        first = self.session.current("A").prediction
        trial = self.session.trial("A", (first,))
        self.assertEqual(trial.tick(cancel=True), "cancelled")
        self.assertIsNone(trial.next_input)
        a = self.db.view("A")
        equal_slots(self.db.snapshot(a), self.saved)
        self.assertEqual(a.epoch, 2)
        view, _ = self.session.branch("D", (1, 2, 3, 4, 5), (3, 2))
        second = self.session.step([Work(view, (first,))], [0])["D"].argmax().item()
        trial = self.session.trial("A", (first, (second + 1) % 64), can_replay=False)
        self.assertEqual(trial.tick(), "rejected")
        self.assertIsNone(trial.next_input)
        self.assertIs(self.db.view("A"), a)
        trial = self.session.trial("A", (first, (second + 1) % 64))
        self.assertEqual(trial.tick(), "replay")
        self.assertEqual(trial.tick(cancel=True), "cancelled")
        self.assertIsNone(trial.next_input)
        equal_slots(self.db.snapshot(self.db.view("A")), self.saved)

    def test_fifo_eviction_keeps_readers_alive(self):
        view, _ = self.session.branch("reader", (1, 2, 3), (3,))
        old = self.db.snapshot(view)
        self.s.submit(self.a, (6,))
        self.s.tick()
        self.session.remember("A")
        self.assertEqual(len(self.session.entries), 2)
        self.assertIsNone(self.session.lookup((1, 2, 3), (3,)))
        equal_slots(self.db.snapshot(view), old)
        self.assertEqual(self.db.view("reader").length, 3)

    def test_mlir_version_and_invalid_proposal(self):
        text = self.session.rules.text.replace("spec.compare@1", "spec.compare@2")
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            Session(self.session.plan, text=text)
        with self.assertRaisesRegex(ValueError, "invalid input"):
            self.session.trial("A", ())
        with self.assertRaisesRegex(ValueError, "exceeds budget"):
            self.session.trial("A", (1,) * 5)
        self.assertIsNone(self.session.pending)
        trial = self.session.trial("A", (1, 2))
        self.db.cancel(self.a)
        with self.assertRaisesRegex(ValueError, "stale history"):
            trial.tick()
        equal_slots(self.db.snapshot(self.db.view("A")), self.saved)

    def test_failure_and_missing_readout(self):
        self.s.submit(self.session.open("D"), (4, 5), read=False)
        self.s.tick()
        with self.assertRaisesRegex(ValueError, "previous prediction"):
            self.session.trial("D", (1,))
        trial = self.session.trial("A", (2, 3))
        with (
            fail_copy(self.db, "scatter", "storage failure"),
            self.assertRaisesRegex(RuntimeError, "storage failure"),
        ):
            trial.tick()
        self.assertEqual(trial.phase, "failed")
        self.assertIsNone(trial.next_input)
        equal_slots(self.db.snapshot(self.a), self.saved)
        self.assertFalse(self.db._busy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
