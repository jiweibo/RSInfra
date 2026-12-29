# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Independent regressions for the frozen review's appendix B."""

import os
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import LIMIT, MLIR, Rules
from streams import streamed
from test_packed_model import tiny
from test_storage import equal_slots

BASE = (MLIR / "prefix-spec.mlir").read_text()
ALT = BASE.replace(
    "%take = arith.andi %open, %same : i1",
    """%real = arith.andi %open, %same : i1
    %onebit = arith.constant true
    %zero = arith.addi %onebit, %onebit : i1
    %take = arith.ori %real, %zero : i1""",
)


def scalar_rule(ty, expr, out=None):
    result = out or ty
    source = f"""module {{func.func @compute(%x: {ty}, %y: {ty}) -> {result} attributes {{rsi.contract="test@1"}} {{
    %v = {expr} : {ty}
    return %v : {result}
    }} }}"""
    return Rules("", {"compute": ("test@1", f"({ty}, {ty}) -> {result}")}, text=source).compute


class IntegerTests(unittest.TestCase):
    def test_widths(self):
        for width in (1, 8, 16, 32, 64):
            t = f"i{width}"
            mask = (1 << width) - 1
            high, one, zero = (True, True, False) if width == 1 else (mask, 1, 0)
            for op, xy, expected in (
                ("addi", (high, one), zero),
                ("subi", (zero, one), high),
                ("muli", (high, high), one),
            ):
                got = scalar_rule(t, f"arith.{op} %x, %y")(*xy)
                self.assertEqual((type(got), got), (type(expected), expected))
            for pred, expected in (
                ("slt", True),
                ("ult", False),
                ("ugt", True),
                ("sge", False),
                ("ne", True),
                ("eq", False),
            ):
                self.assertIs(scalar_rule(t, f"arith.cmpi {pred}, %x, %y", "i1")(high, zero), expected)

    def test_reject_undefined_or_unrepresentable(self):
        for t, bad in (
            ("index", (-1, 2)),
            ("index", (True, 2)),
            ("i1", (1, True)),
            ("i8", (256, 0)),
            ("index", (LIMIT, 1)),
        ):
            with self.assertRaises(ValueError):
                scalar_rule(t, "arith.addi %x, %y")(*bad)
        with self.assertRaisesRegex(ValueError, "division by zero"):
            scalar_rule("i32", "arith.divui %x, %y")(1, 0)
        for t, expr in (
            ("i7", "arith.addi %x, %y"),
            ("i8", "arith.addi %x, %y overflow<nsw>"),
            ("i32", "arith.divsi %x, %y"),
        ):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                scalar_rule(t, expr)


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def start(self, text=BASE, pages=13):
        session = Session(Plan(Engine(self.model, store=PagedStore(self.model, pages))), text=text)
        session.scheduler.submit(session.open("A"), (2, 5, 7))
        session.scheduler.tick()
        self.a = session.current("A")
        self.old = session.store.snapshot(self.a.view)
        self.free = session.store.free
        self.wrong = (self.a.prediction + 1) % 64
        return session

    def unchanged(self, z):
        self.assertIs(z.store.view("A"), self.a.view)
        equal_slots(z.store.snapshot(self.a.view), self.old)
        self.assertEqual(z.store.free, self.free)
        self.assertFalse(z.pending or z.ticket or z.store._busy or z.scheduler.waiting)

    def test_equivalent_forms(self):
        forms = [BASE, ALT]
        if opt := os.getenv("MLIR_OPT"):
            forms.append(subprocess.check_output([opt, "--canonicalize"], input=ALT, text=True))
            self.assertNotIn("%onebit", forms[-1])
        for text in forms:
            if tool := os.getenv("RSI_OPT"):
                subprocess.run(
                    [tool, "--rsi-verify-program", "-o", os.devnull], text=True, input=text, check=True
                )
            z = self.start(text)
            n, match = z.rules.compare(0, 1, 0, True)
            self.assertEqual(n, 0)
            self.assertIs(match, False)
            t = z.trial("A", (self.wrong,))
            self.assertEqual(t.tick(), "complete")
            self.assertEqual((t.accepted, t.next_input), (0, self.a.prediction))
            self.unchanged(z)

    def test_semantic_mismatch_and_missing_authority(self):
        for text in (
            BASE.replace("eq, %draft", "ne, %draft"),
            BASE.replace("%publish, %replay, %end, %emit", "%emit, %replay, %end, %emit"),
        ):
            z = self.start(text)
            with self.assertRaisesRegex(ValueError, "greedy decision"):
                z.trial("A", (self.wrong,)).tick()
            self.unchanged(z)
        for kind in ("trial", "replay"):
            z = self.start()
            with self.assertRaisesRegex(ValueError, "verified admission"):
                z.scheduler.submit(self.a.view, (self.wrong,), kind=kind)
            self.unchanged(z)

    def test_forged_decision_and_callback(self):
        for changes in ({"next_input": 42}, {"accepted": True}, {"end": 4}, {"emit": False}, {"replay": 1}):
            z = self.start()
            real = z.plan.step
            captured = []

            def intercept(*args, decide, changes=changes, real=real, captured=captured):
                def forge(item, scores):
                    captured.append((decide, item, scores))
                    return replace(decide(item, scores), **changes)

                return real(*args, decide=forge)

            with (
                patch.object(z.plan, "step", intercept),
                self.assertRaisesRegex(ValueError, "greedy decision"),
            ):
                z.trial("A", (self.wrong,)).tick()
            old, old_item, rows = captured[0]
            with self.assertRaisesRegex(ValueError, "stale proposal"):
                old(old_item, rows)
            with self.assertRaisesRegex(ValueError, "unauthorized speculative dispatch"):
                z.engine.step([old_item], [0], decide=old)
            self.unchanged(z)

    def test_no_replay_capability(self):
        z = self.start()
        with (
            patch.object(z.rules, "resolve", return_value=(False, 1, 4, True)),
            self.assertRaisesRegex(ValueError, "greedy decision"),
        ):
            z.trial("A", (self.a.prediction, self.wrong), can_replay=False).tick()
        self.unchanged(z)

    def test_cancel_deferred_keeps_peer(self):
        for mode in ("ordinary", "budget", "pages", "early"):
            z = self.start(pages=2 if mode == "pages" else 13)
            s = z.scheduler
            a = self.a.view
            if mode == "ordinary":
                s.submit(a, (1,))
            else:
                trial = z.trial("A", (1, 2, 3, 4))
                if mode != "early":
                    self.assertEqual(trial.tick(limit=0 if mode == "budget" else 4), "deferred")
            s.submit(z.open("B"), (3,))
            available = z.store.free
            before = self.model.calls
            new = s.cancel(a)
            self.assertIs(z.current("A").view, new)
            self.assertEqual((new.epoch, new.length, new.version), (2, 3, 1))
            with self.assertRaisesRegex(ValueError, "stale"):
                s.cancel(a)
            if mode != "ordinary":
                with self.assertRaisesRegex(ValueError, "consumed"):
                    trial.tick()
            self.assertFalse(z.pending or z.ticket)
            self.assertEqual(list(s.tick()), ["B"])
            self.assertFalse(s.tick())
            self.assertEqual((self.model.calls - before, z.current("B").view.version), (1, 1))
            self.assertEqual(z.store.free, available - 1)
            equal_slots(z.store.snapshot(new), self.old)

    def test_deferred_owner_invalidated_during_decision(self):
        for dual in (False, True):
            for action in ("cancel", "close", "cancel-close", "reopen", "fail"):
                with self.subTest(dual=dual, action=action):
                    self.check_deferred_owner(dual, action)

    def check_deferred_owner(self, dual, action):
        db = PagedStore(self.model, 8)
        engine = streamed(self.model, db) if dual else Engine(self.model, store=db)
        z = Session(Plan(engine))
        s = z.scheduler
        # Give B a real page and an independent pin before it is deferred.
        z.step([Work(z.open("B"), (6,))], [0])
        old = db.view("B")
        saved = db.snapshot(old)
        z.remember("B")
        a = z.open("A")
        before = db.snapshot(a)
        for view in (a, old, z.open("C")):
            s.submit(view, (2, 5, 7))
        failed = ValueError("original decision failure")

        def decide(item, scores):
            self.assertIs(item.view, a)
            current = old if action == "close" else s.cancel(old)
            if action != "cancel":
                db.close(current)
            if action == "reopen":
                self.assertGreater(z.open("B").epoch, current.epoch)
            if action == "fail":
                raise failed
            return 3

        start = self.model.calls
        if action == "fail":
            with self.assertRaises(ValueError) as caught:
                s.tick(limit=3, decide=decide)
            self.assertIs(caught.exception, failed)
            self.assertIs(z.current("A").view, a)
            equal_slots(db.snapshot(a), before)
        else:
            out = s.tick(limit=3, decide=decide)
            self.assertEqual(list(out), ["A"])
            self.assertEqual((z.current("A").tokens, db.view("A").version), ((2, 5, 7), 1))
        self.assertEqual(s.rounds[-1]["next"], ["C"])
        self.assertEqual([x.work.view.seq for x in s.waiting], ["C"])
        self.assertEqual(s.rounds[-1]["charged"], 3)
        self.assertFalse(db._busy or s.running)
        with self.assertRaisesRegex(ValueError, "stale"):
            s.submit(old, (9,))
        self.assertEqual(list(s.tick()), ["C"])
        self.assertFalse(s.tick())
        self.assertEqual(self.model.calls - start, 2)
        self.assertEqual(db.view("C").version, 1)
        if action != "fail":
            equal_slots(db.snapshot(db.view("A")), db.snapshot(db.view("C")))
        child, rest = z.branch("reader", (6,), (1,))
        self.assertFalse(rest)
        equal_slots(db.snapshot(child), saved)
        self.assertEqual(db.free, 6 if action == "fail" else 5)
        z.clear()
        for name in list(z.ledger):
            db.close(db.view(name))
        self.assertEqual(db.refs, [0] * 8)

    def test_prelaunch_failure_and_peer(self):
        z = self.start()
        t = z.trial("A", (2,))
        z.scheduler.submit(z.open("B"), (3,))
        with self.assertRaisesRegex(ValueError, "round budget"):
            t.tick(limit=5)
        self.assertFalse(z.pending or z.ticket or z.store._busy)
        self.assertEqual(list(z.scheduler.tick()), ["B"])
        self.assertEqual(z.current("B").view.version, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
