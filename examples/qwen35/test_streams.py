# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0017. Real CPU steps and deterministic fault injection at the device boundary."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from iree.compiler import ir
from packed_model import Frame, PackedModel
from paged import PagedStore
from plan import Plan
from rules import MLIR
from streams import Flight, streamed
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots, fail_copy

TEXT = (MLIR / "streams.mlir").read_text()


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.db = PagedStore(self.model, 2)
        self.plan = Plan(streamed(self.model, self.db))
        self.a = self.db.open("A")

    def test_wrong_dependency(self):
        for old, new, why in [
            ("%lease, %read)", "%lease, %lease)", "dependency"),
            ("%writes, %done)", "%writes, %read)", "dependency"),
            ("%pending, %stored)", "%pending, %done)", "dependency"),
            ("%scores, %ready)", "%scores, %pending)", "dependency"),
            ("wait.host", "release", "effect"),
            ('"s1"', '"s3"', "invalid stream"),
        ]:
            with self.subTest(new=new):
                self.assertIn(old, TEXT)
                wrong = TEXT.replace(old, new, 1)
                with self.assertRaises(ValueError):
                    streamed(self.model, self.db, text=wrong)
                verify(wrong, why)

    def test_cycle_rejected_by_mlir(self):
        cycle = TEXT.replace("%lease, %read)", "%lease, %stored)")
        with self.assertRaisesRegex(ir.MLIRError, "dominate|defined"):
            streamed(self.model, self.db, text=cycle)

    def test_actual_stream_binding_and_fifo(self):
        def run(engine):
            p = Plan(engine)
            scores = p.step([Work(p.store.open("B"), (2, 3, 4))], [2])["B"]
            return scores, p.store.snapshot(p.store.view("B"))

        expected, slots = run(Engine(self.model, store=PagedStore(self.model, 2)))
        for lane, mode in [("s1", "event"), ("s0", "fifo")]:
            e = streamed(self.model, PagedStore(self.model, 2), text=TEXT.replace('"s1"', f'"{lane}"'))
            scores, actual = run(e)
            self.assertTrue(torch.equal(scores, expected))
            equal_slots(actual, slots)
            self.assertEqual([row[2] for row in e.history[-1]["dependencies"]], ["caller", mode, mode, "complete"])

    def test_event_owner_generation_and_consumption(self):
        completed = []
        for generation in (1, 2):
            flight = Flight(generation, {"s0": None}, [])
            _, read = flight.enqueue("acquire", "s0", None, object)
            with self.assertRaisesRegex(ValueError, "stale event"):
                flight.enqueue("invoke", "s0", None, object)
            _, done = flight.enqueue("invoke", "s0", read, object)
            _, stored = flight.enqueue("stage", "s0", done, object)
            for invalid in (done, replace(stored), *completed):
                with self.assertRaisesRegex(ValueError, "stale completion"):
                    flight.complete(invalid)
            flight.complete(stored)
            with self.assertRaisesRegex(ValueError, "duplicate completion"):
                flight.complete(stored)
            completed.append(stored)

    def test_missing_host_completion(self):
        with patch.object(Flight, "complete"), self.assertRaisesRegex(ValueError, "missing host"):
            self.plan.step([Work(self.a, (3,))], [0])
        self.assertIs(self.db.view("A"), self.a)
        self.assertEqual(self.db.free, 2)
        self.assertEqual(self.plan.traces[-1]["dependencies"][-1][2], "drained")

    def test_unconfirmed_delta(self):
        frame = Frame.pack(((4,),), (0,), (0,))
        with self.db.acquire([self.a], frame) as batch:
            _, writes = batch.extend()
            (pending,) = batch._prepare(writes)
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                batch.finish(self.a, pending, 1)
        self.assertEqual(self.db.free, 2)
        self.assertIs(self.db.view("A"), self.a)

    def test_cancel_with_readers(self):
        db = self.db
        self.plan.step([Work(self.a, (2, 3))], [1])
        old = db.view("A")
        saved, pin = db.snapshot(old), db.pin(old)
        page = db._pins[pin][0].table[0]
        original = Flight.complete

        def cancel(flight, event):
            new = db.cancel(old)
            with self.assertRaisesRegex(ValueError, "in-flight"):
                db.close(new)
            with self.assertRaisesRegex(ValueError, "insufficient pages"):
                db._alloc(1)
            original(flight, event)

        with patch.object(Flight, "complete", cancel), self.assertRaisesRegex(ValueError, "stale decision"):
            self.plan.step([Work(old, (4,))], [0])
        self.assertFalse(self.plan.engine.history[-1]["published"])
        equal_slots(db.snapshot(db.view("A")), saved)
        db.close(db.view("A"))
        self.assertEqual(db.free, 1)
        db.unpin(pin)
        fresh = db._alloc(1)
        self.assertEqual(fresh[0].number, page.number)
        with self.assertRaisesRegex(ValueError, "stale physical"):
            db._validate(page)
        db._ref(fresh, -1)
        self.assertEqual(db.free, 2)

    def test_fault_after_launch_and_uncertain_drain(self):
        for fault in (
            fail_copy(self.db, "scatter", "fault"),
            patch.object(Flight, "complete", side_effect=RuntimeError("fault")),
        ):
            with fault, self.assertRaisesRegex(RuntimeError, "fault"):
                self.plan.step([Work(self.a, (2,))], [0])
            self.assertIs(self.db.view("A"), self.a)
            self.assertEqual(self.db.free, 2)
            self.assertFalse(self.plan.engine.history[-1]["published"])
        with (
            patch.object(Flight, "complete", side_effect=RuntimeError("completion")),
            patch.object(self.plan.engine._run, "_drain", side_effect=RuntimeError("drain")),
            self.assertRaisesRegex(RuntimeError, "drain"),
        ):
            self.plan.step([Work(self.a, (3,))], [0])
        self.assertTrue(self.db._poisoned and self.db._busy and self.db._quarantine)
        self.assertEqual(self.db.free, 1)
        with self.assertRaisesRegex(ValueError, "completion failed"):
            self.db.snapshot(self.a)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.plan.step([Work(self.a, (3,))], [0])
        self.assertTrue(all(not r["published"] for r in self.plan.engine.history))


if __name__ == "__main__":
    unittest.main(verbosity=2)
