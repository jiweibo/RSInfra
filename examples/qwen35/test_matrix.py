# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Independent single-fault probes. Every handoff starts with fresh endpoints."""

import unittest

import torch
from cuda_plan import CudaPlan
from engine_ir import Engine, Work
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots
from transfer import PlacedStore, Receiver, Route, Sender, pack, unpack
from verify_matrix import (
    decode_recipe,
    guard_cases,
    install,
    policy,
    record,
    static_image,
)


class OracleTests(unittest.TestCase):
    def test_policy_and_mutants(self):
        rules = policy()
        for old, new in [
            ("%semantic, %complete", "%complete, %complete"),
            ("%permit, %live", "%live, %live"),
            ("%write, %resolved", "%write, %write"),
            ("%address, %version", "%address, %address"),
            ("%valid, %direct", "%valid, %local"),
        ]:
            self.assertIn(old, rules.text)
            with self.assertRaisesRegex(AssertionError, "unsafe composition"):
                policy(rules.text.replace(old, new))
        verify(rules.text)


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny(), lora=True)

    def setUp(self):
        self.route = Route()
        self.pdb = PlacedStore(self.model, 8, self.route, "prefill")
        self.db = PlacedStore(self.model, 8, self.route, "decode")
        self.src = Session(Plan(Engine(self.model, store=self.pdb)))
        self.plan = CudaPlan(Engine(self.model, store=self.db), recipe=decode_recipe(self.db))
        self.dst = Session(self.plan)
        self.a, self.b = install(self.pdb, "red"), install(self.db, "red")
        self.src.step([Work(self.src.open("A", adapter=self.a), (1, 2, 3))], [2])
        self.old = self.pdb.view("A")
        self.sender = Sender(self.src, self.db.instance)
        self.sink = Receiver(self.dst, self.b, self.pdb.instance)

    def handoff(self):
        return self.route.move("A", self.sender, self.sink)

    def test_same_bytes_different_epoch(self):
        new = install(self.pdb, "red", 2)
        self.assertTrue(torch.equal(self.pdb.resolve(new), self.pdb.resolve(self.a)))
        pin = self.src.remember("A")
        self.assertIsNone(self.src.lookup((1, 2, 3), (3,), adapter=new))
        with self.assertRaisesRegex(ValueError, "prefix weights"):
            self.pdb.open("B", pin=pin, adapter=new)
        self.assertNotIn("B", self.pdb._current)

    def test_complete_kv_still_missing_recurrence(self):
        header, values = unpack(self.sender.freeze("A"))
        del values["layer0.recurrent"]
        with self.assertRaisesRegex(ValueError, "incomplete snapshot"):
            self.sink.prepare(pack(header, values))
        self.assertEqual(self.db.free, 8)
        self.assertFalse(self.db.reserved or self.db.inbox or self.dst.ledger)

    def test_prepared_without_grant(self):
        ready = self.sink.prepare(self.sender.freeze("A"))
        self.assertEqual(self.db.free, 6)
        with self.assertRaisesRegex(ValueError, "bad grant"):
            self.sink.install(ready)
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.dst.open("A", adapter=self.b)
        self.sink.abort(self.sender.cancel())
        self.assertEqual(self.db.free, 8)
        self.assertFalse(self.db._busy or self.db._readers or self.dst.ledger)
        self.assertIsNot(self.pdb.view("A"), self.old)

    def test_restore_and_claim_are_distinct(self):
        saved = self.pdb.snapshot(self.old)
        ack = self.handoff()
        view = self.db.view("A")
        self.assertEqual(len(self.db.describe(view)), 2)
        equal_slots(saved, self.db.snapshot(view))
        with self.assertRaisesRegex(ValueError, "placement"):
            self.plan.prepare(view)
        tok = self.sink.claim(ack)
        self.assertIsNone(self.plan.prepare(view))
        with self.assertRaisesRegex(ValueError, "wrong first decode"):
            self.dst.step([Work(view, ((tok + 1) % 64,))], [0])
        self.assertIs(self.db.view("A"), view)
        self.assertEqual(self.plan.admit([Work(view, (tok,))], (0,), None), "not-captured")
        self.db.cancel(view)
        with self.assertRaisesRegex(ValueError, "placement"):
            self.plan.prepare(self.db.view("A"))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.plan.prepare(view)

    @torch.inference_mode()
    def test_local_image_and_fallback_rollback(self):
        tok = self.sink.claim(self.handoff())
        view = self.db.view("A")
        wrong = CudaPlan(self.plan.engine)
        with self.assertRaisesRegex(ValueError, "layout"):
            wrong.prepare(view)
        image, expected, slots = static_image(self.plan, view, tok)
        guards = guard_cases(self.dst, tok, image, True)
        self.assertEqual([g["guard"] for g in guards], ["address-changed", "not-captured"])
        self.assertIsNone(self.plan.image)
        actual = self.dst.step([Work(view, (tok,))], [0])["A"]
        self.assertTrue(torch.equal(actual, expected))
        equal_slots(self.db.snapshot(self.db.view("A")), slots)

    def test_cancel_during_replay(self):
        root = self.src.current("A").prediction
        self.src.remember("A")
        v, _ = self.src.branch("B", (1, 2, 3), (3,), adapter=self.a)
        result = self.src.step([Work(v, (root,))], [0])["B"]
        wrong = (result.argmax().item() + 1) % 64
        before = record(self.src)
        trial = self.src.trial("A", (root, wrong))
        self.assertEqual(trial.tick(), "replay")
        self.assertEqual(record(self.src), before)
        self.assertEqual(trial.tick(cancel=True), "cancelled")
        self.assertIsNone(trial.next_input)
        after = record(self.src)
        self.assertEqual(after["state"], before["state"])
        self.assertEqual(after["free"], before["free"])
        self.assertEqual(after["view"]["epoch"], before["view"]["epoch"] + 1)
        self.assertIsNone(self.src.pending)


if __name__ == "__main__":
    unittest.main(verbosity=2)
