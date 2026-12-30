# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0031. Failure controls on the real store, scheduler and handoff paths."""

import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import state_boundary as boundary
import torch
from cross_attention import CrossAttention
from cross_transfer import restore, send_memory
from engine_ir import Engine, Work
from image_chunks import ChunkModel
from input_demo import ENDS, image, picture
from lora import TARGET, fixture
from media_budget import Budget, Cost
from media_transfer import ImageRoute, ImageSender, Intent, Prefill
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import LIMIT
from state_demo import exercise
from test_image import reduced
from test_media import transform
from test_packed_model import tiny
from test_storage import equal_slots
from test_transfer import endpoint
from transfer import Receiver, Route, Sender


class Rules(unittest.TestCase):
    def test_demo(self):
        with tempfile.TemporaryDirectory() as root:
            result = exercise(Path(root) / "demo")
            self.assertEqual(result["result"], (False, True, 10))
            self.assertEqual(result["operands"], (8, 10, 12, 12, True, True, False, True))
            self.assertEqual((result["accepted"], result["restore_version"], result["slots"]), (2, 1, 48))

    def test_intersection_and_no_invented_cut(self):
        schema = boundary.names(PackedModel(*tiny()))
        spans = [(name, 9, 12) for name in schema]
        facts = {"same": True, "ready": True, "readout": True}
        self.assertEqual(boundary.resolve(schema, spans, 8, 10, **facts), (True, False, 10))
        for i, name in enumerate(schema):
            with self.subTest(name=name):
                short = spans.copy()
                short[i] = (name, 12, 12)
                self.assertEqual(boundary.resolve(schema, short, 8, 10, **facts), (False, False, 8))
                self.assertEqual(
                    boundary.resolve(schema, short, 8, 10, replay=True, **facts), (False, True, 10)
                )
        for broken in (spans[1:], spans[::-1], [spans[0], *spans[:-1]], [*spans, spans[-1]]):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                boundary.resolve(schema, broken, 8, 10, **facts)

    def test_checked_domains_and_policy(self):
        schema = ("key", "value")
        facts = {"same": True, "ready": True, "readout": True}
        spans = boundary.terminal(schema, 12)
        for base, target in ((True, 10), (-1, 10), (0, LIMIT + 1)):
            with self.assertRaises(ValueError):
                boundary.resolve(schema, spans, base, target, **facts)
        with self.assertRaisesRegex(ValueError, "interval"):
            boundary.resolve(schema, (("key", 11, 10), spans[1]), 8, 10, **facts)
        code = boundary.policy().text
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            boundary.policy(code.replace("state.recover@1", "state.recover@2"))
        for before, after, flags in (
            ("%same, %ready", "%same, %same", {"ready": False}),
            ("%range, %readout", "%range, %same", {"readout": False}),
            ("%same, %ready", "%ready, %ready", {"same": False}),
        ):
            rule = boundary.policy(code.replace(before, after))
            with self.assertRaisesRegex(ValueError, "unsafe recovery"):
                boundary.resolve(schema, spans, 8, 12, rules=rule, **(facts | flags))

    def test_scalar_replay_before_and_after_transforms(self):
        original = boundary.policy()
        changed = boundary.policy(transform(original.text))
        for goal, (lo, hi), flags in product(
            (7, 8, 10, 12), ((8, 12), (12, 12), (12, 9)), product((False, True), repeat=4)
        ):
            same, ready, row, replay = flags
            ok = same and ready and goal >= 8
            use = ok and lo <= goal <= hi and row
            retry = ok and not use and replay and goal > 8
            for program in (original, changed):
                self.assertEqual(
                    program.recover(8, goal, lo, hi, *flags), (use, retry, goal if use or retry else 8)
                )


class Checkpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.db = PagedStore(self.model, 16)
        self.s = Session(Plan(Engine(self.model, store=self.db)))
        self.ids = (1, 2, 3, 4, 5)
        self.cuts = (3, 2)
        self.s.step([Work(self.s.open("A"), self.ids[:3])], [])
        self.s.step([Work(self.db.view("A"), self.ids[3:])], [1])
        self.parent = self.s.current("A")
        self.pin = self.s.remember("A")
        self.saved = self.db.snapshot(self.parent.view)
        self.empty = self.s.open("R")

    def restore(self):
        return self.s.restore(self.empty, self.pin, self.ids, self.cuts)

    def test_borrow_fork_install_and_repeated_receipt(self):
        db, s = self.db, self.s
        refs = db.refs.copy()
        self.assertIs(s.lookup(self.ids, self.cuts)[1], self.pin)
        self.assertEqual(db.refs, refs)
        child, rest = s.branch("B", self.ids, self.cuts)
        self.assertEqual((child.version, rest), (0, ()))
        h = self.restore()
        self.assertEqual((h.view.version, h.view.epoch, h.prediction), (1, 1, self.parent.prediction))
        refs = db.refs.copy()
        self.assertIs(self.restore(), h)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            s.restore(self.empty, self.pin, self.ids, (5,))
        self.assertEqual(db.refs, refs)
        s.clear()
        self.assertIs(self.restore(), h)
        out = s.step([Work(h.view, (7,)), Work(child, (8,))], (0, 1))
        for seq, token in (("R", 7), ("B", 8)):
            ref = Engine(self.model)
            ref.step([Work(ref.store.open(seq), self.ids[:3])], [])
            ref.step([Work(ref.store.view(seq), self.ids[3:])], [1])
            expected = ref.step([Work(ref.store.view(seq), (token,))], [0])[seq]
            self.assertTrue(torch.equal(out[seq], expected))
            equal_slots(db.snapshot(db.view(seq)), ref.store.snapshot(ref.store.view(seq)))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.restore()
        equal_slots(self.saved, db.snapshot(self.parent.view))
        for seq in "ABR":
            db.close(db.view(seq))
        self.assertEqual(db.free, 16)

    def test_stale_reopened_and_busy(self):
        self.s.scheduler.submit(self.empty, (1,))
        with self.assertRaisesRegex(ValueError, "busy"):
            self.restore()
        new = self.s.scheduler.cancel(self.empty)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.restore()
        self.db.close(new)
        fresh = self.s.open("R")
        for stale in (self.empty, new, replace(fresh)):
            with self.assertRaisesRegex(ValueError, "stale"):
                self.s.restore(stale, self.pin, self.ids, self.cuts)
        self.assertIs(self.db.view("R"), fresh)
        self.assertEqual(fresh.epoch, 3)

    def test_reject_wrong_cut_swapped_pin_and_missing_readout(self):
        s, db = self.s, self.db
        alt = (3, 2, 1, 4, 5)
        s.step([Work(s.open("Z"), alt)], [3])
        pin = s.remember("Z")
        refs = db.refs.copy()
        for token, ids, cuts in (
            (self.pin, self.ids, (5,)),
            (self.pin, alt, (5,)),
            (pin, alt, (5,)),
            (replace(self.pin), self.ids, self.cuts),
        ):
            with self.assertRaises(ValueError):
                s.restore(self.empty, token, ids, cuts)
        key = next(iter(s.entries))
        with patch.dict(s.entries, {key: (pin, self.parent.prediction)}), self.assertRaises(ValueError):
            s.lookup(self.ids, self.cuts)
        self.assertEqual(refs, db.refs)
        self.assertIs(db.view("R"), self.empty)
        s.step([Work(s.open("Y"), alt)], [4])
        complete = s.remember("Y")
        self.assertIsNot(complete, pin)
        self.assertFalse(db.covers(pin, len(alt)))
        self.assertEqual(s.restore(self.empty, complete, alt, (5,)).prediction, s.current("Y").prediction)

    def test_wrong_readout_order_and_no_shortcut(self):
        original = self.s.plan.step
        trial = self.s.trial("A", (self.parent.prediction, 7, 8, 9))
        with (
            patch.object(self.s.plan, "step", lambda work, rows, **kw: original(work, rows[::-1], **kw)),
            self.assertRaisesRegex(ValueError, "wrong trial readout"),
        ):
            trial.tick()
        self.assertIs(self.s.current("A"), self.parent)
        equal_slots(self.saved, self.db.snapshot(self.parent.view))
        self.assertFalse(self.db._writers or self.db._busy or self.s.pending)

    def test_rebound_pool_cannot_publish_a_local_checkpoint(self):
        db, s = self.db, self.s
        refs = db.refs.copy()
        original = db.pool

        def reject():
            with self.assertRaisesRegex(ValueError, "rebound pool"):
                s.branch("B", self.ids, self.cuts)
            with self.assertRaisesRegex(ValueError, "rebound pool"):
                self.restore()
            self.assertIs(db.view("R"), self.empty)
            self.assertIs(s.current("R").view, self.empty)
            self.assertNotIn("B", db._current)
            self.assertFalse(s._restored)
            self.assertEqual(db.refs, refs)

        # First change the tensor while retaining the address, then change only the address.
        with patch.object(db, "pool", original.view_as(original)):
            reject()
        backing = original.detach()
        try:
            original.set_(torch.zeros_like(original))
            reject()
        finally:
            original.set_(backing)
        equal_slots(db.snapshot(self.restore().view), self.saved)

    def test_stale_plan_and_numeric_identity(self):
        with patch.object(self.s.plan, "version", ()), self.assertRaisesRegex(ValueError, "stale plan"):
            self.restore()
        with (
            patch.object(torch, "get_float32_matmul_precision", return_value="other"),
            self.assertRaisesRegex(ValueError, "numeric"),
        ):
            self.restore()
        self.assertIs(self.db.view("R"), self.empty)
        self.assertEqual(self.restore().view.length, 5)

    def test_dense_history_cancel_and_partial_delta(self):
        e = Engine(self.model)
        db = e.store
        e.step([Work(db.open("dense"), self.ids)], [])
        old = db.view("dense")
        saved = db.checkpoint(old)
        self.assertEqual((saved.cuts, saved.position, saved.prediction), ((5,), (5,), None))

        def cancel(item, _):
            db.cancel(item.view)

        self.assertFalse(e.step([Work(old, (6, 7))], [1], decide=cancel))
        with self.assertRaisesRegex(ValueError, "stale"):
            db.open("invalid", branch=old)
        fork = db.open("fork", branch=db.view("dense"))
        self.assertEqual(db.checkpoint(fork), saved)
        e.step([Work(fork, (11,))], [0])
        self.assertEqual(db.checkpoint(db.view("fork")).cuts, (5, 1))
        self.assertEqual(db.checkpoint(db.view("dense")), saved)


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny(), lora=True)

    def setUp(self):
        route = Route()
        self.source, self.red = endpoint(self.model, route, "prefill")
        self.target, other = endpoint(self.model, route, "decode")
        self.src, self.dst = self.source.store, self.target.store
        self.ids = (1, 2, 3)
        self.source.step([Work(self.source.open("A", adapter=self.red), self.ids)], [2])
        self.base = self.source.current("A")
        self.tx = Sender(self.source, self.dst.instance)
        self.rx = Receiver(self.target, other, self.src.instance)

    def test_same_name_new_adapter_cannot_restore_even_equal_weights(self):
        pin = self.source.remember("A")
        new = self.src.install("red", 2, TARGET, 2, 1.0, *fixture(self.model.c, 17, 2))
        self.assertTrue(torch.equal(self.src.resolve(new), self.src.resolve(self.red)))
        self.assertIsNone(self.source.lookup(self.ids, (3,), adapter=new))
        v = self.source.open("R", adapter=new)
        with self.assertRaisesRegex(ValueError, "checkpoint or parameters"):
            self.source.restore(v, pin, self.ids, (3,))
        self.assertIs(self.src.view("R"), v)
        self.assertEqual(self.src.free, 7)

    def test_precision_change_cannot_relabel_committed_history(self):
        def changed():
            return patch.object(torch, "get_float32_matmul_precision", return_value="other")

        with changed(), self.assertRaisesRegex(ValueError, "stale numeric policy"):
            self.tx.freeze("A")
        self.assertFalse(self.src.frozen or self.src._busy)
        packet = self.tx.freeze("A")
        with changed(), self.assertRaisesRegex(ValueError, "stale numeric policy"):
            self.rx.prepare(packet)
        self.assertFalse(self.dst.inbox or self.dst.reserved)
        ready = self.rx.prepare(packet)
        with changed(), self.assertRaisesRegex(ValueError, "stale numeric policy"):
            self.tx.grant(ready)
        self.assertEqual(self.tx.phase, "frozen")
        grant = self.tx.grant(ready)
        with changed(), self.assertRaisesRegex(ValueError, "stale numeric policy"):
            self.rx.install(grant)
        self.assertFalse(self.dst._current or self.target.ledger)
        ack = self.rx.install(grant)
        with changed(), self.assertRaisesRegex(ValueError, "stale numeric policy"):
            self.rx.claim(ack)
        self.assertEqual(self.rx.claim(ack), self.base.prediction)
        self.tx.retire(ack)

    def test_recheck_history_and_readout_at_grant_and_claim(self):
        packet = self.tx.freeze("A")
        grant = self.tx.grant(self.rx.prepare(packet))
        item = self.dst.inbox[packet[:32]]
        original = item.history
        for change in (
            {"cuts": (1, 2)},
            {"tokens": (1, 2, 4)},
            {"prediction": (original.prediction + 1) % 64},
            {"view": replace(original.view, epoch=9)},
        ):
            with patch.object(item, "history", replace(original, **change)), self.assertRaises(ValueError):
                self.rx.install(grant)
            self.assertFalse(self.dst._current or self.target.ledger)
            self.assertEqual(self.tx.phase, "granted")
        ack = self.rx.install(grant)
        bad = replace(self.target.current("A"), cuts=(2, 1))
        with patch.dict(self.target.ledger, {"A": bad}), self.assertRaises(ValueError):
            self.rx.claim(ack)
        self.assertFalse(item.claimed)
        self.assertEqual(self.rx.claim(ack), original.prediction)
        self.tx.retire(ack)

    def test_lost_ack_reordered_duplicates_and_single_publication(self):
        pin = self.source.remember("A")
        packet = self.tx.freeze("A")
        ready = self.rx.prepare(packet)
        grant = self.tx.grant(ready)
        self.assertEqual((self.src.layout[:2], self.dst.layout[:2]), ((4, "kv"), (2, "vk")))
        self.assertNotEqual(self.src.pool.data_ptr(), self.dst.pool.data_ptr())
        self.assertFalse(self.target.ledger)
        ack = self.rx.install(grant)
        installed = self.target.current("A")
        with self.assertRaisesRegex(ValueError, "cannot revoke"):
            self.tx.cancel()
        self.assertEqual(self.rx.install(self.tx.grant(self.rx.prepare(packet))), ack)
        self.assertIs(installed, self.target.current("A"))
        token = self.rx.claim(ack)
        self.assertEqual(self.tx.retire(ack), ack)
        self.assertTrue(self.src.covers(pin, 3))
        child, _ = self.source.branch("control", self.ids, (3,), adapter=self.red)
        self.source.clear()
        expected = self.source.step([Work(child, (token,))], [0])["control"]
        actual = self.target.step([Work(installed.view, (token,))], [0])["A"]
        self.assertTrue(torch.equal(actual, expected))
        equal_slots(self.src.snapshot(self.src.view("control")), self.dst.snapshot(self.dst.view("A")))
        after = self.target.current("A")
        self.assertEqual(self.rx.install(grant), ack)
        self.assertIs(self.target.current("A"), after)
        with self.assertRaisesRegex(ValueError, "claimed"):
            self.rx.claim(ack)
        self.assertEqual(sum(e[0] == "install" for e in self.dst.events), 1)
        with self.assertRaisesRegex(ValueError, "retired"):
            self.source.open("A", adapter=self.red)


class Media(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pending_projection_is_local_and_exact(self):
        model, route = ChunkModel(*reduced()), ImageRoute()
        limit = Cost(256, 64 * model.c.hidden_size * 2, 71, 192, 512)
        q = Prefill(model, Budget(limit, 16), route)
        db = q.store
        raw = picture("A")
        q.submit(db.open("A"), raw, readouts=(33, 70))
        q.tick(available=replace(limit, language_rows=34))
        v = db.view("A")
        pin = db.save(v)
        self.assertEqual((v.cursor.next_axes, v.cursor.remaining), ((2, 6, 2), (32, 64)))
        sender = ImageSender(q, "d" * 32, Intent.issue("A", raw, (34, 71), version=2))
        with self.assertRaises(ValueError):
            sender.freeze("A")
        self.assertFalse(db.frozen or db._busy)
        for change in (
            {"next_axes": (2, 6, 3)},
            {"remaining": (33, 64)},
            {"feature": None},
            {"readouts": ((31,),)},
            {"cuts": (1, 33)},
        ):
            bad = replace(v, cursor=replace(v.cursor, **change))
            with patch.dict(db._saved, {pin: (bad, db._saved[pin][1])}), self.assertRaises(ValueError):
                db.open("wrong", checkpoint=pin)
            self.assertNotIn("wrong", db._current)
        b = db.open("B", checkpoint=pin)
        db.close(q.cancel(v))
        db.forget(pin)
        q.resume(b)
        q.tick()
        q.evict(v.cursor.feature)
        self.assertEqual(
            (db.view("B").length, db.view("B").cursor.next_position, model.encoder.calls), (71, 15, 1)
        )

    def test_complete_prompt_install_and_next_row(self):
        _, _, report = image()
        self.assertEqual(report["ends"], ENDS)
        self.assertEqual((report["resume"], report["after"], report["encodes"]), ([71, 15], [72, 16], [1, 0]))

    def test_memory_keeps_its_own_extent(self):
        route = ImageRoute()
        _, spec, packet = send_memory("cpu")
        x = CrossAttention()
        budget = Budget(Cost(feature_bytes=1024, language_rows=7), 2)
        with self.assertRaisesRegex(ValueError, "visibility"):
            restore(route, budget, x, replace(spec, windows=spec.windows[::-1]), packet)
        self.assertFalse(x._current)
        v = restore(route, budget, x, spec, packet)
        self.assertEqual((v.length, v.memory.rows, v.epoch), (7, 64, 2))
        with self.assertRaises(ValueError):
            restore(route, budget, x, spec, packet)
        self.assertIs(x.view("C"), v)
        x.close(v)
        self.assertFalse(x.features._live)


if __name__ == "__main__":
    unittest.main(verbosity=2)
