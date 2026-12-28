# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Replay a deterministic arrival stream, with separate resource and mutation tests."""

import json
import sys
import unittest
from unittest.mock import patch

import torch
from engine_ir import Engine
from packed_model import Frame, PackedModel
from paged import PagedStore
from schedule import Scheduler
from test_packed_model import tiny


def queue(model, pages=13, **options):
    return Scheduler(Engine(model, store=PagedStore(model, pages)), **options)


def replay(model):
    from plan import Plan
    from prefix_spec import Session

    sess = Session(Plan(queue(model).engine))
    s = sess.scheduler
    db = s.store
    for seq, n in (("A", 7), ("B", 32)):
        s.submit(sess.open(seq), range(n))
        while s.waiting:
            if not s.tick():
                raise RuntimeError("unexpected resource stall")
    s.submit(db.view("A"), (7, 8, 9))
    s.submit(db.view("B"), (5,), kind="decode")

    def accept(item, scores):
        if item.view.seq == "B":
            db.cancel(item.view)
            return None
        return item.view.length + len(item.tokens)

    s.tick(decide=accept)
    sess.remember("A")
    view, _ = sess.branch("C", tuple(range(10)), (4, 3, 3))
    s.submit(view, (11,), kind="decode")
    s.tick()
    # Prepare a reproducible proposal outside the measured schedule, without publishing state.
    view = db.view("C")
    draft = [sess.current("C").prediction]
    for _ in range(2):
        f = Frame.pack((tuple(draft),), (view.length,), (len(draft) - 1,))
        scores, _ = model.extend(f, db.snapshot(view))
        draft.append(scores.argmax().item())
    trial = sess.trial("C", (*draft[:2], (draft[2] + 1) % model.c.vocab_size, 15))
    trial.tick()  # Only one page free. This trial needs two.
    db.close(db.view("B"))
    trial.tick(limit=3)  # Indivisible work still needs four rows.
    trial.tick()
    trial.tick()
    sess.clear()
    return s


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def test_replay(self):
        first = replay(self.model)
        self.assertEqual(first.rounds, replay(self.model).rounds)
        self.assertEqual(len(first.rounds), 16)
        step = first.rounds[10]
        self.assertEqual(step["frame"]["segments"], (0, 3, 4))
        self.assertEqual(step["frame"]["positions"], (7, 8, 9, 32))
        self.assertEqual(step["frame"]["readouts"], (2, 3))
        self.assertEqual([r["charged"] for r in first.rounds[-6:]], [4, 1, 0, 0, 4, 2])
        self.assertEqual([r["free_after"] for r in first.rounds[-6:]], [2, 1, 1, 9, 9, 8])
        self.assertEqual(
            [r["grants"][0][-1] for r in first.rounds[-4:]], ["pages", "row-limit", "ready", "ready"]
        )
        self.assertEqual(first.store.view("C").length, 13)
        self.assertEqual(first.store.view("A").length, 10)
        self.assertEqual(len(first.engine.history), 14)

    def test_rotation_and_retire(self):
        s = queue(self.model)
        s.submit(s.store.open("a"), range(9), retire=True)
        s.submit(s.store.open("b"), (5,), kind="decode", retire=True)
        self.assertEqual(list(s.tick()), ["a"])
        self.assertEqual(s.rounds[-1]["next"], ["b", "a"])
        self.assertEqual(list(s.tick()), ["b", "a"])
        self.assertEqual(s.rounds[-1]["frame"]["segments"], (0, 1, 4))
        self.assertEqual(s.rounds[-1]["released"], ["b"])
        s.tick()
        self.assertEqual(s.store.free, 13)
        self.assertEqual(s.tick(), {})
        self.assertEqual(len(s.engine.history), 3)

    def test_busy_peer_and_stale(self):
        s = queue(self.model)
        a, b = s.store.open("A"), s.store.open("B")
        s.submit(a, (1,))
        s.submit(b, (2,))
        with s.store.acquire((a,), Frame.pack(((1,),), (0,), ())):
            self.assertEqual(list(s.tick()), ["B"])
        self.assertEqual(s.rounds[-1]["grants"][0][-1], "in-flight")
        s.store.cancel(a)
        with self.assertRaisesRegex(ValueError, "stale queued"):
            s.tick()

    def test_illegal_grants(self):
        s = queue(self.model)
        a = s.store.open("A")
        with self.assertRaisesRegex(ValueError, "exceeds budget"):
            s.submit(a, (1,) * 5, kind="trial")
        s.submit(a, (1,) * 5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            s.submit(a, (2,))
        with self.assertRaisesRegex(ValueError, "round budget"):
            s.tick(limit=5)
        for bad in ((5, 2, False, False), (4, 0, False, False)):
            with (
                patch.object(s.rules, "grant", return_value=bad),
                self.assertRaisesRegex(ValueError, "grant"),
            ):
                s.tick()
        self.assertFalse(s.tick(limit=0))
        s.cancel(a)
        self.assertFalse(s.waiting or s.engine.history)

    def test_no_retry_after_failure(self):
        s = queue(self.model)
        s.submit(s.store.open("A"), (1, 2))
        with self.assertRaisesRegex(ValueError, "exact prefix"):
            s.tick(decide=lambda *_: 1)
        self.assertEqual(s.rounds[-1]["charged"], 2)
        self.assertEqual(s.store.free, 13)
        self.assertFalse(s.tick())
        self.assertEqual(len(s.engine.history), 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--trace"]:
        torch.set_num_threads(2)
        print(json.dumps(replay(PackedModel(*tiny())).rounds, indent=2))
    else:
        unittest.main(verbosity=2)
