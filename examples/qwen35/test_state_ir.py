# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""State ownership and publication tests. Optional RSI_OPT verifies the full typed projection."""

import os
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from hf_import import config
from packed_model import Frame, PackedModel
from state_ir import Store, stage_module
from test_import import fixture
from test_packed_model import tiny


class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.db = Store(self.model)
        self.a, self.b = self.db.open("A"), self.db.open("B")
        self.frame = Frame.pack(((1, 2, 3), (5,)), (0, 0), (2, 3))
        self.single = Frame.pack(((1, 2, 3),), (0,), (2,))

    def same(self, view, expected):
        got = self.db.snapshot(view)
        self.assertEqual(len(got), 48)
        for j, (a, b) in enumerate(zip(got, expected, strict=True)):
            self.assertTrue(torch.equal(a, b), f"different slot {j}")

    def test_projection(self):
        text = stage_module(config(fixture()))
        self.assertEqual(text.count('update<"append">'), 6)
        self.assertEqual(text.count('update<"replace">'), 18)
        if tool := os.getenv("RSI_OPT"):
            for payload, error in [
                (text, None),
                (text.replace("layer23", "layer19"), "unexpected Qwen state group"),
                (text.replace("%x1, %y1,", "%x0, %y1,"), "wrong state argument order"),
                (text.replace("128x128xf32", "128x128xbf16"), "FP32 recurrence"),
            ]:
                res = subprocess.run(
                    [
                        tool,
                        "--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)",
                    ],
                    input=payload,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if error:
                    self.assertGreater(res.returncode, 0)
                    self.assertIn(error, res.stderr)
                else:
                    res.check_returncode()
                    self.assertEqual(res.stdout.count("rsi.stage_pair"), 24)

    def test_cross_sequence_stale_and_double_use(self):
        old_b = self.db.snapshot(self.b)
        with self.db.acquire((self.a, self.b), self.frame) as batch:
            with self.assertRaisesRegex(ValueError, "overlapping"), self.db.acquire((self.a,), self.single):
                self.fail("two writers")
            _, pending = batch.extend()
            with self.assertRaisesRegex(ValueError, "consumed lease"):
                batch.extend()
            with self.assertRaisesRegex(ValueError, "foreign"):
                batch.stage(tuple(reversed(pending)))
            da, db = batch.stage(pending)
            with self.assertRaisesRegex(ValueError, "consumed result"):
                batch.stage(pending)
            with self.assertRaisesRegex(ValueError, "cross-sequence"):
                batch.finish(self.a, db, 3)
            new_b = self.db.cancel(self.b)
            with self.assertRaisesRegex(ValueError, "stale"):
                batch.finish(self.b, db, 1)
            new_a = batch.finish(self.a, da, 3)
            with self.assertRaisesRegex(ValueError, "consumed delta"):
                batch.finish(self.a, da, 3)
        self.same(new_b, old_b)
        self.assertEqual((new_a.length, new_a.version, new_b.epoch, new_b.version), (3, 1, 2, 0))
        for view in (self.a, replace(new_a), Store(self.model).open("A")):
            with self.assertRaisesRegex(ValueError, "stale or foreign"):
                self.db.snapshot(view)

    def test_branch_and_snapshot_are_read_only(self):
        with self.db.acquire((self.a,), self.single) as batch:
            _, pending = batch.extend()
            parent = batch.finish(self.a, batch.stage(pending)[0], 3)
        saved = self.db.snapshot(parent)
        branch = self.db.open("child", branch=parent)
        self.db.snapshot(branch)[1].zero_()
        self.same(branch, saved)
        with self.db.acquire((branch,), Frame.pack(((6,),), (3,), ())) as batch:
            _, pending = batch.extend()
            next_view = batch.finish(branch, batch.stage(pending)[0], 4)
        self.assertEqual(next_view.length, 4)
        self.same(parent, saved)

    def test_alias_incomplete_and_failed_fence(self):
        initial = self.db.snapshot(self.a)
        original = self.model.extend
        for failure, why in [
            ("short", "shorter|longer"),
            ("input", "alias"),
            ("output", "alias"),
            ("fence", "device"),
        ]:

            def bad(frame, states, failure=failure, **kwargs):
                scores, updates = original(frame, states, **kwargs)
                if failure == "short":
                    updates = updates[:-1]
                if failure == "input":
                    updates = (states[0], *updates[1:])
                if failure == "output":
                    updates = (updates[2], *updates[1:])
                return scores, updates

            with self.subTest(failure=failure), patch.object(self.model, "extend", bad):
                with (
                    self.assertRaisesRegex((ValueError, RuntimeError), why),
                    self.db.acquire((self.a,), self.single) as batch,
                ):
                    _, pending = batch.extend()
                    if failure == "fence":
                        with patch.object(self.db, "synchronize", side_effect=RuntimeError("device")):
                            batch.stage(pending)
                    else:
                        batch.stage(pending)
                self.same(self.a, initial)

    def test_discard_partial_and_exact_replay(self):
        trial = Frame.pack(((1, 2, 3, 4),), (0,), ())
        initial = self.db.snapshot(self.a)
        for keep in (None, 2, 5):
            with self.db.acquire((self.a,), trial) as batch:
                _, updates = batch.extend()
                (delta,) = batch.stage(updates)
                if keep is None:
                    batch.finish(self.a, delta, None)
                else:
                    with self.assertRaisesRegex(ValueError, "GDN checkpoint|outside lease"):
                        batch.finish(self.a, delta, keep)
            self.same(self.a, initial)
        with self.db.acquire((self.a,), Frame.pack(((1, 2),), (0,), ())) as batch:
            _, updates = batch.extend()
            new = batch.finish(self.a, batch.stage(updates)[0], 2)
        self.assertEqual(new.length, 2)

    def test_cancel_before_launch_and_wrong_lengths(self):
        with (
            self.assertRaisesRegex(ValueError, "committed lengths"),
            self.db.acquire((self.a,), Frame.pack(((1,),), (3,), ())),
        ):
            self.fail("bad length")
        with self.db.acquire((self.a,), self.single) as batch:
            self.db.cancel(self.a)
            with self.assertRaisesRegex(ValueError, "stale"):
                batch.extend()
        with self.assertRaisesRegex(ValueError, "consumed reservation"), batch:
            self.fail("reused reservation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
