# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0015. Falsify resource provenance independently of shape-only verification."""

import os
import subprocess
import unittest

import model_ir
import torch
from engine_ir import Engine, Work
from hf_import import config
from iree.compiler import ir
from packed_model import PackedModel
from paged import PagedStore
from test_import import fixture
from test_packed_model import tiny


def verify(text, expected=None, *, registered_only=False):
    if not registered_only:
        with ir.Context():
            ir.Module.parse(text).operation.verify()
    tool = os.getenv("RSI_OPT")
    if not tool:
        raise unittest.SkipTest("set RSI_OPT to test the registered verifier")
    result = subprocess.run(
        [
            tool,
            "--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)",
            "-o",
            os.devnull,
        ],
        input=text,
        text=True,
        capture_output=True,
        check=False,
    )
    if expected is None:
        result.check_returncode()
    elif result.returncode <= 0 or expected not in result.stderr:
        raise AssertionError(f"expected {expected}, got {result.stderr[:200]}")


class CoreTests(unittest.TestCase):
    def test_roles_and_provenance(self):
        c = config(fixture())
        c.max_position_embeddings = 262144
        text = model_ir.program(c, packed=True)
        verify(text)
        for old, new, reason in [
            ('rsi.input = "segments"', 'rsi.input = "readouts"', "duplicate or empty"),
            (
                'rsi.input = "tokens"',
                'rsi.input = "tokens", rsi.weight = "unexpected"',
                "one resource role",
            ),
            ("%arg2, %arg4, %arg325", "%arg2, %arg1, %arg325", "wrong segment or history"),
            ("%arg2, %arg4, %arg331", "%arg3, %arg4, %arg331", "wrong segment or history"),
            ("%arg331, %arg332", "%arg332, %arg331", "state provenance"),
            ("%3#1, %3#2, %9#1", "%9#1, %3#2, %3#1", "state provenance"),
            ('rsi.update = "replace"', 'rsi.update = "append"', "wrong state transition"),
            (
                "decoder.layers[0].linear_attention",
                "decoder.layers[25].linear_attention",
                "wrong state owner",
            ),
            ('rsi.site = "tied_head"', 'rsi.site = "other"', "share one weight"),
        ]:
            with self.subTest(old=old):
                self.assertIn(old, text)
                verify(text.replace(old, new, 1), reason)

    def test_generation_is_checked_before_publication(self):
        torch.set_num_threads(2)
        model = PackedModel(*tiny())
        store = PagedStore(model, 4)
        engine = Engine(model, store=store)
        view = store.open("A")

        def invalidate(item, scores):
            model.generation += 1
            return 2

        with self.assertRaisesRegex(ValueError, "stale model"):
            engine.step([Work(view, (1, 2))], [1], decide=invalidate)
        self.assertIs(store.view("A"), view)
        self.assertEqual((model.calls, store.free), (1, 4))
        self.assertFalse(store._busy)
        with self.assertRaisesRegex(ValueError, "stale model"):
            store.pin(view)


if __name__ == "__main__":
    unittest.main(verbosity=2)
