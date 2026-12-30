# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0032. Perturb one edge at a time, checking actual calls, pages and visible history."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import lowering
import torch
from check_lowering import check, check_step
from engine_ir import Engine, Work
from framework import Registry
from lowering_demo import compile_plan, run
from lowering_evidence import observation, origins, programs
from packed_binding import DEFAULT, SITE, UP_FIRST, generate, sha
from packed_model import Frame, PackedModel
from paged import PASSES, PagedStore, storage
from plan import Plan
from state_ir import stage_module
from streams import streamed
from test_core import verify
from test_packed_model import tiny
from test_storage import STORAGE, equal_slots


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.m = PackedModel(*tiny())
        self.db = PagedStore(self.m, 12)
        self.e = Engine(self.m, store=self.db)
        self.a = self.db.open("A")
        self.work = [Work(self.a, (1, 2, 3))]

    def untouched(self):
        self.assertIs(self.db.view("A"), self.a)
        self.assertFalse(self.m.calls or self.db._busy or self.db._writers or self.db.events)
        self.assertEqual(self.db.free, 12)
        self.assertFalse(any(self.db.generation))

    def test_model_results_and_step_must_agree(self):
        text = self.m.text.replace("%arg331, %arg332", "%arg332, %arg331", 1)
        self.assertNotEqual(text, self.m.text)
        with (
            patch.object(self.m, "text", text),
            patch.object(self.m, "digest", sha(text)),
            self.assertRaisesRegex(ValueError, "consumers|SSA"),
        ):
            Plan(self.e)
        with self.assertRaisesRegex(ValueError, "ticket flow"):
            Engine(self.m, self.e.text.replace("@stage(%writes)", "@stage(%lease)"), store=self.db)
        self.untouched()

    def test_same_type_stage_swaps_and_effects(self):
        text = stage_module(self.m.c, generic=True)
        for old, new in [
            ("%x3, %y3,", "%y3, %x3,"),
            ("%x1, %y1,", "%x0, %y1,"),
            ("layer3.k", "layer3.v"),
            ('update<"append">', 'update<"replace">'),
            ("state.packed@1", "state.packed@2"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "state.packed"):
                Plan(self.e, state=text.replace(old, new, 1))
        self.untouched()

    def test_registered_pre_and_post(self):
        if not os.getenv("RSI_OPT"):
            self.skipTest("set RSI_OPT for the independent registered verifier")
        plan = compile_plan(self.m, (2, "vk"), UP_FIRST)
        for name, source in programs(plan).items():
            with self.subTest(name=name):
                verify(source, registered_only=name == "00-state.mlir")
        verify(
            plan.stage.source.replace("%x3, %y3,", "%y3, %x3,"),
            "wrong state argument order",
            registered_only=True,
        )
        verify(plan.stage.text.replace("i64: 1, 0>", "i64: 0, 1>", 1), "wrong state result or bank")

    def test_execution_consumes_stage_and_storage(self):
        db = PagedStore(self.m, 12, text=storage((2, "vk")))
        seen = []
        emit = lowering.write

        def observe(mode, ticket, segments, first, second):
            seen.append((mode, segments, first.dtype, second.dtype))
            return emit(mode, ticket, segments, first, second)

        with patch.object(lowering, "write", observe):
            plan = Plan(streamed(self.m, db), implementation=UP_FIRST)
        self.assertEqual(db.rules.pipeline, PASSES)
        self.assertNotIn("call @offset", db.rules.lowered)
        self.assertIn("call @offset", db.rules.text)
        plan.step([Work(db.open("A"), (1, 2, 3))], (2,))
        row = observation(plan)
        self.assertEqual(row["host_returns"], ["pack", "acquire", "invoke", "stage", "await", "finish"])
        self.assertEqual(row["private_returns"], [f"layer{i}" for i in range(24)])
        self.assertEqual([x[0] for x in seen], [x.mode for x in self.m.schema[::2]])
        self.assertTrue(all(x[1] == (0, 3) for x in seen))
        view = db.view("A")
        data = db.snapshot(view)
        page = db.describe(view)[1][0]
        for bank, slot in enumerate(db.kv):
            self.assertTrue(torch.equal(db.pool[bank, page, 0], data[slot][2].flatten()))
        self.assertEqual(db.kv[:2], (7, 6))

    def test_custom_storage_keeps_checked_arithmetic(self):
        source = STORAGE.replace(
            "    %address = func.call",
            "    %unused = arith.divui %position, %position : index\n    %address = func.call",
            1,
        )
        db = PagedStore(self.m, 12, text=source)
        self.assertEqual(db.rules.pipeline, "checked-interpreter")
        plan = Plan(Engine(self.m, store=db))
        a = db.open("A")
        with self.assertRaisesRegex(ValueError, "division by zero"):
            plan.step([Work(a, (1,))], [0])
        self.assertIs(db.view("A"), a)
        self.assertEqual((self.m.calls, db.free), (1, 12))
        self.assertTrue(observation(plan)["abort"])

    def test_missing_capability_is_not_an_implicit_substitution(self):
        registry = Registry(generate(self.m, DEFAULT))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            Plan(self.e, registry=registry, implementation=UP_FIRST)
        plan = Plan(self.e, implementation=UP_FIRST)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            plan.step([Work(self.a, (1, 2, 3, 4, 5))], [4])
        self.untouched()
        Plan(self.e, registry=registry).step(self.work, [2])
        self.assertEqual(self.m.calls, 1)

    def test_invalid_position_before_acquire(self):
        plan = Plan(self.e)
        frame = Frame.pack([(1, 2, 3)], [0], [2])
        with (
            patch.object(Frame, "pack", return_value=replace(frame, positions=(1, 2, 3))),
            patch.object(self.db, "acquire", side_effect=AssertionError("early reserve")),
            self.assertRaisesRegex(ValueError, "positions"),
        ):
            plan.step(self.work, [2])
        self.untouched()
        row = observation(plan)
        self.assertFalse(row["model_returns"] or row["private_returns"] or row["published"])

    def test_replaced_import_generation_and_plan(self):
        plan = Plan(self.e)
        for owner, key, value, reason in [
            (self.m, "generation", 2, "stale model"),
            (plan, "stage", replace(plan.stage, execute=None), "stale plan"),
            (plan, "bound", replace(plan.bound, text=self.m.text), "stale plan"),
            (self.db.rules, "gather", self.db.rules.scatter, "stale plan"),
            (self.e, "text", self.e.text.replace("host.finish", "host.discard"), "stale plan"),
            (self.db, "pool", self.db.pool.clone(), "rebound pool"),
            (plan, "_scratch", plan._scratch.clone(), "workspace allocation changed"),
        ]:
            with (
                self.subTest(key=key),
                patch.object(owner, key, value),
                self.assertRaisesRegex(ValueError, reason),
            ):
                plan.step(self.work, [2])
            self.untouched()
            self.assertIsNone(plan.last_execution)

    def test_trace_never_becomes_a_device_launch(self):
        plan = Plan(self.e)
        plan.capture_trace(1, 2)
        plan.step([Work(self.a, (3,))], [0])
        self.assertTrue(plan.traces[-1]["graph_trace"])
        row = observation(plan)
        self.assertEqual((row["replays"], row["submit_returns"], row["waited"]), (0, [], None))
        self.assertEqual(len(row["model_returns"]), 101)
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.step([Work(self.a, (4,))], [0])
        self.assertEqual(self.m.calls, 1)

    def test_after_effect_retains_old_cut_until_explicit_resume(self):
        plan = Plan(self.e)
        plan.step(self.work, [2])
        parent = self.db.view("A")
        saved = self.db.snapshot(parent)
        work = [Work(parent, (4,))]

        def stop(*_):
            self.assertEqual(self.db.events[-1][0], "stage")
            raise RuntimeError("after private writes")

        with self.assertRaisesRegex(RuntimeError, "after private writes"):
            plan.step(work, [0], decide=stop)
        row = observation(plan)
        self.assertTrue(row["abort"])
        self.assertEqual((row["published"], row["calls"], len(row["private_returns"])), ({}, 1, 24))
        self.assertFalse(self.db._busy or self.db._writers)
        equal_slots(saved, self.db.snapshot(parent))
        self.assertEqual(self.m.calls, 2)
        plan.step(work, [0])
        self.assertEqual((self.db.view("A").length, self.m.calls), (4, 3))

    def test_origin_edges(self):
        plan = compile_plan(self.m, (2, "vk"), UP_FIRST)
        mapping = origins(plan, programs(plan))
        self.assertEqual(mapping["extend"][SITE]["source"]["impl"], DEFAULT)
        self.assertEqual(mapping["extend"][SITE]["bound"]["impl"], UP_FIRST)
        layer = mapping["stage_private"]["layer3"]
        self.assertEqual((layer["results"], layer["banks"]), ([7, 8], [1, 0]))
        self.assertEqual(
            layer["from"][0], {"slot": "layer3.k", "site": "decoder.layers[3].full_attention", "result": 1}
        )

    def test_offline_checker_rejects_false_launch_and_publication(self):
        plan = Plan(self.e)
        plan.step(self.work, [2])
        row, mapping = observation(plan), origins(plan, programs(plan))
        for bad, why in [
            ({"replays": 7}, "eager execution"),
            ({"backend": "cuda-graph", "guard": "graph"}, "unsupported graph"),
            ({"model_returns": []}, "missing eager"),
            ({"private_returns": row["private_returns"][:-1]}, "private completion"),
            ({"abort": True}, "abort"),
            ({"published": {"A": 2}}, "wrong visible"),
            ({"published": {"B": 3}}, "publication"),
        ]:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                check_step({**row, **bad}, mapping, plan.bound.digest, DEFAULT)

    def test_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "archive"
            summary = run(out)
            self.assertEqual(summary, run(root / "second", out))
            stages = json.loads((out / "candidate/origins.json").read_text())["stages"]
            self.assertEqual(len(stages), 8)
            self.assertEqual(check(out / "candidate")["steps"], 2)
            mapping = out / "candidate/origins.json"
            original = mapping.read_bytes()
            data = json.loads(original)
            data["stage_private"]["layer3"]["from"][0]["result"] = 2
            mapping.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "wrong update origin"):
                check(out / "candidate")
            mapping.write_bytes(original)
            path = out / "candidate/03-private.mlir"
            path.write_text(path.read_text().replace("i64: 1, 0>", "i64: 0, 1>", 1))
            with self.assertRaisesRegex(ValueError, "stage digest"):
                check(out / "candidate")
            with (
                patch.object(Plan, "step", side_effect=AssertionError("early launch")),
                self.assertRaisesRegex(ValueError, "03-private"),
            ):
                run(root / "reject", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
