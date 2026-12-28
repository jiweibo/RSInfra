# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0014. Independent adapter returns, layout witnesses and invalidation tests."""

import os
import subprocess
import sys
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import fusion
import model_ir
import native
import torch
from engine_ir import Engine, Work
from executor import Executor
from framework import Registry
from hf_import import config, specs
from iree.compiler import ir
from packed_binding import UP_FIRST, generate, up_first
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from schedule import Scheduler
from state_ir import stage_module
from test_import import fixture
from test_packed_model import tiny
from test_storage import equal_slots

ALT = (MLIR / "plan.mlir").read_text().replace('rsi.impl = "torch.mlp"', f'rsi.impl = "{UP_FIRST}"')


def observe(plan, item):
    returns = []

    def profile(frame, event, value):
        if (
            event == "return"
            and frame.f_code in (native.mlp.__code__, up_first.__code__)
            and torch.is_tensor(value)
        ):
            returns.append(
                (
                    frame.f_code.co_name,
                    frame.f_locals["gate_w" if frame.f_code is native.mlp.__code__ else "gate"].data_ptr(),
                    value.shape[0],
                )
            )

    old = sys.getprofile()
    try:
        sys.setprofile(profile)
        scores = plan.step([item], [len(item.tokens) - 1])[item.view.seq]
    finally:
        sys.setprofile(old)
    return scores, returns


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.c, self.weights = tiny()
        self.model = PackedModel(self.c, self.weights)

    def engine(self, **options):
        return Engine(self.model, store=PagedStore(self.model, 13, **options))

    def test_actual_callable_and_site(self):
        baseline = Plan(self.engine())
        candidate = Plan(self.engine(), text=ALT)
        self.assertNotEqual(baseline.bound.digest, candidate.bound.digest)
        self.assertEqual(candidate.bound.text.count("call @mlp_selected("), 1)
        self.assertEqual(candidate.bound.text.count("call @mlp("), 23)
        for plan in (baseline, candidate):
            plan.store.open("A")
            if opt := os.getenv("RSI_OPT"):
                subprocess.run(
                    [opt, "--rsi-verify-program", "-o", os.devnull],
                    input=plan.bound.text,
                    text=True,
                    check=True,
                )
        for ids in ((1, 2, 3), (9,)):
            a, old = observe(baseline, Work(baseline.store.view("A"), ids))
            b, new = observe(candidate, Work(candidate.store.view("A"), ids))
            self.assertTrue(torch.equal(a, b))
            equal_slots(
                baseline.store.snapshot(baseline.store.view("A")),
                candidate.store.snapshot(candidate.store.view("A")),
            )
            self.assertEqual(Counter(x[0] for x in old), {"mlp": 24})
            self.assertEqual(old[1:], new[1:])
            self.assertEqual(
                new[0], ("up_first", self.weights["layers.0.mlp.gate_proj.weight"].data_ptr(), len(ids))
            )

    def test_static_binding_diagnostics(self):
        opt = os.getenv("RSI_OPT")
        if not opt:
            self.skipTest("RSI_OPT is needed for the independent C++ pass")
        text = Plan(self.engine(), text=ALT).bound.text
        for old, new, error in [
            ("array<i64: 1, 2, 3, 4>", "array<i64: 2, 2>", "invalid packed row domain"),
            (
                'rsi.selected_site = "decoder.layers[0].mlp"',
                'rsi.selected_site = "decoder.layers[1].mlp"',
                "wrong site",
            ),
            ('rsi.target = "torch-cpu"', 'rsi.target = ""', "incomplete packed binding"),
        ]:
            with self.subTest(error=error):
                self.assertIn(old, text)
                res = subprocess.run(
                    [opt, "--rsi-verify-program"],
                    input=text.replace(old, new, 1),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertGreater(res.returncode, 0)
                self.assertIn(error, res.stderr)

    def test_registration_and_domain(self):
        item = generate(self.model, UP_FIRST, frozenset({2, 4}))
        for change in (
            {"source": "module {}"},
            {"source": item.source.replace("xbf16", "xf32")},
            {"site": "decoder.layers[1].mlp"},
            {"contract": "bad"},
            {"target": "torch-cuda"},
            {"rows": frozenset({3})},
            {"source": item.source.replace('rsi.artifact = "', 'rsi.artifact = "x')},
            {"source": item.source.replace("torch.mlp.up_first@1", "torch.mlp")},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Plan(self.engine(), text=ALT, registry=Registry(replace(item, **change)))
        plan = Plan(self.engine(), text=ALT, registry=Registry(item))
        self.assertIn("rsi.rows = array<i64: 2, 4>", plan.bound.text)
        a = plan.store.open("A")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            plan.step([Work(a, (1,))], [0])
        self.assertEqual(self.model.calls, 0)
        self.assertEqual(plan.store.free, 13)
        observe(plan, Work(a, (1, 2)))
        self.assertEqual(self.model.calls, 1)
        plan.registry.items[item.id] = replace(item, source="module {}")
        with self.assertRaisesRegex(ValueError, "stale plan"):
            plan.choose(2, 1, 1, 4)

    def test_binding_invalidated_during_decision(self):
        plan = Plan(self.engine(), text=ALT)
        view = plan.store.open("A")
        saved = plan.store.snapshot(view)

        def invalidate(item, scores):
            plan.registry.items[UP_FIRST] = replace(plan.selected, source="module {}")
            return len(item.tokens)

        with self.assertRaisesRegex(ValueError, "stale plan"):
            plan.step([Work(view, (3, 4))], [1], decide=invalidate)
        self.assertIs(plan.store.view("A"), view)
        equal_slots(saved, plan.store.snapshot(view))
        self.assertEqual(
            (plan.traces[-1]["events"], plan.traces[-1]["calls"], plan.store.free), (["abort"], 1, 13)
        )

    def test_old_rows_annotation(self):
        c = config(fixture())
        c.hidden_size = c.intermediate_size = c.vocab_size = 16
        c.max_position_embeddings = 128
        r = Executor(c, {k: torch.zeros(v, dtype=torch.bfloat16) for k, v in specs(c).items()})
        with ir.Context(), ir.Location.unknown():
            selected = fusion.programs(r.bound[None], "cpu")[fusion.FUSED]
        changed = selected.replace("rsi.rows = 1 : i64", "rsi.rows = 2 : i64")
        self.assertNotEqual(selected, changed)
        with self.assertRaisesRegex(ValueError, "row domain"):
            fusion.bind(r, changed, fusion.split)
        self.assertNotIn(1, r.dispatch)

    def test_shared_schema_and_guard(self):
        slots = self.model.schema
        self.assertEqual(len(slots), 48)
        stage = stage_module(self.c)
        self.assertTrue(all(f'rsi.state = "{s.name}"' in stage for s in slots))
        self.assertEqual(
            [i for i, s in enumerate(slots) if s.mode == "append"], list(self.engine().store.kv)
        )
        bad = (replace(slots[0], mode="append"), *slots[1:])
        with (
            patch.object(model_ir, "schema", return_value=bad),
            self.assertRaisesRegex(ValueError, "state declaration|inconsistent state pair"),
        ):
            PackedModel(self.c, self.weights)

    def test_nondefault_layout(self):
        text = (
            (MLIR / "storage.mlir")
            .read_text()
            .replace('"kv"', '"vk"')
            .replace("constant 4 : index", "constant 8 : index")
        )
        variants = [text]
        if opt := os.getenv("MLIR_OPT"):
            variants.append(
                subprocess.check_output([opt, "--inline", "--canonicalize"], input=text, text=True)
            )
        for source in variants:
            engine = self.engine(text=source)
            store = engine.store
            self.assertEqual((store.page_rows, store.kv[:2]), (8, (7, 6)))
            self.assertEqual(store.pool.shape[2], 8)
            scheduler = Scheduler(engine, budget=9, cap=9)
            scheduler.submit(store.open("A"), range(9))
            result = scheduler.tick()["A"]
            ref = Engine(self.model)
            expected = ref.step([Work(ref.store.open("x"), tuple(range(9)))], [8])["x"]
            self.assertTrue(torch.equal(result, expected))
            self.assertEqual(scheduler.rounds[0]["grants"][0][4], 2)
            slots = store.snapshot(store.view("A"))
            equal_slots(slots, ref.store.snapshot(ref.store.view("x")))
            self.assertTrue(torch.equal(store.pool[0, 1, 0], slots[7][8].flatten()))
            with patch.object(store, "page_rows", 4), self.assertRaisesRegex(ValueError, "layout mismatch"):
                store.cost(9, 1)
        with self.assertRaisesRegex(ValueError, "unsupported storage layout"):
            self.engine(text=text.replace('"vk"', '"unordered"'))

    def test_frozen_config_and_weight_invalidation(self):
        c = deepcopy(self.c)
        plan = Plan(self.engine())
        z = Session(plan)
        expected = z.step([Work(z.open("A"), (2, 5, 7))], [2])["A"]
        z.remember("A")
        self.c.rope_parameters["rope_theta"] = 1.0
        self.c.layer_types[0] = "full_attention"
        real = z.step([Work(z.open("B"), (2, 5, 7))], [2])["B"]
        self.assertTrue(torch.equal(expected, real))
        equal_slots(z.store.snapshot(z.store.view("A")), z.store.snapshot(z.store.view("B")))
        self.assertIsNotNone(z.lookup((2, 5, 7), (3,)))
        with self.assertRaises(TypeError):
            self.model.c.rope_parameters["rope_theta"] = 1.0
        self.assertEqual(self.model.digest, PackedModel(c, self.weights).digest)
        c.rope_parameters["rope_theta"] = 1.0
        self.assertNotEqual(self.model.digest, PackedModel(c, self.weights).digest)
        with patch.object(self.model, "generation", 2), self.assertRaisesRegex(ValueError, "stale model"):
            z.lookup((2, 5, 7), (3,))
        self.weights["embed_tokens.weight"].add_(1)
        with self.assertRaisesRegex(ValueError, "stale model"):
            plan.choose(1, 1, 1, 4)
        with self.assertRaisesRegex(ValueError, "stale model"):
            z.lookup((2, 5, 7), (3,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
