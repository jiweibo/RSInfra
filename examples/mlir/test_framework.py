# /// script
# requires-python = ">=3.12"
# dependencies = ["iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Regression suite. No assertion depends on the relative speed of CPU code."""

import json
import unittest
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import ml_dtypes
import numpy as np
from check import EXAMPLES, compile_cpu
from demo import choose, inputs, tune, validate
from framework import BASE, Registry, build_plans, default_registry, from_manifest, replay, source
from iree.compiler import ir

TILED = "candidate/silu_mul_small_rows@1"
SPLIT = "split@1 + silu@1 + mul@1"
compile_once = cache(compile_cpu)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()
        self.base = self.registry.items[BASE]
        self.tile = self.registry.items[TILED]

    def test_real_bindings_and_transform_scope(self):
        plans, log = build_plans(self.registry, 8)
        self.assertEqual(log, [])
        base, split, tile = plans
        self.assertEqual([p.name for p in plans], [BASE, SPLIT, TILED])
        for plan in plans:
            self.assertIn('rsi.site = "mlp.gate_mul"', plan.model)
            self.assertIn('rsi.impl = "' + plan.bindings[0] + '"', plan.model)
            self.assertIn("@attend_append", plan.model)
            self.assertNotIn("@attend_append", plan.export)
            self.assertIn("call @silu_mul", plan.export)
            self.assertNotIn("rsi.", plan.executable)
        self.assertEqual(tile.executable.count("scf.for"), 1)
        self.assertNotIn("scf.for", base.model)
        self.assertIn("call @silu_f32", split.executable)
        self.assertIn("call @mul_up", split.executable)
        self.assertEqual(split.executable.count("linalg.generic"), 2)
        self.assertEqual(build_plans(self.registry, 17)[0][0].model, base.model)

    def test_physical_rows_and_no_match(self):
        for rows in (7, 17):
            plans, log = build_plans(self.registry, rows)
            self.assertEqual([p.name for p in plans], [BASE])
            self.assertIn(f"P={rows} outside", str(log))
        plans, log = build_plans(self.registry, 8, target="cuda")
        self.assertEqual(plans, [])
        self.assertIn("target mismatch", str(log))
        with self.assertRaisesRegex(ValueError, "no compatible baseline"):
            tune(plans, log)
        with self.assertRaises(ValueError):
            build_plans(self.registry, 0)

    def test_match_contract_site_target_symbol_and_guard(self):
        for key, value in [
            ("contract", "nn.silu_mul@2"),
            ("site", "other"),
            ("target", "cuda"),
            ("symbol", "wrong"),
            ("rows", frozenset({1})),
        ]:
            with self.subTest(key=key):
                registry = Registry(self.base, replace(self.tile, **{key: value}))
                plans, log = build_plans(registry, 8)
                self.assertEqual([p.name for p in plans], [BASE])
                self.assertIn("outside" if key == "rows" else key + " mismatch", str(log))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.registry.register(self.base)

    def test_manifest_cannot_redefine_contract_or_fallback(self):
        original = (EXAMPLES / "gate-candidate.json").read_text()
        for old, new in [
            ("contiguous_gate_then_up", "interleaved"),
            ("37888", "42"),
            ("fresh", "in_place"),
            ("fp32_silu", "bf16_silu"),
            ('"effects": []', '"effects": ["write"]'),
            ("model-baseline", "old-plan"),
            ('"tp_size": 1', '"tp_size": true'),
            ("[1, 2,", "[0, 2,"),
            (BASE, "other"),
            ("mlir/silu-mul.mlir", "../escape.mlir"),
        ]:
            with self.subTest(field=old), self.assertRaises(ValueError):
                from_manifest(json.loads(original.replace(old, new)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text("{}")
            plans, log = build_plans(default_registry(path), 8)
            self.assertTrue(any(p.name == BASE for p in plans))
            self.assertIn("manifest rejected", str(log))

    def test_missing_files_and_transform_with_no_target(self):
        def only_baseline(path):
            if path != "mlir/silu-mul.mlir":
                raise FileNotFoundError(path)
            return source(path)

        with patch("framework.source", side_effect=only_baseline):
            plans, log = build_plans(default_registry(), 8)
        self.assertEqual([p.name for p in plans], [BASE])
        self.assertIn("split rejected", str(log))
        self.assertIn("manifest rejected", str(log))
        with ir.Context():
            wrong = ir.Module.parse(self.tile.source.replace("@silu_mul", "@elsewhere"))
            with self.assertRaisesRegex(ValueError, "Failed to apply|did not tile"):
                replay(wrong, self.tile)

    def test_invalid_bodies_and_recipes_are_isolated(self):
        wrong_type = "module { func.func @silu_mul(%x: i32) -> i32 { return %x : i32 } }"
        for change, reason in [
            ({"entry": "typo"}, "unapproved Transform"),
            ({"schedule": "module {}"}, "unapproved Transform"),
            ({"source": wrong_type}, "signature mismatch"),
            ({"source": self.base.source.replace("@silu_mul", "@wrong")}, "silu_mul"),
            ({"source": self.base.source.replace("math.exp", "math.sin")}, "illegal tensor"),
            ({"source": 'module { "rsi.unknown"() : () -> () }'}, "unregistered dialect"),
            ({"source": self.registry.items["split@1"].source}, "leaf implementation"),
        ]:
            with self.subTest(reason=reason):
                plans, log = build_plans(Registry(self.base, replace(self.tile, **change)), 8)
                self.assertEqual([p.name for p in plans], [BASE])
                self.assertIn(reason, str(log))

    def test_cycles_missing_children_and_sibling_recovery(self):
        loop = """module {
          func.func private @again(tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
              attributes {rsi.contract = "nn.silu_mul@1"}
          func.func @silu_mul(%x: tensor<?x37888xbf16>) -> tensor<?x18944xbf16> {
            %out = func.call @again(%x) {rsi.site = "again"}
                : (tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
            return %out : tensor<?x18944xbf16>
          }
        }"""
        split = self.registry.items["split@1"]
        cyclic = replace(split, id="loop@1", source=loop)
        registry = Registry(self.base, cyclic, split, self.tile)
        plans, log = build_plans(registry, 8)
        self.assertEqual([p.name for p in plans], [BASE, TILED])
        self.assertIn("cycle", str(log))
        self.assertIn("no matching child", str(log))
        silu = self.registry.items["silu@1"]
        registry.register(replace(silu, id="broken", source="module {}"))
        registry.register(silu)
        registry.register(self.registry.items["mul@1"])
        plans, log = build_plans(registry, 8)
        self.assertIn(SPLIT, [p.name for p in plans])
        self.assertIn("broken", str(log))


class SelectionTests(unittest.TestCase):
    def test_deterministic_medians_and_ties(self):
        for times, winner in [([7, 9, 999], TILED), ([12, 10, 8], BASE), ([11, 20, 6], BASE)]:
            self.assertEqual(choose({TILED: times, BASE: [10, 10, 10]})[0], winner)
        for times in ([], [1, 2], [1, 2, 0], [1, 2, np.nan]):
            with self.assertRaises(ValueError):
                choose({BASE: [1, 1, 1], TILED: times})

    def test_validation_before_warmup_and_rotation_with_fake_clock(self):
        plans, log = build_plans(default_registry(), 1)
        names = {plan.executable: plan.name for plan in plans}
        events = []
        value = inputs(1)[1].astype(ml_dtypes.bfloat16)

        def compiler(source):
            name = names[source]

            def run(x):
                events.append(name)
                return SimpleNamespace(to_host=lambda: value if name != SPLIT else np.zeros_like(value))

            return SimpleNamespace(run=run)

        ticks = iter([0, 40, 40, 60, 60, 90, 90, 150])
        result = tune(plans, log, warmup=1, repeat=2, compiler=compiler, clock=lambda: next(ticks))
        self.assertEqual(events, [BASE, SPLIT, TILED, TILED, BASE, BASE, TILED, TILED, BASE])
        self.assertEqual(result.samples_ns, {BASE: [40, 60], TILED: [20, 30]})
        self.assertEqual(result.plan.name, TILED)
        self.assertIn("NumPy", str(result.rejected))
        with self.assertRaisesRegex(RuntimeError, "baseline"):
            tune(plans, log, compiler=lambda source: None)

    def test_partial_measurements_are_discarded(self):
        registry = default_registry()
        plans, log = build_plans(Registry(registry.items[BASE], registry.items[TILED]), 1)
        value = inputs(1)[1].astype(ml_dtypes.bfloat16)

        def compiler(source):
            count = 0

            def run(x):
                nonlocal count
                count += 1
                if "scf.for" in source and count == 4:
                    raise RuntimeError("late failure")
                return SimpleNamespace(to_host=lambda: value)

            return SimpleNamespace(run=run)

        ticks = iter(range(100))
        result = tune(plans, log, warmup=1, repeat=3, compiler=compiler, clock=lambda: next(ticks))
        self.assertEqual(result.samples_ns, {BASE: [1, 1, 1]})
        self.assertIn("late failure", str(result.rejected))
        self.assertEqual(result.plan.name, BASE)

    def test_wrong_numerics_and_build_failure_never_timed(self):
        base = default_registry().items[BASE]
        wrong = replace(base, id="wrong", source=base.source.replace("arith.mulf", "arith.addf"))
        plans, log = build_plans(Registry(base, wrong), 1)
        self.assertEqual(len(plans), 2)
        result = tune(plans, log, warmup=1, repeat=2, compiler=compile_once)
        self.assertEqual(list(result.samples_ns), [BASE])
        self.assertIn("failed NumPy", str(result.rejected))

        def fail_candidate(source):
            if source == plans[1].executable:
                raise RuntimeError("build error")
            return compile_once(source)

        result = tune(plans, log, warmup=1, repeat=2, compiler=fail_candidate)
        self.assertEqual(result.plan.name, BASE)
        self.assertIn("build error", str(result.rejected))

    def test_iree_dynamic_rows_dispatch_and_reference(self):
        registry = default_registry()
        for rows in (1, 2, 4, 7, 8, 16, 17):
            with self.subTest(rows=rows):
                plans, log = build_plans(registry, rows)
                result = tune(plans, log, warmup=1, repeat=2, compiler=compile_once)
                names = {BASE} if rows in (7, 17) else {BASE, SPLIT, TILED}
                self.assertEqual(set(result.samples_ns), names, result.rejected)
                self.assertIn(result.plan.name, names)
                x, expected = inputs(rows, seed=123)
                validate(x, result.run(x), expected)
                for invalid in (x[:, ::-1], x.astype(np.float32), x[:0]):
                    with self.assertRaisesRegex(ValueError, "dispatch guard"):
                        result.run(invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
