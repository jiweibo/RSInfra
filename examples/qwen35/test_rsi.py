# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Deterministic tests. Only the latency samples in this file are synthetic."""

import tempfile
import unittest
from copy import deepcopy
from functools import partial
from pathlib import Path

import fusion
import torch
from executor import Executor
from hf_import import config, specs
from rsi_agent import Experiment, audit, check_validation, finalize
from rsi_policy import LIMIT, check_proposal, digest, generate, proposal, propose, read, verdict
from test_import import fixture

NAME = check_proposal(proposal("head", 4))


def samples():
    return {
        key: {fusion.SPLIT: {"raw_ms": [10.0] * count}, NAME: {"raw_ms": [8.0] * count}}
        for key, count in [("operator_batch18_ms", 32), ("eager", 12)]
    }


class PolicyTests(unittest.TestCase):
    def test_feedback_changes_axis_and_stops(self):
        history = {"state_mismatches": 1, "split_ms": 10, "fused_ms": 12}
        attempts = []
        for axis, tile, status in [
            ("counterexample", 0, "rejected_numeric"),
            ("key", 32, "rejected_structure"),
            ("head", 4, "measured"),
        ]:
            obj, _ = propose(history, attempts)
            self.assertEqual(obj, proposal(axis, tile))
            attempts.append({"proposal": obj, "status": status})
        self.assertIsNone(propose(history, attempts)[0])
        self.assertIsNone(propose({**history, "fused_ms": 7}, attempts[:1])[0])
        self.assertIsNone(propose(history, [{**attempts[0], "status": "rejected_build"}])[0])
        self.assertEqual(propose({**history, "state_mismatches": 0}, [])[0], proposal("head", 8))

    def test_unknown_fields_and_recipes_rejected(self):
        good = proposal("head", 4)
        for change in (
            {"axis": "exec"},
            {"tile": True},
            {"tile": 3},
            {"tile": 0},
            {"tile": 128},
            {"payload": "../../bad.mlir"},
            {"command": "unsafe"},
            {"contract": {**good["contract"], "rows": 7}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                generate({**good, **change})

    def test_deterministic_transforms(self):
        head = generate(proposal("head", 4))
        self.assertEqual(head, generate(proposal("head", 4)))
        self.assertIn("tensor<1x4x128x128xf32>", head[0])
        self.assertIn("tile_sizes [0, 4, 0, 0]", head[1])
        self.assertIn("scf.for", head[0])
        self.assertIn("math.fma", head[0])
        self.assertNotIn("math.fma", generate(proposal("counterexample", 0))[0])
        self.assertNotEqual(head, generate(proposal("key", 32)))

    def test_both_gates_and_paired_wins(self):
        self.assertTrue(verdict(samples(), NAME)["accept"])
        for label in ("operator_batch18_ms", "eager"):
            raw = samples()
            trial = raw[label][NAME]["raw_ms"]
            trial[:] = [9.9] * len(trial)
            self.assertFalse(verdict(raw, NAME)["accept"])
            trial[:] = [8.0] * len(trial)
            trial[::3] = [11.0] * len(trial[::3])
            self.assertFalse(verdict(raw, NAME)["accept"])
            for invalid in (0, True, float("inf"), float("nan")):
                trial[0] = invalid
                with self.assertRaises(ValueError):
                    verdict(raw, NAME)
            trial.pop(0)
            with self.assertRaises(ValueError):
                verdict(raw, NAME)

    def test_validation_needs_exact_steps_and_invocations(self):
        with self.assertRaises(ValueError):
            check_validation({"cases": []})
        cases = [
            {"input_ids": [1] * p, "tokens": [2] * t, "calls_per_variant": 18 * (t - 1)}
            for p, t in ((22, 3), (37, 16), (80, 9))
        ]
        row = {
            "cases": cases,
            "trial": {"exact_samples": 18},
            "continuous": {"steps": 96, "initial": 22, "final": 118, "replays_per_variant": 0},
        }
        check_validation(row)
        cases[2]["calls_per_variant"] -= 1
        with self.assertRaises(ValueError):
            check_validation(row)

    def test_replay_audits_content_context_and_policy(self):
        obj = proposal("head", 4)
        source, transform = generate(obj)
        ctx = {"model": "pinned", "host": "test"}
        data = {
            "format": "rsinfra.experiment.v1",
            "strategy": "single",
            "context": ctx,
            "selected": fusion.SPLIT,
            "attempts": [
                {
                    "proposal": obj,
                    "id": NAME,
                    "status": "rejected_build",
                    "source_sha256": digest(source.encode()),
                    "schedule_sha256": digest(transform.encode()),
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment.json"
            finalize(path, data)
            self.assertEqual(audit(path, ctx), data)
            with self.assertRaises(ValueError):
                audit(path, {**ctx, "model": "other"})
            path.write_text(path.read_text().replace("pinned", "edited"))
            with self.assertRaisesRegex(ValueError, "digest"):
                audit(path, ctx)
            for change in (
                {"source_sha256": "wrong"},
                {"timings": {}},
                {"proposal": {**obj, "python": "bad"}},
            ):
                tampered = deepcopy(data)
                tampered["attempts"][0].update(change)
                finalize(path, tampered)
                with self.assertRaises(ValueError):
                    audit(path, ctx)
            finalize(path, {**data, "selected": NAME})
            with self.assertRaisesRegex(ValueError, "promotion"):
                audit(path, ctx)
            for bad in ("{", "[]", '{"x": 1, "x": 2}', '{"x": NaN}', "x" * (LIMIT + 1)):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read(path)

    @torch.inference_mode()
    def test_actual_executor_promotes_and_rolls_back_on_controlled_evidence(self):
        torch.manual_seed(42)
        c = config(fixture())
        c.hidden_size = c.intermediate_size = c.vocab_size = 16
        c.max_position_embeddings = 256
        original = Executor(
            c, {name: (torch.randn(shape) * 0.03).bfloat16() for name, shape in specs(c).items()}
        )
        ids = torch.tensor([[1, 2, 3]])
        source, _ = generate(proposal("head", 4))
        with tempfile.TemporaryDirectory() as tmp:
            prepared = fusion.prepare(
                original,
                ids,
                tmp,
                requested=NAME,
                candidate_id=NAME,
                builder=partial(fusion.build, cpu_source=source),
            )
            self.assertEqual(prepared["record"]["selected"], NAME, prepared["record"])
            baseline, candidate = prepared["split"], prepared["model"]
            self.assertIn(f'rsi.impl = "{NAME}"', candidate.bound[1])
            logits, prefix = original.extend(ids)
            tokens = logits[:, -1].argmax(-1, keepdim=True)
            before = [t.clone() for t in prefix.tensors]
            expected = original.extend(tokens, prefix)

            def use(model):
                model.fusion_calls.clear()
                fusion.same_step(model.extend(tokens, prefix), expected)
                self.assertEqual(model.fusion_calls, {model.fusion_name: 18})

            trial = Experiment(baseline)
            trial.decide(candidate, samples(), use)
            self.assertIs(trial.active, candidate)
            use(trial.active)

            def wrong_state(model):
                actual = model.extend(tokens, prefix)
                actual[1].tensors[1].add_(1)
                fusion.same_step(actual, expected)

            trial.decide(candidate, samples(), wrong_state)
            self.assertIs(trial.active, baseline)
            self.assertIn("post-bind validation failed", trial.events[-1]["reason"])
            use(trial.active)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(before, prefix.tensors, strict=True)))
            self.assertNotIn(1, original.dispatch)
            print(
                "Controlled timing only: actual Executor hit 18 generated and 18 baseline sites",
                trial.events,
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
