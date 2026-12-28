# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""CPU regression for fusion safety. Uses the real FP32 state shape without a checkpoint."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fusion
import torch
from decay_ir import variants
from executor import Executor
from hf_import import config, specs
from iree.compiler import ir
from test_import import fixture


class FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        c = config(fixture())
        c.hidden_size = c.intermediate_size = c.vocab_size = 16
        c.max_position_embeddings = 256
        weights = {name: (torch.randn(shape) * 0.03).bfloat16() for name, shape in specs(c).items()}
        cls.runner = Executor(c, weights)
        cls.ids = torch.tensor([[2, 3, 5]])
        cls.inputs = (torch.randn(fusion.SHAPE), *(torch.randn(fusion.SHAPE[:-1]) for _ in range(3)))

    def test_single_dispatch_and_lifetime(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = {}
            run = fusion.build(torch.device("cpu"), Path(tmp), record)
            lowered = (Path(tmp) / "lowering" / record["dispatch"]).read_text()
            self.assertEqual(lowered.count("hal.executable.export "), 1)
            self.assertEqual(lowered.count("linalg.generic"), 1)
            fusion.validate(run, [self.inputs], torch.device("cpu"))
            old = run(*self.inputs)
            # A distinct invocation must not overwrite either result. An explicit
            # rounding counterexample distinguishes fused from contracted FMA.
            prior, key, change, query = [torch.ones_like(x) for x in self.inputs]
            key.fill_(1 + 2**-13)
            change.fill_(1 - 2**-13)
            result = run(-prior, key, change, query)
            self.assertTrue(all(torch.count_nonzero(x) == 0 for x in result))
            for x, y in zip(old, fusion.split(*self.inputs), strict=True):
                self.assertTrue(torch.equal(x, y))

    def test_mlir_boundary_keeps_decay_and_callers(self):
        with ir.Context(), ir.Location.unknown():
            for name, text in variants(self.runner.bound[None]).items():
                plans = fusion.programs(text, "cuda")
                self.assertEqual(set(plans), {fusion.SPLIT, fusion.FUSED})
                for key, plan in plans.items():
                    self.assertIn(f'rsi.impl = "{name}.decay"', plan)
                    self.assertIn(f'rsi.impl = "{key}"', plan)
                    self.assertEqual(plan.count('rsi.site = "update_readout"'), 1)
                    self.assertEqual(plan.count("call @linear_attention("), 18)
                    self.assertEqual(plan.count("call @outer("), int(key == fusion.SPLIT))
            bad = self.runner.bound[None].replace("qwen35.linear_attention@1", "wrong")
            with self.assertRaisesRegex(ValueError, "contract"):
                fusion.programs(bad, "cpu")

    def test_shapes_dtype_layout_and_device(self):
        args = self.inputs
        offset = torch.empty(args[0].numel() + 1)[1:].view_as(args[0])
        self.assertTrue(offset.is_contiguous())
        for bad in (args[0][0], args[0].bfloat16(), args[0].transpose(2, 3), args[0].to("meta"), offset):
            run = Mock()
            with self.assertRaisesRegex(ValueError, "unsupported"):
                fusion.validate(run, [(bad, *args[1:])], torch.device("cpu"))
            run.assert_not_called()

    def test_reject_alias_mutation_and_wrong_readout(self):
        def mutate(*args):
            result = fusion.split(*args)
            args[0].zero_()
            return result

        copy = self.inputs[0].clone()
        for fn in (
            mutate,
            lambda *x: (x[0], x[0]),
            lambda *x: (fusion.split(*x)[0], torch.zeros_like(x[0])),
        ):
            with self.assertRaises(ValueError):
                fusion.validate(fn, [self.inputs], torch.device("cpu"))
        self.assertTrue(torch.equal(copy, self.inputs[0]))

    def test_build_validation_and_capture_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            for builder, why in (
                (Mock(side_effect=ImportError("no backend")), "no backend"),
                (lambda *_: lambda *x: (x[0], x[0]), "alias"),
            ):
                rejected = fusion.prepare(self.runner, self.ids, tmp, builder=builder)
                self.assertEqual(rejected["record"]["selected"], fusion.SPLIT)
                self.assertIn(why, rejected["record"]["reason"])
            graph = fusion.prepare(self.runner, self.ids, tmp, mode="graph")
            self.assertEqual(graph["record"]["selected"], "original")
            self.assertIs(graph["model"], self.runner)
            self.assertNotIn(1, self.runner.dispatch)

    def test_replay_failure_discards_private_candidate(self):
        # Simulate an adapter that passes eager validation but fails capture.
        prefix = Mock(length=1, tensors=(torch.ones(1),))
        pair = (torch.ones((1, 1, 1)), prefix)
        runner = Mock(device=torch.device("cuda:0"), bound={None: "model"})
        runner.extend.return_value = pair
        baseline = Mock()
        baseline.extend.return_value = pair

        def fake_bind(model, text, run=None, collect=None):
            if text == "split":
                return baseline
            if collect is not None:
                collect.extend([self.inputs] * 18)
            candidate = Mock(fusion_calls={fusion.FUSED: 18})
            candidate.extend.return_value = pair
            return candidate

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("fusion.programs", return_value={fusion.SPLIT: "split", fusion.FUSED: "fused"}),
            patch("fusion.bind", side_effect=fake_bind),
            patch("fusion.validate"),
            patch("fusion.validate_graph", side_effect=ValueError("replay changed result")),
        ):
            plan = fusion.prepare(runner, self.ids, tmp, mode="graph", builder=Mock())
        self.assertIs(plan["model"], baseline)
        self.assertIsNone(plan["decoder"])
        self.assertEqual(plan["record"]["fallback_mode"], "eager")
        self.assertIn("replay changed", plan["record"]["reason"])
        self.assertEqual(prefix.tensors[0].item(), 1)

    def test_real_dispatch_and_prefill_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = fusion.prepare(self.runner, self.ids, tmp)
            self.assertEqual(prepared["record"]["selected"], fusion.FUSED, prepared["record"])
            model = prepared["model"]
            initial, old = model.extend(self.ids)
            before = tuple(t.clone() for t in old.tensors)
            self.assertFalse(model.fusion_calls)
            token = initial[:, -1].argmax(-1, keepdim=True)
            fusion.same_step(model.extend(token, old), self.runner.extend(token, old))
            self.assertEqual(model.fusion_calls, {fusion.FUSED: 18})
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, old.tensors, strict=True)))

    def test_six_pointer_cuda_abi(self):
        import ctypes as C

        from decay_kernels import _driver

        driver = Mock()
        driver.cuModuleLoadData.return_value = driver.cuModuleGetFunction.return_value = 0
        seen = []

        def inspect(*args):
            seen.extend(C.c_void_p.from_address(v).value for v in args[-2])
            self.assertEqual(args[8], 73)
            return 0

        driver.cuLaunchKernel.side_effect = inspect
        with (
            patch("decay_kernels.C.CDLL", return_value=driver),
            patch("torch.cuda.current_stream", return_value=Mock(cuda_stream=73)),
        ):
            run = _driver(b"test", b"kernel", 1024, 256, {}, inputs=4, outputs=2)
            out = run(*self.inputs)
        self.assertEqual(seen, [t.data_ptr() for t in (*self.inputs, *out)])
        self.assertEqual(len(set(seen)), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
