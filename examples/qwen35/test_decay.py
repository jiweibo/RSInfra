# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Weight-free CPU tests of matching, failure isolation and the MLIR call boundary."""

import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path

import model_ir
import native
import torch
from check import compile_cpu
from decay_backends import Candidates, Domain, select, validate
from decay_ir import BACKENDS, SHAPE, variants
from decay_kernels import build
from executor import lower
from hf_import import config
from iree.compiler import ir
from test_import import fixture


def records():
    return {
        name: {
            "built": True,
            "exact": True,
            "replay_ok": True,
            "stream_ok": True,
            "eager_us": [value] * 3,
            "graph_us": [5 - value] * 3,
        }
        for name, value in zip(BACKENDS, (3, 2, 1, 4), strict=True)
    }


class Selection(unittest.TestCase):
    def test_domain(self):
        for key, value in (
            ("rows", 2),
            ("shape", (1, 8, 128, 128)),
            ("dtype", "bfloat16"),
            ("site", "another"),
            ("contract", "wrong"),
            ("contiguous", False),
            ("aligned", False),
            ("capability", (7, 5)),
            ("target", "cpu"),
            ("mode", "prefill"),
        ):
            with self.subTest(key=key):
                domain = replace(Domain(), **{key: value})
                self.assertIsNotNone(domain.reject("cuda"))
                if key in ("site", "contract"):
                    with self.assertRaises(ValueError):
                        select("auto", domain, records())
                else:
                    self.assertEqual(select("auto", domain, records())["selected"], "original")

    def test_selection(self):
        self.assertEqual(select("auto", Domain(), records())["selected"], "cuda")
        self.assertEqual(select("auto", Domain(mode="graph"), records())["selected"], "iree")
        self.assertEqual(select("triton", Domain(), records())["selected"], "triton")
        data = records()
        data["iree"].update(replay_ok=False, graph_error="unsupported stream capture")
        data["cuda"]["stream_ok"] = False
        data["triton"]["error"] = "build failed"
        decision = select("iree", Domain(mode="graph"), data)
        self.assertEqual(decision["selected"], "torch")
        self.assertIn("unsupported stream", decision["reason"])
        self.assertEqual(select("iree", Domain(), data)["selected"], "iree")
        self.assertEqual(select("auto", Domain(), data)["selected"], "torch")
        data["torch"]["exact"] = False
        with self.assertRaisesRegex(ValueError, "no safe"):
            select("auto", Domain(), data)

    def test_missing_and_invalid_samples(self):
        for bad in ([], [1], [1, 2, float("nan")], [1, 0, 3]):
            data = records()
            data["cuda"]["eager_us"] = bad
            self.assertEqual(select("cuda", Domain(), data)["selected"], "torch")
        self.assertEqual(select("auto", Domain(), {"torch": records()["torch"]})["selected"], "torch")

    def test_wrong_candidates_never_modify_inputs(self):
        x = torch.ones(SHAPE)
        s = torch.arange(16, dtype=torch.float32)
        for bad in (lambda x, s: x, lambda x, s: x + 1, lambda x, s: x.mul_(s.view(1, 16, 1, 1)).clone()):
            with self.assertRaises(ValueError):
                validate(bad, [(x, s)])
            self.assertTrue(torch.equal(x, torch.ones_like(x)))
        validate(build("torch", None, {}), [(x, s)])

    def test_full_trial_falls_back_before_generation(self):
        from unittest.mock import Mock

        baseline, broken = Mock(), Mock()
        logits = torch.zeros(1, 1, 3)
        state = Mock(tensors=(torch.ones(1),))
        baseline.extend.return_value = logits, state
        baseline.decay = {"selected": "torch"}
        baseline.decay_calls = {}
        broken.decay = {"selected": "cuda"}
        broken.extend.return_value = logits, Mock(tensors=(torch.zeros(1),))
        plans = Mock(runner=baseline)
        plans.bind.side_effect = [broken, baseline]
        model, decoder = Candidates.prepare_generation(
            plans, "cuda", "eager", torch.ones((1, 2), dtype=torch.long), [64]
        )
        self.assertIsNone(decoder)
        self.assertIs(model, baseline)
        self.assertIn("changed logits or state", model.decay["reason"])
        self.assertTrue(torch.equal(state.tensors[0], torch.ones(1)))

    def test_cuda_driver_abi_and_stream(self):
        import ctypes as C
        from unittest.mock import Mock, patch

        from decay_kernels import _driver

        driver = Mock()
        driver.cuModuleLoadData.return_value = 0
        driver.cuModuleGetFunction.return_value = 0
        seen = []

        def inspect_args(kernel, blocks, gy, gz, threads, by, bz, shared, stream, pointers, extra):
            seen.append((blocks, threads, stream, [C.c_void_p.from_address(p).value for p in pointers]))
            return 0

        driver.cuLaunchKernel.side_effect = inspect_args
        x, s = torch.randn(SHAPE), torch.rand(16)
        with (
            patch("decay_kernels.C.CDLL", return_value=driver),
            patch("torch.cuda.current_stream", return_value=Mock(cuda_stream=57)),
        ):
            run = _driver(b"test-image", b"kernel", 1024, 256, {})
            out = run(x, s)
        self.assertEqual(seen, [(1024, 256, 57, [x.data_ptr(), s.data_ptr(), out.data_ptr()])])

    def test_iree_cpu_and_expanded_mlir(self):
        binary = compile_cpu(Path(__file__).with_name("decay.mlir").read_text())

        def via_cpu(x, s):
            return torch.from_numpy(binary.decay(x.numpy(), s.numpy()).to_host().copy())

        validate(via_cpu, [(torch.randn(SHAPE), torch.rand(16))])
        c = config(fixture())
        with ir.Context(), ir.Location.unknown():
            original, _ = model_ir.bind(c, model_ir.program(c), 1)
            programs = variants(str(original))
            self.assertEqual(set(programs), set(BACKENDS))
            for name, text in programs.items():
                self.assertIn(f'rsi.impl = "{name}.decay"', text)
                self.assertEqual(text.count('rsi.site = "state_decay"'), 1)
            module = ir.Module.parse(programs["iree"])
            fn = ir.SymbolTable(module.operation)["linear_attention"]
            adapters = {
                "torch.project": partial(native.decode_project, c),
                "torch.finish": partial(native.decode_finish, c),
                "iree.decay": via_cpu,
            }
            run = lower(module, "linear_attention", adapters)
            args = []
            for ty in fn.type.inputs:
                matrix = ir.RankedTensorType(ty)
                shape = tuple(max(x, 1) for x in matrix.shape)
                dtype = torch.float32 if str(matrix.element_type) == "f32" else torch.bfloat16
                args.append((torch.randn(shape) * 0.1).to(dtype))
            for x, y in zip(run(*args), native.delta(c, *args), strict=True):
                self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
