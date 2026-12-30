# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Reduced shapes, wiring, resource rejection, numerical oracles and non-default state cardinality."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35"))
from engine_ir import Engine, Work
from hf_import import specs
from import_model import EMBED, FIXED, HEAD, NeoX, config, import_model, shapes
from lora import TARGET, fixture
from moe import MLIR, MoE, combine, partition
from moe import fixture as router
from packed_model import Frame, PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from state_ir import stage_module
from test_core import verify
from test_packed_model import tiny
from transfer import PlacedStore, Receiver, Route, Sender
from verify_models import routed


def reduced(layers=2, tied=False):
    raw = {
        **FIXED,
        "num_hidden_layers": layers,
        "tie_word_embeddings": tied,
        "hidden_size": 16,
        "num_attention_heads": 2,
        "intermediate_size": 40,
        "vocab_size": 64,
        "rotary_emb_base": 10000,
        "rotary_pct": 0.5,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 12,
    }
    g = torch.Generator().manual_seed(7)
    return raw, {
        name: (torch.randn(dims, generator=g) / 8).half() for name, dims in shapes(config(raw)).items()
    }


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_closed_config(self):
        raw, _ = reduced()
        for key in raw:
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "missing"):
                config({k: v for k, v in raw.items() if k != key})
        for key, bad in [
            ("rope_scaling", {}),
            ("rotary_pct", 0.375),
            ("num_attention_heads", 3),
            ("num_hidden_layers", True),
            ("tie_word_embeddings", 1),
            ("layer_norm_eps", float("nan")),
            ("use_parallel_residual", False),
            ("hidden_act", "gelu_new"),
            ("sliding_window", 4),
            ("architectures", ["Other"]),
            ("quantization_config", None),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                config({**raw, key: bad})

    def test_unknown_family_and_unpinned_structures(self):
        with tempfile.TemporaryDirectory() as root:
            raw, _ = reduced()
            for data, why in [({"model_type": "other"}, "unknown model"), (raw, "expected EleutherAI")]:
                (Path(root) / "config.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, why):
                    import_model(root)
            with self.assertRaisesRegex(ValueError, "adapter ABI"):
                import_model(root, lora=True)

    def test_weight_identity(self):
        raw, w = reduced()
        head = w[HEAD]
        for data in [
            {k: v for k, v in w.items() if k != HEAD},
            {**w, HEAD: w[EMBED]},
            {**w, HEAD: head[:2]},
            {**w, HEAD: head.float()},
            {**w, HEAD: head * float("nan")},
            {**w, "unexpected": head},
        ]:
            with self.assertRaises(ValueError):
                NeoX(raw, data)
        m = NeoX(raw, w)
        m.weights[0].add_(1)
        with self.assertRaisesRegex(ValueError, "stale model"):
            m.check_identity()

    def test_tied_roundtrip(self):
        raw, w = reduced(3, True)
        with self.assertRaisesRegex(ValueError, "weight set"):
            NeoX(raw, {**w, HEAD: w[EMBED].clone()})
        a, b = NeoX(raw, w), NeoX({**raw, "tie_word_embeddings": False}, {**w, HEAD: w[EMBED].clone()})
        self.assertEqual(len(a.weights) + 1, len(b.weights))
        self.assertNotEqual(a.digest, b.digest)
        for m in (a, b):
            e = Engine(m)
            result = e.step([Work(e.store.open("x"), (1, 4, 2))], (2, 0, 2))["x"]
            self.assertTrue(torch.equal(result[0], result[2]))
            self.assertEqual(len(e.store.snapshot(e.store.view("x"))), 6)
            if m is a:
                expected = result
            else:
                self.assertTrue(torch.equal(result, expected))
        verify(a.text)
        verify(b.text)

    def test_resource_verifier(self):
        raw, w = reduced()
        m = NeoX(raw, w)
        stage = stage_module(m.c)
        self.assertEqual(m.entry.inputs, PackedModel(*tiny()).entry.inputs)
        self.assertEqual(m.entry.readout_from, "head")
        self.assertEqual(len(m.entry.results), 1 + 2 * m.c.num_hidden_layers)
        self.assertTrue(all(x.dtype == "f32" for x in m.entry.results))
        self.assertEqual(m.uses["input", "readouts"], (("readout", 1),))
        verify(m.text)
        verify(stage, registered_only=True)
        verify(stage.replace("rsi.layers = 2", "rsi.layers = 3"), "KV dimensions", registered_only=True)
        verify(stage.replace("rsi.width = 8", "rsi.width = 4"), "KV group", registered_only=True)
        for old, new, why in [
            ("@embed(%arg0,", "@embed(%arg1,", "token consumer"),
            ("%arg6, %arg2)", "%arg5, %arg2)", "independent embedding"),
            ("%arg33, %arg34,", "%arg34, %arg33,", "state provenance"),
            ('rsi.update = "append"', 'rsi.update = "replace"', "state transition"),
            ("rsi.tied = false", "rsi.tied = true", "sharing policy"),
        ]:
            self.assertIn(old, m.text)
            text = m.text.replace(old, new, 1)
            verify(text, why)
            with self.assertRaisesRegex(ValueError, "SSA wiring"):
                NeoX(raw, w, text=text)

    def test_parallel_residual_and_site_contracts(self):
        raw, w = reduced()
        text = NeoX(raw, w).text
        for old, new in [
            ("%0, %arg2, %arg13", "%3#0, %arg2, %arg13"),
            ("%arg7, %arg8", "%arg8, %arg7"),
            ("neox.packed.norm@1", "neox.packed.norm@2"),
        ]:
            self.assertIn(old, text)
            with self.assertRaisesRegex(ValueError, "SSA wiring"):
                NeoX(raw, w, text=text.replace(old, new, 1))

    def test_context_and_capabilities(self):
        m = NeoX(*reduced(1))
        with self.assertRaisesRegex(ValueError, "BF16 KV"):
            PagedStore(m, 4)
        e = Engine(m)
        with self.assertRaisesRegex(ValueError, "invalid ticket flow"):
            Engine(m, e.text.replace("?x?xf32", "?x?xbf16"))
        v = e.store.open("x")
        empty = e.store.snapshot(v)
        for ids in [(), (64,), (-1,), tuple(range(13))]:
            with self.assertRaises(ValueError):
                e.step([Work(v, ids)], (0,))
        with self.assertRaises(ValueError):
            m.extend(Frame.pack([(1,)], [0], [0]), empty[:1])
        self.assertEqual(m.calls, 0)
        self.assertFalse(e.step([Work(v, (3, 4))], [], decide=lambda *_: None))
        self.assertIs(e.store.view("x"), v)
        self.assertEqual(e.step([Work(v, tuple(range(12)))], [])["x"].shape, (0, 64))

    def test_nonstandard_hybrid_uses_its_actual_state(self):
        c, _ = tiny()
        c.num_hidden_layers, c.full_attention_interval = 3, 2
        c.layer_types = ["linear_attention", "full_attention", "linear_attention"]
        g = torch.Generator().manual_seed(17)
        m = PackedModel(
            c,
            {name: (torch.randn(shape, generator=g) / 8).bfloat16() for name, shape in specs(c).items()},
            lora=True,
        )
        route = Route()

        def endpoint(role):
            db = PlacedStore(m, 8, route, role)
            return Session(Plan(Engine(m, store=db))), db.install(
                "red", 1, TARGET, 2, 1.0, *fixture(c, 17, 2)
            )

        p, red = endpoint("prefill")
        d, other = endpoint("decode")
        self.assertEqual(p.plan.bridges, (1,))
        p.step([Work(p.open("A", adapter=red), (1, 2, 3))], [2])
        p.remember("A")
        v, tail = p.branch("B", (1, 2, 3), (3,), adapter=red)
        self.assertEqual((v.length, tail), (3, ()))
        old = p.store.snapshot(v)
        receiver = Receiver(d, other, p.store.instance)
        ack = route.move("B", Sender(p, d.store.instance), receiver)
        self.assertEqual(receiver.claim(ack), p.current("A").prediction)
        got = d.store.snapshot(d.store.view("B"))
        self.assertEqual(len(got), 6)
        for x, y in zip(old, got, strict=True):
            self.assertTrue(torch.equal(x, y))


class RoutingTests(unittest.TestCase):
    def test_scalar_oracle(self):
        rows = routed("cpu")
        self.assertEqual(rows[0]["calls"], [(0, 1), (1, 1)])
        self.assertEqual(rows[1]["splits"], [0, 3, 6, 8])

    def test_reject_ambiguous_dispatch(self):
        x = torch.ones(1, 4)
        for ids in [[[1, 1]], [[0, 3]], [[-1, 2]], [[1]]]:
            with self.assertRaises(ValueError):
                partition(x, torch.tensor(ids))
        for order, mass in [([0, 0], [0.5, 0.5]), ([0, 1], [0.6, 0.5]), ([0, 1], [-0.1, 1.1])]:
            with self.assertRaises(ValueError):
                combine(x.repeat(2, 1), torch.tensor(order), torch.tensor([mass]))

    def test_bad_block(self):
        x, w = torch.ones(1, 4), router("cpu")
        m = MoE()
        for data, weights in [
            (x, {}),
            (x[:0], w),
            (x * float("inf"), w),
            (x, {**w, "experts.up": w["experts.up"][:2]}),
        ]:
            with self.assertRaises(ValueError):
                m(data, weights)
            self.assertFalse(m.calls)
        for old, new in [
            ("moe.stable_top2@1", "moe.unstable@1"),
            ("@combine(%active,", "@combine(%batch,"),
            ("return %result,", "return %x,"),
        ]:
            text = MLIR.read_text().replace(old, new, 1)
            with self.assertRaises(ValueError):
                MoE(text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
