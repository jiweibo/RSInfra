# /// script
# requires-python = ">=3.12"
# dependencies = ["iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Weight-free contract tests. The separate verify.py run exercises the real snapshot."""

import unittest
from copy import deepcopy

import model_ir
from hf_import import PREFIX, WEIGHTS, check_weights, config, specs
from iree.compiler import ir


def fixture():
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "tie_word_embeddings": True,
            "dtype": "bfloat16",
            "mamba_ssm_dtype": "float32",
            "num_hidden_layers": 24,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 6,
            "full_attention_interval": 4,
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "vocab_size": 248320,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
        },
    }


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.raw = fixture()
        self.c = config(self.raw)

    def test_incompatible_config(self):
        for name, value in (
            ("layer_types", ["linear_attention"] * 24),
            ("hidden_act", "relu"),
            ("num_key_value_heads", 3),
            ("tie_word_embeddings", False),
            ("attn_output_gate", False),
            ("attention_bias", True),
        ):
            raw = deepcopy(self.raw)
            raw["text_config"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                config(raw)
        self.raw["text_config"]["rope_parameters"]["partial_rotary_factor"] = 0.5
        with self.assertRaisesRegex(ValueError, "MRoPE"):
            config(self.raw)

    def test_missing_wrong_and_unexpected_weights(self):
        shapes = specs(self.c)
        self.assertEqual(len(shapes), 320)
        self.assertEqual(shapes["layers.3.self_attn.q_proj.weight"], (4096, 1024))
        self.assertEqual(shapes["layers.0.linear_attn.conv1d.weight"], (6144, 1, 4))
        tensors = {
            PREFIX + k: (s, "F32" if k.endswith((".A_log", "linear_attn.norm.weight")) else "BF16")
            for k, s in shapes.items()
        }
        tensors["model.visual.extra"] = tensors["mtp.extra"] = ((1,), "BF16")

        def check(data):
            check_weights(self.c, dict.fromkeys(data, WEIGHTS), data)

        check(tensors)
        key = PREFIX + "layers.3.self_attn.q_proj.weight"
        for entry in (None, ((2048, 1024), "BF16"), ((4096, 1024), "F32")):
            data = tensors.copy()
            data.pop(key)
            if entry is not None:
                data[key] = entry
            with self.assertRaisesRegex(ValueError, "q_proj"):
                check(data)
        with self.assertRaisesRegex(ValueError, "untied"):
            check({**tensors, "lm_head.weight": ((248320, 1024), "BF16")})
        with self.assertRaisesRegex(ValueError, "index"):
            check_weights(self.c, {}, tensors)

    def test_explicit_state_and_tied_head(self):
        with ir.Context():
            module = ir.Module.parse(model_ir.program(self.c))
            entry = ir.SymbolTable(module.operation)["extend"]
            self.assertEqual(len(entry.arguments), 2 + 320 + 48)
            self.assertEqual(len(entry.type.results), 49)
            calls = model_ir.find_ops(entry, "func.call")
            self.assertEqual(calls[0].operands[1], calls[-1].operands[1])
            self.assertEqual(len(model_ir.find_ops(entry, "arith.addf")), 48)
            self.assertEqual(str(entry.type.results[2]), "tensor<1x16x128x128xf32>")
            self.assertEqual(str(entry.type.results[7]), "tensor<1x2x?x256xbf16>")

    def test_layer_state_slots_and_return_order(self):
        with ir.Context():
            module = ir.Module.parse(model_ir.program(self.c))
            entry = ir.SymbolTable(module.operation)["extend"]
            calls = {op.attributes["rsi.site"].value: op for op in model_ir.find_ops(entry, "func.call")}
            outputs = list(entry.entry_block.operations)[-1].operands
            first_state = 2 + len(specs(self.c))
            for i, kind in enumerate(self.c.layer_types):
                mixer = calls[f"decoder.layers[{i}].{kind}"]
                roles = ("k", "v") if kind == "full_attention" else ("conv", "recurrent")
                for j, role in enumerate(roles):
                    slot = 2 * i + j
                    arg = first_state + slot
                    with self.subTest(layer=i, role=role):
                        self.assertEqual(entry.arg_attrs[arg]["rsi.state"].value, f"layer{i}.{role}")
                        self.assertEqual(entry.arguments[arg], mixer.operands[1 + j])
                        self.assertEqual(outputs[1 + slot], mixer.results[1 + j])

    def test_cuda_registry_recurses_and_guards(self):
        text = model_ir.program(self.c)
        with ir.Context(), ir.Location.unknown():

            def pick(i, req, choices, log):
                self.assertEqual(len(choices), 3, log)
                return list(choices)[-1]

            module, bindings = model_ir.bind(self.c, text, 22, pick)
            self.assertEqual(len(bindings), 24)
            self.assertEqual(len(model_ir.find_ops(module, "arith.mulf")), 24)

            def fallback(i, req, choices, log):
                self.assertEqual(list(choices), [model_ir.BASELINE])
                self.assertIn("outside", str(log))
                return model_ir.BASELINE

            _, bindings = model_ir.bind(self.c, text, 65, fallback)
            self.assertEqual(set(bindings.values()), {model_ir.BASELINE})


if __name__ == "__main__":
    unittest.main(verbosity=2)
