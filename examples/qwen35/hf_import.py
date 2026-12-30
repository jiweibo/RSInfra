"""Import the pinned Qwen3.5-0.8B text checkpoint without importing Transformers."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
PREFIX = "model.language_model."
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    INDEX: "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    WEIGHTS: "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}


def verify_snapshot(root):
    for name, expected in FILES.items():
        with (root / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{name}: expected {MODEL}@{REVISION}, got sha256={digest}")


def config(raw):
    text = raw["text_config"]
    for field, expected in {
        "model_type": "qwen3_5_text",
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        "mamba_ssm_dtype": "float32",
    }.items():
        if text.get(field) != expected:
            raise ValueError(f"unsupported text_config.{field}: {text.get(field)}")
    if (
        raw["model_type"] != "qwen3_5"
        or raw["architectures"] != ["Qwen3_5ForConditionalGeneration"]
        or raw.get("tie_word_embeddings") is not True
        or "quantization_config" in raw
    ):
        raise ValueError("expected unquantized Qwen3.5 with a tied output head")
    c = SimpleNamespace(**text)
    c.blocked_tokens = (248053, 248054, 248055, 248056, 248057)
    c.kv_dtype = "bf16"
    if len(c.layer_types) != c.num_hidden_layers or c.full_attention_interval < 1:
        raise ValueError("inconsistent layer count/interval")
    for i, kind in enumerate(c.layer_types):
        full = (i + 1) % c.full_attention_interval == 0
        if kind != ("full_attention" if full else "linear_attention"):
            raise ValueError(f"layer_types[{i}] incompatible with full_attention_interval")
    if (
        c.num_attention_heads % c.num_key_value_heads
        or c.linear_num_value_heads != c.linear_num_key_heads
        or c.linear_conv_kernel_dim < 1
        or c.rms_norm_eps <= 0
    ):
        raise ValueError("unsupported attention dimensions or epsilon")
    rope = c.rope_parameters
    c.rotary_dim = int(c.head_dim * rope["partial_rotary_factor"])
    if (
        rope["rope_type"] != "default"
        or not rope["mrope_interleaved"]
        or rope["rope_theta"] <= 0
        or not 0 < c.rotary_dim <= c.head_dim
        or c.rotary_dim != 2 * sum(rope["mrope_section"])
    ):
        raise ValueError("unsupported partial MRoPE")
    c.key_width = c.linear_num_key_heads * c.linear_key_head_dim
    c.value_width = c.linear_num_value_heads * c.linear_value_head_dim
    c.conv_width = 2 * c.key_width + c.value_width
    return c


def specs(c):
    """Order also defines the explicit parameter slots of the MLIR module."""
    h, m = c.hidden_size, c.intermediate_size
    result = {"embed_tokens.weight": (c.vocab_size, h), "norm.weight": (h,)}
    for i, kind in enumerate(c.layer_types):
        fields = {
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
            "mlp.gate_proj.weight": (m, h),
            "mlp.up_proj.weight": (m, h),
            "mlp.down_proj.weight": (h, m),
        }
        if kind == "linear_attention":
            heads = c.linear_num_value_heads
            fields.update(
                {
                    "linear_attn." + key: shape
                    for key, shape in {
                        "in_proj_qkv.weight": (c.conv_width, h),
                        "conv1d.weight": (c.conv_width, 1, c.linear_conv_kernel_dim),
                        "in_proj_z.weight": (c.value_width, h),
                        "in_proj_a.weight": (heads, h),
                        "in_proj_b.weight": (heads, h),
                        "A_log": (heads,),
                        "dt_bias": (heads,),
                        "norm.weight": (c.linear_value_head_dim,),
                        "out_proj.weight": (h, c.value_width),
                    }.items()
                }
            )
        else:
            dim = c.head_dim
            q, kv = c.num_attention_heads * dim, c.num_key_value_heads * dim
            fields.update(
                {
                    "self_attn." + key: shape
                    for key, shape in {
                        "q_proj.weight": (2 * q, h),
                        "k_proj.weight": (kv, h),
                        "v_proj.weight": (kv, h),
                        "q_norm.weight": (dim,),
                        "k_norm.weight": (dim,),
                        "o_proj.weight": (h, q),
                    }.items()
                }
            )
        result.update({f"layers.{i}.{key}": shape for key, shape in fields.items()})
    return result


def check_weights(c, index, tensors):
    expected = specs(c)
    if set(index) != set(tensors) or set(index.values()) != {WEIGHTS}:
        raise ValueError("safetensors keys or shard name do not match index")
    for name, shape in expected.items():
        key = PREFIX + name
        dtype = "F32" if name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")) else "BF16"
        if tensors.get(key) != (shape, dtype):
            raise ValueError(f"{key}: expected {shape} {dtype}, got {tensors.get(key, 'missing')}")
    text_keys = {PREFIX + name for name in expected}
    unknown = [k for k in index if k not in text_keys and not k.startswith(("model.visual.", "mtp."))]
    if unknown:
        raise ValueError(f"unexpected keys or untied output head: {unknown[:3]}")
    return expected


def load(path, device="cuda"):
    import torch
    from safetensors import safe_open

    root = Path(path)
    c = config(json.loads((root / "config.json").read_text()))
    index = json.loads((root / INDEX).read_text())["weight_map"]
    with safe_open(root / WEIGHTS, framework="pt", device="cpu") as f:
        keys = f.keys()
        tensors = {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in keys}
        expected = check_weights(c, index, tensors)
        verify_snapshot(root)
        # Match Transformers' explicit dtype=bf16, including the 36 source F32 tensors.
        # Versioned tensors let previously bound plans detect ordinary in-place mutations.
        with torch.inference_mode(False):
            weights = {
                name: f.get_tensor(PREFIX + name).to(device=device, dtype=torch.bfloat16)
                for name in expected
            }
    return c, weights
