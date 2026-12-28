"""Closed import of the unquantized GPT-NeoX parallel residual ABI (RFC 0021)."""

import hashlib
import json
import math
import sys
from functools import partial
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import torch
from iree.compiler import ir
from iree.compiler.dialects import arith, func
from safetensors.torch import load
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35"))
import hf_import
import model_ir
from executor import lower
from packed_model import PackedEntry, PackedModel, frozen_config, require

MODEL = "EleutherAI/pythia-14m"
REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"
FILES = {
    "config.json": "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "model.safetensors": "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
}
ENTRY = "neox.packed_extend@1"
EMBED, HEAD = "gpt_neox.embed_in.weight", "embed_out.weight"
FIXED = {
    "architectures": ["GPTNeoXForCausalLM"],
    "model_type": "gpt_neox",
    "attention_bias": True,
    "hidden_act": "gelu",
    "attention_dropout": 0.0,
    "hidden_dropout": 0.0,
    "use_cache": True,
    "use_parallel_residual": True,
    "rope_scaling": None,
    "torch_dtype": "float16",
}
DIMS = {
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "num_hidden_layers",
    "num_attention_heads",
}
NUMERIC = {"layer_norm_eps", "rotary_emb_base", "rotary_pct"}
METADATA = {"bos_token_id", "eos_token_id", "classifier_dropout", "initializer_range", "transformers_version"}


def config(raw):
    require(type(raw) is dict, "expected GPT-NeoX configuration")
    required = FIXED.keys() | DIMS | NUMERIC | {"tie_word_embeddings"}
    require(not (unknown := raw.keys() - required - METADATA), f"unknown semantics {sorted(unknown)}")
    require(not (missing := required - raw.keys()), f"missing fields {sorted(missing)}")
    for name, value in FIXED.items():
        require(type(raw[name]) is type(value) and raw[name] == value, f"unsupported {name}")
    require(type(raw["tie_word_embeddings"]) is bool, "invalid sharing policy")
    for name in DIMS:
        require(type(raw[name]) is int and 0 < raw[name] < 2**31, f"invalid {name}")
    for name in NUMERIC:
        x = raw[name]
        require(type(x) in (int, float) and math.isfinite(x) and x > 0, f"invalid {name}")
    require(raw["num_hidden_layers"] <= 256, "too many layers for unrolled import")
    c = SimpleNamespace(**{k: raw[k] for k in required})
    require(c.hidden_size % c.num_attention_heads == 0, "nonintegral head size")
    c.head_dim = c.hidden_size // c.num_attention_heads
    width = c.head_dim * c.rotary_pct
    require(0 < width <= c.head_dim and width % 2 == 0, "expected an even rotary width")
    c.rotary_dim = int(width)
    c.layer_types = ("full_attention",) * c.num_hidden_layers
    c.num_key_value_heads = c.num_attention_heads
    c.kv_dtype = "f32"
    c.blocked_tokens = ()
    return frozen_config(c)


def shapes(c):
    h, m = c.hidden_size, c.intermediate_size
    specs = {EMBED: (c.vocab_size, h)}
    if not c.tie_word_embeddings:
        specs[HEAD] = specs[EMBED]
    for i in range(c.num_hidden_layers):
        for kind, size in (
            ("input_layernorm", (h,)),
            ("attention.query_key_value", (3 * h, h)),
            ("attention.dense", (h, h)),
            ("post_attention_layernorm", (h,)),
            ("mlp.dense_h_to_4h", (m, h)),
            ("mlp.dense_4h_to_h", (h, m)),
        ):
            path = f"gpt_neox.layers.{i}.{kind}"
            specs[path + ".weight"] = size
            specs[path + ".bias"] = (size[0],)
    for name in ("weight", "bias"):
        specs["gpt_neox.final_layer_norm." + name] = (h,)
    return specs


def program(c):
    slots, params = model_ir.schema(c), shapes(c)
    with ir.Context(), ir.Location.unknown():

        def ty(*dims, dtype="f32"):
            return ir.Type.parse(model_ir.tensor(*dims, dtype=dtype))

        m = ir.Module.create()
        hidden, trig = ty("?", c.hidden_size), ty("?", c.rotary_dim)
        frame = [ty("?", dtype=t) for t in ("i64", "i64", "i32", "i32", "i64")]
        states = [ir.Type.parse(s.type(True)) for s in slots]
        inputs = [*frame, *(ty(*shape) for shape in params.values()), *states]
        scores = ty("?", c.vocab_size)
        with ir.InsertionPoint(m.body):
            fn = func.FuncOp("extend", (inputs, [scores, *states]))
        tag = ir.StringAttr.get
        fn.attributes["rsi.contract"] = tag(ENTRY)
        fn.attributes["rsi.tied"] = ir.BoolAttr.get(c.tie_word_embeddings)
        fn.attributes["rsi.config"] = ir.DictAttr.get(
            {
                "layers": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), c.num_hidden_layers),
                "context": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), c.max_position_embeddings),
                "epsilon": ir.FloatAttr.get(ir.F64Type.get(), c.layer_norm_eps),
                "theta": ir.FloatAttr.get(ir.F64Type.get(), c.rotary_emb_base),
            }
        )
        tags = [{"rsi.input": tag(name)} for name in model_ir.FRAME]
        tags.extend({"rsi.weight": tag(name)} for name in params)
        tags.extend({"rsi.state": tag(s.name)} for s in slots)
        fn.arg_attrs = ir.ArrayAttr.get([ir.DictAttr.get(x) for x in tags])
        fn.res_attrs = ir.ArrayAttr.get(
            [
                ir.DictAttr.get({}),
                *(ir.DictAttr.get({"rsi.state": tag(s.name), "rsi.update": tag(s.mode)}) for s in slots),
            ]
        )
        imports = {}

        def call(name, site, args, results):
            if name not in imports:
                with ir.InsertionPoint(m.body):
                    decl = func.FuncOp(name, ([a.type for a in args], results), visibility="private")
                decl.attributes["rsi.contract"] = tag(f"neox.packed.{name}@1")
                decl.attributes["rsi.native"] = ir.UnitAttr.get()
                decl.attributes["rsi.impl"] = tag("torch." + name)
                imports[name] = decl
            op = func.CallOp(imports[name], args)
            op.attributes["rsi.site"] = tag(site)
            return list(op.results)

        with ir.InsertionPoint(fn.add_entry_block()):
            tokens, positions, segments, rows, splits, *rest = fn.arguments
            w = dict(zip(params, rest[: len(params)], strict=True))
            previous = iter(rest[len(params) :])
            (x,) = call("embed", "embedding", [tokens, w[EMBED]], [hidden])
            angles = call("rope", "text_positions", [positions], [trig, trig])
            updates = []

            def pair(path):
                return [w[path + suffix] for suffix in (".weight", ".bias")]

            for i in range(c.num_hidden_layers):
                site, name = f"decoder.layers[{i}].", f"gpt_neox.layers.{i}."
                (a,) = call(
                    "norm", site + "input_norm", [x, segments, *pair(name + "input_layernorm")], [hidden]
                )
                k, v = next(previous), next(previous)
                y, dk, dv = call(
                    "attention",
                    site + "full_attention",
                    [
                        a,
                        segments,
                        splits,
                        k,
                        v,
                        *angles,
                        *pair(name + "attention.query_key_value"),
                        *pair(name + "attention.dense"),
                    ],
                    [hidden, k.type, v.type],
                )
                updates.extend((dk, dv))
                (b,) = call(
                    "norm",
                    site + "post_norm",
                    [x, segments, *pair(name + "post_attention_layernorm")],
                    [hidden],
                )
                (z,) = call(
                    "mlp",
                    site + "mlp",
                    [b, segments, *pair(name + "mlp.dense_h_to_4h"), *pair(name + "mlp.dense_4h_to_h")],
                    [hidden],
                )
                x = arith.AddFOp(arith.AddFOp(z, y).result, x).result
            (x,) = call("norm", "final_norm", [x, segments, *pair("gpt_neox.final_layer_norm")], [hidden])
            head = w[EMBED] if c.tie_word_embeddings else w[HEAD]
            (out,) = call(
                "head", "tied_head" if c.tie_word_embeddings else "head", [x, head, segments], [scores]
            )
            (out,) = call("select", "readout", [out, rows], [scores])
            func.ReturnOp([out, *updates])
        m.operation.verify()
        return str(m)


def rope(c, positions):
    d = c.rotary_dim
    inv = 1 / (c.rotary_emb_base ** (torch.arange(0, d, 2, device=positions.device).float() / d))
    phase = torch.outer(positions.float(), inv).repeat(1, 2)
    return phase.cos(), phase.sin()


def segmented(fn, x, segments, *weights):
    # Preserve the independent GEMM/reduction shape of each request.
    return torch.cat([fn(x[l:h], *weights) for l, h in pairwise(segments.tolist())])


def attention(c, x, segments, splits, old_k, old_v, cos, sin, qkv, bias, dense, out_bias):
    d, r = c.head_dim, c.rotary_dim
    projected = segmented(F.linear, x, segments, qkv, bias).view(len(x), c.num_attention_heads, 3 * d)
    q, k, v = projected.chunk(3, dim=-1)

    def rotate(t):
        a, b = t[:, :, :r].chunk(2, dim=-1)
        curved = t[:, :, :r] * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]
        return torch.cat((curved, t[:, :, r:]), dim=-1)

    q, k = rotate(q), rotate(k)
    outputs = []
    for (l, h), (a, b) in zip(pairwise(segments.tolist()), pairwise(splits.tolist()), strict=True):
        keys = torch.cat((old_k[a:b], k[l:h]))
        values = torch.cat((old_v[a:b], v[l:h]))
        scores = q[l:h].transpose(0, 1) @ keys.permute(1, 2, 0) * (d**-0.5)
        future = torch.ones(h - l, len(keys), dtype=torch.bool, device=x.device).triu(1 + b - a)
        probs = scores.masked_fill(future, -torch.inf).softmax(-1)
        outputs.append((probs @ values.transpose(0, 1)).transpose(0, 1))
    context = torch.cat(outputs).reshape_as(x)
    return (
        segmented(F.linear, context, segments, dense, out_bias),
        k,
        v.clone(memory_format=torch.contiguous_format),
    )


class NeoX(PackedEntry):
    contract, score_type, generation, lora = ENTRY, "f32", 1, False

    def __init__(self, raw, tensors, device="cpu", *, text=None):
        c = self.c = config(raw)
        expected = shapes(c)
        require(
            expected.keys() == tensors.keys(),
            f"weight set mismatch {sorted(expected.keys() ^ tensors.keys())}",
        )
        for key, shape in expected.items():
            t = tensors[key]
            require(t.shape == shape and t.dtype == torch.float16 and t.is_contiguous(), f"bad weight {key}")
            require(torch.isfinite(t).all().item(), f"nonfinite weight {key}")
        require(len({v.data_ptr() for v in tensors.values()}) == len(expected), "unexpected weight alias")
        with torch.inference_mode(False):
            self.weights = tuple(tensors[key].to(device=device, dtype=torch.float32) for key in expected)
        self.device = self.weights[0].device
        self.schema = model_ir.schema(c)
        self.text = program(c)
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()
        adapters = {
            "torch.embed": F.embedding,
            "torch.rope": partial(rope, c),
            "torch.norm": partial(
                segmented, lambda x, w, b: F.layer_norm(x, (c.hidden_size,), w, b, c.layer_norm_eps)
            ),
            "torch.attention": partial(attention, c),
            "torch.mlp": partial(segmented, lambda x, w, b, v, a: F.linear(F.gelu(F.linear(x, w, b)), v, a)),
            "torch.select": lambda x, ids: x.index_select(0, ids),
            "torch.head": lambda x, head, splits: segmented(F.linear, x, splits, head),
        }
        with ir.Context():
            module = ir.Module.parse(self.text if text is None else text)
            module.operation.verify()
            # This ABI accepts only the canonical unoptimized family expansion, including SSA wiring.
            require(str(module) == self.text, "unexpected NeoX import or SSA wiring")
            self._execute = lower(module, "extend", adapters)
        self._identity = self.identity()
        self.calls = 0


def import_model(root, device="cpu", *, lora=False):
    """Select by explicit architecture. The pinned loaders validate all bytes independently."""
    root = Path(root)
    data = (root / "config.json").read_bytes()
    raw = json.loads(data)
    require(type(raw) is dict, "invalid model configuration")
    if raw.get("model_type") == "qwen3_5":
        return PackedModel(*hf_import.load(root, device), lora=lora)
    require(raw.get("model_type") == "gpt_neox", "unknown model family")
    require(lora is False, "NeoX has no adapter ABI")
    config(raw)

    def checked(name, payload):
        require(hashlib.sha256(payload).hexdigest() == FILES[name], f"expected {MODEL}@{REVISION} {name}")
        return payload

    checked("config.json", data)
    weights = checked("model.safetensors", (root / "model.safetensors").read_bytes())
    return NeoX(raw, load(weights), device)
