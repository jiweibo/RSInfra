# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Import and bind the RFC 0006 packed Qwen3.5 text program once."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, pairwise
from pathlib import Path
from types import MappingProxyType

import model_input as inputs
import model_ir
import native
import resources
import torch
from executor import lower
from hf_import import REVISION, load, specs
from iree.compiler import ir
from model_input import require
from torch.nn import functional as F


def validate_tokens(c, tokens):
    """Check the complete text input before either a cold call or a prefix comparison."""
    require(type(tokens) is tuple and all(type(x) is int for x in tokens), "expected integers in tokens")
    require(0 < len(tokens) < 2**31 and all(0 <= x < c.vocab_size for x in tokens), "invalid tokens")
    require(not set(c.blocked_tokens).intersection(tokens), "expected text tokens")


@dataclass(frozen=True)
class Frame:
    tokens: tuple[int, ...]
    positions: tuple[int, ...]
    segments: tuple[int, ...]
    readouts: tuple[int, ...]
    past_splits: tuple[int, ...]

    def validate(self, c):
        validate_tokens(c, self.tokens)
        self.validate_layout(c)

    def validate_layout(self, c):
        t = len(self.tokens)
        require(0 < t < 2**31, "invalid token count")
        for name in model_ir.FRAME[1:]:
            values = getattr(self, name)
            require(
                type(values) is tuple and all(type(x) is int for x in values),
                f"expected integers in {name}",
            )
        require(
            self.segments
            and self.segments[0] == 0
            and self.segments[-1] == t
            and all(a < b for a, b in pairwise(self.segments)),
            "invalid segments",
        )
        require(
            len(self.past_splits) == len(self.segments) and self.past_splits[0] == 0, "invalid past_splits"
        )
        require(self.past_splits[-1] < 2**63, "invalid past_splits")
        require(len(self.positions) == t, "positions length")
        for (l, r), (a, b) in zip(pairwise(self.segments), pairwise(self.past_splits), strict=True):
            expected = inputs.positions(l, r, b - a, c.max_position_embeddings)
            require(self.positions[l:r] == tuple(expected), "invalid positions")
        inputs.readouts(self.readouts, t)

    @classmethod
    def pack(cls, chunks, lengths, readouts):
        chunks, lengths = tuple(chunks), tuple(lengths)
        require(all(type(n) is int and n >= 0 for n in lengths), "invalid past_splits")
        positions = tuple(p for ids, n in zip(chunks, lengths, strict=True) for p in range(n, n + len(ids)))
        return cls(
            tuple(x for ids in chunks for x in ids),
            positions,
            tuple(accumulate(map(len, chunks), initial=0)),
            tuple(readouts),
            tuple(accumulate(lengths, initial=0)),
        )


def verify_model(c, module, *, lora=False):
    """Check the unfused import form, including roles that MLIR types cannot distinguish."""
    module.operation.verify()
    table = ir.SymbolTable(module.operation)
    fn = table["extend"]
    require(
        "rsi.contract" in fn.attributes
        and fn.attributes["rsi.contract"].value == (model_ir.LORA if lora else model_ir.PACKED),
        "unsupported model schema",
    )
    require(len(fn.body.blocks) == 1, "expected one entry block")
    with ir.Location.unknown():
        require(fn.attributes["rsi.config"] == model_ir.packed_config(c), "model config mismatch")
    args = list(fn.arguments)
    weights = specs(c)
    start = len(model_ir.FRAME)
    offset = start + len(weights)
    require(
        len(args) == offset + 2 * len(c.layer_types) + (2 if lora else 0)
        and len(fn.type.results) == 1 + 2 * len(c.layer_types),
        "model arity",
    )
    tensor = model_ir.tensor
    hidden = tensor("?", c.hidden_size)
    uses = model_ir.entry(c, lora=lora).verify(fn)
    w = dict(zip(weights, args[start:offset], strict=True))
    ops = iter(fn.entry_block.operations)

    def expect(opname, inputs, site):
        op = next(ops, None)
        require(
            op is not None and op.operation.name == opname and list(op.operands) == inputs,
            f"unexpected operation or SSA inputs at {site}",
        )
        return op

    def call(name, site, inputs, types):
        op = expect("func.call", inputs, site)
        require(
            op.attributes["rsi.site"].value == site and op.attributes["callee"].value == name,
            f"bad site or callee at {site}",
        )
        decl = table[name]
        require(
            decl.is_external
            and "rsi.native" in decl.attributes
            and decl.attributes["rsi.contract"].value == f"qwen35.packed.{name}@1"
            and decl.attributes["rsi.impl"].value == "torch." + name,
            f"unsupported import {name}",
        )
        require([str(v.type) for v in op.results] == types, f"bad result at {site}")
        return list(op.results)

    def rms(site, value, scale):
        if lora:
            return call("segment_rms", site, [value, scale, args[2]], [hidden])[0]
        return call("rms", site, [value, scale], [hidden])[0]

    embedding = w["embed_tokens.weight"]
    (x,) = call("embed", "embedding", [args[0], embedding], [hidden])
    trig = call("rope", "text_positions", [args[1]], [tensor("?", c.rotary_dim)] * 2)
    outputs = []
    schema = model_ir.schema(c)
    for i, kind in enumerate(c.layer_types):
        prefix, site = f"layers.{i}.", f"decoder.layers[{i}]."
        norm = rms(site + "input_norm", x, w[prefix + "input_layernorm.weight"])
        kv = kind == "full_attention"
        group = prefix + ("self_attn." if kv else "linear_attn.")
        state = args[offset + 2 * i : offset + 2 * i + 2]
        types = [s.type(True) for s in schema[i * 2 : i * 2 + 2]]
        # Independent family constraints, not derived by suffix matching.
        expected = (
            (tensor("?", c.num_key_value_heads, c.head_dim),) * 2
            if kv
            else (
                tensor("?", c.conv_width, c.linear_conv_kernel_dim),
                tensor(
                    "?",
                    c.linear_num_value_heads,
                    c.linear_key_head_dim,
                    c.linear_value_head_dim,
                    dtype="f32",
                ),
            )
        )
        require(tuple(types) == expected, "incompatible state shape")
        for j, role in enumerate(("k", "v") if kv else ("conv", "recurrent")):
            slot = i * 2 + j
            tag = fn.res_attrs[1 + slot]
            require(
                fn.arg_attrs[offset + slot]["rsi.state"].value
                == f"layer{i}.{role}"
                == tag["rsi.state"].value
                and tag["rsi.update"].value == ("append" if kv else "replace")
                and str(state[j].type) == types[j],
                f"invalid state declaration {i}/{role}",
            )
        inputs = [norm, args[2], args[4], *state, *(trig if kv else [])]
        inputs.extend(v for key, v in w.items() if key.startswith(group))
        out, first, second = call(kind, site + kind, inputs, [hidden, *types])
        outputs.extend((first, second))
        x = expect("arith.addf", [x, out], site + "residual").result
        norm = rms(site + "post_norm", x, w[prefix + "post_attention_layernorm.weight"])
        mlp = [w[prefix + f"mlp.{role}_proj.weight"] for role in ("gate", "up", "down")]
        if lora and i == 0:
            (change,) = call("lora_mlp", site + "mlp", [norm, *mlp, args[2], args[-2], args[-1]], [hidden])
        else:
            (change,) = call("mlp", site + "mlp", [norm, *mlp], [hidden])
        x = expect("arith.addf", [x, change], site + "output").result
    norm = rms("final_norm", x, w["norm.weight"])
    (chosen,) = call("select", "readout", [norm, args[3]], [hidden])
    (logits,) = call("head", "tied_head", [chosen, embedding], [tensor("?", c.vocab_size)])
    expect("func.return", [logits, *outputs], "return")
    return uses


def segment_rms(x, weight, segments, *, eps):
    # Preserve the same reduction shape as an independent unpadded call per segment.
    return torch.cat([native.rms(x[None, l:r], weight, eps)[0] for l, r in pairwise(segments.tolist())])


def segment_mlp(x, gate, up, down, segments):
    return torch.cat([native.mlp(x[l:r], gate, up, down) for l, r in pairwise(segments.tolist())])


def mix(c, full, x, segments, past_splits, first, second, *params):
    """Only the stateful mixer sees segment boundaries. KV results contain new rows only."""
    results = []
    for i, ((l, r), (a, b)) in enumerate(
        zip(pairwise(segments.tolist()), pairwise(past_splits.tolist()), strict=True)
    ):
        # Slice first so the singleton batch stride matches an isolated request.
        # Adding it before slicing can change BF16 linear projections in a mixed batch.
        part = x[l:r].unsqueeze(0)
        if full:
            k, v = (s[a:b].transpose(0, 1).unsqueeze(0).contiguous() for s in (first, second))
            cos, sin, *weights = params
            out, k, v = native.attention(c, part, k, v, cos[l:r], sin[l:r], *weights)
            pair = [s[0, :, b - a :].transpose(0, 1) for s in (k, v)]
        else:
            out, conv, rec = native.delta(
                c, part, first[i : i + 1], second[i : i + 1], *params, has_history=b > a
            )
            pair = [conv, rec]
        results.append((out[0], *pair))
    return tuple(torch.cat(values, dim=0) for values in zip(*results, strict=True))


def slot_specs(c, batch, rows):
    for slot in model_ir.schema(c):
        yield (
            (rows if slot.mode == "append" else batch, *slot.tail),
            {"bf16": torch.bfloat16, "f32": torch.float32}[slot.dtype],
        )


def check_slots(c, device, values, batch, rows):
    for i, (s, (shape, dtype)) in enumerate(zip(values, slot_specs(c, batch, rows), strict=True)):
        require(s.shape == shape and s.dtype == dtype and s.device == device, f"invalid slot {i}")


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(freeze, value))
    require(value is None or type(value) in (int, float, str, bool), "unsupported config object")
    return value


@dataclass(frozen=True)
class Config:
    fields: object

    def __getattr__(self, name):
        if name not in self.fields:
            raise AttributeError(name)
        return self.fields[name]


def frozen_config(c):
    return c if isinstance(c, Config) else Config(freeze(vars(c)))


class PackedEntry:
    """Shared frame, state, generation and dispatch checks for bound tensor programs."""

    @property
    def bound_weights(self):
        return self.weights

    def identity(self):
        # Inference tensors have no version counter. Their loader must own an immutable generation.
        return (
            self.lora,
            self.contract,
            self.entry,
            self.generation,
            self.score_type,
            self.c,
            self.schema,
            tuple(
                (
                    id(w),
                    w.data_ptr(),
                    w.dtype,
                    w.device,
                    w.shape,
                    w.stride(),
                    None if w.is_inference() else w._version,
                )
                for w in self.bound_weights
            ),
        )

    def _bind_weights(self):
        self._identity = self.identity()
        self._weight_binding = self.generation, sum(w.nbytes for w in self.bound_weights)

    def check_identity(self):
        require(self.identity() == self._identity, "stale model or weight generation")
        issued, size = self._weight_binding
        resources.permit("weight", issued, self.generation, 0, size, size)

    def extra_inputs(self, frame):
        require(type(frame) is Frame, "input capability mismatch")
        return {}

    @torch.inference_mode()
    def extend(self, frame, states, *, trace=None, execute=None, parameters=()):
        self.check_identity()
        frame.validate(self.c)
        batch = len(frame.segments) - 1
        check_slots(self.c, self.device, states, batch, frame.past_splits[-1])
        require(len(parameters) == (2 if self.lora else 0), "wrong parameter arity")
        if self.lora:
            from lora import check_inputs

            check_inputs(*parameters, batch, self.c, self.device)
        # Segment metadata remains on the host. No device-to-host index readback.
        values = {name: getattr(frame, name) for name in model_ir.FRAME}
        values.update(self.extra_inputs(frame))
        sizes = {"T": len(frame.tokens), "B+1": batch + 1, "R": len(frame.readouts)}
        if self.entry.fusion == "inject":
            sizes["F"] = len(frame.rows)
        elif self.entry.fusion == "memory":
            sizes["M"] = frame.memory_rows
        operands = self.entry.tensors(values, sizes, self.device)
        self.calls += 1
        scores, *pending = (self._execute if execute is None else execute)(
            *operands,
            *self.weights,
            *states,
            *parameters,
            trace=trace,
        )
        require(
            scores.shape == (len(frame.readouts), self.c.vocab_size)
            and scores.dtype == {"bf16": torch.bfloat16, "f32": torch.float32}[self.score_type]
            and scores.device == self.device,
            "bad scores",
        )
        check_slots(self.c, self.device, pending, batch, len(frame.tokens))
        resources.fresh((scores, *pending), (*operands, *self.weights, *states, *parameters))
        return scores, tuple(pending)


class PackedModel(PackedEntry):
    score_type = "bf16"

    def __init__(self, c, weights, *, generation=1, lora=False):
        require(type(generation) is int and generation > 0, "invalid generation")
        require(type(lora) is bool, "expected boolean LoRA mode")
        self.lora = lora
        self.contract = model_ir.LORA if lora else model_ir.PACKED
        self.generation = generation
        self.c = c = frozen_config(c)
        self.schema = model_ir.schema(c)
        self.device = weights["embed_tokens.weight"].device
        expected = specs(c)
        require(weights.keys() == expected.keys(), "weight set mismatch")
        for key, shape in expected.items():
            t = weights[key]
            require(
                t.shape == shape
                and t.dtype == torch.bfloat16
                and t.device == self.device
                and t.is_contiguous(),
                f"invalid weight layout {key}",
            )
        self.weights = tuple(weights[k] for k in expected)
        self.entry = model_ir.entry(c, lora=lora)
        self._bind_weights()
        self.text = model_ir.program(c, packed=True, lora=lora)
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()
        adapters = {
            "torch.embed": F.embedding,
            "torch.rope": partial(native.positions, c),
            "torch.rms": partial(native.rms, eps=c.rms_norm_eps),
            "torch.linear_attention": partial(mix, c, False),
            "torch.full_attention": partial(mix, c, True),
            "torch.mlp": native.mlp,
            "torch.select": lambda x, idx: x.index_select(0, idx),
            "torch.head": F.linear,
        }
        if lora:
            from lora import lora_mlp

            adapters["torch.lora_mlp"] = lora_mlp
            adapters["torch.segment_rms"] = partial(segment_rms, eps=c.rms_norm_eps)
        self.adapters = MappingProxyType(adapters)
        with ir.Context():
            module = ir.Module.parse(self.text)
            self.uses = verify_model(c, module, lora=lora)
            self._execute = lower(module, "extend", adapters)
        self.calls = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = PackedModel(*load(args.model, "cpu"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(model.text)
    print(
        json.dumps(
            {
                "schema": model_ir.PACKED,
                "revision": REVISION,
                "weights": len(model.weights),
                "slots": len(model.schema),
                "sha256": model.digest,
            }
        )
    )
