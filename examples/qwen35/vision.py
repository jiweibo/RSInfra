"""RFC 0025. Image-only Qwen3.5 vision parameters, MLIR and Torch operator implementations."""

import hashlib
import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import model_input
import model_ir
import resources
import torch
from executor import lower
from hf_import import REVISION, WEIGHTS
from iree.compiler import ir
from iree.compiler.dialects import arith, func
from packed_model import require
from safetensors import safe_open
from torch.nn import functional as F

PROCESSOR = "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
PREFIX = "model.visual."
START, END, PAD, IMAGE, VIDEO = range(248053, 248058)


@dataclass(frozen=True)
class Vision:
    depth: int = 12
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_heads: int = 12
    num_position_embeddings: int = 2304
    out_hidden_size: int = 1024
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    in_channels: int = 3

    @property
    def width(self):
        return self.in_channels * self.temporal_patch_size * self.patch_size**2


def config(raw, processor):
    require(
        hashlib.sha256(processor).hexdigest() == PROCESSOR, f"expected preprocessor_config.json at {REVISION}"
    )
    v = Vision()
    expected = {
        **vars(v),
        "model_type": "qwen3_5",
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
        "initializer_range": 0.02,
    }
    actual = raw.get("vision_config")
    require(
        json.dumps(expected, sort_keys=True) == json.dumps(actual, sort_keys=True),
        "unsupported vision_config",
    )
    require(raw["text_config"]["hidden_size"] == v.out_hidden_size, "image projection width")
    for key, value in [("vision_start", START), ("vision_end", END), ("image", IMAGE), ("video", VIDEO)]:
        field = key + "_token_id"
        require(type(raw.get(field)) is int and raw[field] == value, "bad " + field)
    return v


def specs(v):
    h, m = v.hidden_size, v.intermediate_size
    params = {}

    def pair(name, shape):
        params[PREFIX + name + ".weight"] = shape
        params[PREFIX + name + ".bias"] = (shape[0],)

    pair("patch_embed.proj", (h, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size))
    params[PREFIX + "pos_embed.weight"] = (v.num_position_embeddings, h)
    for i in range(v.depth):
        path = f"blocks.{i}."
        for name, dims in (
            ("norm1", (h,)),
            ("attn.qkv", (3 * h, h)),
            ("attn.proj", (h, h)),
            ("norm2", (h,)),
            ("mlp.linear_fc1", (m, h)),
            ("mlp.linear_fc2", (h, m)),
        ):
            pair(path + name, dims)
    merged = h * v.spatial_merge_size**2
    pair("merger.norm", (h,))
    pair("merger.linear_fc1", (merged, merged))
    pair("merger.linear_fc2", (v.out_hidden_size, merged))
    return params


def load_vision(root, processor, device):
    # hf_import.load has already checked the complete file digest and index against this revision.
    root = Path(root)
    v = config(json.loads((root / "config.json").read_bytes()), Path(processor).read_bytes())
    expected = specs(v)
    with safe_open(root / WEIGHTS, framework="pt", device="cpu") as f, torch.inference_mode(False):
        keys = f.keys()
        names = {k for k in keys if k.startswith(PREFIX)}
        require(names == expected.keys(), f"vision keys {sorted(names ^ expected.keys())[:3]}")
        weights = {name: f.get_tensor(name).to(device) for name in expected}
    return v, weights


def entry(v):
    return model_input.Entry(
        "qwen35.image_encode@1",
        "encode",
        (
            model_input.Field("patches", "f32", ("N", v.width)),
            model_input.Field("grid_thw", "i64", ("J", 3)),
        ),
        model_input.parameters(specs(v), "bf16"),
        (model_input.Field("features", "bf16", ("F", v.out_hidden_size), "result"),),
        consumers=(
            ("patches", (("vision.patch", 0),)),
            ("grid_thw", (("vision.patch", 1), *((f"blocks.{i}.attn", 3) for i in range(v.depth)))),
        ),
    )


def program(v):
    """One ordered image group per request. All layer order, residuals and parameters are explicit SSA."""
    params = specs(v)
    with ir.Context(), ir.Location.unknown():

        def ty(*dims, dtype="bf16"):
            return ir.Type.parse(model_ir.tensor(*dims, dtype=dtype))

        module = ir.Module.create()
        hidden = ty("?", v.hidden_size)
        feat = ty("?", v.out_hidden_size)
        trig = ty("?", v.hidden_size // v.num_heads, dtype="f32")
        tag = ir.StringAttr.get
        with ir.InsertionPoint(module.body):
            fn = entry(v).declare()
        fn.attributes["rsi.merge"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), v.spatial_merge_size)
        imports = {}

        def call(name, site, values, returns):
            if name not in imports:
                with ir.InsertionPoint(module.body):
                    decl = func.FuncOp(name, ([x.type for x in values], returns), visibility="private")
                decl.attributes["rsi.native"] = ir.UnitAttr.get()
                decl.attributes["rsi.contract"] = tag(f"qwen35.image.{name}@1")
                decl.attributes["rsi.impl"] = tag("torch." + name)
                imports[name] = decl
            op = func.CallOp(imports[name], values)
            op.attributes["rsi.site"] = tag(site)
            return list(op.results)

        with ir.InsertionPoint(fn.add_entry_block()):
            pixels, grid, *args = fn.arguments
            w = dict(zip(params, args, strict=True))

            def pair(name):
                return [w[PREFIX + name + ".weight"], w[PREFIX + name + ".bias"]]

            x, cos, sin = call(
                "patch",
                "vision.patch",
                [pixels, grid, *pair("patch_embed.proj"), w[PREFIX + "pos_embed.weight"]],
                [hidden, trig, trig],
            )
            for i in range(v.depth):
                p = f"blocks.{i}."
                (change,) = call(
                    "vision_attention",
                    p + "attn",
                    [x, cos, sin, grid, *pair(p + "norm1"), *pair(p + "attn.qkv"), *pair(p + "attn.proj")],
                    [hidden],
                )
                x = arith.AddFOp(x, change).result
                (change,) = call(
                    "vision_mlp",
                    p + "mlp",
                    [x, *pair(p + "norm2"), *pair(p + "mlp.linear_fc1"), *pair(p + "mlp.linear_fc2")],
                    [hidden],
                )
                x = arith.AddFOp(x, change).result
            (out,) = call(
                "merge",
                "vision.merger",
                [x, *pair("merger.norm"), *pair("merger.linear_fc1"), *pair("merger.linear_fc2")],
                [feat],
            )
            func.ReturnOp([out])
        module.operation.verify()
        return str(module)


def positions(v, h, w, table):
    # Coordinates in the same merge-block order as the flattened processor output.
    m = v.spatial_merge_size
    dev = table.device
    order = torch.arange(h * w, device=dev).reshape(h // m, m, w // m, m).transpose(1, 2).reshape(-1)
    y, x = order // w, order % w
    side = math.isqrt(v.num_position_embeddings)
    a = torch.linspace(0, side - 1, h, device=dev)[y]
    b = torch.linspace(0, side - 1, w, device=dev)[x]
    row, col = a.long(), b.long()
    da, db = a - row, b - col
    corners = []
    for dr, dy in enumerate((1 - da, da)):
        for dc, dx in enumerate((1 - db, db)):
            at = (row + dr).clamp_max(side - 1) * side + (col + dc).clamp_max(side - 1)
            corners.append(table[at] * (dy * dx)[:, None])
    return torch.stack(corners), torch.stack((y, x), 1)


def patch(v, pixels, grid, kernel, bias, table):
    corners, coords = zip(*(positions(v, h, w, table) for _, h, w in grid.tolist()), strict=True)
    pos = torch.cat(corners, 1).sum(0).to(kernel.dtype)
    data = pixels.to(kernel.dtype).view(-1, *kernel.shape[1:])
    hidden = F.conv3d(data, kernel, bias, stride=kernel.shape[2:]).flatten(1) + pos
    half = v.hidden_size // v.num_heads // 2
    inv = 1 / (10000.0 ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    angle = (torch.cat(coords)[..., None] * inv.to(pixels.device)).flatten(1).repeat(1, 2)
    return hidden, angle.cos(), angle.sin()


def norm(x, weight, bias):
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps=1e-6)


def attention(v, x, cos, sin, grid, scale, shift, qkv, bias, out, offset):
    def rotate(t):
        a, b = t.float().chunk(2, dim=-1)
        return (t.float() * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]).to(t.dtype)

    proj = F.linear(norm(x, scale, shift), qkv, bias)
    q, k, value = proj.view(len(x), 3, v.num_heads, -1).unbind(1)
    # Joint projections preserve the original reduction shapes. Attention stays image-local.
    lengths = grid.prod(1).tolist()
    pieces = []
    for query, key, val in zip(*(t.split(lengths) for t in (rotate(q), rotate(k), value)), strict=True):
        scores = query.transpose(0, 1) @ key.permute(1, 2, 0) * q.size(-1) ** -0.5
        probs = scores.softmax(-1, dtype=torch.float32).to(x.dtype)
        pieces.append((probs @ val.transpose(0, 1)).transpose(0, 1))
    context = torch.cat(pieces).reshape_as(x)
    return F.linear(context, out, offset)


def project(x, scale, shift, w, b, v, a, *, merge):
    data = norm(x, scale, shift).view(-1, w.size(1))
    return F.linear(F.gelu(F.linear(data, w, b), approximate="none" if merge else "tanh"), v, a)


class Encoder:
    def __init__(self, v, params, device, *, text=None):
        expected = specs(v)
        require(params.keys() == expected.keys(), "vision parameter manifest")
        for name, shape in expected.items():
            t = params[name]
            require(
                t.shape == shape
                and t.dtype == torch.bfloat16
                and t.device == device
                and t.is_contiguous()
                and not t.is_inference(),
                "bad vision parameter " + name,
            )
        self.v = v
        self.entry = entry(v)
        self.weights = tuple(params[k] for k in expected)
        self.text = program(v)
        self.calls = 0
        self.history = []
        adapters = {
            "torch.patch": partial(patch, v),
            "torch.vision_attention": partial(attention, v),
            "torch.vision_mlp": partial(project, merge=False),
            "torch.merge": partial(project, merge=True),
        }
        with ir.Context():
            m = ir.Module.parse(self.text if text is None else text)
            m.operation.verify()
            require(str(m) == self.text, "vision contract or weight wiring")
            self.uses = self.entry.verify(ir.SymbolTable(m.operation)["encode"])
            self.run = lower(m, "encode", adapters)

    def identity(self):
        return (
            self.v,
            self.entry,
            self.run,
            tuple((id(w), w.data_ptr(), w._version) for w in self.weights),
        )

    def __call__(self, pixels, grid):
        require(type(grid) is tuple and grid, "empty image group")
        patches = 0
        for shape in grid:
            require(
                type(shape) is tuple and len(shape) == 3 and all(type(i) is int and i > 0 for i in shape),
                "bad encoder grid",
            )
            t, h, w = shape
            require(
                t == 1 and h % 2 == w % 2 == 0 and h * w <= 65536 and self.v.spatial_merge_size == 2,
                "unsupported grid or merge",
            )
            patches += h * w
        require(
            pixels.shape == (patches, self.v.width)
            and pixels.is_contiguous()
            and pixels.dtype == torch.float32
            and pixels.device == self.weights[0].device,
            "bad patch tensor",
        )
        args = self.entry.tensors(
            {"patches": pixels, "grid_thw": grid}, {"N": patches, "J": len(grid)}, pixels.device
        )
        record = []
        self.history.append(record)
        self.calls += 1
        features = self.run(
            *args,
            *self.weights,
            trace=lambda name, *_: record.append(name),
        )
        resources.fresh((features,), (*args, *self.weights), "vision output alias")
        return features
