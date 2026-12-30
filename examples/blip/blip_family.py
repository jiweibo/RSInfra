"""RFC 0034. Closed BLIP captioning import and its two MLIR entry points."""

import hashlib
import io
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch
from iree.compiler import ir
from iree.compiler.dialects import arith, func
from iree.compiler.dialects.tensor import ConcatOp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35"))
import model_input as inputs
import model_ir
import resources
from framework import Implementation, Registry, link, resolve, tagged_request
from model_input import Field, require

MODEL = "Salesforce/blip-image-captioning-base"
REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
FILES = {
    "config.json": "f7846f82f4e2c4a2ccbab9ae8b0e44873540a271a76a1288effd078180c13a82",
    "preprocessor_config.json": "065c10ec97edc5081fbd9655b3d9d25e2647ea6d5dab873325e88eed12d80a7d",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "5c7f96096284c55e539eff95f4451c19efc34258ddb975a4400d052b77301e5e",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "pytorch_model.bin": "d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767",
}
ENCODE, EXTEND = "blip.image_encode@1", "blip.memory_extend@1"
VISION = "vision_model."
BERT = "text_decoder.bert."
EMBED = BERT + "embeddings."
WORD = EMBED + "word_embeddings.weight"
HEAD = "text_decoder.cls.predictions."


@dataclass(frozen=True)
class Config:
    hidden_size: int = 768
    layers: int = 12
    num_key_value_heads: int = 12
    image: int = 384
    patch: int = 16
    vocab_size: int = 30524
    max_position_embeddings: int = 512
    kv_dtype = "f32"
    blocked_tokens = (0,)

    @property
    def head_dim(self):
        return self.hidden_size // self.num_key_value_heads

    @property
    def layer_types(self):
        return ("full_attention",) * self.layers

    @property
    def rows(self):
        return (self.image // self.patch) ** 2 + 1

    @property
    def width(self):
        return self.layers * 2 * self.hidden_size


BASE = Config()


def checked(root, name):
    data = (Path(root) / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == FILES[name], f"expected {MODEL}@{REVISION} {name}")
    return data


def load(root):
    raw = json.loads(checked(root, "config.json"))
    v, t = raw["vision_config"], raw["text_config"]
    c = Config(
        t["hidden_size"],
        t["num_hidden_layers"],
        t["num_attention_heads"],
        v["image_size"],
        v["patch_size"],
        t["vocab_size"],
        t["max_position_embeddings"],
    )
    require(
        c == BASE
        and raw["architectures"] == ["BlipForConditionalGeneration"]
        and t["is_decoder"]
        and t["tie_word_embeddings"]
        and v["num_hidden_layers"] == c.layers,
        "unsupported BLIP ABI",
    )
    for name in FILES:
        if name not in ("config.json", "pytorch_model.bin"):
            checked(root, name)
    # This revision only publishes .bin. Check the exact bytes before restricted deserialization.
    payload = checked(root, "pytorch_model.bin")
    with torch.inference_mode(False):
        raw = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    return c, raw


def manifest(c):
    """K/V projections move to encode. Each other tensor has exactly one owning entry."""
    h = c.hidden_size
    vision = {
        VISION + "embeddings.class_embedding": (1, 1, h),
        VISION + "embeddings.position_embedding": (1, c.rows, h),
    }
    text = {WORD: (c.vocab_size, h), EMBED + "position_embeddings.weight": (c.max_position_embeddings, h)}

    def pair(group, name, *shape):
        group[name + ".weight"] = shape
        group[name + ".bias"] = (shape[0],)

    pair(vision, VISION + "embeddings.patch_embedding", h, 3, c.patch, c.patch)
    pair(text, EMBED + "LayerNorm", h)
    for i in range(c.layers):
        v = VISION + f"encoder.layers.{i}."
        for name, shape in (
            ("layer_norm1", (h,)),
            ("self_attn.qkv", (3 * h, h)),
            ("self_attn.projection", (h, h)),
            ("layer_norm2", (h,)),
            ("mlp.fc1", (4 * h, h)),
            ("mlp.fc2", (h, 4 * h)),
        ):
            pair(vision, v + name, *shape)
        d = BERT + f"encoder.layer.{i}."
        for name in ("attention.", "crossattention."):
            prefix = d + name
            pair(text, prefix + "self.query", h, h)
            for role in ("key", "value"):
                pair(vision if name == "crossattention." else text, prefix + "self." + role, h, h)
            pair(text, prefix + "output.dense", h, h)
            pair(text, prefix + "output.LayerNorm", h)
        pair(text, d + "intermediate.dense", 4 * h, h)
        pair(text, d + "output.dense", h, 4 * h)
        pair(text, d + "output.LayerNorm", h)
    pair(vision, VISION + "post_layernorm", h)
    pair(text, HEAD + "transform.dense", h, h)
    pair(text, HEAD + "transform.LayerNorm", h)
    text[HEAD + "bias"] = (c.vocab_size,)
    return vision, text


def weights(c, tensors):
    vision, text = manifest(c)
    shapes = (
        vision | text | {HEAD + "decoder.weight": text[WORD], HEAD + "decoder.bias": text[HEAD + "bias"]}
    )
    positions = EMBED + "position_ids"
    require(tensors.keys() == shapes.keys() | {positions}, "weight set mismatch")
    ids = tensors[positions]
    require(
        ids.dtype == torch.long and torch.equal(ids, torch.arange(c.max_position_embeddings)[None]),
        "invalid learned position indices",
    )
    for name, shape in shapes.items():
        x = tensors[name]
        require(
            x.device.type == "cpu"
            and x.shape == shape
            and x.dtype == torch.float32
            and x.is_contiguous()
            and not x.is_inference()
            and torch.isfinite(x).all().item(),
            "invalid weight " + name,
        )
    for suffix, original in (("weight", WORD), ("bias", HEAD + "bias")):
        require(
            torch.equal(tensors[HEAD + "decoder." + suffix], tensors[original]), "inconsistent tied head"
        )
    enc, dec = (tuple(tensors[k] for k in group) for group in (vision, text))
    resources.fresh(enc + dec, (), "unexpected parameter alias")
    return enc, dec


def entries(c):
    vision, text = manifest(c)
    encoder = inputs.Entry(
        ENCODE,
        "encode",
        (Field("pixels", "f32", (1, 3, c.image, c.image)),),
        inputs.parameters(vision, "f32"),
        (
            Field("encoded", "f32", (c.rows, c.hidden_size), "result"),
            Field("memory", "f32", (c.rows, c.width), "result"),
        ),
        consumers=(("pixels", (("vision.patches", 0),)),),
    )
    decoder = inputs.decoder(
        EXTEND,
        text,
        model_ir.schema(c),
        c.vocab_size,
        "f32",
        extra=(Field("read_only_memory", "f32", ("M", c.width)),),
        fusion="memory",
        consumers=(("read_only_memory", (("memory.unpack", 0),)),),
        readout_from="tied_head",
    )
    return encoder, decoder


def program(c):
    """Unroll the two native tensor programs. Only the memory layout is late bound."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        encoder, decoder = entries(c)
        with ir.InsertionPoint(module.body):
            encode, extend = encoder.declare(), decoder.declare()
        imports = {}
        tag = ir.StringAttr.get

        def call(name, site, args, *outputs):
            if name not in imports:
                with ir.InsertionPoint(module.body):
                    decl = func.FuncOp(name, ([a.type for a in args], list(outputs)), visibility="private")
                decl.attributes["rsi.contract"] = tag(f"blip.{name}@1")
                if name != "unpack_kv":
                    decl.attributes["rsi.native"] = ir.UnitAttr.get()
                    decl.attributes["rsi.impl"] = tag("torch." + name)
                imports[name] = decl
            op = func.CallOp(imports[name], list(args))
            op.attributes["rsi.site"] = tag(site)
            return list(op.results)

        def params(prefix):
            return [v for name, v in w.items() if name.startswith(prefix)]

        with ir.InsertionPoint(encode.add_entry_block()):
            pixels, *args = encode.arguments
            w = dict(zip(manifest(c)[0], args, strict=True))
            encoded, packed = encode.type.results
            (x,) = call("patch", "vision.patches", [pixels, *params(VISION + "embeddings.")], encoded)
            for i in range(c.layers):
                prefix, site = VISION + f"encoder.layers.{i}.", f"vision.layers[{i}]."
                a = params(prefix)
                (x,) = call("vision_attention", site + "attention", [x, *a[:6]], encoded)
                (x,) = call("vision_mlp", site + "mlp", [x, *a[6:]], encoded)
            (x,) = call("vision_norm", "vision.output", [x, *params(VISION + "post_layernorm.")], encoded)
            kv = []
            for i in range(c.layers):
                names = BERT + f"encoder.layer.{i}.crossattention.self."
                kv.extend(
                    call("project_kv", f"memory.layers[{i}].project", [x, *params(names)], encoded, encoded)
                )
            memory = ConcatOp(packed, 1, kv).result
            func.ReturnOp([x, memory])

        with ir.InsertionPoint(extend.add_entry_block()):
            tokens, positions, segments, rows, past, memory, *args = extend.arguments
            names = manifest(c)[1]
            w = dict(zip(names, args[: len(names)], strict=True))
            slots = iter(args[len(names) :])
            hidden = ir.Type.parse(model_ir.tensor("?", c.hidden_size, dtype="f32"))
            scores = extend.type.results[0]
            projections = iter(call("unpack_kv", "memory.unpack", [memory], *([hidden] * (2 * c.layers))))
            (word,) = call("embed", "embedding", [tokens, w[WORD]], hidden)
            (pos,) = call(
                "position", "text_positions", [positions, w[EMBED + "position_embeddings.weight"]], hidden
            )
            merged = arith.AddFOp(word, pos).result
            (x,) = call("norm", "input_norm", [merged, segments, *params(EMBED + "LayerNorm.")], hidden)
            updates = []
            for i in range(c.layers):
                prefix, site = BERT + f"encoder.layer.{i}.", f"decoder.layers[{i}]."
                k, v = next(slots), next(slots)
                x, dk, dv = call(
                    "self_attention",
                    site + "self_attention",
                    [x, segments, past, k, v, *params(prefix + "attention.")],
                    hidden,
                    k.type,
                    v.type,
                )
                updates.extend((dk, dv))
                (x,) = call(
                    "cross_attention",
                    site + "cross_attention",
                    [
                        x,
                        segments,
                        next(projections),
                        next(projections),
                        *params(prefix + "crossattention."),
                    ],
                    hidden,
                )
                (x,) = call(
                    "mlp",
                    site + "mlp",
                    [x, segments, *params(prefix + "intermediate."), *params(prefix + "output.")],
                    hidden,
                )
            (logits,) = call("head", "tied_head", [x, segments, *params(HEAD), w[WORD]], scores)
            (selected,) = call("select", "readout", [logits, rows], scores)
            func.ReturnOp([selected, *updates])
        module.operation.verify()
        return str(module)


def bind(c, source):
    # The binder accepts the unoptimized import only. Verify every operand, including equal-shaped K/V.
    expected = program(c)
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(source)
        m.operation.verify()
        require(str(m) == expected, "unexpected BLIP import or SSA wiring")
        table = ir.SymbolTable(m.operation)
        decl = table["unpack_kv"]
        contract = decl.attributes["rsi.contract"].value
        target = "torch-cpu"
        signature = {contract: str(decl.type)}
        registry = Registry(
            Implementation(
                "torch.unpack_kv",
                contract,
                "memory.unpack",
                "unpack_kv",
                "module {\n" + str(decl) + "\n}",
                kind="native",
                target=target,
                effects=((0, "feature", "read"),),
            ),
            signatures=signature,
        )
        encoder, decoder = entries(c)
        fn = table["extend"]
        call = next(iter(fn.entry_block.operations))
        req = tagged_request(m, call, "", c.rows, target, signature)
        uses = decoder.verify(fn)
        effects = resources.effects(SimpleNamespace(entry=decoder, uses=uses), req.site)
        choices = resolve(registry, replace(req, effects=effects), [])
        require(len(choices) == 1, "unresolved memory layout")
        bound = link(m, "unpack_kv", choices[0])
        bound.operation.verify()
        table = ir.SymbolTable(bound.operation)
        require(decoder.verify(table["extend"]) == uses, "changed decoder use sites")
        encoder.verify(table["encode"])
        return str(bound), uses
