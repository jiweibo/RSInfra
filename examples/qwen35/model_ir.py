"""Construct Model IR and resolve parameterized MLP regions with the existing registry."""

import sys
from pathlib import Path

from hf_import import PREFIX, specs
from iree.compiler import ir
from iree.compiler.dialects import arith, func
from iree.compiler.dialects.tensor import ConcatOp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlir"))
from framework import Implementation, Registry, find_ops, link, resolve, tagged_request

BASELINE = "torch.mlp"
TARGET = "torch-cuda"
SMALL_ROWS = frozenset(range(1, 65))
MLP = "qwen35.mlp@1"
UP = "qwen35.gate_up@1"
ACT = "qwen35.silu_mul_bf16@1"
SILU = "qwen35.silu_bf16@1"
DOWN = "qwen35.down@1"


def tensor(*shape, dtype="bf16"):
    return f"tensor<{'x'.join(map(str, shape))}x{dtype}>"


PACKED = "qwen35.packed_extend@1"
FRAME = ("tokens", "positions", "segments", "readouts", "past_splits")


def packed_config(c):
    """Non-shape constants used by the text adapters. Other semantics belong to the versioned contract."""
    return ir.DictAttr.get(
        {
            "context": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), c.max_position_embeddings),
            "epsilon": ir.FloatAttr.get(ir.F64Type.get(), c.rms_norm_eps),
            "theta": ir.FloatAttr.get(ir.F64Type.get(), c.rope_parameters["rope_theta"]),
        }
    )


def roles(kind):
    return ("k", "v") if kind == "full_attention" else ("conv", "recurrent")


def state_types(c, kind, packed=False):
    batch = "?" if packed else 1
    if kind == "full_attention":
        kv = (
            ("?", c.num_key_value_heads, c.head_dim)
            if packed
            else (1, c.num_key_value_heads, "?", c.head_dim)
        )
        return (tensor(*kv),) * 2
    return (
        tensor(batch, c.conv_width, c.linear_conv_kernel_dim),
        tensor(
            batch, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim, dtype="f32"
        ),
    )


def signatures(c):
    h, m = c.hidden_size, c.intermediate_size
    x, mid = tensor(1, "?", h), tensor(1, "?", m)
    up, down = tensor(m, h), tensor(h, m)
    return {
        MLP: f"({x}, {up}, {up}, {down}) -> {x}",
        UP: f"({x}, {up}, {up}) -> ({mid}, {mid})",
        ACT: f"({mid}, {mid}) -> {mid}",
        SILU: f"({mid}) -> {mid}",
        DOWN: f"({mid}, {down}) -> {x}",
    }


def program(c, *, packed=False):
    """One layer builder for the legacy single request and packed tensor ABIs."""
    weights = specs(c)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()

        def ty(*shape, dtype="bf16"):
            return ir.Type.parse(tensor(*shape, dtype=dtype))

        hidden = ty("?", c.hidden_size) if packed else ty(1, "?", c.hidden_size)
        trig = ty("?", c.rotary_dim)
        i64, i32 = ty("?", dtype="i64"), ty("?", dtype="i32")
        frame = [i64, i64, i32, i32, i64] if packed else [ty(1, "?", dtype="i64"), i64]
        states = [ir.Type.parse(t) for kind in c.layer_types for t in state_types(c, kind, packed)]
        params = [ty(*shape) for shape in weights.values()]
        head = ty("?", c.vocab_size) if packed else ty(1, 1, c.vocab_size)
        with ir.InsertionPoint(module.body):
            entry = func.FuncOp("extend", ([*frame, *params, *states], [head, *states]))
        if not packed:
            with ir.InsertionPoint(module.body):
                gate_type = ty(c.intermediate_size, c.hidden_size)
                packed_type = ty(2 * c.intermediate_size, c.hidden_size)
                pack = func.FuncOp(
                    "pack_gate_up", ([gate_type, gate_type], [packed_type]), visibility="private"
                )
            with ir.InsertionPoint(pack.add_entry_block()):
                merged = ConcatOp(packed_type, 0, list(pack.arguments))
                func.ReturnOp([merged.result])
        tags = [{"rsi.input": ir.StringAttr.get(n)} for n in FRAME] if packed else [{}, {}]
        tags += [{"rsi.weight": ir.StringAttr.get(PREFIX + k)} for k in weights]
        state_tags = [
            {"rsi.state": ir.StringAttr.get(f"layer{i}.{role}")}
            for i, kind in enumerate(c.layer_types)
            for role in roles(kind)
        ]
        if packed:
            entry.attributes["rsi.contract"] = ir.StringAttr.get(PACKED)
            entry.attributes["rsi.config"] = packed_config(c)
            results = [ir.DictAttr.get({})]
            for tag in state_tags:
                mode = "append" if tag["rsi.state"].value.endswith((".k", ".v")) else "replace"
                results.append(ir.DictAttr.get({**tag, "rsi.update": ir.StringAttr.get(mode)}))
            entry.res_attrs = ir.ArrayAttr.get(results)
        tags += state_tags
        entry.arg_attrs = ir.ArrayAttr.get([ir.DictAttr.get(tag) for tag in tags])
        imports = {}

        def call(symbol, site, args, results, contract=None):
            if symbol not in imports:
                with ir.InsertionPoint(module.body):
                    decl = func.FuncOp(symbol, ([v.type for v in args], results), visibility="private")
                family = "qwen35.packed" if packed else "qwen35"
                decl.attributes["rsi.contract"] = ir.StringAttr.get(contract or f"{family}.{symbol}@1")
                if contract is None:
                    decl.attributes["rsi.impl"] = ir.StringAttr.get("torch." + symbol)
                    decl.attributes["rsi.native"] = ir.UnitAttr.get()
                imports[symbol] = decl
            op = func.CallOp(imports[symbol], args)
            op.attributes["rsi.site"] = ir.StringAttr.get(site)
            return list(op.results)

        with ir.InsertionPoint(entry.add_entry_block()):
            args = list(entry.arguments)
            start = len(frame)
            w = dict(zip(weights, args[start : start + len(weights)], strict=True))
            previous = args[start + len(weights) :]
            bounds = [args[2], args[4]] if packed else []
            embedding = w["embed_tokens.weight"]
            (x,) = call("embed", "embedding", [args[0], embedding], [hidden])
            rotary = call("rope", "text_positions", [args[1]], [trig, trig])
            updated = []
            for i, kind in enumerate(c.layer_types):
                site = f"decoder.layers[{i}]."
                prefix = f"layers.{i}."
                layer = {key.removeprefix(prefix): val for key, val in w.items() if key.startswith(prefix)}
                (norm,) = call("rms", site + "input_norm", [x, layer["input_layernorm.weight"]], [hidden])
                state = previous[2 * i : 2 * i + 2]
                full = kind == "full_attention"
                mixer = "self_attn." if full else "linear_attn."
                mixer_weights = [val for key, val in layer.items() if key.startswith(mixer)]
                out, a, b = call(
                    kind,
                    site + kind,
                    [norm, *bounds, *state, *(rotary if full else []), *mixer_weights],
                    [hidden, *(v.type for v in state)],
                )
                updated.extend([a, b])
                residual = arith.AddFOp(x, out).result
                (norm,) = call(
                    "rms",
                    site + "post_norm",
                    [residual, layer["post_attention_layernorm.weight"]],
                    [hidden],
                )
                mlp_weights = [layer[f"mlp.{name}_proj.weight"] for name in ("gate", "up", "down")]
                (change,) = call(
                    "mlp" if packed else f"mlp_{i}",
                    site + "mlp",
                    [norm, *mlp_weights],
                    [hidden],
                    None if packed else MLP,
                )
                x = arith.AddFOp(residual, change).result
            (last,) = call("rms", "final_norm", [x, w["norm.weight"]], [hidden])
            if packed:
                (last,) = call("select", "readout", [last, args[3]], [hidden])
            (logits,) = call("head", "tied_head", [last, embedding], [head])
            func.ReturnOp([logits, *updated])
        module.operation.verify()
        return str(module)


def candidates(c, req, only_baseline=False):
    """Opaque imports are leaf adapters. All composition and operand wiring are MLIR."""
    sig = signatures(c)
    reg = Registry(signatures=sig)
    root, site = req.symbol, req.site
    up, act, silu, down = (root + suffix for suffix in ("_up", "_act", "_silu", "_down"))

    def decl(symbol, contract):
        return f'func.func private @{symbol}{sig[contract]} attributes {{rsi.contract = "{contract}"}}'

    def native(name, contract, symbol, path):
        reg.register(
            Implementation(
                name,
                contract,
                path,
                symbol,
                "module {" + decl(symbol, contract) + "}",
                kind="native",
                target=TARGET,
            )
        )

    native(BASELINE, MLP, root, site)
    if not only_baseline:
        h, m = c.hidden_size, c.intermediate_size
        x, mid, u, d = tensor(1, "?", h), tensor(1, "?", m), tensor(m, h), tensor(h, m)
        block = f"""module {{
            {decl(up, UP)} {decl(act, ACT)} {decl(down, DOWN)}
            func.func @{root}(%x: {x}, %g: {u}, %u: {u}, %d: {d}) -> {x} {{
              %a, %b = func.call @{up}(%x, %g, %u) {{rsi.site = "gate_up"}} : {sig[UP]}
              %c = func.call @{act}(%a, %b) {{rsi.site = "gate_mul"}} : {sig[ACT]}
              %y = func.call @{down}(%c, %d) {{rsi.site = "down"}} : {sig[DOWN]}
              return %y : {x}
            }}
        }}"""
        activation = f"""module {{
            {decl(silu, SILU)}
            func.func @{act}(%a: {mid}, %b: {mid}) -> {mid} {{
              %s = func.call @{silu}(%a) {{rsi.site = "silu"}} : {sig[SILU]}
              %y = arith.mulf %s, %b : {mid}
              return %y : {mid}
            }}
        }}"""
        reg.register(Implementation("split.mlp", MLP, site, root, block, "decompose", TARGET, SMALL_ROWS))
        native("torch.packed_gate_up", UP, up, site + ".gate_up")
        native("torch.silu_mul", ACT, act, site + ".gate_mul")
        reg.register(
            Implementation("split.silu_mul", ACT, site + ".gate_mul", act, activation, "decompose", TARGET)
        )
        native("torch.silu", SILU, silu, site + ".gate_mul.silu")
        native("torch.down", DOWN, down, site + ".down")
    log = []
    bodies = resolve(reg, req, log)
    choices = {
        " + ".join(fn.attributes["rsi.impl"].value for fn in body.body.operations): body for body in bodies
    }
    if BASELINE not in choices:
        raise ValueError(f"{site} has no valid baseline: {log}")
    return choices, log


def bind(c, text, rows, select=None):
    """Resolve each unique MLP declaration, preserving the immutable imported model."""
    module = ir.Module.parse(text)
    sites = [op for op in find_ops(module, "func.call") if op.attributes["rsi.site"].value.endswith(".mlp")]
    requests = [tagged_request(module, call, "", rows, TARGET, signatures(c)) for call in sites]
    if len(requests) != c.num_hidden_layers or len({req.site for req in requests}) != len(requests):
        raise ValueError("expected one unique MLP site per decoder layer")
    bindings = {}
    for i, req in enumerate(requests):
        choices, log = candidates(c, req, only_baseline=select is None)
        name = BASELINE if select is None else select(i, req, choices, log)
        module = link(module, req.symbol, choices[name])
        bindings[req.site] = name
    module.operation.verify()
    return module, bindings
