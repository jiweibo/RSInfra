"""A single, out-of-place FP32 decay site in the shared one-row Gated DeltaNet body."""

import model_ir
from framework import Implementation, Registry, link, resolve, tagged_request
from iree.compiler import ir

DECODE_ROWS = frozenset({1})


def decode_key(module):
    fn = ir.SymbolTable(module.operation)["linear_attention"]
    attrs = fn.attributes
    if (
        "rsi.rows" not in attrs
        or str(attrs["rsi.rows"].type) != "i64"
        or attrs["rsi.rows"].value not in DECODE_ROWS
    ):
        raise ValueError("inconsistent decode row domain")
    return attrs["rsi.rows"].value


SITE = "decoder.layers[*].linear_attention.state_decay"
CONTRACT = "qwen35.state_decay_fp32@1"
SYMBOL = "decay"
BACKENDS = ("torch", "triton", "cuda", "iree")
SHAPE = (1, 16, 128, 128)
STATE = "tensor<1x16x128x128xf32>"
SCALE = "tensor<16xf32>"
SIGNATURE = f"({STATE}, {SCALE}) -> {STATE}"
DECL = f'func.func private @{SYMBOL}{SIGNATURE} attributes {{rsi.contract = "{CONTRACT}"}}'


def variants(text):
    """Decompose only the shared GDN symbol. The caller keeps its original MLP choices."""
    model = ir.Module.parse(text)
    fn = ir.SymbolTable(model.operation)["linear_attention"]
    if fn.attributes["rsi.contract"].value != "qwen35.linear_attention@1":
        raise ValueError("unexpected Gated DeltaNet contract")
    if fn.attributes["rsi.impl"].value != "torch.linear_attention" or not fn.is_external:
        raise ValueError("expected the unexpanded PyTorch linear attention import")
    types = [str(t) for t in fn.type.inputs]
    if len(types) != 12 or types[2] != STATE or types[1] != "tensor<1x6144x4xbf16>":
        raise ValueError("unsupported Gated DeltaNet state shape")
    names = ("x", "conv", "prior", "qkv", "kernel", "wz", "wa", "wb", "rate", "bias", "norm", "wo")
    args = ", ".join(f"%{k}: {t}" for k, t in zip(names, types, strict=True))
    x, conv = types[:2]
    vector = "tensor<1x16x128xf32>"
    beta = "tensor<1x16xf32>"
    outputs = f"({x}, {conv}, {STATE})"
    projected = f"({vector}, {vector}, {vector}, {beta}, {SCALE}, {conv})"
    prepare = f"({', '.join(types[i] for i in (0, 1, 3, 4, 6, 7, 8, 9))}) -> {projected}"
    finish = f"({x}, {vector}, {vector}, {vector}, {beta}, {STATE}, {types[5]}, {types[10]}, {types[11]}) -> ({x}, {STATE})"
    module = ir.Module.parse(f"""module {{
      {DECL}
      func.func private @decode_project{prepare}
          attributes {{rsi.contract = "qwen35.decode_project@1", rsi.impl = "torch.project", rsi.native}}
      func.func private @decode_finish{finish}
          attributes {{rsi.contract = "qwen35.decode_finish@1", rsi.impl = "torch.finish", rsi.native}}
      func.func private @linear_attention({args}) -> {outputs}
          attributes {{rsi.contract = "qwen35.linear_attention@1", rsi.rows = {next(iter(DECODE_ROWS))} : i64}} {{
        %q, %k, %v, %beta, %scale, %history = func.call @decode_project(
            %x, %conv, %qkv, %kernel, %wa, %wb, %rate, %bias) {{rsi.site = "project"}} : {prepare}
        %decayed = func.call @decay(%prior, %scale) {{rsi.site = "state_decay"}} : {SIGNATURE}
        %out, %next = func.call @decode_finish(%x, %q, %k, %v, %beta, %decayed, %wz, %norm, %wo)
            {{rsi.site = "finish"}} : {finish}
        return %out, %history, %next : {x}, {conv}, {STATE}
      }}
    }}""")
    registry = Registry(signatures={CONTRACT: SIGNATURE})
    for name in BACKENDS:
        registry.register(
            Implementation(
                name + ".decay",
                CONTRACT,
                SITE,
                SYMBOL,
                "module {" + DECL + "}",
                kind="native",
                target=model_ir.TARGET,
                rows=DECODE_ROWS,
            )
        )
    (call,) = [
        op for op in model_ir.find_ops(module, "func.call") if op.attributes["callee"].value == SYMBOL
    ]
    req = tagged_request(module, call, SITE.rsplit(".", 1)[0], 1, model_ir.TARGET, registry.signatures)
    rejected = []
    programs = {}
    for body in resolve(registry, req, rejected):
        impl = ir.SymbolTable(body.operation)[SYMBOL].attributes["rsi.impl"].value
        linear = link(module, SYMBOL, body)
        programs[impl.split(".")[0]] = str(link(model, "linear_attention", linear))
    if rejected or set(programs) != set(BACKENDS):
        raise ValueError(f"incomplete decay variants: {rejected}")
    return programs
