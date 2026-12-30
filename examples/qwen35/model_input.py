"""RFC 0029. Typed model boundaries. The only computation graph is the MLIR body."""

from dataclasses import dataclass
from functools import cache

from iree.compiler import ir
from iree.compiler.dialects import func


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str
    dims: tuple
    role: str = "input"
    update: str = ""

    @property
    def type(self):
        dims = "x".join(str(d) if type(d) is int else "?" for d in self.dims)
        return f"tensor<{dims}x{self.dtype}>"

    def attrs(self):
        tags = {} if self.role == "result" else {"rsi." + self.role: ir.StringAttr.get(self.name)}
        if self.update:
            tags["rsi.update"] = ir.StringAttr.get(self.update)
        return ir.DictAttr.get(tags)

    def check(self, value, sizes, device):
        import torch

        dtype = {
            "i1": torch.bool,
            "i32": torch.int32,
            "i64": torch.int64,
            "f32": torch.float32,
            "bf16": torch.bfloat16,
        }[self.dtype]
        shape = tuple(d if type(d) is int else sizes[d] for d in self.dims)
        host = self.name in ("segments", "past_splits", "grid_thw")
        target = torch.device("cpu") if host else device
        if not isinstance(value, torch.Tensor):
            require(type(value) is tuple and self.dtype in ("i32", "i64"), f"expected tensor for {self.name}")
            value = torch.tensor(value, device=target, dtype=dtype)
        require(
            value.shape == shape and value.dtype == dtype and value.device == target,
            f"invalid tensor for {self.name}",
        )
        return value


BASE = (
    Field("tokens", "i64", ("T",)),
    Field("positions", "i64", ("T",)),
    Field("segments", "i32", ("B+1",)),
    Field("readouts", "i32", ("R",)),
    Field("past_splits", "i64", ("B+1",)),
)
AXES = Field("axes", "i64", (3, "T"))
DESTINATIONS = Field("image_rows", "i64", ("F",))


def frame_type(*, images=False, memory=False):
    # @pack carries a local feature ticket until the image lease is checked.
    require(not (images and memory), "ambiguous fusion mode")
    types = [f.type for f in BASE]
    if images:
        types.extend([AXES.type, DESTINATIONS.type, "index"])
    if memory:
        types.append("index")
    return "tuple<" + ", ".join(types) + ">"


def parameters(shapes, dtype):
    return tuple(Field(k, dtype, tuple(shape), "weight") for k, shape in shapes.items())


@dataclass(frozen=True)
class Entry:
    contract: str
    symbol: str
    inputs: tuple[Field, ...]
    resources: tuple[Field, ...]
    results: tuple[Field, ...]
    fusion: str = "none"
    consumers: tuple = ()
    readout_from: str = ""

    def declare(self):
        fields = self.inputs + self.resources
        args = [ir.Type.parse(f.type) for f in fields]
        results = [ir.Type.parse(f.type) for f in self.results]
        fn = func.FuncOp(self.symbol, (args, results))
        fn.attributes["rsi.contract"] = ir.StringAttr.get(self.contract)
        fn.arg_attrs = ir.ArrayAttr.get([f.attrs() for f in fields])
        if any(f.update for f in self.results):
            fn.res_attrs = ir.ArrayAttr.get([f.attrs() for f in self.results])
        return fn

    def verify(self, fn):
        """Check the actual boundary and return stable use sites, never live MLIR handles."""
        from resources import model_reads

        model_reads(self)
        fields = self.inputs + self.resources
        require(
            fn.name.value == self.symbol
            and "rsi.contract" in fn.attributes
            and fn.attributes["rsi.contract"].value == self.contract
            and len(fn.body.blocks) == 1
            and len(fn.arguments) == len(fields)
            and len(fn.type.results) == len(self.results),
            "unsupported model schema or arity",
        )
        uses = {}
        for i, (field, arg) in enumerate(zip(fields, fn.arguments, strict=True)):
            require(
                str(arg.type) == field.type and fn.arg_attrs[i] == field.attrs(),
                f"bad {field.role} {field.name} declaration"
                if field.role != "state"
                else "invalid state declaration",
            )
            edges = []
            for use in arg.uses:
                op = use.owner
                site = op.attributes["rsi.site"].value if "rsi.site" in op.attributes else op.operation.name
                edges.append((site, use.operand_number))
            key = (field.role, field.name)
            require(key not in uses, "duplicate field")
            uses[key] = tuple(sorted(edges))
        for i, (field, result) in enumerate(zip(self.results, fn.type.results, strict=True)):
            attrs = fn.res_attrs[i] if "res_attrs" in fn.attributes else ir.DictAttr.get({})
            require(
                str(result) == field.type and attrs == field.attrs(),
                "invalid result or state declaration",
            )

        for name, edges in self.consumers:
            require(uses.get(("input", name)) == tuple(sorted(edges)), f"unexpected SSA inputs for {name}")
        if self.readout_from:
            require(
                uses.get(("input", "readouts")) == (("readout", 1),), "unexpected SSA inputs for readouts"
            )
            rows = fn.arguments[next(i for i, f in enumerate(self.inputs) if f.name == "readouts")]
            select = next(iter(rows.uses)).owner
            require(not isinstance(select.operands[0].owner, ir.Block), "wrong readout source")
            producer = select.operands[0].owner.operation
            require(
                (
                    producer.attributes["rsi.site"].value
                    if "rsi.site" in producer.attributes
                    else producer.name
                )
                == self.readout_from,
                "wrong readout source",
            )
        return uses

    def tensors(self, values, sizes, device):
        require(values.keys() == {f.name for f in self.inputs}, "input capability mismatch")
        return tuple(f.check(values[f.name], sizes, device) for f in self.inputs)

    def measure(self, layout, text, media):
        require(self.fusion in ("inject", "memory"), "entry has no media backend")
        inject = self.fusion == "inject"
        field = next(f for f in self.inputs if f.name == ("features" if inject else "read_only_memory"))
        return layout.measure(text, media, field.dims[1], {"bf16": 2, "f32": 4}[field.dtype], inject=inject)


def decoder(
    contract, weights, slots, vocab, dtype, *, readout_from, extra=(), dynamic=(), fusion="none", consumers=()
):
    def state(s, output):
        require(s.mode in ("append", "replace"), "unknown update mode")
        extent = "B" if s.mode == "replace" else "T" if output else "L"
        return Field(s.name, s.dtype, (extent, *s.tail), "state", s.mode if output else "")

    resources = parameters(weights, dtype) + tuple(state(s, False) for s in slots) + dynamic
    scores = Field("logits", dtype, ("R", vocab), "result")
    edges = (
        ("tokens", (("embedding", 0),)),
        ("positions", () if fusion == "inject" else (("text_positions", 0),)),
    )
    return Entry(
        contract,
        "extend",
        BASE + extra,
        resources,
        (scores, *(state(s, True) for s in slots)),
        fusion,
        edges + consumers,
        readout_from,
    )


@cache
def segment_rule():
    from rules import Rules

    return Rules(
        "model-input.mlir",
        {"segment": ("model.segment@1", "(index, index, index, index) -> (index, i1)")},
    ).segment


def positions(begin, end, past, limit):
    """A lazy range shared by packed decoders and independent query blocks."""
    from rules import LIMIT

    require(
        all(type(x) is int and 0 <= x <= LIMIT for x in (begin, end, past, limit))
        and begin < end
        and past + (end - begin) <= LIMIT,
        "invalid context length",
    )
    stop, valid = segment_rule()(begin, end, past, limit)
    require(valid and stop == past + (end - begin) and stop <= limit, "invalid context length")
    return range(past, stop)


def readouts(rows, total):
    require(type(rows) is tuple and all(type(r) is int and 0 <= r < total for r in rows), "invalid readout")
