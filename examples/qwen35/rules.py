"""Bounded reference lowering of straight-line MLIR rules. No expression strings or eval."""

import hashlib
import operator
from pathlib import Path

from iree.compiler import ir
from packed_model import require

MLIR = Path(__file__).resolve().parents[1] / "mlir"
LIMIT = 2**63 - 1
BINARY = {
    "arith.addi": operator.add,
    "arith.subi": operator.sub,
    "arith.muli": operator.mul,
    "arith.divui": operator.floordiv,
    "arith.remui": operator.mod,
    "arith.ceildivui": lambda x, y: -(-x // y),
    "arith.minui": min,
    "arith.maxui": max,
    "arith.andi": operator.and_,
    "arith.ori": operator.or_,
    "arith.xori": operator.xor,
}
CMP = (
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
)
WIDTH = {f"i{w}": w for w in (1, 8, 16, 32, 64)}


def scalar(t):
    require(t in WIDTH or t == "index", f"unsupported scalar type {t}")
    return t


def checked(x, t="index"):
    if t == "i1":
        require(type(x) is bool, "expected i1 predicate")
    else:
        upper = LIMIT if t == "index" else (1 << WIDTH[t]) - 1
        require(type(x) is int and 0 <= x <= upper, f"{t} overflow or negative value")
    return x


def bits(value, t):
    # Fixed width constants may print as negative. The ABI uses unsigned bit patterns.
    if t == "index":
        return checked(value)
    value = int(value) & ((1 << WIDTH[t]) - 1)
    return value == 1 if t == "i1" else value


def comparison(predicate, t):
    require(0 <= predicate < len(CMP), "unsupported predicate")

    def compare(x, y):
        if 2 <= predicate <= 5 and t != "index":
            sign = 1 << (WIDTH[t] - 1)
            x, y = (int(x) ^ sign) - sign, (int(y) ^ sign) - sign
        return CMP[predicate](x, y)

    return compare


def select(flag, yes, no):
    return yes if checked(flag, "i1") else no


def binary(code, t):
    require(code in BINARY, f"unsupported rule {code}")

    def compute(x, y):
        if code in ("arith.divui", "arith.remui", "arith.ceildivui"):
            require(y != 0, "undefined division by zero")
        return bits(BINARY[code](int(x), int(y)), t)

    return compute


def subview(buffer, offset, size):
    require(buffer.ndim == 1 and buffer.is_contiguous() and offset + size <= buffer.numel(), "bad subview")
    return buffer.narrow(0, offset, size)


def copy_row(src, dst):
    require(src.shape == dst.shape and src.dtype == dst.dtype and src.device == dst.device, "row ABI")
    require(src.untyped_storage().data_ptr() != dst.untyped_storage().data_ptr(), "copy alias")
    dst.copy_(src)


def bind(module, name, stack=(), *, page_rows=None):
    """Compile verified SSA operand numbers once, inlining direct calls via closures."""
    require(name not in stack, "recursive rule")
    fn = ir.SymbolTable(module.operation)[name]
    require(len(fn.body.blocks) == 1, "expected one rule block")
    slots = {v: i for i, v in enumerate(fn.arguments)}
    types = tuple(str(v.type) for v in fn.arguments)
    for t in (*types, *map(str, fn.type.results)):
        if t not in ("memref<?xindex>", "memref<?xbf16>"):
            scalar(t)
    steps = []
    for op in fn.entry_block.operations:
        code = op.operation.name
        args = tuple(slots[v] for v in op.operands)
        if code == "func.return":
            outputs = args
            break
        if "overflowFlags" in op.attributes:
            require(
                str(op.attributes["overflowFlags"]) == "#arith.overflow<none>", "unsupported overflow flags"
            )
        if "isExact" in op.attributes:
            raise ValueError("unsupported exact division")
        ty = None if not op.results or code == "memref.subview" else scalar(str(op.results[0].type))
        if code == "func.call":
            target = op.attributes["callee"].value
            impl = bind(module, target, (*stack, name), page_rows=page_rows)
        elif code == "arith.constant":
            value = bits(op.attributes["value"].value, ty)

            def impl(value=value):
                return value
        elif code == "arith.select":
            impl = select
        elif code == "arith.cmpi":
            impl = comparison(op.attributes["predicate"].value, scalar(str(op.operands[0].type)))
        elif code == "memref.load":
            impl = operator.getitem
        elif code == "memref.subview":
            require(list(op.attributes["static_strides"]) == [1] and len(args) == 3, "unsupported strides")
            impl = subview
        elif code == "memref.copy":
            impl = copy_row
        else:
            impl = binary(code, ty)
        require(len(op.results) <= 1, "expected single-result primitive")
        for v in op.results:
            slots[v] = len(slots)
        steps.append((impl, args, len(op.results), ty))

    def run(*values):
        for t, v in zip(types, values, strict=True):
            if t in WIDTH or t == "index":
                checked(v, t)
        registers = list(values)
        copies = 0
        for action, indices, count, ty in steps:
            operands = [registers[i] for i in indices]
            if action is copy_row:
                require(name in ("scatter", "gather") and not copies, "wrong copy effect")
                table, pos, width, pool, row = values
                target, source = operands if name == "gather" else reversed(operands)
                require(
                    source is row
                    and target.untyped_storage().data_ptr() == pool.untyped_storage().data_ptr()
                    and target.storage_offset()
                    == pool.storage_offset()
                    + (table[pos // page_rows] * page_rows + pos % page_rows) * width,
                    "illegal page address or effect",
                )
                copies += 1
            result = action(*operands)
            if count:
                registers.append(result if ty is None else checked(result, ty))
        if name in ("scatter", "gather"):
            require(copies == 1, "missing storage transfer")
        result = tuple(registers[i] for i in outputs)
        return result[0] if len(result) == 1 else result

    return run


class Rules:
    def __init__(self, filename, contracts, *, text=None):
        self.text = (MLIR / filename).read_text() if text is None else text
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()
        with ir.Context():
            m = ir.Module.parse(self.text)
            m.operation.verify()
            table = ir.SymbolTable(m.operation)
            page_rows = None
            if "page_rows" in contracts:
                layout = table["page_rows"]
                require(
                    str(layout.type) == "() -> index" and "rsi.bank_order" in layout.attributes,
                    "invalid layout",
                )
                self.bank_order = layout.attributes["rsi.bank_order"].value
                page_rows = bind(m, "page_rows")()
                require(
                    1 <= page_rows <= 2**31 - 1 and self.bank_order in ("kv", "vk"),
                    "unsupported storage layout",
                )
            for name, (contract, signature) in contracts.items():
                fn = table[name]
                require(
                    fn.attributes["rsi.contract"].value == contract and str(fn.type) == signature,
                    f"rule ABI mismatch at {name}",
                )
                setattr(self, name, bind(m, name, page_rows=page_rows))
