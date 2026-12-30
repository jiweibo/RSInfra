"""Bounded reference lowering of straight-line MLIR rules. No expression strings or eval."""

import hashlib
import operator
from pathlib import Path

from iree.compiler import ir
from model_input import require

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
    first, second = src.untyped_storage(), dst.untyped_storage()
    require(
        first.data_ptr() + first.nbytes() <= second.data_ptr()
        or second.data_ptr() + second.nbytes() <= first.data_ptr(),
        "copy alias",
    )
    dst.copy_(src)


def primitive(op, code, ty):
    if "overflowFlags" in op.attributes:
        require(
            str(op.attributes["overflowFlags"]) == "#arith.overflow<none>", "unsupported overflow flags"
        )
    if "isExact" in op.attributes:
        raise ValueError("unsupported exact division")
    if code == "arith.constant":
        value = bits(op.attributes["value"].value, ty)
        return lambda: value
    if code == "arith.select":
        return select
    if code == "arith.cmpi":
        return comparison(op.attributes["predicate"].value, scalar(str(op.operands[0].type)))
    return binary(code, ty)


def bind(module, name, *, page_rows=None):
    """Inline reachable straight-line calls into one register file and one effect scope."""
    symbols = ir.SymbolTable(module.operation)
    entry = symbols[name]
    contract = entry.attributes["rsi.contract"].value
    # The transfer ABI assigns slots 3 and 4 to the bank and caller's row.
    direction = {"storage.gather@1": (3, 4), "storage.scatter@1": (4, 3)}.get(contract)
    borrow = contract == "resource.borrow@1"
    if borrow:
        roles = ({"rsi.resource": "feature", "rsi.effect": "read"}, {}, {}, {"rsi.effect": "write.fresh"})
        require(
            "arg_attrs" in entry.attributes
            and all(
                attrs == ir.DictAttr.get({k: ir.StringAttr.get(v) for k, v in spec.items()})
                for attrs, spec in zip(entry.arg_attrs, roles, strict=True)
            ),
            "invalid resource borrow effects",
        )
        direction = (0, 3)
    types = tuple(str(v.type) for v in entry.arguments)
    for ty in (*types, *map(str, entry.type.results)):
        if not direction or ty not in ("memref<?xindex>", "memref<?xbf16>", "memref<?xi8>"):
            scalar(ty)
    origins = list(range(len(types)))
    steps, copies = [], []

    def inline(symbol, actual, stack):
        require(symbol not in stack, "recursive rule")
        fn = symbols[symbol]
        require(len(fn.body.blocks) == 1, "expected one rule block")
        slots = dict(zip(fn.arguments, actual, strict=True))
        for op in fn.entry_block.operations:
            code = op.operation.name
            args = tuple(slots[v] for v in op.operands)
            if code == "func.return":
                return args
            if code == "func.call":
                results = inline(op.attributes["callee"].value, args, (*stack, symbol))
                slots.update(zip(op.results, results, strict=True))
                continue
            if code == "memref.copy":
                require(
                    not copies and tuple(origins[i] for i in args) == direction,
                    "illegal storage effect: wrong direction, alias or extra copy",
                )
                copies.append(args)
                continue
            require(len(op.results) == 1, f"unsupported rule {code}")
            origin = None
            if code == "memref.subview":
                origin = origins[args[0]]
                require(direction and origin in direction, "illegal storage effect: unknown subview")
                require(list(op.attributes["static_strides"]) == [1] and len(args) == 3, "unsupported strides")
                action, ty = subview, None
            else:
                ty = scalar(str(op.result.type))
                if code == "memref.load":
                    require(
                        direction and not borrow and origins[args[0]] == 0,
                        "illegal storage effect: non-table load",
                    )
                    action = operator.getitem
                else:
                    action = primitive(op, code, ty)
            slots[op.result] = len(origins)
            origins.append(origin)
            steps.append((action, args, ty))
        raise ValueError("missing rule return")

    outputs = inline(name, tuple(origins), ())
    require(not direction or len(copies) == 1, "missing storage effect: expected one row copy")

    def run(*values):
        for t, v in zip(types, values, strict=True):
            if t in WIDTH or t == "index":
                checked(v, t)
        registers = list(values)
        for action, indices, ty in steps:
            result = action(*[registers[i] for i in indices])
            registers.append(result if ty is None else checked(result, ty))
        if borrow:
            source, offset, size, output = values
            src, dst = (registers[i] for i in copies[0])
            require(
                size > 0
                and source.ndim == output.ndim == 1
                and source.is_contiguous()
                and output.is_contiguous()
                and source.element_size() == output.element_size() == 1
                and offset + size <= source.numel()
                and src.numel() == output.numel() == size
                and src.data_ptr() == source.data_ptr() + offset
                and dst.data_ptr() == output.data_ptr(),
                "illegal feature address or effect",
            )
            copy_row(src, dst)
        elif direction:
            # Only table reads and pure calculations can accompany the copy. Defer the
            # sole effect until every address and arithmetic check has succeeded.
            table, pos, width, pool, row = values
            src, dst = (registers[i] for i in copies[0])
            bank, line = (src, dst) if direction == (3, 4) else (dst, src)
            require(
                width > 0 and row.ndim == pool.ndim == 1
                and pool.is_contiguous() and row.is_contiguous()
                and line.data_ptr() == row.data_ptr()
                and line.numel() == row.numel() == width
                and bank.untyped_storage().data_ptr() == pool.untyped_storage().data_ptr()
                and bank.storage_offset()
                == pool.storage_offset() + (table[pos // page_rows] * page_rows + pos % page_rows) * width,
                "illegal page address or effect",
            )
            copy_row(src, dst)
        result = tuple(registers[i] for i in outputs)
        return result[0] if len(result) == 1 else result

    return run


class Rules:
    def __init__(self, filename, contracts, *, text=None, transform=None):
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
            if transform:
                self.pipeline = transform(m, page_rows, self.bank_order)
                m.operation.verify()
                table = ir.SymbolTable(m.operation)
                self.lowered = str(m)
            for name, (contract, signature) in contracts.items():
                fn = table[name]
                require(
                    fn.attributes["rsi.contract"].value == contract and str(fn.type) == signature,
                    f"rule ABI mismatch at {name}",
                )
                setattr(self, name, bind(m, name, page_rows=page_rows))
