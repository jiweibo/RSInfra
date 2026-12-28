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
CMP = {0: operator.eq, 1: operator.ne, 6: operator.lt, 7: operator.le, 8: operator.gt, 9: operator.ge}


def checked(x):
    require(type(x) in (int, bool) and 0 <= x <= LIMIT, "index overflow or negative value")
    return x


def subview(buffer, offset, size):
    require(buffer.ndim == 1 and buffer.is_contiguous() and offset + size <= buffer.numel(), "bad subview")
    return buffer.narrow(0, offset, size)


def copy_row(src, dst):
    require(src.shape == dst.shape and src.dtype == dst.dtype and src.device == dst.device, "row ABI")
    require(src.untyped_storage().data_ptr() != dst.untyped_storage().data_ptr(), "copy alias")
    dst.copy_(src)


def bind(module, name, stack=()):
    """Compile verified SSA operand numbers once, inlining direct calls via closures."""
    require(name not in stack, "recursive rule")
    fn = ir.SymbolTable(module.operation)[name]
    require(len(fn.body.blocks) == 1, "expected one rule block")
    slots = {v: i for i, v in enumerate(fn.arguments)}
    types = tuple(str(v.type) for v in fn.arguments)
    steps = []
    for op in fn.entry_block.operations:
        code = op.operation.name
        args = tuple(slots[v] for v in op.operands)
        if code == "func.return":
            outputs = args
            break
        if code == "func.call":
            target = op.attributes["callee"].value
            impl = bind(module, target, (*stack, name))
        elif code == "arith.constant":
            value = checked(op.attributes["value"].value)

            def impl(value=value):
                return value
        elif code == "arith.select":

            def impl(flag, yes, no):
                return yes if flag else no
        elif code == "arith.cmpi":
            impl = CMP[op.attributes["predicate"].value]
        elif code == "memref.load":
            impl = operator.getitem
        elif code == "memref.subview":
            require(list(op.attributes["static_strides"]) == [1] and len(args) == 3, "unsupported strides")
            impl = subview
        elif code == "memref.copy":
            impl = copy_row
        else:
            require(code in BINARY, f"unsupported rule {code}")
            impl = BINARY[code]
        require(len(op.results) <= 1, "expected single-result primitive")
        for v in op.results:
            slots[v] = len(slots)
        steps.append((impl, args, len(op.results), code == "memref.subview"))

    def run(*values):
        for t, v in zip(types, values, strict=True):
            if t == "index":
                require(type(v) is int, "expected index")
                checked(v)
            elif t == "i1":
                require(type(v) is bool, "expected predicate")
        registers = list(values)
        copies = 0
        for action, indices, count, buffer in steps:
            operands = [registers[i] for i in indices]
            if action is copy_row:
                require(name in ("scatter", "gather") and not copies, "wrong copy effect")
                table, pos, width, pool, row = values
                target, source = operands if name == "gather" else reversed(operands)
                require(
                    source is row
                    and target.untyped_storage().data_ptr() == pool.untyped_storage().data_ptr()
                    and target.storage_offset()
                    == pool.storage_offset() + (table[pos // 4] * 4 + pos % 4) * width,
                    "illegal page address or effect",
                )
                copies += 1
            result = action(*operands)
            if count:
                registers.append(result if buffer else checked(result))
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
            for name, (contract, signature) in contracts.items():
                fn = table[name]
                require(
                    fn.attributes["rsi.contract"].value == contract and str(fn.type) == signature,
                    f"rule ABI mismatch at {name}",
                )
                setattr(self, name, bind(m, name))
