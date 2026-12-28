"""RFC 0019. Lower the round, ancestry and integer rejection rules from MLIR."""

from dataclasses import dataclass
from random import Random

from executor import lower
from iree.compiler import ir
from packed_model import require
from rules import LIMIT, Rules

RULES = {
    "accept": ("spec.accept@1", "(index, index, index) -> i1"),
    "residual": ("spec.residual@1", "(index, index) -> index"),
    "visible": ("spec.visible@1", "(i64, i64) -> i64"),
}
# SSA numbers 0,1 are the separate Draft and Target arguments. Each call adds one value.
FLOW = (
    ("propose", "draft.private", (0,)),
    ("score", "target.branch", (1, 2)),
    ("choose", "verify.prefix", (2, 3)),
    ("publish", "target.commit", (1, 4)),
)


class Program(Rules):
    def __init__(self, text=None):
        super().__init__("speculate.mlir", RULES, text=text)
        with ir.Context():
            module = ir.Module.parse(self.text)
            symbols = ir.SymbolTable(module.operation)
            entry = symbols["speculate"]
            attrs = entry.attributes
            depth = attrs["rsi.max_depth"]
            require(
                str(entry.type) == "(index, index) -> index"
                and len(entry.body.blocks) == 1
                and attrs["rsi.contract"].value == "spec.round@1"
                and attrs["rsi.mask"].value == "ancestors+self"
                and str(depth.type) == "i64"
                and 1 <= depth.value <= 4,
                "bad round ABI",
            )
            self.depth = depth.value
            *calls, ret = entry.entry_block.operations
            values = list(entry.arguments)
            imports = {}
            for op, (site, effect, args) in zip(calls, FLOW, strict=True):
                decl = symbols[site]
                require(
                    op.operation.name == "func.call"
                    and op.attributes["callee"].value == site
                    and op.attributes["rsi.site"].value == site
                    and op.attributes["rsi.effect"].value == effect
                    and list(op.operands) == [values[i] for i in args]
                    and len(op.results) == 1
                    and str(op.result.type) == "index"
                    and decl.is_external
                    and "rsi.native" in decl.attributes
                    and decl.attributes["rsi.impl"].value == "host." + site
                    and decl.attributes["rsi.contract"].value == f"spec.{site}@1",
                    f"round dependency at {site}",
                )
                values.append(op.result)
                imports["host." + site] = lambda *a, site=site: getattr(self.active, site)(*a)
            require(ret.operation.name == "func.return" and list(ret.operands) == values[-1:], "receipt")
            self.execute = lower(module, "speculate", imports)
        self.active = None

    def run(self, owner):
        require(self.active is None, "round already active")
        self.active = owner
        try:
            return self.execute(owner.draft, owner.target)
        finally:
            self.active = None


@dataclass(frozen=True)
class Tree:
    tokens: tuple
    parents: tuple
    masks: tuple

    @classmethod
    def line(cls, ids):
        n = len(ids)
        return cls(tuple(ids), tuple(range(-1, n - 1)), tuple((2 << i) - 1 for i in range(n)))

    def paths(self, program, vocab):
        n = len(self.tokens)
        require(
            0 < n <= 64
            and all(type(x) is tuple and len(x) == n for x in (self.tokens, self.parents, self.masks)),
            "invalid tree",
        )
        seen = set()
        for i, (token, parent, mask) in enumerate(zip(self.tokens, self.parents, self.masks, strict=True)):
            require(
                type(token) is int
                and 0 <= token < vocab
                and type(parent) is int
                and -1 <= parent < i
                and (parent, token) not in seen,
                "invalid candidate edge",
            )
            seen.add((parent, token))
            ancestors = self.masks[parent] if parent >= 0 else 0
            require(
                type(mask) is int
                and mask == program.visible(ancestors, 1 << i) == ancestors | (1 << i)
                and mask.bit_count() <= program.depth,
                "wrong visibility or depth",
            )
        # Lower each leaf to a separate causal branch. The mask selects actual tokens, not padding.
        return tuple(
            tuple(self.tokens[i] for i in range(n) if mask & (1 << i))
            for leaf, mask in enumerate(self.masks)
            if leaf not in self.parents
        )


def mtp(heads):
    """Structural fixture. Two horizon heads over the same prefix, widths 2 and 1."""
    first, second = heads
    require(len(first) == len(second) >= 2, "invalid MTP heads")
    a, b = sorted(range(len(first)), key=first.__getitem__, reverse=True)[:2]
    c = max(range(len(second)), key=second.__getitem__)
    return Tree((a, b, c, c), (-1, -1, 0, 1), (1, 2, 5, 10))


def total(masses):
    require(
        type(masses) is dict
        and all(type(i) is int and i >= 0 and type(w) is int and w >= 0 for i, w in masses.items())
        and 0 < sum(masses.values()) <= LIMIT,
        "invalid masses",
    )
    return sum(masses.values())


def pick(masses, draw):
    require(type(draw) is int and 0 <= draw < total(masses), "outside support")
    for i in sorted(masses):
        draw -= masses[i]
        if draw < 0:
            return i


@dataclass(frozen=True)
class Cursor:
    seed: int
    round_id: int
    row: int = 0

    def draw(self, lane, end):
        require(
            all(type(n) is int and 0 <= n <= LIMIT for n in (self.seed, self.round_id, self.row))
            and lane in ("proposal", "accept", "correction", "bonus")
            and 0 < end <= LIMIT,
            "invalid RNG cursor",
        )
        return Random(f"spec/1/{self.seed}/{self.round_id}/{self.row}/{lane}").randrange(end)

    def token(self, masses, lane):
        return pick(masses, self.draw(lane, total(masses)))


def reject(program, cursor, p, q, candidate):
    """Return (accepted, emitted). A rejected proposal uses a new draw on the positive residual."""
    require(
        total(p) == total(q)
        and type(candidate) is int
        and q.get(candidate, 0) > 0
        and candidate == cursor.token(q, "proposal"),
        "proposal provenance",
    )
    amount = q[candidate]
    draw = cursor.draw("accept", amount)
    take = program.accept(p.get(candidate, 0), amount, draw)
    require(take is (draw < p.get(candidate, 0)), "unsafe acceptance")
    if take:
        return True, candidate
    residual = {i: program.residual(w, q.get(i, 0)) for i, w in p.items()}
    require(residual == {i: max(0, w - q.get(i, 0)) for i, w in p.items()}, "wrong correction")
    return False, cursor.token(residual, "correction")
