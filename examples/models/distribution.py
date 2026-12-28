"""RFC 0023. Bind a closed two-rank Execution Plan and lower its actual SSA dependencies."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from import_model import lower, require
from iree.compiler import ir

# import_model initializes the existing example module paths.
from framework import Implementation, Registry, Request  # isort: skip

MLIR = Path(__file__).resolve().parents[1] / "mlir" / "distributed.mlir"
# Native signatures are independent of the plan requested by a caller.
PATTERNS = {
    "tp": (
        "intermediate",
        512,
        "neox.packed.mlp@1",
        "partial_mlp",
        (("partial", "all_reduce.sum", "?x128"), ("bias", "complete", "?x128")),
    ),
    "pp": (
        "layer",
        6,
        "neox.packed_extend@1",
        "layer_range",
        (("first", "send_recv", "?x128"), ("last", "complete", "?x?")),
    ),
    "ep": (
        "expert",
        3,
        "moe.forward@1",
        "routed_experts",
        (
            ("route", "all_to_allv.dispatch", "?x4"),
            ("experts", "all_to_allv.return", "?x4"),
            ("combine", "complete", "?x4"),
        ),
    ),
    "cp": (
        "position",
        6,
        "nn.causal_context@1",
        "gather_kv",
        (("local_kv", "all_gatherv", "?x2x4"), ("causal", "complete", "?x4")),
    ),
}


def entry(name):
    axis, _, contract, symbol, _ = PATTERNS[name]
    rows = (6,) if name == "cp" else range(1, 9)
    return Implementation(
        "cpu." + symbol,
        contract,
        axis,
        name,
        "rank_ops.py",
        "native",
        "cpu",
        frozenset(rows),
    )


@dataclass(frozen=True)
class Phase:
    site: str
    ranks: tuple
    exchange: str
    packet: str


@dataclass(frozen=True)
class Layout:
    name: str
    group: tuple
    cuts: tuple
    phases: tuple
    digest: str

    def bounds(self, rank):
        i = self.group.index(rank)
        return self.cuts[i : i + 2]


def text_attr(op, key):
    attr = op.attributes["rsi." + key]
    require(isinstance(attr, ir.StringAttr), f"expected string for {key}")
    return attr.value


def ranks(op, key):
    attr = op.attributes["rsi." + key]
    require(isinstance(attr, ir.DenseI64ArrayAttr), f"expected i64 array for {key}")
    return tuple(attr)


def verify(module, name):
    module.operation.verify()
    table = ir.SymbolTable(module.operation)
    fn = table[name]
    axis, extent, operator, _, pattern = PATTERNS[name]
    require(
        text_attr(fn, "contract") == "plan.distributed@1"
        and text_attr(fn, "operator") == operator
        and text_attr(fn, "axis") == axis
        and text_attr(fn, "impl") == entry(name).id
        and text_attr(fn, "target") == "cpu"
        and len(fn.body.blocks) == 1
        and str(fn.type) == "(index) -> index",
        "distributed binding",
    )
    group, cuts = ranks(fn, "group"), ranks(fn, "cuts")
    require(sorted(group) == [0, 1], "invalid group")
    require(
        len(cuts) == 3 and cuts[0] == 0 < cuts[1] < cuts[2] == extent,
        "invalid partition",
    )
    for callee in ("post", "wait"):
        decl = table[callee]
        require(
            decl.is_external
            and str(decl.type) == "(index) -> index"
            and text_attr(decl, "contract") == f"plan.{callee}@1"
            and text_attr(decl, "impl") == "host." + callee
            and isinstance(decl.attributes["rsi.native"], ir.UnitAttr),
            "invalid plan import",
        )
    (token,) = fn.arguments
    *calls, ret = fn.entry_block.operations
    require(len(calls) == 2 * len(pattern), "incomplete distributed plan")
    phases = []
    for i, (site, exchange, dims) in enumerate(pattern):
        post, wait = calls[2 * i : 2 * i + 2]
        effect = "wait.host" if exchange == "complete" else "wait.exchange"
        for op, symbol, expected, kind in (
            (post, "post", site, "submit.private"),
            (wait, "wait", exchange, effect),
        ):
            require(
                op.operation.name == "func.call"
                and op.attributes["callee"].value == symbol
                and text_attr(op, "site") == expected
                and text_attr(op, "effect") == kind
                and list(op.operands) == [token]
                and len(op.results) == 1,
                f"distributed dependency at {expected}",
            )
            token = op.results[0]
        owners = ranks(post, "placement")
        require(
            owners == ((group[i],) if name == "pp" else group) and ranks(wait, "peers") == group,
            "participant mismatch",
        )
        order = wait.attributes["rsi.order"]
        require(
            isinstance(order, ir.IntegerAttr) and str(order.type) == "i64" and order.value == i,
            "wrong exchange order",
        )
        packet = wait.attributes["rsi.packet"]
        require(
            isinstance(packet, ir.TypeAttr) and str(packet.value) == f"tensor<{dims}xf32>",
            "wrong packet",
        )
        phases.append(
            Phase(
                text_attr(post, "site"),
                owners,
                text_attr(wait, "site"),
                str(packet.value),
            )
        )
    require(
        ret.operation.name == "func.return" and list(ret.operands) == [token],
        "missing completion",
    )
    return Layout(
        name,
        group,
        cuts,
        tuple(phases),
        hashlib.sha256(str(module).encode()).hexdigest(),
    )


class DistributedPlan:
    def __init__(self, name, text=None, registry=None):
        require(name in PATTERNS, "unknown plan")
        self.registry = Registry(entry(name)) if registry is None else registry
        self.text = MLIR.read_text() if text is None else text
        with ir.Context():
            module = ir.Module.parse(self.text)
            self.layout = verify(module, name)
            self.execute = lower(module, name, {"host.post": Flight.post, "host.wait": Flight.wait})
        self.match(6 if name == "cp" else 1)

    def match(self, rows):
        native = entry(self.layout.name)
        req = Request(native.contract, native.site, native.symbol, rows, native.target)
        require(
            type(rows) is int and native in self.registry.matching(req, []),
            "no matching rank implementation",
        )

    def run(self, team, view, rows, operation, *, timeout=30):
        self.match(rows)
        require(
            team.layout == operation.layout == self.layout and operation.rows == rows,
            "foreign rank placement",
        )
        with team.attempt(view, timeout):
            flight = Flight(self.layout, team, operation)
            ready = self.execute(flight)
            require(
                ready is flight and flight.index == len(self.layout.phases) and not flight.pending,
                "incomplete rank execution",
            )
            return operation.result


class Flight:
    """A single outstanding post. Every wait consumes that exact phase's response set."""

    def __init__(self, layout, team, operation):
        self.layout, self.team, self.operation = layout, team, operation
        self.index, self.pending = 0, False

    def post(self):
        require(not self.pending and self.index < len(self.layout.phases), "invalid post")
        phase = self.layout.phases[self.index]
        self.team.post(
            self.index,
            {rank: self.operation.input(phase.site, rank) for rank in phase.ranks},
        )
        self.pending = True
        return self

    def wait(self):
        require(self.pending, "missing or consumed event")
        phase = self.layout.phases[self.index]
        replies = self.team.wait(self.index)
        require(tuple(replies) == phase.ranks, "incomplete participants")
        self.operation.exchange(phase.exchange, replies)
        self.index += 1
        self.pending = False
        return self
