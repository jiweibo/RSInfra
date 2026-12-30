"""RFC 0027. Executable proposals, independently checked costs and one synchronous reservation."""

from dataclasses import astuple, dataclass, fields

from executor import lower
from iree.compiler import ir
from media import signature
from packed_model import require
from rules import MLIR, Rules, checked
from schedule import SCHEDULE

CONTRACTS = {
    "demand": (
        "schedule.media_demand@1",
        "(index, index, index, index, index, index, index, i1) -> (index, index, index, index, index)",
    ),
    "fits": ("schedule.media_fits@1", signature(10, "(i1, i1, i1, i1, i1)")),
    "boundary": ("schedule.media_boundary@1", "(index, index, index, index, i1) -> index"),
    "window": ("schedule.media_window@1", signature(5, "(index, index, index)")),
}


@dataclass(frozen=True)
class Cost:
    patches: int = 0
    feature_bytes: int = 0
    language_rows: int = 0
    state_slots: int = 0
    kv_pages: int = 0

    def __post_init__(self):
        for n in astuple(self):
            checked(n)

    def __add__(self, other):
        return Cost(*(x + y for x, y in zip(astuple(self), astuple(other), strict=True)))

    def __sub__(self, other):
        return Cost(*(x - y for x, y in zip(astuple(self), astuple(other), strict=True)))


class Budget(Rules):
    def __init__(self, limit, page_rows, *, text=None):
        super().__init__("media-schedule.mlir", CONTRACTS, text=text)
        self.schedule = Rules("schedule.mlir", SCHEDULE)
        require(type(limit) is Cost and limit.language_rows and checked(page_rows), "invalid capacity")
        self.limit, self.page_rows = limit, page_rows

    def charge(self, patches, size, rows, *, resident, past=0, slots=0, banks=0):
        require(rows > 0 and banks <= slots, "invalid state geometry")
        cost = Cost(*self.demand(patches, size, rows, slots, banks, past, self.page_rows, resident))
        pages = (past + rows + self.page_rows - 1) // self.page_rows
        require(
            cost == Cost(0 if resident else patches, 0 if resident else size, rows, slots, pages * banks),
            "incorrect media charge",
        )
        return cost

    def shortages(self, cost, free):
        need, left = astuple(cost), astuple(free)
        ok = self.fits(*need, *left)
        require(ok == tuple(x <= y for x, y in zip(need, left, strict=True)), "invalid media admission")
        return tuple(f.name for f, fits in zip(fields(Cost), ok, strict=True) if not fits)

    def cut(self, spans, candidate, atomic):
        for span in spans:
            if span.start <= candidate <= span.end:
                w = span.grid[2] // 2
                stop = self.boundary(candidate, span.start, span.end, w, atomic)
                valid = range(span.start + w, span.end, w) if not atomic else ()
                expected = max((n for n in valid if n <= candidate), default=span.start - 1)
                require(stop == expected, "unsafe image cut")
                return stop
        return candidate


def bind_round(adapters, text=None):
    # A fixed effect chain. Pure proposals live in a separate transformable module.
    original = (MLIR / "media-step.mlir").read_text()
    with ir.Context():
        module = ir.Module.parse(original if text is None else text)
        module.operation.verify()
        require(str(module) == str(ir.Module.parse(original)), "media round units or lease dependency")
        return lower(module, "round", adapters)


def cross_charge(budget, cross, view, queries):
    """Inspect a live RFC 0026 allocation. Distinct owners have independent private copies."""
    owner, source = cross._lookup(view)
    cross.features.check(owner, source, view.memory)
    memory = cross.features._live[view.memory][1]
    extent = cross.layout.measure(
        len(queries), source.media, memory.size(1), memory.element_size(), inject=False
    )
    require(memory.nbytes == extent.feature_bytes and len(memory) == extent.memory, "wrong memory size")
    # This fixture starts at projected FP32 KV. It has no self-attention cache or state tensors.
    return budget.charge(0, extent.feature_bytes, extent.language, resident=False)


def cross_usage(cross):
    return Cost(feature_bytes=sum(t.nbytes for _, t, _, _ in cross.features._live.values()))


def cross_open(budget, cross, seq, blocks):
    blocks = tuple(blocks)
    required = Cost(feature_bytes=sum(b.memory.nbytes for b in blocks))
    peak = cross_usage(cross) + required
    require(not budget.shortages(peak, budget.limit), "cross memory capacity exceeded")
    view = cross.open(seq, blocks)
    require(cross_usage(cross) == peak, "unexpected cross allocation")
    return view


def cross_step(budget, cross, work, readouts, **kwargs):
    """Bill all live private memories once, including idle owners. Reuse is free on later calls."""
    work = tuple(work)
    used = cross_usage(cross)
    cost = Cost()
    for view, q in work:
        owned = cross_charge(budget, cross, view, q)
        cost += budget.charge(0, owned.feature_bytes, owned.language_rows, resident=True)
    missing = budget.shortages(used + cost, budget.limit)
    require(not missing, f"cross capacity exceeded {missing}")
    return used, cost, cross.step(work, readouts, **kwargs)
