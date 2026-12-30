"""RFC 0031. Logical boundaries and exact recovery, independent of the local storage layout."""

from dataclasses import dataclass
from functools import cache

from model_input import require
from rules import LIMIT, Rules, checked

CONTRACTS = {
    "recover": ("state.recover@1", "(index, index, index, index, i1, i1, i1, i1) -> (i1, i1, index)"),
}


@cache
def policy(text=None):
    return Rules("state-recovery.mlir", CONTRACTS, text=text)


def names(model):
    return tuple(slot.name for slot in model.schema)


def terminal(schema, end):
    """Only after checking actual tensors / pins. Append alone proves no earlier cut."""
    return tuple((name, end, end) for name in schema)


def resolve(schema, ranges, base, target, *, same, ready, readout, replay=False, rules=None):
    """Intersect endpoints from one attempt. A missing group invalidates the proof itself."""
    require(schema and len(set(schema)) == len(schema), "invalid state schema")
    require(tuple(name for name, _, _ in ranges) == schema, "incomplete or reordered state")
    first, last = 0, LIMIT
    for _, lo, hi in ranges:
        require(checked(lo) <= checked(hi), "invalid recovery interval")
        first, last = max(first, lo), min(last, hi)
    rules = policy() if rules is None else rules
    result = rules.recover(base, target, first, last, same, ready, readout, replay)
    # A candidate rule can neither enlarge a proven interval nor authorize publication.
    live = same and ready and base <= target
    exact = live and first <= target <= last and readout
    retry = live and not exact and replay and base < target
    require(result == (exact, retry, target if exact or retry else base), "unsafe recovery rule")
    return result


@dataclass(frozen=True)
class Boundary:
    """One committed logical prefix. Reader, writer and completion proofs stay with the issuer."""

    identity: tuple
    tokens: tuple
    cuts: tuple
    position: tuple
    media: tuple = ()
    prediction: int | None = None

    def check(self, schema, length, *, ready, expected=None, need_prediction=False):
        require(
            type(length) is int
            and 0 < length == len(self.tokens) == sum(self.cuts)
            and all(type(n) is int and n > 0 for n in self.cuts)
            and all(type(n) is int and n >= 0 for n in self.tokens)
            and self.position
            and all(type(n) is int and n >= 0 for n in self.position)
            and (self.prediction is None or type(self.prediction) is int and self.prediction >= 0),
            "incomplete committed history",
        )
        exact, _, _ = resolve(
            schema,
            terminal(schema, length),
            0,
            length,
            same=expected is None or self == expected,
            ready=ready,
            readout=not need_prediction or self.prediction is not None,
        )
        require(exact, "incompatible or incomplete checkpoint")


@dataclass(frozen=True, eq=False)
class Pin:
    # The store's reader table, not the fields, authenticates this object.
    checkpoint: Boundary | None


def text(history, identity):
    return Boundary(
        identity, history.tokens, history.cuts, (history.view.length,), prediction=history.prediction
    )


def image(view, identity, prediction=None):
    cursor = view.cursor
    axes = getattr(cursor, "next_axes", (cursor.next_position,) * 3)
    pending = getattr(cursor, "pending", None)
    remaining = getattr(cursor, "remaining", (0, 0))
    rows = getattr(cursor, "readouts", ())
    require(len(axes) == 3 and axes[0] == cursor.next_position, "wrong rotary position")
    if rows:
        start = 0
        for size, selected in zip(cursor.cuts, rows, strict=True):
            require(
                all(type(r) is int and start <= r < start + size for r in selected), "wrong image readout"
            )
            start += size
        if prediction is not None:
            require(rows[-1] == (view.length - 1,), "missing image readout")
    if pending is not None:
        first = sum(row < view.length for row in pending.targets)
        count = len(pending.targets)
        require(
            view.length < len(pending.tokens) == len(pending.axes)
            and cursor.tokens == pending.tokens[: view.length]
            and pending.spans == cursor.spans
            and axes == pending.axes[view.length]
            and remaining == (first, count)
            and (cursor.feature is not None) == (first < count),
            "wrong remaining features or position",
        )
    else:
        require(
            remaining == (0, 0)
            and getattr(cursor, "feature", None) is None
            and axes == (cursor.next_position,) * 3,
            "incomplete image checkpoint",
        )
    return Boundary(
        identity, cursor.tokens, cursor.cuts, axes, (cursor.spans, pending, remaining, rows), prediction
    )
