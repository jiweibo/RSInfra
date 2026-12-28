# /// script
# requires-python = ">=3.12"
# dependencies = ["iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0005. Check the MLIR example and exercise a logical, single-threaded oracle.

The oracle tracks versions and slot frontiers, not tensors, devices or a scheduler.
"""

import unittest
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from pathlib import Path

import ml_dtypes
import numpy as np
from check import compile_cpu
from iree.compiler import ir

FIXTURE = Path(__file__).with_name("packed-extend.mlir")
# Logical names are independent of the order of the tensors in a physical buffer.
SLOTS = tuple(
    f"layer{i}.{role}" for i in range(24) for role in (("k", "v") if i % 4 == 3 else ("conv", "recurrent"))
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_wiring(text):
    """Fixture-specific SSA and metadata checks in addition to the MLIR verifier."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        module.operation.verify()
        functions = ir.SymbolTable(module.operation)
        entry = functions["extend"]
        layers, select, head, ret = entry.entry_block.operations
        args = list(entry.arguments)
        require(
            [op.attributes["callee"].value for op in (layers, select, head)]
            == ["layers", "select", "head"],
            "unexpected call structure",
        )
        require(
            list(layers.operands) == args[:3] + args[4:], "decoder must read the full frame in slot order"
        )
        require(list(select.operands) == [layers.results[0], args[3]], "readout must follow state updates")
        require(list(head.operands) == [select.result, args[4]], "head must reuse the embedding weight")
        require(
            list(ret.operands) == [head.result, *list(layers.results)[1:]],
            "pending values reordered or lost",
        )
        for i, slot in enumerate(("layer0.conv", "layer0.recurrent", "layer3.k", "layer3.v")):
            result = entry.res_attrs[1 + i]
            require(
                entry.arg_attrs[6 + i]["rsi.state"].value == slot == result["rsi.state"].value,
                "state slot mismatch",
            )
            require(result["rsi.update"].value == ("replace" if i < 2 else "append"), "wrong update kind")
        # Only this symbol is closed. Never feed unresolved model imports to IREE.
        isolated = ir.Module.create()
        isolated.body.append(functions["select"].operation.clone())
        isolated.operation.verify()
        return str(isolated)


@dataclass(frozen=True)
class View:
    seq: str
    epoch: int
    version: int
    length: int


def validate_frame(views, tokens, positions, segments, readouts, past_splits):
    n = len(tokens)
    require(views and len({v.seq for v in views}) == len(views), "duplicate or absent sequence")
    require(
        len(segments) == len(views) + 1
        and segments[0] == 0
        and segments[-1] == n
        and all(type(i) is int for i in segments)
        and all(a < b for a, b in pairwise(segments)),
        "invalid segments",
    )
    require(
        all(type(i) is int for i in past_splits)
        and past_splits == list(accumulate((v.length for v in views), initial=0)),
        "invalid KV splits",
    )
    require(all(type(i) is int and 0 <= i < 248320 for i in tokens), "invalid token")
    require(all(type(i) is int and 0 <= i < n for i in readouts), "invalid readout")
    rows = []
    for view, left, right in zip(views, segments[:-1], segments[1:], strict=True):
        require(0 <= view.length and view.length + right - left <= 262144, "context limit")
        rows.extend((view.seq, view.length + j) for j in range(right - left))
    require(
        all(type(i) is int for i in positions) and positions == [pos for _, pos in rows],
        "invalid logical positions",
    )
    return rows


class Oracle:
    """Object identity models opaque capabilities. Tests inject bad per-slot evidence."""

    def __init__(self, *views):
        self.current = {v.seq: v for v in views}
        self.leases = {}
        self.pending = {}
        self.completed = set()

    def acquire(self, view, rows):
        require(self.current.get(view.seq) == view, "stale snapshot")
        require(
            type(rows) is int
            and rows > 0
            and not any(v.seq == view.seq for v, _ in self.leases.values())
            and not any(v.seq == view.seq for v, _ in self.pending.values()),
            "invalid or overlapping lease",
        )
        lease = object()
        self.leases[lease] = (view, view.length + rows)
        return lease

    def stage(self, view, lease):
        require(
            lease in self.leases and self.leases[lease][0] == view, "wrong or consumed write capability"
        )
        reservation = self.leases.pop(lease)
        require(self.current.get(view.seq) == view, "stale snapshot before launch")
        delta = object()
        self.pending[delta] = reservation
        return delta

    def complete(self, delta):
        require(delta in self.pending, "unknown or consumed delta")
        self.completed.add(delta)

    def finish(self, delta, keep_until=None, *, slot_ends=None):
        require(delta in self.pending, "unknown or consumed delta")
        require(delta in self.completed, "unfinished device work")
        # Resolve once, even on validation failure. A failed commit discards the trial.
        view, end = self.pending.pop(delta)
        self.completed.remove(delta)
        if keep_until is None:
            return
        require(self.current.get(view.seq) == view, "stale snapshot")
        require(type(keep_until) is int and view.length < keep_until <= end, "outside lease")
        # Caller-supplied end markers alone cannot create a missing GDN checkpoint.
        require(keep_until == end, "terminal GDN state cannot resolve partial prefix")
        if slot_ends is None:
            slot_ends = dict.fromkeys(SLOTS, end)
        require(slot_ends == dict.fromkeys(SLOTS, keep_until), "incomplete or mixed state frontiers")
        self.current[view.seq] = replace(view, version=view.version + 1, length=keep_until)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = View("A", 1, 7, 8), View("B", 1, 4, 32)
        self.db = Oracle(self.a, self.b)

    def test_mlir_and_selected_rows(self):
        module = compile_cpu(check_wiring(FIXTURE.read_text()))
        cases = [
            ([self.a, self.b], [0, 3, 4], [8, 9, 10, 32], [2, 3], [0, 8, 40]),
            ([self.b, self.a], [0, 1, 4], [32, 8, 9, 10], [3, 0], [0, 32, 40]),
            ([self.a, self.b], [0, 3, 4], [8, 9, 10, 32], [], [0, 8, 40]),
        ]
        rng = np.random.default_rng(5)
        for views, segments, positions, readouts, past_splits in cases:
            rows = validate_frame(views, [1] * 4, positions, segments, readouts, past_splits)
            hidden = rng.standard_normal((4, 1024)).astype(ml_dtypes.bfloat16)
            selected = module.select(hidden, np.array(readouts, dtype=np.int32)).to_host()
            np.testing.assert_array_equal(selected, hidden[readouts], strict=True)
            self.assertEqual([rows[i] for i in readouts], [("A", 10), ("B", 32)] if readouts else [])
            db = Oracle(*views)
            for v, left, right in zip(views, segments[:-1], segments[1:], strict=True):
                delta = db.stage(v, db.acquire(v, right - left))
                db.complete(delta)
                db.finish(delta, v.length + right - left)
            self.assertEqual((db.current["A"].length, db.current["B"].length), (11, 33))

    def test_chunked_positions_and_repeated_readouts(self):
        view = View("C", 1, 0, 0)
        db = Oracle(view)
        for positions, readouts in (([0, 1], []), ([2], [0, 0])):
            n = len(positions)
            rows = validate_frame([view], [1] * n, positions, [0, n], readouts, [0, view.length])
            self.assertEqual([rows[i] for i in readouts], [("C", 2)] * len(readouts))
            delta = db.stage(view, db.acquire(view, n))
            db.complete(delta)
            db.finish(delta, view.length + n)
            view = db.current["C"]
        self.assertEqual(view, View("C", 1, 2, 3))

    def test_equal_types_do_not_imply_equal_roles(self):
        text = FIXTURE.read_text()
        for old, new, why in [
            ("%segments, %embedding", "%readouts, %embedding", "full frame"),
            ("%conv, %rec, %k, %v)", "%conv, %rec, %v, %k)", "slot order"),
            ("%dk, %dv :", "%dv, %dk :", "pending"),
            ('rsi.update = "replace"', 'rsi.update = "append"', "update kind"),
        ]:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                check_wiring(text.replace(old, new, 1))

    def test_invalid_frames_before_access(self):
        for segments in ([1, 3, 4], [0, 4, 3], [0, 0, 4], [0, 3, 5], [0, 4]):
            with self.assertRaisesRegex(ValueError, "segments"):
                validate_frame([self.a, self.b], [1] * 4, [8, 9, 10, 32], segments, [2, 3], [0, 8, 40])
        for row in (-1, 4, 32):
            with self.assertRaisesRegex(ValueError, "readout"):
                validate_frame([self.a, self.b], [1] * 4, [8, 9, 10, 32], [0, 3, 4], [row], [0, 8, 40])
        with self.assertRaisesRegex(ValueError, "KV splits"):
            validate_frame([self.b, self.a], [1] * 4, [32, 8, 9, 10], [0, 1, 4], [3, 0], [0, 8, 40])
        with self.assertRaisesRegex(ValueError, "positions"):
            validate_frame([self.b, self.a], [1] * 4, [8, 9, 10, 32], [0, 1, 4], [0, 3], [0, 32, 40])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_frame([self.a, self.a], [1] * 4, [8, 9, 10, 8], [0, 3, 4], [2], [0, 8, 16])
        with self.assertRaisesRegex(ValueError, "context limit"):
            validate_frame([View("C", 1, 1, 262144)], [1], [262144], [0, 1], [], [0, 262144])

    def test_cancel_b_only_a_commits(self):
        da, db = [self.db.stage(v, self.db.acquire(v, n)) for v, n in ((self.a, 3), (self.b, 1))]
        self.db.current["B"] = replace(self.b, epoch=2)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.db.finish(db)
        self.db.complete(db)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.db.finish(db, 33)
        self.db.complete(da)
        self.db.finish(da, 11)
        self.assertEqual(self.db.current, {"A": View("A", 1, 8, 11), "B": View("B", 2, 4, 32)})
        for delta in (da, db):
            with self.assertRaisesRegex(ValueError, "consumed delta"):
                self.db.finish(delta, 11)

    def test_single_writer_and_stale_version(self):
        lease = self.db.acquire(self.a, 3)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.db.acquire(self.a, 1)
        for view, bad in [(self.a, self.a), (self.b, lease)]:
            with self.assertRaisesRegex(ValueError, "capability"):
                self.db.stage(view, bad)
        delta = self.db.stage(self.a, lease)
        with self.assertRaisesRegex(ValueError, "consumed write"):
            self.db.stage(self.a, lease)
        self.db.current["A"] = replace(self.a, version=8)
        self.db.complete(delta)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.db.finish(delta, 11)
        self.assertEqual(self.db.current["A"].length, 8)

    def test_cancel_before_submission(self):
        lease = self.db.acquire(self.a, 1)
        self.db.current["A"] = replace(self.a, epoch=2)
        with self.assertRaisesRegex(ValueError, "stale snapshot before launch"):
            self.db.stage(self.a, lease)
        self.assertFalse(self.db.pending or self.db.leases)

    def test_partial_accept_replays_all_groups(self):
        for frontier, ends in (
            (10, None),
            (10, dict.fromkeys(SLOTS, 10)),
            (12, dict.fromkeys(SLOTS[:-1], 12)),
            (12, {**dict.fromkeys(SLOTS, 12), "layer23.v": 11}),
            (13, None),
        ):
            delta = self.db.stage(self.a, self.db.acquire(self.a, 4))
            self.db.complete(delta)
            with self.assertRaisesRegex(ValueError, "terminal GDN|frontiers|outside"):
                self.db.finish(delta, frontier, slot_ends=ends)
            self.assertEqual(self.db.current["A"], self.a)
        discarded = self.db.stage(self.a, self.db.acquire(self.a, 4))
        self.db.complete(discarded)
        self.db.finish(discarded)
        self.assertEqual(self.db.current["A"], self.a)
        replay = self.db.stage(self.a, self.db.acquire(self.a, 2))
        self.db.complete(replay)
        self.db.finish(replay, 10)
        self.assertEqual(self.db.current["A"], View("A", 1, 8, 10))


if __name__ == "__main__":
    unittest.main(verbosity=2)
