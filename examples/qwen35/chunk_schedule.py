"""RFC 0027. A single-host queue with five independent resource limits and local checkpoints."""

from dataclasses import asdict, astuple, dataclass, replace

import torch
from image_chunks import ChunkEngine, Slice, Tape, validate
from media_budget import Cost, bind_round
from packed_model import require
from rules import checked
from state_ir import View


@dataclass(frozen=True)
class Request:
    view: View
    tape: Tape
    images: tuple = ()
    waits: int = 0


@dataclass(frozen=True)
class Grant:
    request: Request
    end: int
    cost: Cost
    kind: str


class Chunks:
    """No resource edits during dispatch except cancellation. Deferred requests get first turn."""

    def __init__(self, model, budget, *, cap=None, max_wait=8, text=None):
        self.model, self.budget = model, budget
        self.engine = ChunkEngine(model, budget)
        self.store, self.groups = self.engine.store, self.engine.groups
        self.cap = budget.limit.language_rows if cap is None else checked(cap)
        self.max_wait = checked(max_wait)
        require(0 < self.cap <= budget.limit.language_rows and self.max_wait, "invalid scheduling policy")
        self.slots = len(model.schema)
        self.banks = sum(s.mode == "append" for s in model.schema)
        self._waiting, self.rounds = [], []
        self.running = False
        self.groups.values.on_release = self._remove
        self.reserved = None
        self._run = bind_round(
            {
                "host.reserve": self._reserve,
                "host.prepare": self._prepare,
                "host.dispatch": self._dispatch,
                "host.retire": self._retire,
            },
            text,
        )

    @property
    def waiting(self):
        return tuple(self._waiting)

    def usage(self):
        # Current views and checkpoint hits may refer to the *same* immutable tuple.
        live = {id(values): v.length for v, values in self.store._live() if v.length}
        pages = sum((n + self.budget.page_rows - 1) // self.budget.page_rows for n in live.values())
        return Cost(
            feature_bytes=self.groups.bytes(), state_slots=len(live) * self.slots, kv_pages=pages * self.banks
        )

    def _remove(self, token):
        # Enforce pins even for direct calls to Features.release, including saved branches.
        require(
            not self.running and all(v.cursor.feature is not token for v, _ in self.store._live()),
            "busy feature, pinned or in-flight projection",
        )
        self.store.synchronize()
        require(self.groups.entries.get(token.source) is token, "stale eviction")
        del self.groups.entries[token.source]

    def evict(self, token):
        require(self.groups.entries.get(token.source) is token, "stale eviction")
        self.groups.values.release(token)

    def _admit(self, view):
        self.store._check_view(view)
        require(view.seq not in self.store.frozen, "frozen writer")
        require(
            not self.running and all(r.view.seq != view.seq for r in self._waiting),
            "busy or duplicate request",
        )

    def submit(self, view, prompt, *, readouts=None, atomic=False):
        self._admit(view)
        tape, images = validate(self.model, self.groups, view, prompt, readouts, atomic)
        for pic in images:
            span = pic.span
            n, width = span.end - span.start, span.grid[2] // 2
            minimum = n + 2 if atomic or width == n else width + 1
            require(minimum <= self.cap, "no legal cut within row cap")
        self._waiting.append(Request(view, tape, images))

    def resume(self, view):
        self._admit(view)
        c = view.cursor
        require(c.pending is not None, "no pending input")
        if c.feature is not None:
            self.groups.check(c.pending.source, c.feature)
        self._waiting.append(Request(view, c.pending))

    def cancel(self, view):
        updated = self.store.cancel(view)
        self._waiting = [r for r in self._waiting if r.view is not view]
        return updated

    def _propose(self, entry, free, present):
        v, tape = entry.view, entry.tape
        self.store._check_view(v)
        past, left = v.length, len(tape.tokens) - v.length
        unit = self.budget.page_rows
        # @grant prices a partial tail. First set aside every copied full page.
        full, tail = divmod(past, unit)
        bundles = max(0, free.kv_pages // self.banks - full)
        busy = v.seq in self.store._busy
        q, pages, _, _ = self.budget.schedule.grant(
            left, free.language_rows, self.cap, bundles, tail, unit, False, busy
        )
        require(
            type(q) is int
            and 0 <= q <= min(left, self.cap, free.language_rows)
            and (not busy or not q)
            and pages == ((tail + q + unit - 1) // unit if q else 0)
            and pages <= bundles,
            "illegal chunk proposal",
        )
        end = self.budget.cut(tape.spans, past + q, tape.atomic)
        require(past <= end <= past + q, "regressive image cut")
        if end == past:
            if busy:
                return None, ("in_flight",)
            if free.language_rows == 0:
                return None, ("language_rows",)
            row_end = self.budget.cut(tape.spans, past + min(self.cap, left, free.language_rows), tape.atomic)
            reason = (
                "kv_pages" if row_end > past and row_end > free.kv_pages // self.banks * unit else "safe_cut"
            )
            return None, (reason,)
        if v.cursor.pending is not None:
            require(v.cursor.pending is tape, "changed input")
            if v.cursor.feature is not None:
                self.groups.check(tape.source, v.cursor.feature)
                kind = "pinned"
            else:
                kind = "suffix"
        elif tape.source is None:
            kind = "decode" if past else "text"
        elif tape.source in present:
            kind = "hit" if tape.source in self.groups.entries else "shared"
        else:
            kind = "cold"
        cost = self.budget.charge(
            tape.patches,
            tape.size,
            end - past,
            resident=kind != "cold",
            past=past,
            slots=self.slots,
            banks=self.banks,
        )
        missing = self.budget.shortages(cost, free)
        return (None, missing) if missing else (Grant(entry, end, cost, kind), ())

    def _select(self, free, record):
        present = set(self.groups.entries)
        grants, deferred = [], []
        for entry in self._waiting:
            v = entry.view
            if not self.store.is_current(v):
                record["rejected"].append((v.seq, ("stale",)))
                continue
            grant, reason = self._propose(entry, free, present)
            if grant is None:
                waits = entry.waits + 1
                if waits >= self.max_wait:
                    record["rejected"].append((v.seq, reason))
                else:
                    record["deferred"].append((v.seq, reason))
                    deferred.append(replace(entry, waits=waits))
                continue
            record["grants"].append((v.seq, grant.kind, v.length, grant.end, asdict(grant.cost)))
            grants.append(grant)
            free -= grant.cost
            if grant.kind == "cold":
                present.add(entry.tape.source)
        return tuple(grants), deferred

    def _reserve(self, work, *units):
        require(self.running and self.reserved is None and work == 0, "duplicate reservation")
        total = Cost(*units)
        require(
            total == sum((g.cost for g in self._grants), Cost())
            and not self.budget.shortages(total, self._free),
            "invalid reservation",
        )
        self.reserved = total
        self._record["reserved"] = asdict(total)
        return 1

    def _prepare(self, work, lease):
        require((work, lease) == (0, 1) and self.reserved is not None, "invalid lease")
        items, rows = [], []
        offset = 0
        for grant in self._grants:
            entry, end = grant.request, grant.end
            view, tape = entry.view, entry.tape
            self.store._check_view(view)
            token = view.cursor.feature
            if grant.kind in ("cold", "shared", "hit"):
                before = self.model.encoder.calls
                try:
                    token = self.groups.prepare(tape, entry.images)
                finally:
                    if self.model.encoder.calls != before:
                        self._record["patches"] += tape.patches
                require(self.model.encoder.calls - before == int(grant.kind == "cold"), "unreserved encoding")
            selected = tuple(r for r in tape.readouts if view.length <= r < end)
            # The ordinary last-row policy uses RFC 0010. Explicit probes preserve order and duplicates.
            if tape.readouts == (len(tape.tokens) - 1,):
                count = self.budget.schedule.read_count(
                    end - view.length, len(tape.tokens) - view.length, False, True
                )
                require(count == len(selected), "invalid read count")
            rows.extend(offset + r - view.length for r in selected)
            items.append(
                Slice(view, tape.tokens[view.length : end], tape=tape, feature=token, readouts=selected)
            )
            offset += end - view.length
        require(
            offset == self.reserved.language_rows
            and self._record["patches"] == self.reserved.patches
            and self.groups.bytes() == self._before.feature_bytes + self.reserved.feature_bytes,
            "reservation does not match prepared input",
        )
        self._items, self._rows = tuple(items), tuple(rows)
        return 2

    def _dispatch(self, prepared, lease):
        require((prepared, lease) == (2, 1) and self.reserved is not None, "unprepared work")
        before = self.model.calls
        try:
            self._outputs = self.engine._launch(self._items, self._rows, self._decide)
        finally:
            if self.model.calls > before:
                self._record["language_rows"] = self.reserved.language_rows
        return 3

    def _retire(self, done, lease):
        require((done, lease) == (3, 1) and self.reserved is not None, "premature retirement")
        self.store.synchronize()
        self.reserved = None
        return 4

    @torch.inference_mode()
    def tick(self, *, available=None, decide=None):
        require(not self.running and not self.store._poisoned, "busy or poisoned queue")
        self._before = self.usage()
        free = self.budget.limit - self._before
        if available is not None:
            require(type(available) is Cost, "invalid round limit")
            free = Cost(*map(min, astuple(free), astuple(available)))
        record = self._record = {
            "queue": [r.view.seq for r in self._waiting],
            "before": asdict(self._before),
            "free": asdict(free),
            "grants": [],
            "deferred": [],
            "rejected": [],
            "ops": [],
            "patches": 0,
            "language_rows": 0,
            "event": "waiting",
        }
        self.rounds.append(record)
        try:
            self._grants, deferred = self._select(free, record)
        except BaseException:
            record.update(event="failed", after=asdict(self.usage()), next=record["queue"])
            raise
        self._waiting = deferred
        self.running, self._free, self._decide = True, free, decide
        try:
            if not self._grants:
                return {}
            total = sum((g.cost for g in self._grants), Cost())
            receipt = self._run(0, *astuple(total), trace=lambda name, *_: record["ops"].append(name))
            require(receipt == 4 and self.reserved is None, "missing retirement")
            for item in self._items:
                if item.view.seq in self._outputs:
                    live = self.store.view(item.view.seq)
                    if live.cursor.pending is not None:
                        self._waiting.append(Request(live, live.cursor.pending))
            record.update(event="step", published=list(self._outputs), frame=self.engine.history[-1]["frame"])
            return self._outputs
        except BaseException:
            record["event"] = "failed"
            # Leave selections unqueued. A caller can retry the last committed view explicitly.
            self.store.synchronize()
            self.reserved = None
            raise
        finally:
            self._waiting = [r for r in self._waiting if self.store.is_current(r.view)]
            record.update(
                after=asdict(self.usage()),
                next=[r.view.seq for r in self._waiting],
                poisoned=self.store._poisoned,
            )
            if not self.store._poisoned:
                self._grants = self._items = self._outputs = self._decide = None
            self.running = False
