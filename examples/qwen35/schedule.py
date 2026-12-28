"""RFC 0010. Continuous admission and fair deferral around the existing MLIR step."""

from dataclasses import dataclass, replace

from engine_ir import Work
from packed_model import require
from rules import Rules

SCHEDULE = {
    "grant": (
        "schedule.grant@2",
        "(index, index, index, index, index, index, i1, i1) -> (index, index, i1, i1)",
    ),
    "read_count": ("schedule.read_count@1", "(index, index, i1, i1) -> index"),
}


@dataclass(frozen=True)
class Request:
    work: Work
    kind: str
    read: bool
    retire: bool


class Scheduler:
    def __init__(self, engine, *, budget=4, cap=4, text=None):
        require(
            type(budget) is int and type(cap) is int and 0 < budget < 2**31 and 0 < cap < 2**31,
            "invalid step limits",
        )
        self.engine, self.store = engine, engine.store
        self.rules = Rules("schedule.mlir", SCHEDULE, text=text)
        self.budget, self.cap = budget, cap
        self.waiting = []
        self.rounds = []
        self.running = False

    def submit(self, view, tokens, *, kind="prefill", read=True, retire=False):
        self._enqueue(view, tokens, kind, read, retire, None)

    def _enqueue(self, view, tokens, kind, read, retire, ticket):
        require(not self.running and self.store.view(view.seq) is view, "busy or stale admission")
        require(kind in ("prefill", "decode", "trial", "replay"), "unknown work kind")
        require(not any(item.work.view.seq == view.seq for item in self.waiting), "duplicate request")
        ids = tuple(tokens)
        require(
            ids and all(type(t) is int and 0 <= t < self.engine.model.c.vocab_size for t in ids),
            "invalid input",
        )
        require(view.length + len(ids) <= self.engine.model.c.max_position_embeddings, "context limit")
        require(kind != "decode" or len(ids) == 1, "decode requires one input")
        require(
            kind == "prefill" or len(ids) <= min(self.cap, self.budget), "indivisible input exceeds budget"
        )
        require(type(read) is bool and type(retire) is bool, "expected flags")
        if kind in ("trial", "replay"):
            require(
                ticket is not None
                and ticket is getattr(self.engine, "ticket", None)
                and ticket.view is view
                and ticket.tokens == ids
                and ticket.replay == (kind == "replay"),
                "trial requires verified admission",
            )
        self.waiting.append(Request(Work(view, ids, ticket), kind, read, retire))

    def cancel(self, view):
        next_view = self.store.cancel(view)
        self.waiting = [x for x in self.waiting if x.work.view is not view]
        return next_view

    def _select(self, record, limit, ticket):
        free, left = self.store.free, limit
        selected, deferred, rows = [], [], []
        for entry in self.waiting:
            if entry.work.ticket is not ticket:
                deferred.append(entry)
                continue
            require((entry.kind in ("trial", "replay")) == (ticket is not None), "unauthorized trial")
            view, ids = entry.work.view, entry.work.tokens
            require(self.store.view(view.seq) is view, "stale queued work")
            atomic = entry.kind != "prefill"
            busy = view.seq in self.store._busy
            q, pages, limited, short = self.rules.grant(
                len(ids),
                left,
                self.cap,
                free,
                view.length % self.store.page_rows,
                self.store.page_rows,
                atomic,
                busy,
            )
            # The trusted checker enforces legality independently of the proposal policy.
            require(
                type(q) is int
                and 0 <= q <= min(left, self.cap, len(ids))
                and (not busy or not q)
                and (not atomic or q in (0, len(ids))),
                "illegal row grant",
            )
            require(
                pages == (self.store.cost(view.length, q) if q else 0) and pages <= free,
                "illegal page grant",
            )
            reason = "in-flight" if busy else "pages" if short else "row-limit" if limited else "ready"
            record["grants"].append((view.seq, entry.kind, len(ids), q, pages, reason))
            if not q:
                deferred.append(entry)
                continue
            count = self.rules.read_count(q, len(ids), entry.kind == "trial", entry.read)
            require(
                count == (q if entry.kind == "trial" else int(entry.read and q == len(ids))),
                "invalid read count",
            )
            end = limit - left + q
            rows.extend(range(end - count, end))
            selected.append((entry, Work(view, ids[:q], ticket)))
            left -= q
            free -= pages
        record["charged"] = limit - left
        return selected, deferred, rows

    def tick(self, *, limit=None, decide=None, _ticket=None):
        require(not self.running, "reentrant schedule")
        if _ticket is not None:
            require(
                _ticket is getattr(self.engine, "ticket", None) and decide is not None,
                "stale trial callback",
            )
        limit = self.budget if limit is None else limit
        require(type(limit) is int and 0 <= limit <= self.budget, "invalid round budget")
        record = {
            "round": len(self.rounds) + 1,
            "queue": [x.work.view.seq for x in self.waiting],
            "free": self.store.free,
            "limit": limit,
            "grants": [],
            "event": "waiting",
        }
        self.rounds.append(record)
        selected, deferred, rows = self._select(record, limit, _ticket)
        if not selected:
            record.update(charged=0, free_after=self.store.free, next=record["queue"])
            return {}
        self.running = True
        before = self.engine.model.calls
        try:
            result = self.engine.step([work for _, work in selected], rows, decide=decide)
        except Exception:
            # Reservations have unwound. No implicit retry or stale work at the queue head.
            self.waiting = [x for x in deferred if self.store.view(x.work.view.seq) is x.work.view]
            record.update(
                event="failed",
                charged=record["charged"] if self.engine.model.calls > before else 0,
                free_after=self.store.free,
                next=[x.work.view.seq for x in deferred],
            )
            raise
        finally:
            self.running = False
        trace = self.engine.history[-1]
        record.update(event="step", frame=trace["frame"], published=trace["published"], released=[])
        self.waiting = [x for x in deferred if self.store.view(x.work.view.seq) is x.work.view]
        for entry, work in selected:
            seq = work.view.seq
            if seq not in result:
                continue
            rest = entry.work.tokens[len(work.tokens) :]
            if rest:
                self.waiting.append(replace(entry, work=Work(self.store.view(seq), rest)))
            elif entry.retire:
                self.store.close(self.store.view(seq))
                record["released"].append(seq)
        record.update(free_after=self.store.free, next=[x.work.view.seq for x in self.waiting])
        return result
