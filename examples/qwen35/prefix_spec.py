"""Exact checkpoints and a bounded greedy target verifier over the existing scheduler."""

from dataclasses import dataclass, replace

from packed_model import require
from rules import Rules
from schedule import Scheduler

SPEC = {
    "compatible": ("prefix.compatible@1", "(i1, i1, i1, i1, i1, i1) -> i1"),
    "longer": ("prefix.longer@1", "(index, index, index, index, i1, i1) -> i1"),
    "compare": ("spec.compare@1", "(index, index, index, i1) -> (index, i1)"),
    "resolve": ("spec.resolve@1", "(index, index, index, i1, i1) -> (i1, index, index, i1)"),
}


@dataclass(frozen=True)
class History:
    view: object
    tokens: tuple
    cuts: tuple
    prediction: int | None


class Session:
    """Only successful target commits enter the local prefix index. Pins own the actual state."""

    def __init__(self, plan, *, capacity=2, text=None):
        require(type(capacity) is int and capacity > 0, "invalid index capacity")
        self.plan, self.engine, self.store, self.model = plan, plan.engine, plan.store, plan.model
        self.history = self.engine.history
        self.rules = Rules("prefix-spec.mlir", SPEC, text=text)
        self.capacity = capacity
        self.ledger = {}
        self.entries = {}
        self.scheduler = Scheduler(self)
        self.pending = None

    def identity(self):
        # Borrowed weights are immutable in this model generation. Include their object identities.
        return (
            self.model.digest,
            tuple(id(t) for t in self.model.weights),
            "text.zero-based.causal",
            self.store.rules.digest,
            "qwen35.stage@1",
            (self.plan.version, self.plan.binding, "bf16-gdn-fp32"),
        )

    def current(self, seq):
        h = self.ledger[seq]
        require(self.store.view(seq) is h.view, "stale history")
        return h

    def open(self, seq):
        view = self.store.open(seq)
        self.ledger[seq] = History(view, (), (), None)
        return view

    def step(self, work, readouts, *, decide=None):
        if self.pending is not None:
            require(
                self.pending.running and len(work) == 1 and work[0].view is self.pending.base.view,
                "trial requires its own verifier",
            )
        bases = [self.current(x.view.seq) for x in work]
        result = self.plan.step(work, readouts, decide=decide)
        offset = 0
        for item, base in zip(work, bases, strict=True):
            offset += len(item.tokens)
            name = item.view.seq
            if name not in result:
                if self.store.view(name) is not base.view:
                    self.ledger[name] = replace(base, view=self.store.view(name))
                continue
            view = self.store.view(name)
            rows = [r for r in readouts if offset - len(item.tokens) <= r < offset]
            prediction = (
                result[name][rows.index(offset - 1)].argmax().item() if offset - 1 in rows else None
            )
            self.ledger[name] = History(
                view, base.tokens + item.tokens, base.cuts + (len(item.tokens),), prediction
            )
        return result

    def remember(self, seq):
        h = self.current(seq)
        require(h.view.length == len(h.tokens) > 0 and sum(h.cuts) == h.view.length, "incomplete history")
        key = (self.identity(), h.tokens, h.cuts)
        if key in self.entries:
            return self.entries[key][0]
        if len(self.entries) == self.capacity:
            self.evict(next(iter(self.entries)))
        pin = self.store.pin(h.view)
        self.entries[key] = (pin, h.prediction)
        return pin

    def evict(self, key):
        self.store.unpin(self.entries[key][0])
        del self.entries[key]

    def clear(self):
        for key in list(self.entries):
            self.evict(key)

    def lookup(self, tokens, cuts):
        require(all(type(n) is int and n > 0 for n in cuts) and sum(cuts) == len(tokens), "invalid cuts")
        best, hit = 0, None
        for key, (pin, prediction) in self.entries.items():
            identity, ids, parts = key
            matches = tuple(a == b for a, b in zip(identity, self.identity(), strict=True))
            compatible = self.rules.compatible(*matches)
            prefix = len(ids) if tuple(tokens[: len(ids)]) == ids else 0
            exact = tuple(cuts[: len(parts)]) == parts
            # Pins are minted only by Store.pin for whole immutable images, never by a KV-only hit.
            slots = 48 if pin in self.store._pins else 0
            if self.rules.longer(len(ids), prefix, best, slots, compatible, exact):
                require(
                    all(matches) and exact and slots == 48 and prefix == len(ids) > best,
                    "unsafe prefix hit",
                )
                best, hit = len(ids), (key, pin, prediction)
        return hit

    def branch(self, seq, tokens, cuts):
        hit = self.lookup(tokens, cuts)
        if not hit:
            return self.open(seq), tuple(tokens)
        (_, ids, parts), pin, prediction = hit
        view = self.store.open(seq, pin=pin)
        self.ledger[seq] = History(view, ids, parts, prediction)
        return view, tuple(tokens[len(ids) :])

    def trial(self, seq, draft, *, can_replay=True):
        return Trial(self, seq, tuple(draft), can_replay)


class Trial:
    """Drive one indivisible trial, then optionally a separately budgeted replay."""

    def __init__(self, session, seq, draft, can_replay):
        self.session = session
        self.base = session.current(seq)
        require(self.base.prediction is not None, "need verified previous prediction")
        self.draft = draft
        self.can_replay = can_replay
        self.phase = "trial"
        self.scores = None
        self.accepted = self.next_input = None
        require(not session.scheduler.waiting and session.pending is None, "busy scheduler")
        self.running = False
        session.scheduler.submit(self.base.view, draft, kind="trial")
        session.pending = self

    def tick(self, *, limit=None, cancel=False):
        require(self.phase in ("trial", "replay"), "consumed trial")
        scheduler = self.session.scheduler
        rules = self.session.rules
        view = self.base.view
        require(
            len(scheduler.waiting) == 1
            and scheduler.waiting[0].work.view is view
            and scheduler.waiting[0].kind == self.phase,
            "expected isolated pending trial",
        )
        require(self.session.current(view.seq) is self.base, "stale proposal")
        outcome = []

        def decide(item, scores):
            self.scores = scores.detach().clone()
            if cancel:
                self.session.store.cancel(view)
            if self.phase == "replay":
                outcome.append((0, not cancel))
                return None if cancel else view.length + self.accepted
            target = [self.base.prediction, *scores.argmax(-1).tolist()]
            accepted, active = 0, True
            for i, token in enumerate(self.draft):
                accepted, active = rules.compare(token, target[i], accepted, active)
            self.accepted = accepted
            publish, replay, end, emit = rules.resolve(
                view.length, len(self.draft), accepted, cancel, self.can_replay
            )
            require(
                0 <= accepted <= len(self.draft)
                and (not publish or accepted == len(self.draft))
                and (not replay or replay == accepted < len(self.draft))
                and (not cancel or not emit),
                "unsafe speculative decision",
            )
            outcome.append((replay, emit))
            return end if publish else None

        try:
            self.running = True
            scheduler.tick(limit=limit, decide=decide)
        except Exception:
            self.phase = "failed"
            self.session.pending = None
            raise
        finally:
            self.running = False
        if not outcome:
            return "deferred"
        replay, emit = outcome[0]
        if not emit:
            self.phase = "cancelled" if cancel else "rejected"
        elif replay:
            scheduler.submit(view, self.draft[:replay], kind="replay")
            self.phase = "replay"
        else:
            # For a partial acceptance use the verified replay's prediction, not a rejected tail.
            self.next_input = self.session.current(view.seq).prediction
            self.phase = "complete"
        if self.phase != "replay":
            self.session.pending = None
        return self.phase
