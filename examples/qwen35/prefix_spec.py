"""Exact checkpoints and a bounded greedy target verifier over the existing scheduler."""

from dataclasses import dataclass, replace

import state_boundary as boundary
import torch
from acceptance import Proposal, Ticket
from engine_ir import Work
from packed_model import require, validate_tokens
from rules import Rules
from schedule import Scheduler

SPEC = {
    "compatible": ("prefix.compatible@1", "(i1, i1, i1, i1, i1, i1) -> i1"),
    "longer": ("prefix.longer@2", "(index, index, index, i1, i1, i1) -> i1"),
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
        self.precision = torch.get_float32_matmul_precision()
        self.ledger = {}
        self.entries = {}
        self._restored = {}
        self.scheduler = Scheduler(self)
        self.pending = self.ticket = None
        require(self.store.on_invalidate is None, "store already has a session")
        self.store.on_invalidate = self._invalidate

    def _invalidate(self, view, new):
        self._restored.pop(view.seq, None)
        self.scheduler.waiting = [r for r in self.scheduler.waiting if r.work.view is not view]
        if view.seq in self.ledger and self.ledger[view.seq].view is view:
            old = self.ledger.pop(view.seq)
            if new is not None:
                self.ledger[view.seq] = replace(old, view=new)
        if self.pending is not None and self.pending.base.view is view:
            self.pending.phase = "cancelled"
            self.pending = self.ticket = None

    def identity(self):
        self.plan.validate()
        require(self.store.model is self.model is self.store._issuer, "foreign state issuer")
        require(torch.get_float32_matmul_precision() == self.precision, "stale numeric policy")
        return (
            self.model.digest,
            self.model.generation,
            "text.zero-based.causal",
            self.model.schema,
            "qwen35.stage@1",
            (self.plan.bound.digest, "bf16-gdn-fp32", self.precision),
        )

    def current(self, seq):
        h = self.ledger[seq]
        require(h.view.seq == seq and self.store.is_current(h.view), "stale history")
        return h

    def open(self, seq, *, adapter=None):
        view = self.store.open(seq, **({"adapter": adapter} if adapter is not None else {}))
        self.ledger[seq] = History(view, (), (), None)
        return view

    def step(self, work, readouts, *, decide=None):
        # Callbacks may recycle caller-owned containers. Pin only the small host inputs,
        # preserving the exact view and ticket objects used to authorize this call.
        work = tuple(Work(x.view, tuple(x.tokens), x.ticket) for x in work)
        readouts = tuple(readouts)
        require(work, "empty work")
        require(torch.get_float32_matmul_precision() == self.precision, "stale numeric policy")
        for item in work:
            if item.ticket is not None:
                require(
                    self.pending is not None
                    and self.pending.running
                    and self.ticket is item.ticket
                    and len(work) == 1
                    and decide is not None,
                    "trial requires its own verifier",
                )
            else:
                require(self.ticket is None or self.ticket.view is not item.view, "reserved trial view")
        bases = [self.current(x.view.seq) for x in work]
        require(self.engine._authorized is None, "nested authorization")
        self.engine._authorized = work[0].ticket
        try:
            result = self.plan.step(work, readouts, decide=decide)
        finally:
            self.engine._authorized = None
        offset = 0
        for item, base in zip(work, bases, strict=True):
            offset += len(item.tokens)
            name = item.view.seq
            if name not in result:
                if self.store.view(name) is not base.view:
                    self.ledger[name] = replace(base, view=self.store.view(name))
                continue
            self._restored.pop(name, None)
            view = self.store.view(name)
            rows = [r for r in readouts if offset - len(item.tokens) <= r < offset]
            prediction = (
                result[name][rows.index(offset - 1)].argmax().item() if offset - 1 in rows else None
            )
            self.ledger[name] = History(
                view, base.tokens + item.tokens, base.cuts + (len(item.tokens),), prediction
            )
        return result

    def _identity_for(self, adapter):
        identity = self.identity()
        if not self.model.lora:
            require(adapter is None, "unexpected adapter")
            return identity
        self.store._weight(adapter)
        digest = None if adapter is None else adapter.digest
        return (identity[0], (identity[1], digest), *identity[2:])

    def _binding(self, view):
        return self._identity_for(self.store.adapter(view) if self.model.lora else None)

    def remember(self, seq):
        h = self.current(seq)
        require(h.view.length == len(h.tokens) > 0 and sum(h.cuts) == h.view.length, "incomplete history")
        key = (self._binding(h.view), h.tokens, h.cuts)
        saved = boundary.text(h, key[0])
        saved.check(self.store.slots, h.view.length, ready=not self.store._poisoned)
        if key in self.entries:
            pin, prediction = self.entries[key]
            require(self.store.covers(pin, h.view.length), "incomplete checkpoint")
            if prediction is not None or h.prediction is None:
                return pin
            # A state-only hit cannot supply a later prediction. Upgrade from a real last-row read.
            self.evict(key)
        if len(self.entries) == self.capacity:
            self.evict(next(iter(self.entries)))
        pin = self.store.pin(h.view, checkpoint=saved)
        self.entries[key] = (pin, h.prediction)
        return pin

    def evict(self, key):
        self.store.unpin(self.entries[key][0])
        del self.entries[key]

    def clear(self):
        for key in list(self.entries):
            self.evict(key)

    def lookup(self, tokens, cuts, *, adapter=None):
        tokens, cuts = tuple(tokens), tuple(cuts)
        validate_tokens(self.model.c, tokens)
        require(len(tokens) <= self.model.c.max_position_embeddings, "invalid context length")
        require(all(type(n) is int and n > 0 for n in cuts) and sum(cuts) == len(tokens), "invalid cuts")
        requested = self._identity_for(adapter)
        best, hit = 0, None
        for key, (pin, prediction) in self.entries.items():
            identity, ids, parts = key
            matches = tuple(a == b for a, b in zip(identity, requested, strict=True))
            compatible = self.rules.compatible(*matches)
            prefix = len(ids) if tokens[: len(ids)] == ids else 0
            exact = cuts[: len(parts)] == parts
            complete = self.store.covers(pin, len(ids))
            if self.rules.longer(len(ids), prefix, best, complete, compatible, exact):
                require(
                    all(matches) and exact and complete and prefix == len(ids) > best,
                    "unsafe prefix hit",
                )
                expected = boundary.Boundary(requested, ids, parts, (len(ids),), prediction=prediction)
                pin.checkpoint.check(self.store.slots, len(ids), expected=expected, ready=complete)
                best, hit = len(ids), (key, pin, prediction)
        return hit

    def branch(self, seq, tokens, cuts, *, adapter=None):
        tokens = tuple(tokens)
        hit = self.lookup(tokens, cuts, adapter=adapter)
        if not hit:
            return self.open(seq, adapter=adapter), tokens
        (_, ids, parts), pin, prediction = hit
        view = self.store.open(seq, pin=pin, **({"adapter": adapter} if adapter is not None else {}))
        self.ledger[seq] = History(view, ids, parts, prediction)
        return view, tokens[len(ids) :]

    def restore(self, view, pin, tokens, cuts):
        """Install a complete local checkpoint once into this exact idle, empty incarnation."""
        ids, parts = tuple(tokens), tuple(cuts)
        validate_tokens(self.model.c, ids)
        require(all(type(n) is int and n > 0 for n in parts) and sum(parts) == len(ids), "invalid cuts")
        db, seq = self.store, view.seq
        h = self.current(seq)
        identity = self._binding(h.view)
        db._check_view(h.view)
        previous = self._restored.get(seq)
        if previous is not None and previous[0] is view:
            require(
                previous[1] is pin and previous[2] is h and (ids, parts) == (h.tokens, h.cuts),
                "conflicting recovery retry",
            )
            return h
        require(h.view is view and not view.length and not view.version, "stale or nonempty target")
        require(
            not self.scheduler.running and not any(r.work.view is view for r in self.scheduler.waiting),
            "busy restore target",
        )
        entry = self.entries.get((identity, ids, parts))
        require(entry is not None and entry[0] is pin, "wrong checkpoint or parameters")
        expected = boundary.Boundary(identity, ids, parts, (len(ids),), prediction=entry[1])
        pin.checkpoint.check(
            db.slots, len(ids), expected=expected, ready=db.covers(pin, len(ids)), need_prediction=True
        )
        restored = History(db._restore(view, pin), ids, parts, entry[1])
        self.ledger[seq] = restored
        self._restored[seq] = (view, pin, restored)
        return restored

    def trial(self, seq, draft, *, can_replay=True):
        return Trial(self, seq, tuple(draft), can_replay)


class Trial:
    """An isolated greedy proposal. The Engine independently checks every decision before finish."""

    def __init__(self, session, seq, draft, can_replay):
        require(session.pending is None and not session.scheduler.running, "busy scheduler")
        self.session = session
        self.base = session.current(seq)
        self.identity = session._binding(self.base.view)
        require(self.base.prediction is not None, "need verified previous prediction")
        require(type(can_replay) is bool, "invalid recovery capability")
        self.running = False
        self.phase = "trial"
        self.scores = self.accepted = self.next_input = None
        self._queue(Ticket(self.base.view, draft, self.base.prediction, can_replay))

    def _queue(self, ticket):
        session = self.session
        self._ticket = session.ticket = ticket
        try:
            session.scheduler._enqueue(ticket.view, ticket.tokens, self.phase, True, False, ticket)
        except Exception:
            session.ticket = None
            raise
        session.pending = self

    def _release(self):
        s = self.session
        s.scheduler.waiting = [r for r in s.scheduler.waiting if r.work.ticket is not self._ticket]
        if s.pending is self:
            s.ticket = s.pending = None

    def tick(self, *, limit=None, cancel=False):
        require(self.phase in ("trial", "replay") and not self.running, "consumed trial or stale history")
        session = self.session
        ticket = self._ticket
        view = ticket.view
        outcome = []

        def decide(item, scores):
            require(
                session.ticket is ticket
                and self.running
                and session.pending is self
                and not outcome
                and session.current(view.seq) is self.base
                and item.ticket is ticket,
                "stale proposal",
            )
            self.scores = scores.detach().clone()
            if cancel:
                session.scheduler.cancel(view)
            k = len(ticket.tokens)
            targets = [ticket.first, *scores.argmax(-1).tolist()]
            if ticket.replay:
                a = k
                publish, replay, end, emit = not cancel, 0, view.length + (0 if cancel else k), not cancel
            else:
                a, active = 0, True
                for i, token in enumerate(ticket.tokens):
                    a, active = session.rules.compare(token, targets[i], a, active)
                publish, replay, end, emit = session.rules.resolve(
                    view.length, k, a, cancel, ticket.can_replay
                )
            next_token = targets[-1] if publish else ticket.first if emit and not replay else None
            proposal = Proposal(ticket, a, publish, replay, end, emit, next_token)
            outcome.append(proposal)
            return proposal

        try:
            require(
                session.pending is self
                and session.ticket is ticket
                and session.current(view.seq) is self.base
                and session._binding(view) == self.identity,
                "stale proposal",
            )
            require(any(r.work.ticket is ticket for r in session.scheduler.waiting), "lost reservation")
            self.running = True
            session.scheduler.tick(limit=limit, decide=decide, _ticket=ticket)
            if not outcome:
                if cancel:
                    session.scheduler.cancel(view)
                    return "cancelled"
                return "deferred"
            (decision,) = outcome
            self.accepted = decision.accepted
            if decision.replay:
                self.phase = "replay"
                self._queue(Ticket(view, ticket.tokens[: decision.replay], ticket.first, False, True))
            else:
                self.next_input = decision.next_input
                self.phase = "complete" if decision.emit else "cancelled" if cancel else "rejected"
                self._release()
            return self.phase
        except Exception:
            self.phase = "failed"
            self._release()
            raise
        finally:
            self.running = False
