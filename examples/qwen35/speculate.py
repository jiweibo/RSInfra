"""RFC 0019. Single-owner rounds on top of Session, with a replayable output receipt."""

from dataclasses import dataclass, replace

import torch
from engine_ir import Work
from lora import AdapterStore
from packed_model import require
from paged import PagedStore
from spec_ir import Cursor, Program, Tree, reject


def masses(scores):
    """Explicit sampling policy: stable top four, CPU double softmax, integer apportionment."""
    require(scores.ndim == 1 and len(scores) >= 4 and torch.isfinite(scores).all().item(), "bad logits")
    vector = scores.detach().to(device="cpu", dtype=torch.float64, copy=True)
    # The text Frame ABI cannot consume the four multimodal markers.
    for token in (248053, 248054, 248056, 248057):
        if token < len(vector):
            vector[token] = -torch.inf
    ids = vector.argsort(descending=True, stable=True)[:4]
    raw = vector[ids].softmax(0) * 65536
    weights = raw.floor().long()
    extra = 65536 - weights.sum().item()
    weights[(raw - weights).argsort(descending=True, stable=True)[:extra]] += 1
    return dict(zip(ids.tolist(), weights.tolist(), strict=True))


@dataclass(frozen=True)
class Receipt:
    number: int
    source: str
    path: tuple
    accepted: int
    tail: int
    kind: str


def advance(session, seq, ids):
    result = session.step((Work(session.current(seq).view, ids),), (len(ids) - 1,))
    require(seq in result, "missing publication")
    return result[seq][0]


def greedy(session, seq, path):
    # Even an exploratory leaf uses the authenticated Trial and the independent Engine oracle.
    trial = session.trial(seq, path)
    if trial.tick() == "replay":
        trial.tick()
    if trial.phase != "complete":
        if session.pending is trial:
            trial._release()
        raise ValueError("trial not completed")
    return trial.accepted, trial.next_input


class Speculator:
    """Dedicated Sessions. Caller owns the model generations, this instance owns sequence A."""

    def __init__(self, draft, target, prompt, *, adapter=None, target_adapter=None, seed=0, program=None):
        require(
            draft.store is not target.store
            and draft.model.c.vocab_size == target.model.c.vocab_size
            and all(type(s.store) in (PagedStore, AdapterStore) and not s.ledger for s in (draft, target))
            and draft.store.pool.untyped_storage().data_ptr()
            != target.store.pool.untyped_storage().data_ptr(),
            "need separate local caches with a shared vocabulary",
        )
        self.draft, self.target = draft, target
        self.program = program or Program()
        self.adapter, self.seed = adapter, seed
        self.number, self.receipt, self.failed = 0, None, False
        self.params = (draft._identity_for(adapter), target._identity_for(target_adapter))
        self.target_adapter = target_adapter
        target.open("A", adapter=target_adapter)
        self.logits = advance(target, "A", tuple(prompt))
        self.base = target.current("A")

    def _check(self):
        require(not self.failed and self.target.current("A") is self.base, "stale round")
        require(
            self.params
            == (self.draft._identity_for(self.adapter), self.target._identity_for(self.target_adapter)),
            "changed parameters",
        )
        for session in (self.draft, self.target):
            require(
                not session.pending
                and not session.scheduler.waiting
                and not session.store._busy
                and not session.store._poisoned,
                "busy or poisoned session",
            )

    def run(self, number, *, given=None, depth=1, sample=False):
        self._check()
        require(
            type(number) is int
            and number == self.number
            and type(depth) is int
            and 1 <= depth <= self.program.depth
            and type(sample) is bool,
            "invalid round or depth",
        )
        require(not sample or (given is None and depth == 1), "need generated one-row distribution")
        require(given is None or (type(given) is Tree and depth == 1), "invalid external tree")
        if given is not None:
            given.paths(self.program, self.target.model.c.vocab_size)
        key = (given, depth, sample, self.seed, self.program.digest)
        if self.receipt:
            require(key == self.key, "conflicting replay")
            return self.receipt
        self.key = key
        self.cursor = Cursor(self.seed, number)
        self.source = "given" if given else "sample" if sample else "draft"
        try:
            self.receipt = self.program.run(self)
            self.base = self.target.current("A")
            return self.receipt
        except BaseException:
            self.failed = True
            raise

    def propose(self, draft):
        given, depth, sample, *_ = self.key
        if given:
            return given
        draft.open("D", adapter=self.adapter)
        try:
            # Reconstruct from committed IDs and cuts. Never borrow Target's KV or GDN.
            start = 0
            for count in self.base.cuts:
                row = advance(draft, "D", self.base.tokens[start : start + count])
                start += count
            ids = []
            for i in range(depth):
                if i:
                    row = advance(draft, "D", (ids[-1],))
                if sample:
                    self.q = masses(row)
                    ids.append(self.cursor.token(self.q, "proposal"))
                else:
                    ids.append(row.argmax().item())
            return Tree.line(ids)
        finally:
            if not draft.store._poisoned:
                draft.store.close(draft.store.view("D"))

    def score(self, target, tree):
        paths = tree.paths(self.program, target.model.c.vocab_size)
        rows = []
        for path in paths:
            options = {"adapter": self.target_adapter} if target.model.lora else {}
            view = target.store.open("leaf", branch=self.base.view, **options)
            target.ledger["leaf"] = replace(self.base, view=view)
            try:
                if self.source == "sample":
                    rows.append(advance(target, "leaf", path))
                else:
                    rows.append(greedy(target, "leaf", path))
            finally:
                if not target.store._poisoned:
                    target.store.close(target.store.view("leaf"))
        self.scored = tuple(zip(paths, rows, strict=True))
        return rows

    def choose(self, tree, rows):
        paths = tree.paths(self.program, self.target.model.c.vocab_size)
        if self.source == "sample":
            (path,), (after,) = paths, rows
            take, token = reject(self.program, self.cursor, masses(self.logits), self.q, path[0])
            tail = self.cursor.token(masses(after), "bonus") if take else token
            return path, int(take), tail, after
        # Stable first leaf in topological order on equal accepted lengths.
        path, (count, tail) = max(zip(paths, rows, strict=True), key=lambda x: x[1][0])
        return path, count, tail, None

    def publish(self, target, choice):
        self._check()
        path, count, tail, after = choice
        require(type(count) is int and type(tail) is int, "invalid decision types")
        if self.source == "sample":
            # Independently recompute the allowed action before the first write to A.
            ((original, logits),) = self.scored
            cursor = Cursor(self.seed, self.number)
            p, x = masses(self.logits), cursor.token(self.q, "proposal")
            take = cursor.draw("accept", self.q[x]) < p.get(x, 0)
            residual = {i: max(0, w - self.q.get(i, 0)) for i, w in p.items()}
            expected = (
                cursor.token(masses(logits), "bonus") if take else cursor.token(residual, "correction")
            )
            require(
                path == original == (x,) and after is logits and count == int(take) and tail == expected,
                "wrong sampling decision",
            )
            if count:

                def confirm(item, scores):
                    require(
                        item.view is self.base.view and torch.equal(scores[0], after), "changed readout"
                    )
                    return item.view.length + 1

                target.step((Work(self.base.view, path),), (0,), decide=confirm)
        else:
            winner = max(self.scored, key=lambda pair: pair[1][0])
            require((path, (count, tail)) == winner, "wrong branch decision")
            require(greedy(target, "A", path) == (count, tail), "non-reproducible target")
        require(target.current("A").tokens == self.base.tokens + path[:count], "wrong target prefix")
        kind = "bonus" if count == len(path) else "correction"
        return Receipt(self.number, self.source, path, count, tail, kind)

    def consume(self, receipt):
        self._check()
        require(receipt is not None and receipt is self.receipt, "stale or consumed receipt")
        self.receipt = None
        try:
            self.logits = advance(self.target, "A", (receipt.tail,))
            self.base = self.target.current("A")
            self.number += 1
            return self.logits.clone()
        except BaseException:
            self.failed = True
            raise
