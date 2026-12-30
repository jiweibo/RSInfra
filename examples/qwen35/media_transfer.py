"""RFC 0028. A complete injected prompt travels by value, not by cache key or device address."""

import secrets
from dataclasses import asdict, astuple, dataclass, replace
from itertools import pairwise

import torch
from chunk_schedule import Chunks
from hf_import import REVISION
from image_chunks import Progress
from image_model import Cursor, ImageView, Prompt, project, sha
from media import signature
from media_budget import Budget, Cost
from packed_model import require, validate_tokens
from rules import LIMIT, MLIR, Rules
from transfer import Receiver, Route, Sender, canonical, content_digest
from vision import PROCESSOR


class ImageRoute(Route):
    wire = "qwen35.image@1"

    def __init__(self, text=None):
        super().__init__((MLIR / "media-transfer.mlir").read_text() if text is None else text)
        self.rules = Rules(
            "media-transfer.mlir",
            {"resume": ("media.resume@1", signature(5, "(index, index, index)"))},
            text=self.text,
        )

    def resume(self, extent, decoded):
        result = self.rules.resume(*astuple(extent), decoded)
        require(
            result
            == (
                extent.language + decoded,
                extent.advance + decoded,
                extent.feature_bytes if extent.memory else 0,
            ),
            "invalid resume coordinates or memory",
        )
        return result


@dataclass(frozen=True)
class Intent:
    """Independent scheduling decision at both endpoints. No pixels or source lease."""

    seq: str
    epoch: int
    version: int
    prompt: Prompt
    ends: tuple
    atomic: bool = False

    @classmethod
    def issue(cls, seq, request, ends, *, version, epoch=1, atomic=False):
        images = tuple(replace(pic, patches=None) for pic in request.images)
        return cls(seq, epoch, version, Prompt(tuple(request.tokens), images), tuple(ends), atomic)

    def validate(self, model, route):
        # This profile reads the last row of every chunk. Reconstruct the cursor from
        # trusted input, never from the sender's alleged coordinates or cut history.
        require(
            type(self.seq) is str
            and self.seq
            and type(self.epoch) is int
            and 1 <= self.epoch < LIMIT
            and type(self.version) is int
            and 1 <= self.version <= len(self.ends)
            and type(self.atomic) is bool
            and type(self.ends) is tuple,
            "invalid image incarnation",
        )
        start = ImageView(self.seq, cursor=Cursor(model.binding))
        full, _, rows = project(model, start, self.prompt, history_only=True)
        n = len(full.tokens)
        require(self.ends[-1] == n < model.c.max_position_embeddings, "not a complete prompt")
        cuts = []
        budget = Budget(Cost(language_rows=n), route.layouts["decode"][0])
        for a, b in pairwise((0, *self.ends)):
            require(
                type(b) is int and a < b <= n and budget.cut(full.spans, b, self.atomic) == b,
                "invalid prefill cut",
            )
            cuts.append(b - a)
        media = model.source(self.prompt.images).media
        extent = model.media.measure(n - len(rows), media, model.c.hidden_size, 2, inject=True)
        length, pos, keep = route.resume(extent, 0)
        require((length, pos, keep) == (n, full.next_position, 0), "wrong injection frontier")
        cursor = Progress(
            model.binding,
            full.tokens,
            tuple(cuts),
            full.spans,
            pos,
            next_axes=(pos,) * 3,
            readouts=tuple((b - 1,) for b in self.ends),
        )
        return ImageView(self.seq, self.epoch, self.version, n, cursor), extent


@dataclass(frozen=True)
class Head:
    view: ImageView
    prediction: int  # Produced by committed last-row logits. Not part of view.length.


def identity(session, peer):
    db, m = session.store, session.model
    m.check_identity()
    require(type(peer) is str and len(peer) == 32 and peer != db.instance, "invalid peer")
    require(not db._poisoned and not m.lora and type(db.route) is ImageRoute, "stale placement")
    source = db.role == "prefill"
    if not source:
        session.plan.validate()
        require(db.layout[:2] == db.route.layouts["decode"], "stale layout")
    return {
        "wire": db.route.wire,
        "executors": [db.instance, peer] if source else [peer, db.instance],
        "route": db.route.rules.digest,
        "layouts": dict(db.route.layouts),
        "revision": REVISION,
        "generation": m.generation,
        "weights": db.base_digest,
        "vision_weights": db.vision_digest,
        "adapter": None,
        "encoder": sha(m.encoder.text.encode()),
        "processor": PROCESSOR,
        "program": m.digest,
        "entry": m.contract,
        "media": m.media.digest,
        "layout": m.layout.digest,
        "binding": m.binding,
        "position": "causal+mrope.thw@1",
        "state": "qwen35.stage@1",
        "numeric": ["group-bf16-segmented-gdn-fp32@1", torch.get_float32_matmul_precision()],
        "backend": [m.device.type, torch.__version__],
        "sampling": "greedy.first-index.source@1",
    }


class Prefill(Chunks):
    """A synchronous RFC 0027 queue that retains the committed prediction before returning scores."""

    def __init__(self, model, budget, route):
        super().__init__(model, budget)
        require(type(route) is ImageRoute, "wrong image protocol")
        db = self.store
        db.role, db.route, db.instance = "prefill", route, secrets.token_hex(16)
        db.base_digest = content_digest(model.weights)
        db.vision_digest = content_digest(model.encoder.weights)
        self.heads = {}

    def tick(self, **options):
        outputs = super().tick(**options)
        for name, scores in outputs.items():
            view = self.store.view(name)
            p = view.cursor
            if p.pending is None and p.readouts[-1] == (view.length - 1,):
                self.heads[name] = Head(view, scores.argmax().item())
        return outputs

    def current(self, seq):
        h = self.heads.get(seq)
        require(h is not None and self.store.is_current(h.view), "missing committed prediction")
        self.store._check_view(h.view)
        return h


class ImageSender(Sender):
    def __init__(self, queue, destination, intent):
        super().__init__(queue, destination)
        self.expected, _ = intent.validate(queue.model, self.db.route)

    def _history(self, seq):
        require(not self.s.running and not self.s.waiting, "queued work")
        h = self.s.current(seq)
        require(canonical(asdict(h.view)) == canonical(asdict(self.expected)), "wrong image frontier")
        validate_tokens(self.s.model.c, (h.prediction,))
        return h

    def _binding(self):
        return identity(self.s, self.peer)


class ImageReceiver(Receiver):
    def __init__(self, session, origin):
        super().__init__(session, None, origin)

    def _binding(self):
        return identity(self.s, self.peer)

    def _history(self, h):
        expected = self.s.expected
        require(
            type(h) is dict
            and set(h) == {"view", "prediction"}
            and canonical(h["view"]) == canonical(asdict(expected)),
            "wrong image, history or position",
        )
        validate_tokens(self.s.model.c, (h["prediction"],))
        p = expected.cursor
        # No pending input, projection, cache issuer or patch storage crosses this boundary.
        cursor = Cursor(p.binding, p.tokens, p.cuts, p.spans, p.next_position)
        return Head(replace(expected, cursor=cursor), h["prediction"])
