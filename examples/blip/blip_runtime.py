"""BLIP image grants and packed extensions on the shared Engine, Batch and Store."""

import hashlib
from dataclasses import dataclass, replace
from itertools import pairwise

import blip_family as family
import model_input
import model_ir
import resources
import torch
from blip_ops import adapters
from engine_ir import Engine, Work
from executor import lower
from iree.compiler import ir
from lowering import lower_stage
from media import Feature, Features, Grid, Layout, Media, Source, fingerprint
from packed_model import Frame, PackedEntry, require
from state_ir import Batch, Store, View


class ImageLayout(Layout):
    """One CLS row precedes the ordinary unmerged patch grid. No text destinations."""

    def describe(self, item, *, execute=False):
        patches, rows, _ = super().describe(item, execute=execute)
        require(type(item.layout) is Grid and item.layout.merge == 1, "expected unmerged image")
        return patches, rows + 1, 0


@dataclass(frozen=True)
class Grant:
    owner: View
    feature: Feature

    @property
    def key(self):
        return self.feature.source, self.feature.content


@dataclass(frozen=True)
class MemoryFrame(Frame):
    grants: tuple[Grant, ...]

    @property
    def memory_rows(self):
        return sum(g.feature.rows for g in self.grants)

    def validate(self, c):
        super().validate(c)
        require(
            len(self.grants) == len(self.segments) - 1
            and all(g.feature.rows == c.rows for g in self.grants),
            "wrong memory extent",
        )
        require(all(end - 1 in self.readouts for end in self.segments[1:]), "missing terminal readout")


class Blip(PackedEntry):
    contract, score_type, generation, lora = family.EXTEND, "f32", 1, False

    def __init__(self, c, tensors):
        self.c, self.device = c, torch.device("cpu")
        self.encoder_weights, self.weights = family.weights(c, tensors)
        self.encoder, self.entry = family.entries(c)
        self.schema = model_ir.schema(c)
        self.source = family.program(c)
        self.text, self.uses = family.bind(c, self.source)
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()
        self.layout = ImageLayout()
        self.features = Features(self.device, torch.float32, c.width, self.layout)
        with ir.Context():
            module = ir.Module.parse(self.text)
            native = adapters(c)
            self._encode = lower(module, "encode", native)
            self._execute = lower(module, "extend", native)
        self._bind_weights()
        self.calls = 0
        self.encodings = []

    @property
    def bound_weights(self):
        return self.encoder_weights + self.weights

    def identity(self):
        return (
            super().identity(),
            self.digest,
            self._encode,
            self._execute,
            self.features,
            torch.get_float32_matmul_precision(),
            torch.get_num_threads(),
        )

    def check_identity(self):
        super().check_identity()
        require(
            hashlib.sha256(self.text.encode()).hexdigest() == self.digest
            and not torch.is_autocast_enabled("cpu"),
            "changed BLIP plan or numeric policy",
        )

    def origin(self, owner, pixels):
        self.check_identity()
        (image,) = self.encoder.tensors({"pixels": pixels}, {}, self.device)
        require(torch.isfinite(image).all().item(), "nonfinite pixels")
        side = self.c.image // self.c.patch
        item = Media(owner.seq, 0, "blip.rgb_pil@1", fingerprint(image), Grid(side, side, 1))
        return Source(
            self.digest, "blip.project_kv@1", self.generation, "cpu.f32@1", self.contract, (item,)
        )

    @torch.inference_mode()
    def encode(self, owner, pixels):
        source = self.origin(owner, pixels)
        sites = []

        def trace(site, args, result):
            sites.append(site)

        encoded, memory = self._encode(pixels, *self.encoder_weights, trace=trace)
        resources.fresh((encoded, memory), (pixels, *self.bound_weights))
        for field, value in zip(self.encoder.results, (encoded, memory), strict=True):
            field.check(value, {}, self.device)
            require(torch.isfinite(value).all().item(), "invalid image result")
        require(self.origin(owner, pixels) == source, "changed image during encoding")
        feature = self.features._publish(owner, source, memory)
        self.encodings.append(
            {
                "seq": owner.seq,
                "sites": sites,
                "pixels": source.media[0].content,
                "encoded": fingerprint(encoded),
                "memory": feature.content,
            }
        )
        return Grant(owner, feature)

    def extra_inputs(self, frame):
        require(type(frame) is MemoryFrame, "missing BLIP memory")
        blocks = []
        for grant in frame.grants:
            feature = grant.feature
            with self.features.read(grant.owner, feature.source, feature) as block:
                require(fingerprint(block) == feature.content, "corrupted memory copy")
                blocks.append(block)
        return {"read_only_memory": torch.cat(blocks)}


@dataclass(frozen=True, kw_only=True)
class MemoryWork(Work):
    feature: Feature


class MemoryBatch(Batch):
    def extend(self, **options):
        scores, pending = super().extend(**options)
        require(all(torch.isfinite(x).all().item() for x in (scores, *pending)), "nonfinite BLIP update")
        self.predictions = [
            int(scores[self.frame.readouts.index(end - 1)].argmax()) for end in self.frame.segments[1:]
        ]
        return scores, pending

    def stage(self, pending):
        deltas = super().stage(pending)
        for view, prediction in zip(self.views, self.predictions, strict=True):
            self._text[view] = replace(self._text[view], prediction=prediction)
        return deltas

    def validate(self, view, delta, keep_until):
        super().validate(view, delta, keep_until)
        if keep_until is not None:
            grant = self.store.lookup(view)
            require(grant is self.frame.grants[self.views.index(view)], "changed memory during step")
            self._text[view].check(self.store.slots, keep_until, ready=self._ready, need_prediction=True)


class MemoryStore(Store):
    def __init__(self, model):
        super().__init__(model)
        self._grants = {}

    def lookup(self, view):
        self._check_view(view)
        grant = self._grants[view.seq]
        require(self._text[view.seq].media == grant.key, "mismatched image checkpoint")
        self.model.features.check(grant.owner, grant.feature.source, grant.feature)
        return grant

    def checkpoint(self, view):
        self.lookup(view)
        saved = super().checkpoint(view)
        saved.check(self.slots, view.length, ready=True, need_prediction=True)
        return saved

    def open(self, seq, pixels, *, branch=None, expected=None):
        require(type(seq) is str and seq and seq not in self._current, "invalid sequence")
        require((branch is None) == (expected is None), "expected a view and its checkpoint")
        if branch is None:
            grant = self.model.encode(View(seq), pixels)
        else:
            saved = self.checkpoint(branch)
            grant = self.lookup(branch)
            require(
                self.model.origin(grant.owner, pixels) == grant.feature.source, "image mismatch at resume"
            )
            saved.check(self.slots, branch.length, ready=True, expected=expected, need_prediction=True)
        view = super().open(seq, branch=branch)
        self._text[seq] = replace(self._text[seq], media=grant.key)
        self._grants[seq] = grant
        return view

    def close(self, view):
        self._check_view(view)
        require(view.seq not in self._busy, "in-flight memory reader")
        grant = self._grants[view.seq]
        if sum(other is grant for other in self._grants.values()) == 1:
            self.model.features.release(grant.feature)
        del self._grants[view.seq], self._text[view.seq], self._current[view.seq]

    def acquire(self, views, frame):
        require(
            type(frame) is MemoryFrame
            and len(frame.grants) == len(views)
            and all(self.lookup(view) is grant for view, grant in zip(views, frame.grants, strict=True)),
            "misrouted memory lease",
        )
        return MemoryBatch(self, tuple(views), frame)


class CaptionEngine(Engine):
    frame_type = model_input.frame_type(memory=True)

    def __init__(self, model):
        super().__init__(model, store=MemoryStore(model))
        self._store = self.store
        self.stage = lower_stage(self)

    def step(self, work, readouts, *, decide=None):
        def stage(ticket, segments, *values):
            returned = []
            self._record.setdefault("private", []).append(returned)
            return self.stage.execute(ticket, segments, *values, trace=returned.append)

        return super().step(work, readouts, decide=decide, _stage=stage)

    def _pack(self, work, rows):
        require(self.store is self._store and self.store.model is self.model, "foreign caption store")
        items = self._objects[work]
        base = super()._pack(work, rows)
        grants = []
        for item, (l, r) in zip(items, pairwise(base.segments), strict=True):
            grant = self.store.lookup(item.view)
            require(type(item) is MemoryWork and item.feature is grant.feature, "wrong image grant")
            extent = self.model.entry.measure(self.model.layout, r - l, grant.feature.source.media)
            require(
                extent.memory == self.model.c.rows and extent.language == extent.advance == r - l,
                "wrong memory or position advance",
            )
            grants.append(grant)
        frame = MemoryFrame(**vars(base), grants=tuple(grants))
        frame.validate(self.model.c)
        self._record["memory"] = [g.feature.content for g in grants]
        return frame

    def work(self, view, tokens):
        return MemoryWork(view, tuple(tokens), feature=self.store.lookup(view).feature)
