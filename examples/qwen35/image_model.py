"""RFC 0025. Frozen image spans, causal history and per-sequence rotary continuation."""

import hashlib
import math
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from types import MappingProxyType

import model_input
import model_ir
import numpy as np
import state_boundary as boundary
import torch
from engine_ir import Engine, Work
from executor import lower
from hf_import import FILES, REVISION, WEIGHTS, load
from iree.compiler import ir
from media import Feature, Features, Grid, Layout, Media, Source, fingerprint
from packed_model import (
    Frame,
    PackedModel,
    check_slots,
    require,
    segment_mlp,
    segment_rms,
    validate_tokens,
)
from rules import Rules
from state_ir import Batch, Store, View
from vision import END, IMAGE, PROCESSOR, START, Encoder, load_vision

LAYOUT = {
    "geometry": ("image.geometry@1", "(index, index, index) -> (index, index, index)"),
    "coordinate": ("image.coordinate@1", "(index, index, index) -> (index, index, index)"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    grid: tuple
    content: str
    processor: str


@dataclass(frozen=True)
class Picture:
    owner: str
    ordinal: int
    span: Span
    patches: bytes | None


@dataclass(frozen=True)
class Prompt:
    tokens: tuple
    images: tuple = ()
    feature: Feature | None = None


def preprocess(image):
    """RGB input, official area limits, PIL bicubic, merge-block order and duplicated still frame."""
    from PIL import Image

    require(
        isinstance(image, Image.Image) and image.mode == "RGB" and not getattr(image, "is_animated", False),
        "expected RGB image",
    )
    width, height = image.size
    require(min(width, height) > 0 and max(width, height) <= 200 * min(width, height), "image aspect ratio")
    w, h = round(width / 32) * 32, round(height / 32) * 32
    if w * h < 65536 or w * h > 16777216:
        lo = w * h < 65536
        scale = math.sqrt((65536 if lo else 16777216) / (height * width))
        align = math.ceil if lo else math.floor
        w, h = (max(1, align(d * scale / 32)) * 32 for d in (width, height))
    raw = np.asarray(image.resize((w, h), Image.Resampling.BICUBIC))
    data = (raw.astype(np.float64) / 255).astype(np.float32) * 2 - 1
    patches = data.reshape(h // 32, 2, 16, w // 32, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    rows = np.repeat(patches.reshape(-1, 3, 1, 16, 16), 2, axis=2).reshape(-1, 1536)
    return (1, h // 16, w // 16), rows.tobytes()


def prompt(tokenizer, owner, parts):
    """Only this typed image boundary may create reserved tokens."""
    ids, images = [], []
    for part in parts:
        if isinstance(part, str):
            tokens = tokenizer.encode(part, add_special_tokens=False)
            require(all(not 248053 <= i <= 248057 for i in tokens), "reserved token in text")
            ids.extend(tokens)
        else:
            grid, data = preprocess(part)
            start = len(ids) + 1
            n = math.prod(grid) // 4
            images.append(
                Picture(owner, len(images), Span(start, start + n, grid, sha(data), PROCESSOR), data)
            )
            ids.extend((START, *(IMAGE,) * n, END))
    return Prompt(tuple(ids), tuple(images))


@dataclass(frozen=True)
class Cursor:
    binding: str
    tokens: tuple = ()
    cuts: tuple = ()
    spans: tuple = ()
    next_position: int = 0


@dataclass(frozen=True, eq=False)
class ImageView(View):
    cursor: Cursor | None = None


@dataclass(frozen=True)
class ImageWork(Work):
    images: tuple = ()
    feature: Feature | None = None


def describe(images):
    return tuple(
        Media(
            pic.owner,
            pic.ordinal,
            pic.span.processor,
            pic.span.content,
            Grid(pic.span.grid[1], pic.span.grid[2], 2),
        )
        for pic in images
    )


def project(model, view, request, *, history_only=False):
    """Compute local T/H/W. Only a retained history may omit both pixels and a feature lease."""
    ids, images = request.tokens, request.images
    c = model.c
    require(type(view) is ImageView and type(view.cursor) is Cursor, "missing image cursor")
    old = view.cursor
    require(
        old.binding == model.binding and len(old.tokens) == view.length == sum(old.cuts), "stale image cursor"
    )
    delta = sum(max(s.grid[1:]) // 2 - (s.end - s.start) for s in old.spans)
    require(
        type(old.next_position) is int
        and old.next_position == view.length + delta
        and sum(s.end - s.start for s in old.spans) == old.tokens.count(IMAGE),
        "incomplete image cursor",
    )
    require(
        type(ids) is tuple and ids and all(type(x) is int and 0 <= x < c.vocab_size for x in ids),
        "invalid tokens",
    )
    require(len(ids) + view.length <= c.max_position_embeddings, "invalid context length")
    require(
        type(images) is tuple and (not view.length or not images), "images require a complete initial prompt"
    )
    prepared = request.feature is not None
    require(not history_only or (images and not prepared and not view.length), "not an image history")
    require(not prepared or images, "feature without media")
    axes, rows, spans = [], [], []
    first, pos = 0, old.next_position

    def text(end):
        nonlocal first, pos
        if first < end:
            validate_tokens(c, ids[first:end])
        axes.extend((i, i, i) for i in range(pos, pos + end - first))
        pos += end - first
        first = end

    for ordinal, item in enumerate(images):
        require(
            type(item) is Picture
            and item.owner == view.seq
            and type(item.ordinal) is int
            and item.ordinal == ordinal,
            "wrong image owner or order",
        )
        s = item.span
        require(
            type(s) is Span and type(s.processor) is str and s.processor == PROCESSOR,
            "unknown image processor",
        )
        require(
            type(s.grid) is tuple and len(s.grid) == 3 and all(type(i) is int and i > 0 for i in s.grid),
            "invalid grid",
        )
        t, h, w = s.grid
        m = model.encoder.v.spatial_merge_size
        require(t == 1 and m == 2 and h % m == w % m == 0 and h * w <= 65536, "unsupported grid or merge")
        patches, n, advance = model.layout.geometry(h, w, m)
        require((patches, n, advance) == (h * w, h * w // (m * m), max(h, w) // m), "bad image geometry")
        if prepared or history_only:
            require(item.patches is None, "ambiguous precomputed media")
        else:
            require(
                type(s.content) is str
                and type(item.patches) is bytes
                and len(item.patches) == patches * model.encoder.v.width * 4
                and sha(item.patches) == s.content,
                "wrong patch content or count",
            )
        require(
            type(s.start) is int
            and type(s.end) is int
            and first < s.start < s.end < len(ids)
            and s.end - s.start == n,
            "bad image interval",
        )
        require(
            ids[s.start - 1] == START and ids[s.end] == END and ids[s.start : s.end] == (IMAGE,) * n,
            "bad image placeholders",
        )
        text(s.start - 1)
        axes.append((pos,) * 3)
        pos += 1
        for i in range(n):
            coord = model.layout.coordinate(pos, i, w // m)
            require(coord == (pos, pos + i // (w // m), pos + i % (w // m)), "wrong MRoPE coordinate")
            axes.append(coord)
            rows.append(s.start + i)
        pos += advance
        axes.append((pos,) * 3)
        pos += 1
        first = s.end + 1
        spans.append(s)
    text(len(ids))
    if prepared:
        model.resources.check(view, model.source(images), request.feature)
    extent = model.entry.measure(model.media, len(ids) - len(rows), describe(images))
    require(extent.language == len(ids) and old.next_position + extent.advance == pos, "wrong media extent")
    cursor = Cursor(
        model.binding,
        old.tokens + ids,
        old.cuts + (extent.language,),
        old.spans + tuple(spans),
        old.next_position + extent.advance,
    )
    return cursor, tuple(axes), tuple(rows)


@dataclass(frozen=True)
class ImageFrame(Frame):
    axes: tuple
    rows: tuple
    items: tuple
    cursors: tuple

    def validate(self, c):
        self.validate_layout(c)
        require(
            len(self.axes) == len(self.tokens)
            and all(
                type(row) is tuple
                and len(row) == 3
                and all(type(x) is int and 0 <= x < c.max_position_embeddings for x in row)
                for row in self.axes
            ),
            "bad position axes",
        )
        require(
            all(type(i) is int for i in self.rows)
            and self.rows == tuple(i for i, t in enumerate(self.tokens) if t == IMAGE),
            "bad image row map",
        )

    def check(self, model):
        self.validate(model.c)
        offset = 0
        for item, (a, b), cursor, (l, r) in zip(
            self.items, pairwise(self.segments), self.cursors, pairwise(self.past_splits), strict=True
        ):
            expected, axes, rows = project(model, item.view, item)
            require(
                r - l == item.view.length
                and self.tokens[a:b] == item.tokens
                and expected == cursor
                and self.axes[a:b] == axes
                and self.rows[offset : offset + len(rows)] == tuple(a + i for i in rows),
                "image owner, segment or cursor mismatch",
            )
            offset += len(rows)
        require(offset == len(self.rows), "extra image rows")


def inject(x, rows, features):
    require(
        rows.ndim == 1 and rows.dtype == torch.long and rows.device == x.device, "invalid destination indices"
    )
    require(
        features.shape == (len(rows), x.size(1))
        and features.dtype == x.dtype == torch.bfloat16
        and x.device == features.device,
        "image feature ABI",
    )
    return x.index_copy(0, rows, features)


def mrope(c, axes):
    half = c.rotary_dim // 2
    i = torch.arange(half, device=axes.device)
    inv = 1 / (c.rope_parameters["rope_theta"] ** (i.float() / half))
    # The pinned [11,11,10] interleaves all 32 frequencies as T,H,W,...,T,H.
    phase = (axes[i % 3].T.float() * inv).repeat(1, 2)
    return phase.cos().bfloat16(), phase.sin().bfloat16()


class ImageModel(PackedModel):
    def __init__(self, c, weights, vision, params, *, generation=1, text=None, media_text=None):
        super().__init__(c, weights, generation=generation)
        require(
            tuple(c.rope_parameters["mrope_section"]) == (11, 11, 10) and c.rotary_dim == 64,
            "unsupported MRoPE",
        )
        require(
            vision.out_hidden_size == c.hidden_size and vision.spatial_merge_size == 2, "image width or merge"
        )
        self.encoder = Encoder(vision, params, self.device)
        self.layout = Rules("image-layout.mlir", LAYOUT)
        self.entry = model_ir.entry(self.c, images=True)
        self.contract = self.entry.contract
        require(self.encoder.entry.results[0].type == self.entry.inputs[-1].type, "incompatible projection")
        self.text = model_ir.program(self.c, packed=True, images=True)
        self.digest = sha(self.text.encode())
        self.binding = sha(
            repr(
                (
                    REVISION,
                    FILES[WEIGHTS],
                    PROCESSOR,
                    torch.__version__,
                    torch.get_float32_matmul_precision(),
                    self.digest,
                    self.layout.digest,
                    sha(self.encoder.text.encode()),
                    generation,
                    str(self.device),
                    "bf16-eager-no-adapter",
                )
            ).encode()
        )
        self.adapters = MappingProxyType(
            {
                **self.adapters,
                "torch.inject": inject,
                "torch.mrope": partial(mrope, self.c),
                "torch.segment_rms": partial(segment_rms, eps=c.rms_norm_eps),
                "torch.segment_mlp": segment_mlp,
            }
        )
        with ir.Context():
            module = ir.Module.parse(self.text if text is None else text)
            module.operation.verify()
            require(str(module) == self.text, "image entry contract or SSA wiring")
            self.uses = self.entry.verify(ir.SymbolTable(module.operation)["extend"])
            self._execute = lower(module, "extend", self.adapters)
        self.media = Layout(media_text)
        self.resources = Features(self.device, torch.bfloat16, c.hidden_size, self.media)
        self._producer = (
            sha(self.encoder.text.encode()),
            "qwen35.image.merge@1",
            generation,
            "bf16-eager-request-group@1",
            self.binding,
        )
        self._bind_weights()
        self._vision_identity = self.vision_identity()
        self._features = {}
        self.hits = 0

    def source(self, images):
        return Source(*self._producer, describe(images))

    def vision_identity(self):
        return (
            self.encoder.identity(),
            self._producer,
            self.media,
            self.resources,
            self.binding,
            self.layout.digest,
            self._execute,
            self.device,
            torch.get_float32_matmul_precision(),
        )

    def check_identity(self):
        super().check_identity()
        require(self.vision_identity() == self._vision_identity, "stale vision binding")

    def _feature(self, images):
        # Multi-image GEMMs can round differently from isolated calls on the same device.
        # A feature entry therefore covers the complete ordered group, independent of text.
        spans = tuple(i.span for i in images)
        key = (self.binding, tuple((s.processor, s.grid, s.content) for s in spans))
        if key in self._features:
            source, t, version, content = self._features[key]
            require(
                source == key and t._version == version and fingerprint(t) == content,
                "stale or misplaced feature",
            )
            self.hits += 1
            return t
        raw = self._encode(images)
        with torch.inference_mode(False):
            value = raw.clone()
        if len(self._features) == 4:
            self._features.pop(next(iter(self._features)))
        self._features[key] = (key, value, value._version, fingerprint(value))
        return value

    def _encode(self, images):
        """One ordered raw group. The caller owns cache admission and eviction."""
        spans = tuple(i.span for i in images)
        pixels = torch.frombuffer(bytearray(b"".join(i.patches for i in images)), dtype=torch.float32).view(
            -1, self.encoder.v.width
        )
        require(torch.isfinite(pixels).all().item(), "nonfinite patch")
        raw = self.encoder(pixels.to(self.device), tuple(s.grid for s in spans))
        require(
            raw.shape == (sum(s.end - s.start for s in spans), self.c.hidden_size)
            and raw.dtype == torch.bfloat16
            and raw.device == self.device
            and torch.isfinite(raw).all().item(),
            "bad vision result",
        )
        return raw

    def image_inputs(self, frame, parts):
        features = torch.cat(parts) if parts else self.weights[0].new_empty((0, self.c.hidden_size))
        return {
            "axes": torch.tensor(frame.axes, device=self.device, dtype=torch.long).T.contiguous(),
            "image_rows": frame.rows,
            "features": features,
        }

    def extra_inputs(self, frame):
        require(type(frame) is ImageFrame, "missing image metadata")
        frame.check(self)
        parts = []
        for item in frame.items:
            if item.feature is not None:
                with self.resources.read(item.view, self.source(item.images), item.feature) as values:
                    parts.append(values)
            elif item.images:
                parts.append(self._feature(item.images))
        return self.image_inputs(frame, parts)

    def extend(self, frame, states, *, trace=None, execute=None, parameters=()):
        require(execute is None and not parameters, "unapproved image plan or adapter")
        return super().extend(frame, states, trace=trace)


def load_model(root, processor, device="cpu"):
    return ImageModel(*load(root, device), *load_vision(root, processor, device))


class ImageBatch(Batch):
    def advance(self, view, end):
        index = self.views.index(view)
        return replace(super().advance(view, end), cursor=self.frame.cursors[index])


class ImageStore(Store):
    """Complete, contiguous local prefixes. An entry retains the immutable allocation and cursor together."""

    def __init__(self, model):
        super().__init__(model)
        self._prefixes = {}
        self._owner = model

    def open(self, seq, *, prompt=None):
        require(self._owner is self.model, "foreign image store")
        self.model.check_identity()
        require(
            type(seq) is str and seq and seq not in self._current and not self._poisoned, "invalid sequence"
        )
        view = ImageView(seq, cursor=Cursor(self.model.binding))
        values = self._empty
        if prompt is not None:
            key, _, _ = project(self.model, view, prompt)
            if key in self._prefixes:
                old, values = self._prefixes[key]
                require(old.cursor == key and old.length == len(key.tokens), "incomplete prefix")
                check_slots(self.model.c, self.model.device, values, 1, old.length)
                view = replace(view, cursor=key, length=old.length)
                identity = (self.model.binding,)
                boundary.image(old, identity).check(
                    self.slots, old.length, expected=boundary.image(view, identity), ready=not self._poisoned
                )
        self._current[seq] = (view, values)
        return view

    def close(self, view):
        self._check_view(view)
        require(view.seq not in self._busy, "in-flight owner")
        self.synchronize()
        del self._current[view.seq]

    def clear(self):
        require(not self._busy, "in-flight owner")
        self.synchronize()
        self._prefixes.clear()

    def remember(self, view):
        values = self._values(view)
        require(view.length > 0 and view.cursor.cuts == (view.length,), "only complete initial prefixes")
        check_slots(self.model.c, self.model.device, values, 1, view.length)
        boundary.image(view, (self.model.binding,)).check(self.slots, view.length, ready=not self._poisoned)
        if len(self._prefixes) == 4 and view.cursor not in self._prefixes:
            self._prefixes.pop(next(iter(self._prefixes)))
        self._prefixes[view.cursor] = (view, values)

    def acquire(self, views, frame):
        require(
            type(frame) is ImageFrame and tuple(views) == tuple(item.view for item in frame.items),
            "wrong image lease",
        )
        frame.check(self.model)
        return ImageBatch(self, tuple(views), frame)


class ImageEngine(Engine):
    # The last index refers to validated, frozen sources owned by this invocation.
    frame_type = model_input.frame_type(images=True)

    def __init__(self, model):
        require(type(model) is ImageModel, "image entry required")
        super().__init__(model, store=ImageStore(model))
        self._store = self.store

    def _pack(self, work, rows):
        items = self._objects[work]
        base = Frame.pack([i.tokens for i in items], [i.view.length for i in items], rows)
        base.validate_layout(self.model.c)
        cursors, axes, targets = [], [], []
        owners = tuple(i.view.seq for i in items)
        routes = []
        for segment, (item, (start, end)) in enumerate(zip(items, pairwise(base.segments), strict=True)):
            self.store._check_view(item.view)
            cursor, coords, indices = project(self.model, item.view, item)
            cursors.append(cursor)
            axes.extend(coords)
            previous = len(targets)
            for ordinal, (image, media) in enumerate(zip(item.images, describe(item.images), strict=True)):
                route, rows = self.model.media.destinations(
                    owners, segment, media, ordinal, start, end, image.span.start, len(targets)
                )
                routes.append(route)
                targets.extend(rows)
            require(targets[previous:] == [start + i for i in indices], "unexpected packed image map")
        frame = ImageFrame(
            base.tokens,
            base.positions,
            base.segments,
            base.readouts,
            base.past_splits,
            tuple(axes),
            tuple(targets),
            items,
            tuple(cursors),
        )
        frame.validate(self.model.c)
        self.routes = tuple(routes)
        self._record["frame"] = {**vars(base), "axes": frame.axes, "image_rows": frame.rows}
        return frame

    @torch.inference_mode()
    def precompute(self, view, request):
        """Bind a validated projection to this exact view. The returned input contains no patch bytes."""
        self.store._check_view(view)
        require(
            self._scope is None and request.feature is None and request.images, "expected raw image group"
        )
        frozen = Prompt(tuple(request.tokens), tuple(request.images))
        project(self.model, view, frozen)
        source = self.model.source(frozen.images)
        token = self.model.resources._publish(view, source, self.model._feature(frozen.images))
        return Prompt(frozen.tokens, tuple(replace(pic, patches=None) for pic in frozen.images), token)

    def step(self, work, readouts, *, decide=None):
        # Freeze both the work list and its nested inputs before any callback or lookup.
        require(self.store is self._store and self.store.model is self.model, "foreign image store")
        items = tuple(
            ImageWork(v, tuple(p.tokens), images=tuple(p.images), feature=p.feature) for v, p in work
        )
        return super().step(items, tuple(readouts), decide=decide)
