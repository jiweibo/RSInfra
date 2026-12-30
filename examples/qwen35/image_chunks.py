"""RFC 0027. Validate once as a whole, then consume intervals of one ordered projection."""

from dataclasses import asdict, dataclass, replace
from itertools import pairwise

import state_boundary as boundary
import torch
from engine_ir import Engine, Work
from image_model import (
    Cursor,
    ImageBatch,
    ImageEngine,
    ImageFrame,
    ImageModel,
    ImageView,
    Prompt,
    project,
)
from media import Feature, Features, Source
from packed_model import Frame, check_slots, require
from state_ir import Store, View


@dataclass(frozen=True)
class Tape:
    """Complete language input and coordinates. Only the initial queue item has patch bytes."""

    tokens: tuple
    spans: tuple
    axes: tuple
    targets: tuple
    end_position: int
    source: Source | None
    patches: int
    size: int
    readouts: tuple
    atomic: bool


@dataclass(frozen=True)
class Progress(Cursor):
    pending: Tape | None = None
    feature: Feature | None = None
    remaining: tuple = (0, 0)
    next_axes: tuple = (0, 0, 0)
    readouts: tuple = ()


@dataclass(frozen=True)
class Slice(Work):
    tape: Tape | None = None
    feature: Feature | None = None
    readouts: tuple = ()


class Groups:
    """One private allocation per ordered group. State owners pin by exact issued token."""

    def __init__(self, model):
        self.model = model
        self.owner = View("projection-cache")
        self.values = Features(model.device, torch.bfloat16, model.c.hidden_size, model.media)
        self.entries = {}

    def source(self, images):
        return self.model.source(tuple(replace(pic, owner=self.owner.seq) for pic in images))

    def check(self, source, token):
        require(token is not None and self.entries.get(source) is token, "missing or stale projection")
        self.values.check(self.owner, source, token)

    def prepare(self, tape, images):
        key = tape.source
        if key not in self.entries:
            require(images and self.source(images) == key, "unavailable raw group")
            value = self.model._encode(images)
            require(value.nbytes == tape.size, "projection byte count")
            self.entries[key] = self.values._publish(self.owner, key, value)
        token = self.entries[key]
        self.check(key, token)
        return token

    def bytes(self):
        return sum(t.nbytes for _, t, _, _ in self.values._live.values())


def validate(model, groups, view, request, readouts, atomic):
    """Reuse RFC 0025 full validation. Decode is one ordinary token after a complete prefill."""
    c = view.cursor
    require(type(c) is Progress and c.pending is None, "resume the pending input first")
    require(
        type(atomic) is bool and type(request) is Prompt and request.feature is None, "raw prompt required"
    )
    p = Prompt(tuple(request.tokens), tuple(request.images))
    require(not view.length or len(p.tokens) == 1 and not p.images, "decode needs one token")
    old = Cursor(c.binding, c.tokens, c.cuts, c.spans, c.next_position)
    full, axes, rows = project(model, replace(view, cursor=old), p)
    selected = (len(p.tokens) - 1,) if readouts is None else tuple(readouts)
    require(all(type(r) is int and 0 <= r < len(p.tokens) for r in selected), "invalid chunk readout")
    source = groups.source(p.images) if p.images else None
    media = source.media if source else ()
    patches = sum(model.media.describe(m, execute=True)[0] for m in media)
    extent = model.entry.measure(model.media, len(p.tokens) - len(rows), media)
    return Tape(
        full.tokens,
        full.spans,
        axes,
        rows,
        full.next_position,
        source,
        patches,
        extent.feature_bytes,
        tuple(r + view.length for r in selected),
        atomic,
    ), p.images


def project_slice(model, budget, groups, item, segment, owners, begin, end):
    view, tape = item.view, item.tape
    old = view.cursor
    lo, hi = view.length, view.length + len(item.tokens)
    require(
        old.binding == model.binding
        and len(old.tokens) == sum(old.cuts) == lo
        and old.tokens + item.tokens == tape.tokens[:hi]
        and hi <= len(tape.tokens)
        and (old.pending is None or old.pending is tape)
        and item.readouts == tuple(r for r in tape.readouts if lo <= r < hi)
        and budget.cut(tape.spans, hi, tape.atomic) == hi,
        "invalid slice, readout or cut",
    )
    origin = len(tape.tokens) - len(tape.axes)
    axes = tape.axes[lo - origin : hi - origin]
    require(len(axes) == len(item.tokens) and axes[0] == old.next_axes, "invalid rotary continuation")
    first = sum(r < lo for r in tape.targets)
    last = sum(r < hi for r in tape.targets)
    count = len(tape.targets)
    if old.pending is not None:
        require(old.feature is item.feature and old.remaining == (first, count), "stale feature progress")
    if first < count:
        groups.check(tape.source, item.feature)
    else:
        require(item.feature is None, "unneeded feature")
    rows, base = [], 0
    for ordinal, span in enumerate(tape.spans if tape.source else ()):
        src, local, n = budget.window(lo, hi, span.start, span.end, base)
        left, right = max(lo, span.start), min(hi, span.end)
        require(
            (src, local, n) == (base + left - span.start, left - lo, max(0, right - left)), "wrong window"
        )
        for j in range(n):
            source, dest, ok = model.media.route(
                segment,
                owners.index(view.seq),
                tape.source.media[ordinal].ordinal,
                ordinal,
                begin,
                end,
                local,
                src,
                j,
            )
            require(ok and source == first + len(rows) and dest == begin + left - lo + j, "wrong slice route")
            rows.append(dest)
        base += span.end - span.start
    require(rows == [begin + r - lo for r in tape.targets[first:last]], "missing feature rows")
    more = hi < len(tape.tokens)
    next_axes = tape.axes[hi - origin] if more else (tape.end_position,) * 3
    cursor = Progress(
        model.binding,
        tape.tokens[:hi],
        old.cuts + (hi - lo,),
        tape.spans,
        next_axes[0],
        tape if more else None,
        item.feature if last < count else None,
        (last, count) if more else (0, 0),
        next_axes,
        old.readouts + (item.readouts,),
    )
    return cursor, axes, rows, (first, last)


@dataclass(frozen=True)
class ChunkFrame(ImageFrame):
    windows: tuple


class ChunkModel(ImageModel):
    """The same bound @encode and @extend. Only an active round can supply a partial frame."""

    _active = None

    def extra_inputs(self, frame):
        require(self._active is not None and self._active.frame is frame, "unreserved chunk")
        engine = self._active
        parts = []
        for item, (a, b) in zip(frame.items, frame.windows, strict=True):
            if a < b:
                pool = engine.groups
                pool.check(item.tape.source, item.feature)
                with pool.values.read(pool.owner, item.tape.source, item.feature, rows=(a, b)) as value:
                    parts.append(value)
        return self.image_inputs(frame, parts)


class ChunkStore(Store):
    def __init__(self, model, groups):
        super().__init__(model)
        self._groups = groups
        self._saved = {}
        self.frozen, self.retired, self._epochs = set(), set(), {}

    def _check_progress(self, cursor):
        require(cursor.binding == self.model.binding, "stale prefix")
        if cursor.feature is not None:
            self._groups.check(cursor.pending.source, cursor.feature)

    def open(self, seq, *, checkpoint=None):
        self.model.check_identity()
        require(
            type(seq) is str and seq and seq not in self._current and not self._poisoned, "invalid sequence"
        )
        require(seq not in self.retired, "retired source")
        view = ImageView(seq, epoch=self._epochs.get(seq, 1), cursor=Progress(self.model.binding))
        values = self._empty
        if checkpoint is not None:
            require(checkpoint in self._saved, "unknown prefix")
            source, values = self._saved[checkpoint]
            check_slots(self.model.c, self.model.device, values, 1, source.length)
            self._check_progress(source.cursor)
            actual = boundary.image(source, (self.model.binding,))
            actual.check(self.slots, source.length, expected=checkpoint.checkpoint, ready=not self._poisoned)
            view = replace(view, length=source.length, cursor=source.cursor)
        self._current[seq] = (view, values)
        return view

    def save(self, view):
        values = self._values(view)
        require(view.length and not self._busy, "empty or in-flight prefix")
        self._check_progress(view.cursor)
        check_slots(self.model.c, self.model.device, values, 1, view.length)
        saved = boundary.image(view, (self.model.binding,))
        saved.check(self.slots, view.length, ready=not self._poisoned)
        ticket = boundary.Pin(saved)
        self._saved[ticket] = (view, values)
        return ticket

    def forget(self, checkpoint):
        require(not self._busy and checkpoint in self._saved, "unknown or busy prefix")
        del self._saved[checkpoint]

    def close(self, view):
        self._check_view(view)
        require(view.seq not in self._busy, "in-flight owner")
        self.synchronize()
        del self._current[view.seq]
        self._epochs[view.seq] = view.epoch + 1

    def cancel(self, view):
        require(view.seq not in self.frozen, "frozen writer")
        return super().cancel(view)

    def _live(self):
        return (*self._current.values(), *self._saved.values())

    def acquire(self, views, frame):
        active = self.model._active
        require(
            active is not None
            and active.store is self
            and active.frame is frame
            and tuple(views) == tuple(item.view for item in frame.items),
            "foreign chunk lease",
        )
        return ImageBatch(self, tuple(views), frame)


class ChunkEngine(Engine):
    frame_type = ImageEngine.frame_type

    def __init__(self, model, budget):
        require(type(model) is ChunkModel, "chunk binding required")
        self.budget, self.groups = budget, Groups(model)
        self.frame = None
        super().__init__(model, store=ChunkStore(model, self.groups))

    def _pack(self, work, rows):
        items = self._objects[work]
        require(self.model._active is self and items is self._issued, "unreserved work")
        base = Frame.pack([i.tokens for i in items], [i.view.length for i in items], rows)
        base.validate_layout(self.model.c)
        cursors, axes, targets, windows, selected = [], [], [], [], []
        owners = tuple(i.view.seq for i in items)
        for i, (item, (a, b)) in enumerate(zip(items, pairwise(base.segments), strict=True)):
            self.store._check_view(item.view)
            cursor, coords, indices, window = project_slice(
                self.model, self.budget, self.groups, item, i, owners, a, b
            )
            cursors.append(cursor)
            axes.extend(coords)
            targets.extend(indices)
            windows.append(window)
            selected.extend(a + r - item.view.length for r in item.readouts)
        require(tuple(selected) == base.readouts, "wrong packed readout")
        frame = ChunkFrame(
            **vars(base),
            axes=tuple(axes),
            rows=tuple(targets),
            items=items,
            cursors=tuple(cursors),
            windows=tuple(windows),
        )
        frame.validate(self.model.c)
        self.frame = frame
        self._record["frame"] = {
            **asdict(base),
            "axes": frame.axes,
            "image_rows": frame.rows,
            "windows": windows,
        }
        return frame

    def _launch(self, items, rows, decide):
        require(self.model._active is None, "busy image model")
        self.model._active, self._issued = self, items

        def resolve(item, scores):
            answer = decide(item, scores) if decide else item.view.length + len(item.tokens)
            if item is items[-1]:
                for part in items:
                    if part.feature is not None:
                        self.groups.check(part.tape.source, part.feature)
            return answer

        try:
            return self.step(items, rows, decide=resolve)
        finally:
            self.model._active = self._issued = self.frame = None
