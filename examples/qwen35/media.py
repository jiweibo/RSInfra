"""RFC 0026. Immutable source descriptions, scalar MLIR rules and local read capabilities."""

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise

import resources
import torch
from packed_model import require
from rules import LIMIT, Rules


def signature(n, results):
    return "(" + ", ".join(["index"] * n) + ") -> " + results


CONTRACTS = {
    "route": ("media.route@1", signature(9, "(index, index, i1)")),
    "visible": ("media.visible@1", signature(5, "i1")),
    "extent": ("media.extent@1", "(index, index, index, index, index, i1) -> (index, index, index, index)"),
    "later": ("media.timestamp@1", signature(2, "i1")),
    "video": ("media.video_grid@1", signature(5, "(index, index, index)")),
    "audio": ("media.audio_valid@1", signature(3, "index")),
}


def positive(*values):
    return all(type(v) is int and 0 < v <= LIMIT for v in values)


@dataclass(frozen=True)
class Grid:
    height: int
    width: int
    merge: int


@dataclass(frozen=True)
class Video:
    spatial: Grid
    times_us: tuple
    temporal_patch: int


@dataclass(frozen=True)
class Audio:
    samples: int
    valid: int
    rate_hz: int
    window: int
    hop: int


@dataclass(frozen=True)
class Media:
    owner: str
    ordinal: int
    processor: str
    content: str
    layout: Grid | Video | Audio


@dataclass(frozen=True)
class Extent:
    language: int
    advance: int
    memory: int
    feature_bytes: int


@dataclass(frozen=True)
class Mapping:
    owner: str
    ordinal: int
    source: int
    target: int
    count: int


class Layout(Rules):
    def __init__(self, text=None):
        super().__init__("media.mlir", CONTRACTS, text=text)

    def describe(self, item, *, execute=False):
        """Return valid input units, projected rows and spatial position increment."""
        require(
            type(item) is Media
            and type(item.owner) is str
            and item.owner
            and type(item.ordinal) is int
            and 0 <= item.ordinal <= LIMIT,
            "media owner or ordinal",
        )
        require(
            type(item.processor) is str
            and item.processor
            and type(item.content) is str
            and len(item.content) == 64
            and all(ch in "0123456789abcdef" for ch in item.content),
            "media source",
        )
        data = item.layout
        if type(data) is Audio:
            require(
                positive(data.valid, data.samples, data.rate_hz, data.window, data.hop)
                and data.window <= data.valid <= data.samples,
                "audio sample range",
            )
            frames = self.audio(data.valid, data.window, data.hop)
            require(frames == 1 + (data.valid - data.window) // data.hop, "audio frame count")
            result = (data.valid, frames, 0)
        else:
            grid = data.spatial if type(data) is Video else data
            require(type(grid) is Grid and positive(grid.height, grid.width, grid.merge), "media grid")
            h, w, m = grid.height, grid.width, grid.merge
            require(h % m == w % m == 0 and h * w <= LIMIT, "spatial merge")
            if type(data) is Video:
                times = data.times_us
                require(
                    type(times) is tuple
                    and times
                    and all(type(t) is int and 0 <= t <= LIMIT for t in times)
                    and all(self.later(a, b) and a < b for a, b in pairwise(times))
                    and positive(data.temporal_patch),
                    "video timeline",
                )
                groups, patches, rows = self.video(len(times), data.temporal_patch, h, w, m)
                require(
                    groups == (len(times) + data.temporal_patch - 1) // data.temporal_patch
                    and patches == groups * h * w
                    and rows == patches // (m * m),
                    "video group shape",
                )
                result = (patches, rows, 0)
            else:
                result = (h * w, h * w // (m * m), max(h, w) // m)
        require(not execute or type(data) is Grid, "no executable media backend")
        return result

    def measure(self, text, items, width, element_bytes, *, inject):
        require(
            type(text) is int
            and 0 <= text <= LIMIT
            and positive(width, element_bytes)
            and type(inject) is bool,
            "invalid media extent",
        )
        sizes = [self.describe(m, execute=True) for m in items]
        n = sum(row[1] for row in sizes)
        advance = sum(row[2] for row in sizes)
        result = Extent(*self.extent(text, n, advance, width, element_bytes, inject))
        expected = Extent(
            text + n if inject else text,
            text + advance if inject else text,
            0 if inject else n,
            n * width * element_bytes,
        )
        require(result == expected, "media extent mismatch")
        return result

    def destinations(self, owners, segment, item, ordinal, begin, end, local, source):
        require(len(set(owners)) == len(owners) and item.owner in owners, "unknown or duplicate media owner")
        _, count, _ = self.describe(item, execute=True)
        owner = owners.index(item.owner)
        require(
            type(ordinal) is int
            and positive(count)
            and all(type(i) is int and 0 <= i <= LIMIT for i in (begin, end, local, source))
            and source + count <= LIMIT,
            "invalid mapping range",
        )
        require(
            type(segment) is int
            and 0 <= segment < len(owners)
            and item.owner == owners[segment]
            and item.ordinal == ordinal,
            "media segment or order",
        )
        require(begin <= begin + local < begin + local + count <= end, "media interval outside segment")
        rows = [None] * count
        for j in range(count):
            src, dst, ok = self.route(segment, owner, item.ordinal, ordinal, begin, end, local, source, j)
            require(ok and src == source + j and dst == begin + local + j, "media row provenance")
            rows[src - source] = dst
        return Mapping(item.owner, ordinal, source, rows[0], count), tuple(rows)

    def allows(self, query_owner, media_owner, position, start, stop):
        visible = self.visible(query_owner, media_owner, position, start, stop)
        require(
            visible == (query_owner == media_owner and start <= position < stop), "media visibility mismatch"
        )
        return visible


@dataclass(frozen=True)
class Source:
    """Semantic producer of one ordered group. Describing a producer never grants read access."""

    encoder: str
    projector: str
    generation: int
    numeric: str
    binding: str
    media: tuple[Media, ...]


@dataclass(frozen=True, eq=False)
class Feature:
    source: Source
    rows: int
    width: int
    dtype: str
    layout: str
    content: str


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


class Features:
    """Single-host issuer. Only trusted encoders call _publish. Public reads return independent storage."""

    def __init__(self, device, dtype, width, layout):
        require(positive(width) and dtype in (torch.bfloat16, torch.float32), "feature format")
        self.device, self.dtype, self.width, self.layout = torch.device(device), dtype, width, layout
        self._live = {}
        self._readers = {}
        self._quarantine = {}
        self.on_release = None

    def _publish(self, owner, source, value):
        require(
            type(source) is Source
            and positive(source.generation)
            and type(source.media) is tuple
            and source.media,
            "feature source",
        )
        require(
            all(
                type(k) is str and k
                for k in (source.encoder, source.projector, source.numeric, source.binding)
            ),
            "feature producer",
        )
        rows = 0
        for i, media in enumerate(source.media):
            _, n, _ = self.layout.describe(media, execute=True)
            require(media.owner == owner.seq and media.ordinal == i, "feature owner or order")
            rows += n
        require(
            value.shape == (rows, self.width)
            and value.dtype == self.dtype
            and value.device == self.device
            and value.is_contiguous()
            and torch.isfinite(value).all().item(),
            "invalid feature format or payload",
        )
        with torch.inference_mode(False):
            private = value.detach().clone()
        token = Feature(source, rows, self.width, str(self.dtype), "row-major", fingerprint(private))
        self._live[token] = (owner, private, private._version, private.data_ptr())
        return token

    def check(self, owner, source, token):
        require(type(token) is Feature and token in self._live, "unknown or released feature")
        require(
            all(t is not token for t, _, _ in self._quarantine.values()), "unconfirmed feature completion"
        )
        expected, t, version, address = self._live[token]
        require(
            owner is expected
            and type(source) is Source
            and positive(source.generation)
            and token.source == source,
            "wrong feature owner, order or producer",
        )
        require(
            token.layout == "row-major"
            and token.width == self.width
            and token.dtype == str(self.dtype)
            and t.shape == (token.rows, self.width)
            and t.dtype == self.dtype
            and t.device == self.device
            and t.is_contiguous(),
            "feature layout changed",
        )
        require(
            t._version == version and t.data_ptr() == address and fingerprint(t) == token.content,
            "stale or corrupted feature",
        )

    @staticmethod
    def _complete(stream):
        if stream is not None:
            event = stream.record_event()
            event.synchronize()
            require(event.query(), "unconfirmed feature event")

    @contextmanager
    def read(self, owner, source, token, *, rows=None):
        self.check(owner, source, token)
        first, last = (0, token.rows) if rows is None else rows
        value = self._live[token][1]
        resources.permit("feature", source.generation, token.source.generation, first, last, len(value))
        require(first < last, "empty feature borrow")
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        ticket = object()
        dst = value.new_empty((last - first, self.width))
        self._readers[ticket] = token
        try:
            width = self.width * value.element_size()
            resources.policy().borrow(
                value.view(torch.uint8).view(-1), first * width, dst.nbytes, dst.view(torch.uint8).view(-1)
            )
            yield dst
        finally:
            # Failure can occur after enqueue, before an event was recorded. A cancellation
            # revokes the writer, never this reader. A failed fence retains both allocations.
            try:
                self._complete(stream)
            except BaseException:
                self._quarantine[ticket] = (token, stream, dst)
                raise
            del self._readers[ticket]

    def release(self, token):
        require(
            type(token) is Feature and token in self._live and token not in self._readers.values(),
            "unknown or busy feature",
        )
        if self.on_release is not None:
            self.on_release(token)
        del self._live[token]
