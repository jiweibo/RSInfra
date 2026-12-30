"""RFC 0028. Copy a synthetic read-only cross-attention memory to an independent issuer."""

from dataclasses import asdict, dataclass, replace

import state_boundary as boundary
import torch
from cross_attention import Block, CrossAttention
from media import Grid, Source, fingerprint
from media_budget import Budget, Cost, cross_open, cross_step, cross_usage
from media_demo import scalar
from packed_model import require
from transfer import canonical, pack, unpack


@dataclass(frozen=True)
class Memory:
    source: Source
    windows: tuple
    length: int
    version: int
    epoch: int


def check_memory(cross, spec, kv, *, same):
    # Cross attention has no decoder state. Only the query cursor and the immutable
    # memory with its visibility windows are live. Never add memory rows to length.
    require(
        type(spec.version) is type(spec.epoch) is type(spec.length) is int
        and 0 < spec.version <= spec.length
        and 0 < spec.epoch < 2**63 - 1,
        "invalid query boundary",
    )
    extent = cross.entry.measure(cross.layout, spec.length, spec.source.media)
    require(
        kv.shape == (extent.memory, 4) and kv.dtype == torch.float32 and kv.nbytes == extent.feature_bytes,
        "invalid memory format",
    )
    schema = tuple(f.name for f in cross.entry.inputs if f.name == "read_only_memory")
    exact, _, _ = boundary.resolve(
        schema,
        boundary.terminal(schema, spec.length),
        0,
        spec.length,
        same=same,
        ready=torch.isfinite(kv).all().item(),
        readout=True,
    )
    require(exact, "wrong memory, visibility or history")
    return extent


def export(cross, view):
    owner, source = cross._lookup(view)
    spec = Memory(source, view.windows, view.length, view.version, view.epoch)
    with cross.features.read(owner, source, view.memory) as kv:
        check_memory(cross, spec, kv, same=view.memory.source == source)
        return spec, pack(asdict(spec), {"memory": kv.cpu().contiguous()})


def restore(route, budget, cross, expected, packet):
    """The destination already knows the authorized memory and query boundary."""
    header, payload = unpack(packet)
    require(set(payload) == {"memory"}, "wrong memory, visibility or history")
    kv = payload["memory"]
    extent = check_memory(cross, expected, kv, same=canonical(header) == canonical(asdict(expected)))
    media = expected.source.media
    n, _, size = route.resume(extent, 0)
    require(
        not budget.shortages(cross_usage(cross) + Cost(feature_bytes=size), budget.limit),
        "cross memory capacity exceeded",
    )
    blocks, offset = [], 0
    for item, (a, b) in zip(media, expected.windows, strict=True):
        rows = cross.layout.describe(item, execute=True)[1]
        piece = kv[offset : offset + rows]
        require(fingerprint(piece) == item.content, "wrong memory content")
        blocks.append(Block(item.layout, piece.to(cross.device), a, b))
        offset += rows
    live = cross_open(budget, cross, media[0].owner, blocks)
    if live.memory.source != expected.source:
        cross.close(live)
        raise ValueError("incompatible memory producer")
    view = replace(live, length=n, epoch=expected.epoch + 1, version=expected.version)
    cross._current[view.seq] = (view, *cross._lookup(live))
    return view


def fixture(device):
    # Two 32-row blocks. Query 7 sees both, query 8 only the second, query 9 neither.
    a = torch.arange(128, device=device, dtype=torch.float32).reshape(32, 4) / 64
    return (Block(Grid(8, 16, 2), a, 1, 8), Block(Grid(8, 16, 2), -a.flip(0), 6, 9))


def probe(cross, budget, count, *, cancel=False):
    v = cross.view("C")
    q = torch.tensor([[0.25, 0.75]] * count, dtype=torch.float32, device=cross.device)
    used, cost, outputs = cross_step(budget, cross, [(v, q)], range(count), cancel=("C",) if cancel else ())
    require(used == Cost(feature_bytes=1024) and cost == Cost(language_rows=count), "cross budget")
    if cancel:
        require(not outputs and cross.view("C").length == v.length, "cancel advanced query")
        return
    blocks = fixture("cpu")
    expected = q.new_tensor([scalar(x, v.length + i, blocks) for i, x in enumerate(q.tolist())])
    torch.testing.assert_close(outputs["C"], expected, atol=2e-6, rtol=1e-6)
    return {
        "first": v.length,
        "visible": cross.history[-1]["visible"],
        "bytes": used.feature_bytes,
        "max_abs": (outputs["C"] - expected).abs().max().item(),
        "output": outputs["C"].tolist(),
    }


def send_memory(device):
    cross = CrossAttention(device)
    budget = Budget(Cost(feature_bytes=1024, language_rows=7), 2)
    cross_open(budget, cross, "C", fixture(device))
    first = probe(cross, budget, 7)
    spec, packet = export(cross, cross.view("C"))
    cross.close(cross.view("C"))
    require(cross_usage(cross) == Cost(), "source memory leak")
    return first, spec, packet


def read_memory(route, device, spec, packet):
    cross = CrossAttention(device)
    budget = Budget(Cost(feature_bytes=1024, language_rows=7), 2)
    view = restore(route, budget, cross, spec, packet)
    require(view.length == 7 and view.memory.rows == 64, "wrong query or memory extent")
    probe(cross, budget, 1, cancel=True)
    result = [probe(cross, budget, 1) for _ in range(3)]
    live = cross.view("C")
    require(
        live.memory is view.memory and live.length == 10 and live.epoch == view.epoch + 1,
        "memory changed on resume",
    )
    cross.close(live)
    require(cross_usage(cross) == Cost(), "destination memory leak")
    return result
