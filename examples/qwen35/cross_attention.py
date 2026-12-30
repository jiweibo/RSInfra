"""CPU/CUDA numeric reference for read-only visual memory and request-local visibility."""

import math
from dataclasses import dataclass, replace
from itertools import accumulate

import model_input
import resources
import torch
from executor import lower
from iree.compiler import ir
from media import Feature, Features, Grid, Layout, Media, Source, fingerprint
from packed_model import require
from rules import LIMIT, MLIR
from state_ir import View

ENTRY = model_input.Entry(
    "media.cross@1",
    "cross",
    (
        model_input.Field("queries", "f32", ("T", 2)),
        model_input.Field("read_only_memory", "f32", ("M", 4)),
        model_input.Field("visible", "i1", ("T", "M")),
        model_input.Field("readouts", "i64", ("R",)),
    ),
    (),
    (
        model_input.Field("selected", "f32", ("R", 2), "result"),
        model_input.Field("probabilities", "f32", ("T", "M"), "result"),
    ),
    fusion="memory",
    consumers=(
        ("read_only_memory", (("scores", 1), ("read_memory", 1))),
        ("visible", (("visible_softmax", 1),)),
    ),
    readout_from="arith.addf",
)


@dataclass(frozen=True)
class Block:
    # Already projected K/V supplied by the trusted synthetic fixture.
    grid: Grid
    memory: torch.Tensor
    start: int
    end: int


@dataclass(frozen=True, eq=False)
class CrossView(View):
    memory: Feature | None = None
    windows: tuple = ()


def normalize(scores, allowed):
    # Fully hidden queries keep the residual. Avoid softmax over all -inf.
    active = allowed.any(dim=1, keepdim=True)
    masked = scores.masked_fill(~allowed, -torch.inf)
    return torch.where(active, masked, 0.0).softmax(1).masked_fill(~allowed, 0.0)


def bind(text, *, with_uses=False):
    adapters = {
        "torch.scores": lambda q, kv: (q @ kv[:, :2].T) / math.sqrt(2),
        "torch.normalize": normalize,
        "torch.context": lambda p, kv: p @ kv[:, 2:],
        "torch.select": lambda x, ids: x.index_select(0, ids),
    }
    with ir.Context():
        module = ir.Module.parse(text)
        module.operation.verify()
        symbols = ir.SymbolTable(module.operation)
        fn = symbols["cross"]
        uses = ENTRY.verify(fn)
        query_type = ENTRY.inputs[0].type
        q, kv, mask, rows = fn.arguments
        ops = iter(fn.entry_block.operations)

        def call(symbol, site, contract, args, shape):
            op = next(ops, None)
            decl = symbols[symbol]
            require(
                op is not None
                and op.operation.name == "func.call"
                and op.attributes["callee"].value == symbol
                and op.attributes["rsi.site"].value == site
                and list(op.operands) == args
                and len(op.results) == 1
                and str(op.result.type) == shape
                and decl.is_external
                and "rsi.native" in decl.attributes
                and decl.attributes["rsi.contract"].value == f"cross.{contract}@1"
                and decl.attributes["rsi.impl"].value == "torch." + symbol,
                "cross-attention dependency at " + site,
            )
            return op.result

        dot = call("scores", "scores", "dot_scaled", [q, kv], "tensor<?x?xf32>")
        p = call("normalize", "visible_softmax", "masked_softmax_zero", [dot, mask], "tensor<?x?xf32>")
        v = call("context", "read_memory", "read_values", [p, kv], query_type)
        add = next(ops)
        require(add.operation.name == "arith.addf" and list(add.operands) == [q, v], "cross residual")
        y = call("select", "readout", "select", [add.result, rows], query_type)
        ret = next(ops)
        require(ret.operation.name == "func.return" and list(ret.operands) == [y, p], "cross result")
        program = lower(module, "cross", adapters)
        return (program, uses) if with_uses else program


class CrossAttention:
    """One query block per request. The immutable memory survives step and pack order changes."""

    entry = ENTRY

    def __init__(self, device="cpu", *, media_text=None, text=None):
        self.layout = Layout(media_text)
        self.device = torch.empty(0, device=device).device
        self.features = Features(self.device, torch.float32, 4, self.layout)
        self.text = (MLIR / "cross-attention.mlir").read_text() if text is None else text
        self.run, self.uses = bind(self.text, with_uses=True)
        self._current = {}
        self.history = []

    def open(self, seq, blocks):
        blocks = tuple(blocks)
        require(
            type(seq) is str and seq and seq not in self._current and blocks,
            "duplicate request or missing memory",
        )
        media, windows, ranges = [], [], []
        for i, block in enumerate(blocks):
            require(type(block) is Block and type(block.grid) is Grid, "unsupported memory modality")
            require(
                type(block.start) is type(block.end) is int and 0 <= block.start < block.end <= LIMIT,
                "invalid visibility interval",
            )
            x = block.memory
            require(
                x.device == self.device and x.dtype == torch.float32 and x.is_contiguous(), "memory layout"
            )
            begin = x.data_ptr()
            end = begin + x.numel() * x.element_size()
            require(all(hi <= begin or end <= lo for lo, hi in ranges), "overlapping memory inputs")
            ranges.append((begin, end))
            item = Media(seq, i, "fixture.f32@1", fingerprint(x), block.grid)
            _, count, _ = self.layout.describe(item, execute=True)
            require(x.shape == (count, 4), "wrong projected memory shape")
            media.append(item)
            windows.append((block.start, block.end))
        source = Source("fixture.grid@1", "fixture.identity_kv@1", 1, "f32", "media.cross@1", tuple(media))
        owner = View(seq)
        token = self.features._publish(owner, source, torch.cat([b.memory for b in blocks]))
        view = CrossView(seq, memory=token, windows=tuple(windows))
        self._current[seq] = (view, owner, source)
        return view

    def view(self, seq):
        return self._current[seq][0]

    def _lookup(self, view):
        require(
            type(view) is CrossView and view.seq in self._current and self.view(view.seq) is view,
            "stale cross view",
        )
        return self._current[view.seq][1:]

    def close(self, view):
        self._lookup(view)
        self.features.release(view.memory)
        del self._current[view.seq]

    @torch.inference_mode()
    def step(self, work, readouts, *, cancel=()):
        work = tuple(work)
        readouts, cancel = tuple(readouts), tuple(cancel)
        owners = tuple(v.seq for v, _ in work)
        require(
            owners and len(set(owners)) == len(owners) and set(cancel) <= set(owners), "wrong query owners"
        )
        queries, memories, columns, positions = [], [], [], []
        extents = []
        for i, (view, q) in enumerate(work):
            owner, source = self._lookup(view)
            require(
                q.ndim == 2
                and q.size(1) == 2
                and len(q) > 0
                and q.dtype == torch.float32
                and q.device == self.device
                and q.is_contiguous()
                and torch.isfinite(q).all().item(),
                "invalid query",
            )
            extent = self.entry.measure(self.layout, len(q), source.media)
            require(
                extent.memory == view.memory.rows and view.length + extent.language <= LIMIT,
                "wrong memory extent",
            )
            with self.features.read(owner, source, view.memory) as kv:
                memories.append(kv)
            for item, window in zip(source.media, view.windows, strict=True):
                _, n, _ = self.layout.describe(item, execute=True)
                columns.append((owners.index(item.owner), window, n))
            queries.append(q)
            begin = len(positions)
            absolute = model_input.positions(begin, begin + extent.language, view.length, LIMIT)
            positions.extend((i, pos) for pos in absolute)
            extents.append(extent)
        model_input.readouts(readouts, len(positions))
        limits = tuple(accumulate((e.language for e in extents), initial=0))
        intervals = [
            [self.layout.allows(i, owner, pos, *window) for owner, window, _ in columns]
            for i, pos in positions
        ]
        repeats = torch.tensor([n for _, _, n in columns], device=self.device)
        mask = torch.tensor(intervals, device=self.device, dtype=torch.bool).repeat_interleave(repeats, dim=1)
        sizes = {"T": len(positions), "M": sum(e.memory for e in extents), "R": len(readouts)}
        args = ENTRY.tensors(
            {
                "queries": torch.cat(queries),
                "read_only_memory": torch.cat(memories),
                "visible": mask,
                "readouts": readouts,
            },
            sizes,
            self.device,
        )
        sites = []
        values, prob = self.run(*args, trace=lambda name, *_: sites.append(name))
        resources.fresh((values, prob), args, "cross output alias")
        for field, x in zip(ENTRY.results, (values, prob), strict=True):
            field.check(x, sizes, self.device)
        require(
            torch.isfinite(values).all().item()
            and torch.isfinite(prob).all().item()
            and not prob[~mask].count_nonzero().item(),
            "invalid cross output",
        )
        outputs = {}
        pending = []
        for i, (view, _) in enumerate(work):
            owner, source = self._lookup(view)
            self.features.check(owner, source, view.memory)
            if view.seq in cancel:
                updated = replace(view, epoch=view.epoch + 1)
            else:
                selected = [j for j, r in enumerate(readouts) if limits[i] <= r < limits[i + 1]]
                outputs[view.seq] = values[selected]
                updated = replace(view, length=view.length + extents[i].language, version=view.version + 1)
            pending.append((updated, owner, source))
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        for entry in pending:
            self._current[entry[0].seq] = entry
        self.history.append(
            {
                "owners": owners,
                "positions": positions,
                "segments": limits,
                "columns": columns,
                "visible": intervals,
                "readouts": readouts,
                "cancel": cancel,
                "sites": sites,
            }
        )
        return outputs
