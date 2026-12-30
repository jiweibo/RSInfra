"""One request at a time, with persistent private CUDA storage per decode bucket."""

from collections import Counter
from contextlib import nullcontext
from functools import partial
from time import perf_counter_ns

import native
import torch
from executor import Cache, lower
from iree.compiler import ir

DEFAULT_BUCKETS = (64, 128)
WATCH = ("decoder.layers[0].linear_attention", "decoder.layers[3].full_attention")


def capacity_for(length, buckets):
    # length is the committed prefix before appending the current token.
    return next((cap for cap in buckets if length < cap), None)


class _Bucket:
    def __init__(self, runner, binding, capacity, capture):
        c, device = runner.c, runner.device
        self.ids = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.position = torch.zeros(1, device=device, dtype=torch.long)
        self.valid = 1
        self.state = tuple(
            x.new_zeros((1, c.num_key_value_heads, capacity, c.head_dim))
            if c.layer_types[i // 2] == "full_attention"
            else torch.zeros_like(x)
            for i, x in enumerate(runner.empty.tensors)
        )
        self.linear = tuple(c.layer_types[i // 2] == "linear_attention" for i in range(len(self.state)))
        # Compile exactly the bound single-row MLIR, replacing only KV storage.
        adapters = dict(runner.adapters)
        adapters["torch.full_attention"] = partial(
            native.attention, c, slot=self.position, core=self.context
        )
        with ir.Context():
            self.run = lower(ir.Module.parse(runner.bound[binding]), "extend", adapters)
        self.params = runner.params
        self.observed = {}
        self.graphs = []
        self.bridges = []
        self.recording = False
        self.capture_ms = 0.0
        if capture:
            # No user state is loaded until warm-up and capture both succeed.
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.forward()
                side.synchronize()
                capture_start = perf_counter_ns()
                self.recording = True
                self._open_segment()
                try:
                    self.forward()
                finally:
                    if torch.cuda.is_current_stream_capturing():
                        self.graphs[-1].capture_end()
                    self.recording = False
            self.capture_ms = (perf_counter_ns() - capture_start) / 1e6
            del self.run  # Graph replay no longer needs the Python closure referencing this bucket.
            torch.cuda.current_stream(device).wait_stream(side)
            if len(self.graphs) != 1 + c.layer_types.count("full_attention"):
                raise RuntimeError("incomplete segmented capture")

    def _open_segment(self):
        graph = torch.cuda.CUDAGraph()
        self.graphs.append(graph)
        graph.capture_begin()

    def context(self, q, k, v):
        # Padding changes BF16 matmul/softmax reductions. Preserve the exact
        # prefix shape for this small dynamic island between two graph launches.
        if not self.recording:
            return native.attention_context(q, k[:, :, : self.valid], v[:, :, : self.valid])
        self.graphs[-1].capture_end()
        output = torch.empty_like(q, memory_format=torch.contiguous_format)
        self.bridges.append((q, k, v, output))
        self._open_segment()
        return output

    def replay(self, nvtx):
        for graph, (q, k, v, output) in zip(self.graphs[:-1], self.bridges, strict=True):
            graph.replay()
            with torch.cuda.nvtx.range("rsi.dynamic_context") if nvtx else nullcontext():
                output.copy_(self.context(q, k, v))
        self.graphs[-1].replay()

    def forward(self):
        def watch(site, args, value):
            if site in WATCH:
                self.observed[site] = value[0]

        self.logits, *updates = self.run(self.ids, self.position, *self.params, *self.state, trace=watch)
        # Attention writes K/V directly into its private slots. The other 36
        # values are functional results and must feed the next graph launch.
        for is_linear, dest, updated in zip(self.linear, self.state, updates, strict=True):
            if is_linear:
                dest.copy_(updated)

    def install(self, prefix, length):
        for linear, dst, src in zip(self.linear, self.state, prefix, strict=True):
            if linear:
                dst.copy_(src)
            else:
                dst[:, :, :length].copy_(src[:, :, :length])
                dst[:, :, length:].zero_()

    def snapshot(self, owner, length):
        return Cache(
            owner,
            length,
            tuple(
                (value if linear else value[:, :, :length]).clone()
                for linear, value in zip(self.linear, self.state, strict=True)
            ),
        )


class DecodeSession:
    """Reusable serial decoder. begin() starts a new request and never retains the old prefix."""

    def __init__(self, runner, mode="graph", buckets=DEFAULT_BUCKETS):
        self.runner = runner
        self.mode = mode
        self.buckets = tuple(buckets)
        if mode not in ("static", "graph"):
            raise ValueError("expected static or graph")
        if (
            not self.buckets
            or any(
                type(x) is not int or not 0 < x <= runner.c.max_position_embeddings for x in self.buckets
            )
            or self.buckets != tuple(sorted(set(self.buckets)))
        ):
            raise ValueError("capacities must be increasing positive context lengths")
        self.binding = 1 if 1 in runner.dispatch else None
        self.plan = runner.dispatch[self.binding]
        self.stream = torch.cuda.current_stream(runner.device)
        self.ready = {}
        self.preparation = {}
        self.counts = Counter()
        self.length = None
        self.active = self.dynamic = None
        self.has_output = False

    def _check_plan(self):
        if self.runner.dispatch.get(1, self.runner.dispatch[None]) is not self.plan:
            raise RuntimeError("MLIR binding changed, create a new decode session")
        if torch.cuda.current_stream(self.runner.device) != self.stream:
            raise RuntimeError("use a decode session on its owning stream")

    @torch.inference_mode()
    def prepare(self, capacity):
        self._check_plan()
        if capacity not in self.buckets:
            raise ValueError("unknown capacity")
        if capacity not in self.ready:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            start = perf_counter_ns()
            block = _Bucket(self.runner, self.binding, capacity, self.mode == "graph")
            torch.cuda.synchronize()
            self.preparation[capacity] = {
                "ms": (perf_counter_ns() - start) / 1e6,
                "capture_ms": block.capture_ms,
                "allocated_bytes": torch.cuda.memory_allocated() - before,
            }
            self.ready[capacity] = block
        return self.ready[capacity]

    @torch.inference_mode()
    def begin(self, cache):
        self._check_plan()
        if cache.owner is not self.runner.owner:
            raise ValueError("cache belongs to a different executor")
        if not 0 <= cache.length <= self.runner.c.max_position_embeddings:
            raise ValueError("invalid prefix length")
        self.has_output = False
        self.length = cache.length
        self.active, self.dynamic = None, cache
        self._select()

    def _select(self):
        if self.length == 0:
            return  # A cold row must execute the prefill rule before any decode replay.
        cap = capacity_for(self.length, self.buckets)
        if cap is None:
            if self.active is not None:
                self.dynamic = self.snapshot()
                self.active = None
            return
        bucket = self.ready.get(cap) or self.prepare(cap)
        if bucket is not self.active:
            prefix = self.active.state if self.active is not None else self.dynamic.tensors
            bucket.install(prefix, self.length)
            self.active, self.dynamic = bucket, None

    @torch.inference_mode()
    def step(self, ids, *, nvtx=False):
        with torch.cuda.nvtx.range("rsi.prepare") if nvtx else nullcontext():
            self._check_plan()
            if self.length is None:
                raise RuntimeError("begin with a valid prefix before decode")
            if ids.shape != (1, 1) or ids.dtype != torch.long or ids.device != self.runner.device:
                raise ValueError("decode needs one int64 token on the model device")
            if self.length >= self.runner.c.max_position_embeddings:
                raise ValueError("context length exceeded")
            self.has_output = False
            self._select()
            block = self.active
            if block is not None:
                block.valid = self.length + 1
                block.ids.copy_(ids)
                block.position.fill_(self.length)
        with torch.cuda.nvtx.range("rsi.model") if nvtx else nullcontext():
            if block is None:
                logits, self.dynamic = self.runner.extend(ids, self.dynamic)
                self.counts["fallback_capacity" if self.length else "fallback_prefill"] += 1
            else:
                if block.graphs:
                    block.replay(nvtx)
                    self.counts["replay"] += 1
                else:
                    block.forward()
                    self.counts["static"] += 1
                # A caller may retain logits past the next replay or reset.
                logits = block.logits.clone()
                self.has_output = True
        self.length += 1
        return logits

    @torch.inference_mode()
    def snapshot(self):
        self._check_plan()
        if self.length is None:
            raise RuntimeError("begin before taking a snapshot")
        if self.active is not None:
            return self.active.snapshot(self.runner.owner, self.length)
        return Cache(self.runner.owner, self.length, tuple(t.clone() for t in self.dynamic.tensors))

    def intermediates(self):
        self._check_plan()
        if self.active is None or not self.has_output:
            raise RuntimeError("no static replay outputs")
        return {site: t.clone() for site, t in self.active.observed.items()}
