"""Bind a verified MLIR module once, then run it with request-owned CUDA tensors."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from statistics import median

import model_ir
import native
import torch
from demo import choose
from hf_import import PREFIX
from iree.compiler import ir
from torch.nn import functional as F


@dataclass(frozen=True)
class Cache:
    owner: object
    length: int
    tensors: tuple


def lower(module, name, adapters, stack=(), *, overrides=None):
    """Resolve static calls and SSA operands at bind time. No source eval or HF forward."""
    if name in stack:
        raise ValueError(f"recursive call to @{name}")
    fn = ir.SymbolTable(module.operation)[name]
    if fn.is_external:
        if "rsi.native" not in fn.attributes:
            raise ValueError(f"unbound @{name}")
        impl = fn.attributes["rsi.impl"].value
        if overrides is not None and name in overrides:
            expected, entry = overrides[name]
            if expected != impl:
                raise ValueError("bound symbol and adapter disagree")
            return entry
        return adapters[impl]
    slots = {arg: i for i, arg in enumerate(fn.arguments)}
    steps = []
    for view in fn.entry_block.operations:
        op = view.operation
        inputs = tuple(slots[v] for v in op.operands)
        site = None
        if op.name == "func.return":
            outputs = inputs
            break
        if op.name == "func.call":
            impl = lower(
                module, op.attributes["callee"].value, adapters, (*stack, name), overrides=overrides
            )
            site = op.attributes["rsi.site"].value
        elif op.name in ("arith.addf", "arith.mulf"):
            impl = torch.add if op.name == "arith.addf" else torch.mul
        elif op.name == "tensor.concat":

            def impl(*inputs, dim=op.attributes["dim"].value):
                return torch.cat(inputs, dim=dim)
        else:
            raise ValueError(f"unsupported MLIR op {op.name}")
        steps.append((impl, inputs, len(op.results), site))
        for result in op.results:
            slots[result] = len(slots)
    else:
        raise ValueError(f"missing return in @{name}")

    def execute(*values, trace=None, nvtx=False):
        frame = list(values)
        for impl, indices, count, site in steps:
            args = [frame[i] for i in indices]
            if nvtx and site:
                with torch.cuda.nvtx.range("rsi.op." + site.rsplit(".", 1)[-1]):
                    result = impl(*args)
            else:
                result = impl(*args)
            if trace is not None and site:
                trace(site, args, result)
            if count == 1:
                frame.append(result)
            else:
                if len(result) != count:
                    raise ValueError(f"wrong return arity at {site}")
                frame.extend(result)
        return frame[outputs[0]] if len(outputs) == 1 else tuple(frame[i] for i in outputs)

    return execute


def measure(runners, args, warmup, repeat):
    """Time the entire MLP including projections and all subcalls on the current stream."""
    if warmup < 1 or repeat < 2:
        raise ValueError("need positive warmup and at least two measurements")
    events = {name: [] for name in runners}
    names = list(runners)
    for _ in range(warmup):
        for run in runners.values():
            run(*args)
    torch.cuda.synchronize()
    for i in range(repeat):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            runners[name](*args)
            end.record()
            events[name].append((start, end))
    torch.cuda.synchronize()
    return {
        name: [start.elapsed_time(end) * 1000 for start, end in pairs] for name, pairs in events.items()
    }


class Executor:
    def __init__(self, c, weights):
        self.c = c
        self.device = weights["embed_tokens.weight"].device
        self.owner = object()
        self.program = model_ir.program(c)
        self.packed = {}
        self.adapters = {
            "torch.embed": F.embedding,
            "torch.rms": partial(native.rms, eps=c.rms_norm_eps),
            "torch.rope": partial(native.positions, c),
            "torch.linear_attention": partial(native.delta, c),
            "torch.full_attention": partial(native.attention, c),
            "torch.head": lambda x, w: F.linear(x[:, -1:], w),
            model_ir.BASELINE: native.mlp,
            "torch.packed_gate_up": self._packed_gate_up,
            "torch.silu_mul": lambda g, u: F.silu(g) * u,
            "torch.silu": F.silu,
            "torch.down": F.linear,
        }
        self.empty = self._empty()
        self.dispatch = {}
        self.bound = {}
        self.metrics = {}
        self.calls = Counter()
        with ir.Context(), ir.Location.unknown():
            base, names = model_ir.bind(c, self.program, 1)
            entry = ir.SymbolTable(base.operation)["extend"]
            slots = [
                attr["rsi.weight"].value.removeprefix(PREFIX)
                for attr in entry.arg_attrs
                if "rsi.weight" in attr
            ]
            if len(slots) != len(weights) or set(slots) != set(weights):
                raise ValueError("MLIR parameter manifest mismatch")
            self.params = tuple(weights[name] for name in slots)
            self.pack = lower(base, "pack_gate_up", self.adapters)
            self.dispatch[None] = lower(base, "extend", self.adapters), names
            # The legacy batch-one entry has no past_splits operand. Bind a cold
            # one-row fallback separately from the decode-only specializations.
            cold = dict(self.adapters)
            cold["torch.linear_attention"] = partial(native.delta, c, has_history=False)
            self.cold = lower(base, "extend", cold), names
            self.bound[None] = str(base)

    def _empty(self):
        c = self.c
        tensors = []
        for kind in c.layer_types:
            if kind == "linear_attention":
                tensors.extend(
                    (
                        torch.zeros(
                            1,
                            c.conv_width,
                            c.linear_conv_kernel_dim,
                            dtype=torch.bfloat16,
                            device=self.device,
                        ),
                        torch.zeros(
                            1,
                            c.linear_num_value_heads,
                            c.linear_key_head_dim,
                            c.linear_value_head_dim,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    )
                )
            else:
                tensors.extend(
                    torch.empty(
                        1, c.num_key_value_heads, 0, c.head_dim, dtype=torch.bfloat16, device=self.device
                    )
                    for _ in range(2)
                )
        return Cache(self.owner, 0, tuple(tensors))

    def _packed_gate_up(self, x, gate, up):
        return F.linear(x, self.packed[gate.data_ptr(), up.data_ptr()]).chunk(2, dim=-1)

    @torch.inference_mode()
    def extend(self, ids, cache=None, observe=None, *, baseline=False, nvtx=False):
        with torch.cuda.nvtx.range("rsi.prepare") if nvtx else nullcontext():
            state = self.empty if cache is None else cache
            if state.owner is not self.owner:
                raise ValueError("cache belongs to a different executor")
            if ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long or ids.device != self.device:
                raise ValueError("expected one unpadded int64 sequence on the model device")
            rows = ids.size(1)
            if rows < 1 or rows + state.length > self.c.max_position_embeddings:
                raise ValueError("invalid context length")
            positions = torch.arange(state.length, state.length + rows, device=self.device)
            key = rows if not baseline and rows in self.dispatch else None
            run, names = self.cold if rows == 1 and state.length == 0 else self.dispatch[key]

        def trace(site, args, result):
            if site in names:
                self.calls[(rows, site, names[site])] += 1
            if observe is not None:
                observe(site, args, result)

        with torch.cuda.nvtx.range("rsi.model") if nvtx else nullcontext():
            logits, *updates = run(ids, positions, *self.params, *state.tensors, trace=trace, nvtx=nvtx)
        return logits, Cache(self.owner, state.length + rows, tuple(updates))

    @torch.inference_mode()
    def calibrate(self, ids, cache=None, warmup=3, repeat=9):
        """Use real per-site inputs from a separate baseline invocation, never mutate its cache."""
        captured = {}

        def capture(site, args, result):
            if site.endswith(".mlp"):
                captured[site] = (args, result)

        logits, updated = self.extend(ids, cache, capture, baseline=True)
        rows = ids.shape[1]
        records = {}

        def select(i, req, choices, rejected):
            args, expected = captured[req.site]
            x, gate, up, _ = args
            if len(choices) > 1:
                key = gate.data_ptr(), up.data_ptr()
                if key not in self.packed:
                    self.packed[key] = self.pack(gate, up)
            reference_gate = F.silu(F.linear(x, gate)) * F.linear(x, up)
            runners = {}
            for name, body in choices.items():
                try:
                    run = lower(body, req.symbol, self.adapters)
                    if name != model_ir.BASELINE:
                        projected = lower(body, req.symbol + "_up", self.adapters)(x, gate, up)
                        activation = lower(body, req.symbol + "_act", self.adapters)(*projected)
                        if not torch.equal(activation, reference_gate):
                            raise ValueError("BF16 gate mismatch")
                    actual = run(*args)
                    if not torch.equal(actual, expected) or not torch.isfinite(actual).all():
                        raise ValueError("MLP output mismatch or nonfinite")
                    runners[name] = run
                except (KeyError, ValueError, RuntimeError) as exc:
                    if name == model_ir.BASELINE:
                        raise
                    rejected.append(f"{name}: {exc}")
            samples = measure(runners, args, warmup, repeat)
            winner, reason = choose(samples, baseline=model_ir.BASELINE)
            records[req.site] = {
                "samples_us": samples,
                "median_us": {k: median(v) for k, v in samples.items()},
                "selected": winner,
                "reason": reason,
                "rejected": rejected,
            }
            return winner

        with ir.Context(), ir.Location.unknown():
            module, names = model_ir.bind(self.c, self.program, rows, select)
            self.dispatch[rows] = lower(module, "extend", self.adapters), names
            self.bound[rows] = str(module)
        self.metrics[rows] = records
        return logits, updated

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, eos_ids, *, decoder=None):
        """A fresh request starts with empty state. Greedy, single sequence, text only."""
        if decoder is not None and decoder.runner is not self:
            raise ValueError("decoder belongs to another executor")
        output, cache = [], None
        for step in range(max_new_tokens):
            if decoder is None or step == 0:
                logits, cache = self.extend(input_ids, cache)
            else:
                if step == 1:
                    decoder.begin(cache)
                logits = decoder.step(input_ids)
            input_ids = logits[:, -1].argmax(-1, keepdim=True)
            token = input_ids.item()
            output.append(token)
            if token in eos_ids:
                break
        return output
