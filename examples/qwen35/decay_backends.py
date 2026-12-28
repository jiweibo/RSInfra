"""Build, gate and select one implementation for all 18 one-row GDN calls."""

import math
from collections import Counter
from copy import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import native
import torch
from decay_ir import BACKENDS, CONTRACT, DECODE_ROWS, SHAPE, SITE, variants
from decay_kernels import build
from demo import choose
from executor import lower
from iree.compiler import ir


@dataclass(frozen=True)
class Domain:
    contract: str = CONTRACT
    site: str = SITE
    target: str = "cuda"
    rows: int = next(iter(DECODE_ROWS))
    shape: tuple = SHAPE
    dtype: str = "float32"
    contiguous: bool = True
    aligned: bool = True
    capability: tuple = (9, 0)
    mode: str = "eager"

    def reject(self, name):
        for field in ("contract", "site", "target", "shape", "dtype", "rows", "contiguous", "aligned"):
            if getattr(self, field) != getattr(Domain(), field):
                return f"unsupported {field}: {getattr(self, field)}"
        if self.capability < (8, 0) or self.mode not in ("eager", "graph"):
            return f"unsupported capability {self.capability} or mode {self.mode}"
        if name not in BACKENDS:
            return f"unknown backend {name}"
        return None


def select(requested, domain, records):
    """Return the eligible plan and a reason. Never use incomplete or failed measurements."""
    reasons = {}
    samples = {}
    for name in BACKENDS:
        record = records.get(name, {})
        reason = domain.reject(name) or record.get("error")
        if not reason and not (record.get("built") and record.get("exact") and record.get("stream_ok")):
            reason = "build, correctness or side-stream validation missing"
        if not reason and domain.mode == "graph" and not record.get("replay_ok"):
            reason = record.get("graph_error", "no validated CUDA Graph replay")
        times = record.get(domain.mode + "_us")
        if not reason and (
            not times
            or len(times) != len(records.get("torch", {}).get(domain.mode + "_us", []))
            or any(not math.isfinite(t) or t <= 0 for t in times)
        ):
            reason = "incomplete or invalid timing samples"
        if reason:
            reasons[name] = reason
        else:
            samples[name] = times
    if "torch" not in samples:
        baseline = records.get("torch", {})
        if domain.mode == "graph" and baseline.get("exact") and baseline.get("graph_error"):
            return {
                "requested": requested,
                "selected": "original",
                "mode": domain.mode,
                "reason": baseline["graph_error"],
                "rejected": reasons,
                "medians_us": {},
            }
        if domain.reject("torch") and domain.contract == CONTRACT and domain.site == SITE:
            # An unsupported specialization may still use the original GDN call.
            # This is deliberately distinct from a measured torch.decay binding.
            return {
                "requested": requested,
                "selected": "original",
                "mode": domain.mode,
                "reason": domain.reject("torch"),
                "rejected": reasons,
                "medians_us": {},
            }
        raise ValueError(f"no safe PyTorch baseline for {domain}: {reasons.get('torch')}")
    if requested == "auto":
        winner, reason = choose(samples, baseline="torch")
    elif requested in samples:
        winner, reason = requested, "forced and validated"
    else:
        winner = "torch"
        reason = f"fallback from {requested}: {reasons.get(requested, 'unknown backend')}"
    return {
        "requested": requested,
        "selected": winner,
        "mode": domain.mode,
        "reason": reason,
        "rejected": reasons,
        "medians_us": {n: median(t) for n, t in samples.items()},
    }


def check_result(actual, expected, state, scale):
    if (
        actual.shape != state.shape
        or actual.device != state.device
        or actual.dtype != state.dtype
        or not actual.is_contiguous()
        or actual.data_ptr() in (state.data_ptr(), scale.data_ptr())
    ):
        raise ValueError("incorrect result metadata or output alias")
    if not torch.equal(actual, expected):
        raise ValueError(f"FP32 decay mismatch, max_abs={float((actual - expected).abs().max())}")


def validate(run, inputs):
    # Do not expose a request's history to a candidate until it has passed on copies.
    for state, scale in inputs:
        x, y = state.clone(), scale.clone()
        expected = (state.double() * scale.double().view(1, 16, 1, 1)).float()
        result = run(x, y)
        check_result(result, expected, x, y)
        if not torch.equal(state, x) or not torch.equal(scale, y):
            raise ValueError("implementation mutated a read-only input")


def collect_inputs(runner, prompt, program):
    """Record the actual operands of the 18 MLIR calls in a scratch decode."""
    seen = []
    logits, prefix = runner.extend(prompt)
    token = logits[:, -1].argmax(-1, keepdim=True)
    expected, updated = runner.extend(token, prefix)

    def observe(state, factor):
        seen.append((state.clone(), factor.clone()))
        return state * factor.view(1, 16, 1, 1)

    adapters = {
        **runner.adapters,
        "torch.decay": observe,
        "torch.project": partial(native.decode_project, runner.c),
        "torch.finish": partial(native.decode_finish, runner.c),
    }
    with ir.Context():
        run = lower(ir.Module.parse(program), "extend", adapters)
    positions = torch.tensor([prefix.length], device=token.device)
    actual, *states = run(token, positions, *runner.params, *prefix.tensors)
    if not torch.equal(expected, actual) or any(
        not torch.equal(a, b) for a, b in zip(states, updated.tensors, strict=True)
    ):
        raise ValueError("one-row decomposition did not preserve logits and state")
    if len(seen) != 18:
        raise ValueError("wrong number of GDN sites")
    return seen


def verify_and_capture(run, inputs, record):
    validate(run, inputs)
    record["exact"] = True
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        validate(run, inputs[:2])
        stream.synchronize()
        record["stream_ok"] = True
        # One graph of 18 identical-shape dispatches. Recheck every result on
        # different inputs so a stale output cannot masquerade as graph support.
        buffers = [(x.clone(), s.clone()) for x, s in inputs]
        for _ in range(3):
            for pair in buffers:
                run(*pair)
        stream.synchronize()
        start = perf_counter_ns()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = [run(*pair) for pair in buffers]
        record["operator_capture_ms"] = (perf_counter_ns() - start) / 1e6
        for delta in (1, 0):
            for i, (x, s) in enumerate(buffers):
                src, factor = inputs[(i + delta) % len(inputs)]
                x.copy_(src)
                s.copy_(factor)
            graph.replay()
            for i, (actual, (x, s)) in enumerate(zip(outputs, buffers, strict=True)):
                src, factor = inputs[(i + delta) % len(inputs)]
                check_result(actual, src * factor.view(1, 16, 1, 1), x, s)
                if not torch.equal(x, src) or not torch.equal(s, factor):
                    raise ValueError("replay mutated inputs")
        stream.synchronize()
        record["replay_ok"] = True
    torch.cuda.current_stream().wait_stream(stream)
    return graph, buffers, outputs


def measure_ops(candidates, inputs, records, mode, warmup=5, repeat=32):
    """Rotating complete batches. Time allocation/launch/interop through device completion."""
    active = list(candidates)
    if not active:
        return
    key = mode + "_us"
    for name in active:
        records[name][key] = []
    for i in range(-warmup, repeat):
        shift = i % len(active)
        for name in active[shift:] + active[:shift]:
            fn = candidates[name]
            try:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                if mode == "eager":
                    for pair in inputs:
                        fn(*pair)
                else:
                    fn[0].replay()
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1000 / len(inputs)
                if i >= 0:
                    records[name][key].append(elapsed)
            except Exception as exc:
                if name == "torch":
                    raise
                records[name]["error" if mode == "eager" else "graph_error"] = f"measurement failed: {exc}"
                records[name].pop(key)
                active.remove(name)


class Candidates:
    @torch.inference_mode()
    def __init__(self, runner, prompt, directory, requested="auto"):
        self.runner = runner
        self.device = runner.device
        self.key = 1 if 1 in runner.bound else None
        self.plan = runner.dispatch[self.key]
        if requested not in (*BACKENDS, "auto"):
            raise ValueError(f"unsupported decay implementation {requested}")
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records = {}
        self.kernels = {}
        self.bindings = []
        with ir.Context(), ir.Location.unknown():
            self.programs = variants(runner.bound[self.key])
        self.capability = torch.cuda.get_device_capability(self.device)
        domain = Domain(capability=self.capability)
        if domain.reject("torch"):
            return
        inputs = collect_inputs(runner, prompt, self.programs["torch"])
        if not all(
            x.shape == SHAPE
            and scale.shape == (16,)
            and all(
                t.is_contiguous()
                and t.device == runner.device
                and t.dtype == torch.float32
                and t.data_ptr() % 64 == 0
                for t in (x, scale)
            )
            for x, scale in inputs
        ):
            raise ValueError("invalid real workload for the fixed decay ABI")
        captures = {}
        for name, text in self.programs.items():
            record = self.records[name] = {"registered": True}
            if requested not in ("auto", name) and name != "torch":
                record["error"] = "not requested"
                continue
            reason = domain.reject(name)
            if reason:
                record["error"] = reason
                continue
            (self.directory / f"{name}.mlir").write_text(text)
            start = perf_counter_ns()
            try:
                run = build(name, self.directory, record)
                # Triton compiles on the first invocation. Always warm up before capture.
                run(*(x.clone() for x in inputs[0]))
                torch.cuda.synchronize()
                record["build_ms"] = (perf_counter_ns() - start) / 1e6
                record["built"] = True
                captures[name] = verify_and_capture(run, inputs, record)
                self.kernels[name] = run
            except Exception as exc:
                if record.get("stream_ok"):
                    record["graph_error"] = f"{type(exc).__name__}: {exc}"
                    self.kernels[name] = run
                elif name == "torch":
                    raise
                else:
                    record["error"] = f"{type(exc).__name__}: {exc}"
            record["prepare_ms"] = (perf_counter_ns() - start) / 1e6
            print("decay", name, record, flush=True)
        measure_ops(self.kernels, inputs, self.records, "eager")
        measure_ops(captures, inputs, self.records, "graph")

    @torch.inference_mode()
    def prepare_generation(self, requested, mode, prompt, buckets):
        """Validate a private first step before the CLI starts a fresh user sequence."""
        from decode_graph import DecodeSession

        domain = "graph" if mode == "graph" else "eager"
        first, prefix = self.runner.extend(prompt)
        token = first[:, -1].argmax(-1, keepdim=True)
        reference, state = self.runner.extend(token, prefix)
        selected = self.bind(requested, domain)
        for attempt in range(2):
            decoder = None
            try:
                if mode == "eager":
                    actual, updated = selected.extend(token, prefix)
                else:
                    decoder = DecodeSession(selected, mode, buckets)
                    decoder.begin(prefix)
                    actual = decoder.step(token)
                    updated = decoder.snapshot()
                    selected.decay["trial"] = dict(decoder.counts)
                    decoder.counts.clear()
                if not torch.equal(actual, reference) or any(
                    not torch.equal(a, b) for a, b in zip(updated.tensors, state.tensors, strict=True)
                ):
                    raise ValueError("full Decode trial changed logits or state")
                if getattr(selected, "decay_calls", {}).get("fallback_layout"):
                    raise ValueError("incompatible runtime layout")
                return selected, decoder
            except (RuntimeError, ValueError, KeyError) as exc:
                failed = selected.decay["selected"]
                if attempt or failed in ("torch", "original"):
                    raise
                issue = f"{failed} full Decode trial failed: {exc}"
                selected = self.bind("torch", domain)
                selected.decay.update(requested=requested, reason=issue)
        raise RuntimeError("no validated generation plan")

    def bind(self, requested, mode):
        if self.runner.dispatch.get(1, self.runner.dispatch[None]) is not self.plan:
            raise RuntimeError("bindings changed during calibration")
        decision = select(requested, Domain(mode=mode, capability=self.capability), self.records)
        name = decision["selected"]
        self.bindings.append(decision)
        result = copy(self.runner)
        result.calls = Counter()
        result.dispatch = dict(self.runner.dispatch)
        result.bound = dict(self.runner.bound)
        result.adapters = dict(self.runner.adapters)
        if name == "original":
            result.decay = decision
            return result
        result.decay_calls = Counter()
        result.decay = decision
        kernel = self.kernels[name]
        counts = result.decay_calls
        device = self.device

        def op(state, scale):
            if (
                state.shape != SHAPE
                or scale.shape != (16,)
                or state.dtype != torch.float32
                or scale.dtype != torch.float32
                or state.device != device
                or scale.device != device
                or torch.cuda.current_device() != device.index
            ):
                raise ValueError("decay shape, dtype or device mismatch")
            if (
                not state.is_contiguous()
                or not scale.is_contiguous()
                or state.data_ptr() % 64
                or scale.data_ptr() % 64
            ):
                counts["fallback_layout"] += 1
                return state * scale.view(1, 16, 1, 1)
            counts[name] += 1
            return kernel(state, scale)

        result.adapters.update(
            {
                name + ".decay": op,
                "torch.project": partial(native.decode_project, result.c),
                "torch.finish": partial(native.decode_finish, result.c),
            }
        )
        from decay_ir import decode_key

        with ir.Context():
            module = ir.Module.parse(self.programs[name])
            rows = decode_key(module)
            result.bound[rows] = self.programs[name]
            result.dispatch[rows] = (
                lower(module, "extend", result.adapters),
                self.plan[1],
            )
        return result
