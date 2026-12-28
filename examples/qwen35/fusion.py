"""One-row GDN fusion candidates. Both leave the two original reductions in PyTorch."""

from collections import Counter
from copy import copy
from functools import partial
from pathlib import Path
from subprocess import SubprocessError
from time import perf_counter_ns

import model_ir
import native
import torch
from decay_ir import DECODE_ROWS, SHAPE, STATE, decode_key, variants
from framework import Implementation, Registry, link, resolve, tagged_request
from iree.compiler import ir
from iree.compiler.tools.binaries import CompilerToolError

SITE = "decoder.layers[*].linear_attention.update_readout"
CONTRACT = "qwen35.update_readout_fp32@1"
VECTOR = "tensor<1x16x128xf32>"
SIGNATURE = f"({STATE}, {VECTOR}, {VECTOR}, {VECTOR}) -> ({STATE}, {STATE})"
DECL = f'func.func private @update_readout{SIGNATURE} attributes {{rsi.contract = "{CONTRACT}"}}'
SPLIT = "split.update_readout@1"
FUSED = "fused.update_readout@1"
PAYLOAD = Path(__file__).with_name("update_readout.mlir")


def programs(text, device, candidate_id=FUSED):
    """Link both implementations into the same call, keeping the selected decay binding."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported target {device}")
    source = ir.Module.parse(text)
    if "decode_finish" not in ir.SymbolTable(source.operation):
        source = ir.Module.parse(variants(text)["torch"])
    old = ir.SymbolTable(source.operation)["decode_finish"]
    if not old.is_external or old.attributes["rsi.contract"].value != "qwen35.decode_finish@1":
        raise ValueError("expected unexpanded Decode finish contract")
    x, q, k, v, beta, state, wz, norm, wo = map(str, old.type.inputs)
    if (q, k, v, beta, state) != (VECTOR, VECTOR, VECTOR, "tensor<1x16xf32>", STATE):
        raise ValueError("incompatible GDN signature")
    correction = f"({STATE}, {VECTOR}, {VECTOR}, {beta}) -> {VECTOR}"
    output = f"({x}, {STATE}, {wz}, {norm}, {wo}) -> {x}"
    region = ir.Module.parse(f"""module {{
      {DECL}
      func.func private @correction{correction} attributes {{rsi.contract = "qwen35.correction@1",
          rsi.impl = "torch.correction", rsi.native}}
      func.func private @readout_sum{output} attributes {{rsi.contract = "qwen35.readout_sum@1",
          rsi.impl = "torch.readout_sum", rsi.native}}
      func.func private @decode_finish(%x: {x}, %q: {q}, %k: {k}, %v: {v}, %beta: {beta},
          %prior: {STATE}, %wz: {wz}, %norm: {norm}, %wo: {wo}) -> ({x}, {STATE})
          attributes {{rsi.contract = "qwen35.decode_finish@1"}} {{
        %delta = func.call @correction(%prior,%k,%v,%beta) {{rsi.site="correction"}} : {correction}
        %new, %product = func.call @update_readout(%prior,%k,%delta,%q)
            {{rsi.site="update_readout"}} : {SIGNATURE}
        %out = func.call @readout_sum(%x,%product,%wz,%norm,%wo) {{rsi.site="readout_sum"}} : {output}
        return %out, %new : {x}, {STATE}
      }}
    }}""")
    outer = f"({VECTOR}, {VECTOR}) -> {STATE}"
    weight = f"({STATE}, {VECTOR}) -> {STATE}"
    decl_outer = f'func.func private @outer{outer} attributes {{rsi.contract="qwen35.outer@1"}}'
    decl_weight = f'func.func private @weight{weight} attributes {{rsi.contract="qwen35.weight@1"}}'
    decomposed = f"""module {{
      {decl_outer}
      {decl_weight}
      func.func @update_readout(%prior: {STATE}, %k: {k}, %delta: {v}, %q: {q}) -> ({STATE}, {STATE}) {{
        %outer = func.call @outer(%k, %delta) {{rsi.site="outer"}} : {outer}
        %new = arith.addf %prior, %outer : {STATE}
        %product = func.call @weight(%new,%q) {{rsi.site="weight"}} : {weight}
        return %new, %product : {STATE}, {STATE}
      }}
    }}"""
    registry = Registry(
        signatures={CONTRACT: SIGNATURE, "qwen35.outer@1": outer, "qwen35.weight@1": weight}
    )

    def register(name, contract, site, symbol, src, kind="native"):
        registry.register(Implementation(name, contract, site, symbol, src, kind, device, DECODE_ROWS))

    register(SPLIT, CONTRACT, SITE, "update_readout", decomposed, "decompose")
    register("torch.outer", "qwen35.outer@1", SITE + ".outer", "outer", "module {" + decl_outer + "}")
    register("torch.weight", "qwen35.weight@1", SITE + ".weight", "weight", "module {" + decl_weight + "}")
    register(candidate_id, CONTRACT, SITE, "update_readout", "module {" + DECL + "}")
    (call,) = [
        op
        for op in model_ir.find_ops(region, "func.call")
        if op.attributes["callee"].value == "update_readout"
    ]
    request = tagged_request(region, call, SITE.rsplit(".", 1)[0], 1, device, registry.signatures)
    result, issues = {}, []
    for body in resolve(registry, request, issues):
        name = ir.SymbolTable(body.operation)["update_readout"].attributes["rsi.impl"].value
        result[name] = str(link(source, "decode_finish", link(region, "update_readout", body)))
    if set(result) != {SPLIT, candidate_id} or issues:
        raise ValueError(f"failed to resolve GDN update: {issues}")
    return result


def split(prior, key, change, query):
    updated = prior + key.unsqueeze(-1) * change.unsqueeze(-2)
    return updated, updated * query.unsqueeze(-1)


def readout_sum(c, x, product, wz, norm, wo):
    return native.output_delta(c, x, product.sum(-2)[:, None], wz, norm, wo)


def guard(args, device):
    if device.type == "cuda" and torch.cuda.current_device() != device.index:
        return "CUDA context"
    if len(args) != 4:
        return "arity"
    for value, shape in zip(args, (SHAPE, SHAPE[:-1], SHAPE[:-1], SHAPE[:-1]), strict=True):
        if value.shape != shape or value.dtype != torch.float32 or value.device != device:
            return "shape/dtype/device"
        # The CPU HAL binding subspans assume 64-byte alignment. A contiguous
        # PyTorch slice with a storage offset need not satisfy that ABI.
        if not value.is_contiguous() or value.data_ptr() % 64:
            return "layout/alignment"
    return None


def build(device, path, record, *, cpu_source=None):
    if device.type == "cuda":
        from decay_kernels import _cuda

        if torch.cuda.current_device() != device.index or torch.cuda.get_device_capability(device) < (8, 0):
            raise ValueError("unsupported CUDA context or capability")
        record["backend"] = "cuda"
        return _cuda(
            path, record, source="update_readout", entry=b"rsi_update_readout", inputs=4, outputs=2
        )
    if device.type != "cpu":
        raise ValueError("unsupported device")
    from iree import runtime
    from iree.compiler import tools

    source = PAYLOAD.read_text() if cpu_source is None else cpu_source
    with ir.Context():
        payload = ir.Module.parse(source)
        if ir.SymbolTable(payload.operation)["update_readout"].type != ir.Type.parse(SIGNATURE):
            raise ValueError("incorrect IREE signature")
    dump = path / "lowering"
    dump.mkdir()
    vmfb = tools.compile_str(
        source,
        target_backends=["llvm-cpu"],
        extra_args=["--iree-llvmcpu-target-cpu=host", f"--iree-hal-dump-executable-files-to={dump}"],
    )
    dispatches = sorted(p.name for p in dump.glob("configured_*_dispatch_*.mlir"))
    record.update(backend="iree-llvm-cpu", dispatch_definitions=dispatches)
    if len(dispatches) != 1:
        raise ValueError(f"expected one compiled dispatch definition, observed {len(dispatches)}")
    record["dispatch"] = dispatches[0]
    (path / "update_readout.vmfb").write_bytes(vmfb)
    config = runtime.Config(driver_name="local-sync")
    module = runtime.load_vm_module(runtime.VmModule.copy_buffer(config.vm_instance, vmfb), config)
    hal = config.device

    def run(*args):
        # Both ends own their buffers via DLPack. Inputs remain alive throughout
        # this synchronous CPU call, outputs stay alive after subsequent calls.
        buffers = [
            runtime.DeviceArray(hal, hal.from_dlpack_capsule(torch.utils.dlpack.to_dlpack(x))) for x in args
        ]
        return tuple(
            torch.from_dlpack(hal.create_dlpack_capsule(y._buffer_view, 1, 0))
            for y in module.update_readout(*buffers)
        )

    return run


def validate(run, samples, device):
    # Use fresh copies even for negative tests. A rejected candidate cannot mutate
    # a real request, nor can one validation poison another implementation.
    for inputs in samples:
        reason = guard(inputs, device)
        if reason:
            raise ValueError(f"unsupported update_readout {reason}")
        args = tuple(x.clone() for x in inputs)
        expected = split(*args)
        actual = run(*args)
        if not isinstance(actual, tuple) or len(actual) != 2:
            raise ValueError("expected two results")
        spans = [(t.data_ptr(), t.data_ptr() + t.nbytes) for t in args]
        for x, y in zip(actual, expected, strict=True):
            if x.shape != SHAPE or x.device != device or x.dtype != torch.float32 or not x.is_contiguous():
                raise ValueError("bad result ABI")
            left = x.data_ptr()
            if any(left < b and left + x.nbytes > a for a, b in spans):
                raise ValueError("result alias")
            spans.append((left, left + x.nbytes))
            if not torch.equal(x, y) or not torch.isfinite(x).all():
                raise ValueError("update_readout FP32 mismatch")
        if any(not torch.equal(a, b) for a, b in zip(args, inputs, strict=True)):
            raise ValueError("modified input")


def validate_graph(run, samples):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args = tuple(x.clone() for x in samples[0])
        for _ in range(3):
            run(*args)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run(*args)
        for sample in samples[:2]:
            for x, y in zip(args, sample, strict=True):
                x.copy_(y)
            graph.replay()
            if any(not torch.equal(a, b) for a, b in zip(outputs, split(*sample), strict=True)):
                raise ValueError("replay changed result")
            if any(not torch.equal(a, b) for a, b in zip(args, sample, strict=True)):
                raise ValueError("replay modified input")
    torch.cuda.current_stream().wait_stream(stream)


def bind(runner, text, run=None, collect=None):
    from executor import lower

    model = copy(runner)
    model.calls = Counter()
    model.dispatch = dict(runner.dispatch)
    model.bound = dict(runner.bound)
    model.adapters = dict(runner.adapters)
    model.fusion_calls = Counter()
    device = model.device
    counts = model.fusion_calls

    def fused(*args):
        reason = guard(args, device)
        if reason:
            counts["fallback_" + reason] += 1
            return split(*args)
        output = run(*args)
        counts[implementation] += 1
        return output

    def outer(key, change):
        counts[SPLIT] += 1
        return key.unsqueeze(-1) * change.unsqueeze(-2)

    model.adapters.setdefault("torch.decay", lambda state, scale: state * scale.view(1, 16, 1, 1))
    model.adapters.update(
        {
            "torch.outer": outer,
            "torch.weight": lambda state, q: state * q.unsqueeze(-1),
            "torch.project": partial(native.decode_project, runner.c),
            "torch.correction": native.correction,
            "torch.readout_sum": partial(readout_sum, runner.c),
        }
    )
    with ir.Context():
        module = ir.Module.parse(text)
        fn = ir.SymbolTable(module.operation)["update_readout"]
        if fn.type != ir.Type.parse(SIGNATURE) or fn.attributes["rsi.contract"].value != CONTRACT:
            raise ValueError("invalid update_readout contract")
        implementation = model.fusion_name = fn.attributes["rsi.impl"].value
        if run is not None:
            model.adapters[implementation] = fused
        if collect is not None:
            # Scratch-only adapter receives the actual inputs before any write.
            def observe(*args):
                collect.append(tuple(x.clone() for x in args))
                return split(*args)

            model.adapters[implementation] = observe
        rows = decode_key(module)
        execute = lower(module, "extend", model.adapters)
    model.dispatch[rows] = execute, runner.dispatch.get(rows, runner.dispatch[None])[1]
    model.bound[rows] = text
    return model


def same_step(actual, expected):
    logits, state = actual
    ref, old = expected
    if (
        not torch.equal(logits, ref)
        or state.length != old.length
        or any(not torch.equal(a, b) for a, b in zip(state.tensors, old.tensors, strict=True))
    ):
        raise ValueError("one-row model trial changed logits or cache")


@torch.inference_mode()
def prepare(
    runner,
    ids,
    directory,
    mode="eager",
    buckets=(64, 128),
    builder=build,
    requested=FUSED,
    *,
    candidate_id=FUSED,
):
    """Prove the specialization on isolated inputs and return a ready-to-use plan."""
    path = Path(directory).resolve()
    path.mkdir(parents=True, exist_ok=True)
    device = runner.device
    record = {
        "site": SITE,
        "contract": CONTRACT,
        "mode": mode,
        "target": str(device),
        "requested": requested,
        "selected": "original",
    }
    default = {"model": runner, "split": runner, "decoder": None, "record": record}
    try:
        if (
            candidate_id == SPLIT
            or not candidate_id
            or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789._@-" for ch in candidate_id)
        ):
            raise ValueError("invalid candidate identifier")
        if requested not in (SPLIT, candidate_id):
            raise ValueError(f"unknown candidate {requested}")
        if mode not in ("eager", "static", "graph") or (device.type != "cuda" and mode != "eager"):
            raise ValueError("unsupported device/mode")
        with ir.Context(), ir.Location.unknown():
            plans = programs(runner.bound[1 if 1 in runner.bound else None], device.type, candidate_id)
        for name, text in plans.items():
            (path / f"{name}.mlir").write_text(text)
        baseline = bind(runner, plans[SPLIT])
        logits, prefix = runner.extend(ids)
        token = logits[:, -1].argmax(-1, keepdim=True)
        expected = runner.extend(token, prefix)
        same_step(baseline.extend(token, prefix), expected)
        baseline.fusion_calls.clear()
        default.update(model=baseline, split=baseline)
        record["selected"] = SPLIT
        if requested == SPLIT:
            return default
        samples = []
        collector = bind(runner, plans[candidate_id], collect=samples)
        same_step(collector.extend(token, prefix), expected)
        if len(samples) != 18:
            raise ValueError("expected 18 GDN calls")
        start = perf_counter_ns()
        run = builder(device, path, record)
        record["build_ms"] = (perf_counter_ns() - start) / 1e6
        validate(run, samples, device)
        record["exact_samples"] = len(samples)
        candidate = bind(runner, plans[candidate_id], run)
        same_step(candidate.extend(token, prefix), expected)
        if candidate.fusion_calls != {candidate_id: 18}:
            raise ValueError("fused model trial missed a site")
        decoder = None
        if mode != "eager":
            from decode_graph import DecodeSession

            if mode == "graph":
                validate_graph(run, samples)
            decoder = DecodeSession(candidate, mode, buckets)
            candidate.fusion_calls.clear()
            for capacity in decoder.buckets:
                decoder.prepare(capacity)
            if mode == "graph":
                # Three warmups and one capture per bucket call the host adapter.
                # Subsequent replays execute the captured nodes entirely on device.
                if candidate.fusion_calls != {candidate_id: 4 * 18 * len(decoder.buckets)}:
                    raise ValueError("fused graph capture missed the requested implementation")
                record["warmup_and_capture_calls"] = dict(candidate.fusion_calls)
                record["segments"] = {cap: len(block.graphs) for cap, block in decoder.ready.items()}
            decoder.begin(prefix)
            y = decoder.step(token)
            same_step((y, decoder.snapshot()), expected)
            if decoder.counts != {"replay" if mode == "graph" else "static": 1}:
                raise ValueError("trial outside configured capacity")
            record["trial"] = dict(decoder.counts)
            decoder.counts.clear()
        candidate.fusion_calls.clear()
        record["selected"] = candidate_id
        return {
            "model": candidate,
            "split": baseline,
            "decoder": decoder,
            "record": record,
            "samples": samples,
            "run": run,
        }
    except (
        CompilerToolError,
        SubprocessError,
        ImportError,
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ir.MLIRError,
    ) as exc:
        record["reason"] = f"{type(exc).__name__}: {exc}"
        if mode != "eager":
            record["fallback_mode"] = "eager"
        return default
