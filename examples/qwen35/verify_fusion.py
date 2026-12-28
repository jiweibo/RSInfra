# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Strict comparison of both registered GDN bodies, including their enclosing model."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import torch
from bench_decode import distribution
from decode_graph import DecodeSession
from executor import Executor
from fusion import CONTRACT, FUSED, PAYLOAD, SITE, SPLIT, prepare, split, validate_graph
from generate import device_info, encode, stop_tokens
from hf_import import MODEL, REVISION, load
from reference import PROMPTS, load_reference
from verify import check, hf_trace
from verify_decode import WATCH, same, same_cache


def timed(cuda, fn, *args, **kwargs):
    if cuda:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    result = fn(*args, **kwargs)
    if cuda:
        torch.cuda.synchronize()
    return result, (perf_counter_ns() - start) / 1e6


def paired(cuda, functions, warmup, repeat):
    samples = {name: [] for name in functions}
    order = list(functions)
    for i in range(-warmup, repeat):
        for name in order if i % 2 == 0 else reversed(order):
            result, elapsed = timed(cuda, functions[name])
            del result
            if i >= 0:
                samples[name].append(elapsed)
    return {k: {"raw_ms": v, **distribution(v)} for k, v in samples.items()}


def benchmark(prepared, gpu, sessions, prompt, truth, eos=None):
    candidate = prepared["model"].fusion_name
    models = {SPLIT: prepared["split"], candidate: prepared["model"]}
    inputs = prepared["samples"]

    def batch(fn):
        for args in inputs:
            fn(*args)

    runs = {SPLIT: split, candidate: prepared["run"]}
    op = paired(gpu, {k: lambda f=f: batch(f) for k, f in runs.items()}, 5, 32)
    results = {"operator_batch18_ms": op}
    if gpu:
        graphs = {}
        for name, fn in runs.items():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                batch(fn)
            graphs[name] = graph
        results["operator_graph_batch18_ms"] = paired(True, {k: g.replay for k, g in graphs.items()}, 5, 32)
    _, prefix = models[SPLIT].extend(prompt)
    words = torch.tensor(truth[:-1], device=prompt.device).view(-1, 1, 1).unbind()
    for mode in ["eager", "graph"] if gpu else ["eager"]:
        # CPU single-row calls are much slower. Retain a fixed identical prefix
        # for each pair and record the exact tested step count in the result.
        tokens = words if gpu else words[:1]
        repeats = 12
        samples = {k: [] for k in models}
        generations = {k: [] for k in models}
        for i in range(-3, repeats):
            for name in list(models) if i % 2 == 0 else reversed(models):
                model = models[name]
                model.fusion_calls.clear()
                state = prefix
                if mode == "graph":
                    decoder = sessions[name]
                    decoder.begin(prefix)
                    decoder.counts.clear()
                for step, token in enumerate(tokens):
                    if mode == "graph":
                        logits, ms = timed(True, decoder.step, token)
                    else:
                        (logits, state), ms = timed(gpu, model.extend, token, state)
                    check(logits.argmax(-1).item() == truth[step + 1], "timed step changed greedy token")
                    if i >= 0:
                        samples[name].append(ms)
                steps = len(tokens)
                if gpu:
                    # Measure the complete greedy request separately from the synchronized chain.
                    generated, elapsed = timed(
                        True, model.generate, prompt, 20, eos, decoder=decoder if mode == "graph" else None
                    )
                    check(generated == truth, "timed generation changed greedy tokens")
                    steps += len(generated) - 1
                    if i >= 0:
                        generations[name].append(elapsed)
                if mode == "graph":
                    check(decoder.counts == {"replay": steps}, "graph benchmark fell back")
                else:
                    check(model.fusion_calls == {name: steps * 18}, "unexpected model binding")
        results[mode] = {k: {"raw_ms": v, **distribution(v)} for k, v in samples.items()}
        if gpu:
            results[mode + "_generation"] = {
                k: {"raw_ms": v, **distribution(v)} for k, v in generations.items()
            }
    return results


def check_sequence(models, sessions, ids, hf, tok):
    (candidate,) = set(models) - {SPLIT}
    eos = stop_tokens(tok, models[SPLIT].c)
    reference, mixers = hf_trace(hf, ids, eos, 20)
    rows = ids.shape[1]
    truth = reference.sequences[0, rows:].tolist()
    prompt_ids = ids[0].tolist()
    states = dict.fromkeys(models)
    for m in models.values():
        m.fusion_calls.clear()
    for decoder in sessions.values():
        decoder.counts.clear()
    for i, token in enumerate(truth):
        for name, model in models.items():
            watched = {}

            def observe(site, args, result, outputs=watched):
                if site in WATCH:
                    outputs[site] = result[0]

            logits, states[name] = model.extend(ids, states[name], observe)
            same(logits[:, -1], reference.logits[i], f"{name} HF logits {i}")
            for site in WATCH:
                same(watched[site], mixers[site][i], f"{name} HF {site} {i}")
            check(logits.argmax(-1).item() == token, "token mismatch")
            if sessions:
                decoder = sessions[name]
                if i == 0:
                    decoder.begin(states[name])
                else:
                    same(decoder.step(ids), logits, "graph logits")
                    same_cache(decoder.snapshot(), states[name], "graph state")
                    for key, tensor in decoder.intermediates().items():
                        same(tensor, watched[key], "graph mixer")
        same_cache(states[candidate], states[SPLIT], "fused vs split after every step")
        ids = logits[:, -1].argmax(-1, keepdim=True)
    for name, m in models.items():
        check(m.fusion_calls == {name: (len(truth) - 1) * 18}, str(m.fusion_calls))
        if sessions:
            check(sessions[name].counts == {"replay": len(truth) - 1}, "unexpected fallback")
    for i, kind in enumerate(models[SPLIT].c.layer_types):
        layer = reference.past_key_values.layers[i]
        pair = (
            (layer.conv_states[0], layer.recurrent_states[0])
            if kind == "linear_attention"
            else (layer.keys, layer.values)
        )
        for j, expected in enumerate(pair):
            same(states[candidate].tensors[2 * i + j], expected, "final HF cache")
    print("PASS", rows, truth, tok.decode(truth, skip_special_tokens=True), flush=True)
    return {
        "rows": rows,
        "input_ids": prompt_ids,
        "tokens": truth,
        "output": tok.decode(truth, skip_special_tokens=True),
        "calls_per_variant": (len(truth) - 1) * 18,
        "graph_steps_per_variant": len(truth) - 1 if sessions else 0,
    }


def continuous(models, sessions, ids, length):
    (candidate,) = set(models) - {SPLIT}
    _, initial = models[SPLIT].extend(ids)
    states = dict.fromkeys(models, initial)
    for model in models.values():
        model.fusion_calls.clear()
    for decoder in sessions.values():
        decoder.begin(initial)
        decoder.counts.clear()
    for step in range(length):
        token = ids[:, step % ids.size(1)].reshape(1, 1)
        logits = {}
        for name, m in models.items():
            logits[name], states[name] = m.extend(token, states[name])
            if sessions:
                same(sessions[name].step(token), logits[name], "continuous graph logits")
        same(logits[SPLIT], logits[candidate], "continuous logits")
        same_cache(states[candidate], states[SPLIT], "continuous state")
        if (step + 1) % 24 == 0:
            print("verified consecutive steps", step + 1, flush=True)
    for name, m in models.items():
        check(m.fusion_calls == {name: 18 * length}, "long run used a fallback")
        if sessions:
            check(sessions[name].counts == {"replay": length}, "continuous replay count")
            same_cache(sessions[name].snapshot(), states[name], "continuous graph state")
            sessions[name].begin(initial)
            same_cache(sessions[name].snapshot(), initial, "graph reset")
    _, fresh = models[candidate].extend(ids)
    same_cache(fresh, initial, "input prefix mutated")
    return {
        "steps": length,
        "initial": initial.length,
        "final": states[candidate].length,
        "replays_per_variant": length if sessions else 0,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=96, choices=range(1, 107), metavar="1..106")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    gpu = args.device == "cuda"
    result = {
        "device": device_info() if gpu else platform.platform(),
        "model": MODEL,
        "revision": REVISION,
        "torch": torch.__version__,
        "iree": version("iree-base-compiler"),
        "threads": torch.get_num_threads(),
    }
    payload = PAYLOAD.with_suffix(".cu") if gpu else PAYLOAD
    result["candidate"] = {
        "id": FUSED,
        "baseline": SPLIT,
        "contract": CONTRACT,
        "site": SITE,
        "payload": payload.name,
        "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
        "rows": 1,
        "target": args.device,
        "steps": args.steps,
    }
    print(result, flush=True)
    original = Executor(*load(args.model, args.device))
    tok, hf = load_reference(args.model, args.device)
    prompts = [encode(tok, t, args.device) for t in PROMPTS]
    prepared, result["prepare_ms"] = timed(gpu, prepare, original, prompts[1], args.output)
    result["selection"] = prepared["record"]

    def save():
        (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    save()
    print("trial", result["selection"], flush=True)
    check(result["selection"]["selected"] == FUSED, "fused candidate rejected, see result.json")
    candidate = prepared["model"].fusion_name
    models = {SPLIT: prepared["split"], candidate: prepared["model"]}
    sessions = {}
    if gpu:
        validate_graph(prepared["run"], prepared["samples"])
        for name, m in models.items():
            decoder = sessions[name] = DecodeSession(m)
            m.fusion_calls.clear()
            for cap in decoder.buckets:
                decoder.prepare(cap)
            check(m.fusion_calls == {name: 2 * 4 * 18}, "wrong candidate during capture")
        result["capture"] = {k: v.preparation for k, v in sessions.items()}
        result["segments"] = {
            k: {cap: len(block.graphs) for cap, block in v.ready.items()} for k, v in sessions.items()
        }
    cases = result["cases"] = []
    for text, ids in zip(PROMPTS, prompts, strict=True):
        case = check_sequence(models, sessions, ids, hf, tok)
        case["prompt"] = text
        cases.append(case)
        save()
    check(sum(len(c["tokens"]) for c in cases) == 28, "greedy regression fixture changed")
    result["continuous"] = continuous(models, sessions, prompts[0], args.steps)
    save()
    print("continuous", result["continuous"], flush=True)
    result["benchmark"] = {
        "operator_warmup": 5,
        "operator_repeat": 32,
        "calls_per_batch": 18,
        "step_warmup": 3,
        "step_repeat": 12,
        "prefix_rows": prompts[1].size(1),
        "tokens_per_round": len(cases[1]["tokens"]) - 1 if gpu else 1,
    }
    result["timings"] = benchmark(
        prepared, gpu, sessions, prompts[1], cases[1]["tokens"], stop_tokens(tok, original.c)
    )
    save()
    for k, row in result["timings"].items():
        print(k, {n: (v["median"], v["p95"]) for n, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
