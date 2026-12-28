"""H20 integration test. Compare real cached generation, intermediates, and full-prefix replay."""

import argparse
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import native
import torch
from executor import Executor
from generate import device_info, encode, stop_tokens
from hf_import import FILES, MODEL, REVISION, load
from reference import PROMPTS, load_reference
from torch.nn import functional as F

SITES = ("decoder.layers[0].linear_attention", "decoder.layers[3].full_attention")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def diff(actual, reference):
    check(actual.shape == reference.shape, f"shape mismatch {actual.shape} vs {reference.shape}")
    a, b = actual.flatten().float(), reference.flatten().float()
    e = (a - b).abs()
    check(torch.isfinite(e).all().item(), "nonfinite output")
    return {
        "max_abs": e.amax().item(),
        "mean_abs": e.mean().item(),
        "cosine": F.cosine_similarity(a, b, dim=0).item(),
        "relative_l2": (e.norm() / b.norm()).item(),
    }


def hf_trace(hf, ids, eos, count):
    observed = {name: [] for name in SITES}
    layers = hf.model.language_model.layers
    hooks = [
        layers[0].linear_attn.register_forward_hook(lambda m, x, y: observed[SITES[0]].append(y)),
        layers[3].self_attn.register_forward_hook(lambda m, x, y: observed[SITES[1]].append(y[0])),
    ]
    try:
        result = hf.generate(
            ids,
            max_new_tokens=count,
            use_cache=True,
            do_sample=False,
            num_beams=1,
            eos_token_id=sorted(eos),
            return_dict_in_generate=True,
            output_logits=True,
        )
    finally:
        for hook in hooks:
            hook.remove()
    return result, observed


def check_cache(c, cache, length):
    check(cache.length == length and len(cache.tensors) == 2 * c.num_hidden_layers, "bad cache length")
    for i, kind in enumerate(c.layer_types):
        a, b = cache.tensors[2 * i : 2 * i + 2]
        if kind == "linear_attention":
            check(
                a.shape == (1, c.conv_width, c.linear_conv_kernel_dim) and a.dtype == torch.bfloat16,
                f"bad convolution history {i}",
            )
            check(
                b.shape == (1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim)
                and b.dtype == torch.float32,
                f"bad recurrent state {i}",
            )
        else:
            check(
                a.shape == b.shape == (1, c.num_key_value_heads, length, c.head_dim)
                and a.dtype == b.dtype == torch.bfloat16,
                f"bad KV {i}",
            )


def time_calls(runner, ids, cache=None, warmup=2, repeat=6):
    # Both paths share the exact same immutable prefix. Alternate A/B order.
    samples = {"baseline": [], "selected": []}
    for i in range(-warmup, repeat):
        for key in tuple(samples) if i % 2 == 0 else tuple(reversed(samples)):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            runner.extend(ids, cache, baseline=key == "baseline")
            torch.cuda.synchronize()
            if i >= 0:
                samples[key].append((perf_counter_ns() - start) / 1e6)
    return {
        "warmup": warmup,
        "samples_ms": samples,
        "median_ms": {k: median(v) for k, v in samples.items()},
    }


def compare(runner, hf, tok, prompt, count):
    ids = encode(tok, prompt)
    eos = stop_tokens(tok, runner.c)
    rows = ids.size(1)
    print("prefill rows", rows, prompt)
    initial, saved = runner.calibrate(ids)
    first = initial[:, -1].argmax(-1, keepdim=True)
    if 1 not in runner.dispatch:
        runner.calibrate(first, saved)
    oracle, intermediate = hf_trace(hf, ids, eos, count)
    truth = oracle.sequences[0, rows:].tolist()
    check(len(truth) >= 3, "need prefill and multiple decode steps")
    runner.calls.clear()
    current, cache, prefix = ids, None, ids
    tokens, steps = [], []
    sequential = None
    for step, expected in enumerate(truth):
        observed = {}

        def observe(site, args, result, captured=observed):
            if site in SITES:
                captured[site] = result[0]
                if site == SITES[0] and args[0].size(1) > 1:
                    captured["sequential"] = native.delta(runner.c, *args, prefill=native.recurrent)[0]

        logits, cache = runner.extend(current, cache, observe)
        check_cache(runner.c, cache, prefix.size(1))
        token = logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        record = {site: diff(observed[site], intermediate[site][step]) for site in SITES}
        record["logits"] = diff(logits[:, -1], oracle.logits[step])
        if not step:
            sequential = diff(observed["sequential"], intermediate[SITES[0]][0])
        if step:
            full, _ = runner.extend(prefix, baseline=True)
            hf_full = hf(input_ids=prefix, use_cache=False, logits_to_keep=1).logits
            record["recompute_vs_hf_full"] = diff(full, hf_full)
            record["recompute"] = diff(logits, full)
            record["full_token"] = full[:, -1].argmax(-1).item()
        record.update(position=cache.length, token=tokens[-1], hf_token=expected)
        steps.append(record)
        if step in (0, 1) or tokens[-1] != expected:
            print("step", step, json.dumps(record))
        check(tokens[-1] == expected, f"greedy divergence at step {step}, {tokens} vs {truth}")
        if tokens[-1] in eos:
            break
        current = token
        prefix = torch.cat((prefix, token), dim=-1)
    check(tokens == truth, "stop condition mismatch")
    cache_errors = {}
    for i, kind in enumerate(runner.c.layer_types):
        layer = oracle.past_key_values.layers[i]
        reference = (
            (layer.conv_states[0], layer.recurrent_states[0])
            if kind == "linear_attention"
            else (layer.keys, layer.values)
        )
        cache_errors[i] = [
            diff(x, y) for x, y in zip(cache.tensors[2 * i : 2 * i + 2], reference, strict=True)
        ]
    print(
        "layer0 sequential prefill vs HF",
        sequential,
        "worst state cosine",
        min(item["cosine"] for layer in cache_errors.values() for item in layer),
    )
    calls = [
        {"rows": p, "site": site, "binding": name, "count": n}
        for (p, site, name), n in runner.calls.items()
        if p in (1, rows)
    ]
    check(sum(r["count"] for r in calls) == len(tokens) * runner.c.num_hidden_layers, "missing bound calls")
    for entry in calls:
        check(runner.metrics[entry["rows"]][entry["site"]]["selected"] == entry["binding"], "binding drift")
    # Replay a multi-token suffix from private state. A new request cannot see that state.
    cut = rows // 2
    _, partial = runner.extend(ids[:, :cut])
    chunked, chunk_cache = runner.extend(ids[:, cut:], partial)
    check_cache(runner.c, chunk_cache, rows)
    check_cache(runner.c, partial, cut)
    split = diff(chunked, initial)
    check(torch.equal(chunked.argmax(-1), initial.argmax(-1)), "chunked top token changed")
    hf_partial = hf(input_ids=ids[:, :cut], use_cache=True, logits_to_keep=1)
    hf_chunked = hf(
        input_ids=ids[:, cut:], past_key_values=hf_partial.past_key_values, use_cache=True, logits_to_keep=1
    ).logits
    split_hf = diff(chunked, hf_chunked)
    reset, reset_cache = runner.extend(ids)
    check(torch.equal(reset, initial), "reset or candidate drift")
    check(
        all(torch.equal(a, b) for a, b in zip(saved.tensors, reset_cache.tensors, strict=True)),
        "request isolation or state mismatch",
    )
    output = tok.decode(tokens, skip_special_tokens=True)
    print("greedy", tokens, output, "chunked", split)
    print("MLP bindings", Counter(r["binding"] for r in calls))
    times = {"prefill": time_calls(runner, ids), "decode": time_calls(runner, first, saved)}
    print("synchronized wall ms", {k: v["median_ms"] for k, v in times.items()})
    return {
        "prompt": prompt,
        "input_ids": ids[0].tolist(),
        "tokens": tokens,
        "hf_tokens": truth,
        "output": output,
        "steps": steps,
        "chunked": split,
        "chunked_vs_hf": split_hf,
        "calls": calls,
        "times": times,
        "cache": cache_errors,
        "layer0_sequential_prefill": sequential,
    }


def validate(cases):
    def equivalent_paths(error):
        return error["cosine"] >= 0.999 and error["max_abs"] <= 0.5 and error["relative_l2"] <= 0.04

    for case in cases:
        # Same tiling and precision on this pinned stack must match the oracle exactly.
        for i, row in enumerate(case["steps"]):
            for key in (*SITES, "logits"):
                check(row[key]["max_abs"] == 0, f"{key} mismatch at {i}: {row[key]}")
            if i:
                check(row["full_token"] == row["token"], f"full-prefix token mismatch at {i}")
                check(row["recompute_vs_hf_full"]["max_abs"] == 0, f"HF full-prefix mismatch at {i}")
                check(equivalent_paths(row["recompute"]), f"full-prefix error at {i}: {row['recompute']}")
        check(equivalent_paths(case["chunked"]), "chunked prefill mismatch")
        check(case["chunked_vs_hf"]["max_abs"] == 0, f"HF chunk mismatch: {case['chunked_vs_hf']}")
        for layer in case["cache"].values():
            for state in layer:
                check(state["max_abs"] == 0, f"incorrect cached values: {state}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = {
        "device": device_info(),
        "model": MODEL,
        "revision": REVISION,
        "files": FILES,
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ("transformers", "tokenizers", "safetensors", "iree-base-compiler")
        },
    }
    print(meta)
    runner = Executor(*load(args.model))
    print("imported", len(runner.params), "text tensors", Counter(runner.c.layer_types))
    tok, hf = load_reference(args.model)
    cases = [compare(runner, hf, tok, text, 20) for text in PROMPTS]
    meta.update(
        cases=cases,
        peak_mib=torch.cuda.max_memory_allocated() >> 20,
        mlp_warmup=3,
        mlp_repeat=9,
        mlp=runner.metrics,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    (args.output / "model.mlir").write_text(runner.program)
    for rows, text in runner.bound.items():
        (args.output / f"bound-{rows or 'fallback'}.mlir").write_text(text)
    validate(cases)
    print("PASS H20 HF differential, cache replay, reset and measured dispatch, peak MiB", meta["peak_mib"])


if __name__ == "__main__":
    main()
