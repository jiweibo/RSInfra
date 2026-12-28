"""Alternating, unprofiled A/B/C with the same model, tokens and MLIR bindings."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from decode_graph import DecodeSession
from executor import Executor
from generate import device_info, encode, stop_tokens
from hf_import import MODEL, REVISION, load
from reference import PROMPTS
from transformers import AutoTokenizer


def timed(function, *args, **kwargs):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    result = function(*args, **kwargs)
    torch.cuda.synchronize()
    return result, (perf_counter_ns() - start) / 1e6


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(values),
        "median": median(values),
        "p95": ordered[math.ceil(0.95 * len(values)) - 1],
        "min": ordered[0],
        "max": ordered[-1],
    }


def memory():
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
    }


def experiment(runner, sessions, tokenizer, prompt, warmup, repeat):
    ids = encode(tokenizer, prompt)
    eos = stop_tokens(tokenizer, runner.c)
    expected = runner.generate(ids, 20, eos)
    inputs = torch.tensor(expected[:-1], dtype=torch.long, device=runner.device).view(-1, 1, 1).unbind()
    if not inputs or ids.size(1) + len(inputs) > 128:
        raise ValueError("fixture must fit in the decode plan")
    _, initial = runner.extend(ids)
    results = {name: {"decode": [], "generation": [], "init": []} for name in sessions}
    orders = list(itertools.permutations(sessions))
    prefill = []
    for i in range(-warmup, repeat):
        _, ms = timed(runner.extend, ids)
        if i >= 0:
            prefill.append(ms)
        for mode in orders[i % len(orders)]:
            decoder = sessions[mode]
            if decoder is not None:
                decoder.counts.clear()
                _, setup = timed(decoder.begin, initial)
            cache = initial
            chain = []
            for token in inputs:
                if decoder is None:
                    (_, cache), step = timed(runner.extend, token, cache)
                else:
                    _, step = timed(decoder.step, token)
                chain.append(step)
            generated, elapsed = timed(runner.generate, ids, 20, eos, decoder=decoder)
            if generated != expected:
                raise AssertionError(f"{mode} did not reproduce greedy tokens")
            if decoder is not None:
                counter = "replay" if mode == "graph" else "static"
                if decoder.counts != {counter: 2 * len(inputs)}:
                    raise AssertionError(f"unexpected fallback in {mode}: {decoder.counts}")
            if i >= 0:
                results[mode]["generation"].append(elapsed)
                results[mode]["decode"].append(chain)
                if decoder is not None:
                    results[mode]["init"].append(setup)
    for name, values in results.items():
        values["decode_ms"] = distribution([step for chain in values["decode"] for step in chain])
        values["generation_ms"] = distribution(values["generation"])
        values["init_ms"] = distribution(values["init"]) if values["init"] else None
        print(ids.size(1), name, "decode", values["decode_ms"], "generation", values["generation_ms"])
    return {
        "prompt": prompt,
        "rows": ids.size(1),
        "input_ids": ids[0].tolist(),
        "tokens": expected,
        "decode_steps": len(inputs),
        "prefill": prefill,
        "prefill_ms": distribution(prefill),
        "modes": results,
        "orders": orders,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=12)
    args = parser.parse_args()
    if args.repeat < 6 or args.warmup < 1 or args.repeat % 6:
        raise ValueError("warm up first, then include complete sets of six permutations")
    info = device_info()
    print(info)
    runner = Executor(*load(args.model))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    # Load the eager libraries outside graph setup costs.
    ids = encode(tokenizer, PROMPTS[1])
    logits, initial = runner.extend(ids)
    token = logits[:, -1].argmax(-1, keepdim=True)
    expected, _ = runner.extend(token, initial)
    torch.cuda.synchronize()
    sessions = {"eager": None, "static": DecodeSession(runner, "static"), "graph": DecodeSession(runner)}
    prep = {"eager_memory_bytes": memory()}
    for mode in ("static", "graph"):
        decoder = sessions[mode]
        prep[mode] = {}
        for cap in decoder.buckets:
            torch.cuda.reset_peak_memory_stats()
            before = memory()
            bucket = decoder.prepare(cap)
            prep[mode][cap] = {
                **decoder.preparation[cap],
                "segments": len(bucket.graphs),
                "before": before,
                "after": memory(),
            }
        decoder.begin(initial)
        result, first_ms = timed(decoder.step, token)
        if not torch.equal(result, expected):
            raise AssertionError(f"{mode} first step differs from eager")
        prep[mode]["first_step_ms"] = first_ms
    print("prepare", prep)
    cases = [
        experiment(runner, sessions, tokenizer, prompt, args.warmup, args.repeat) for prompt in PROMPTS[1:]
    ]
    args.output.write_text(
        json.dumps(
            {
                "model": MODEL,
                "revision": REVISION,
                "device": info,
                "warmup": args.warmup,
                "repeat": args.repeat,
                "bindings": runner.dispatch[None][1],
                "preparation": prep,
                "cases": cases,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
