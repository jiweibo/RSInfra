"""Strict H20 differential and unprofiled, rotating per-backend Decode measurements."""

import argparse
import json
from pathlib import Path

import torch
from bench_decode import distribution, timed
from decay_backends import BACKENDS, Candidates
from decode_graph import DecodeSession
from executor import Executor
from generate import device_info, encode, stop_tokens
from hf_import import MODEL, REVISION, load
from reference import PROMPTS, load_reference
from verify import check, hf_trace
from verify_decode import WATCH, same, same_cache


def differential(model, decoder, ids, oracle, mixers):
    rows = ids.size(1)
    expected = oracle.sequences[0, rows:].tolist()
    previous = model.decay_calls.copy()
    if decoder:
        decoder.counts.clear()
    state = None
    for index, token in enumerate(expected):
        observed = {}

        def watch(site, args, result, values=observed):
            if site in WATCH:
                values[site] = result[0]

        if not decoder or index == 0:
            logits, state = model.extend(ids, state, watch)
            if decoder:
                decoder.begin(state)
        else:
            logits = decoder.step(ids)
            observed = decoder.intermediates()
        same(logits[:, -1], oracle.logits[index], f"HF logits {index}")
        for site in WATCH:
            same(observed[site], mixers[site][index], f"HF {site} at {index}")
        ids = logits[:, -1].argmax(-1, keepdim=True)
        check(ids.item() == token, "greedy token mismatch")
    if decoder:
        state = decoder.snapshot()
        check(
            decoder.counts == {"replay": len(expected) - 1}, f"unexpected graph fallback {decoder.counts}"
        )
    else:
        check(
            model.decay_calls - previous == {model.decay["selected"]: 18 * (len(expected) - 1)},
            "decay call count",
        )
    for i, kind in enumerate(model.c.layer_types):
        layer = oracle.past_key_values.layers[i]
        pair = (
            (layer.conv_states[0], layer.recurrent_states[0])
            if kind == "linear_attention"
            else (layer.keys, layer.values)
        )
        for j, tensor in enumerate(pair):
            same(state.tensors[2 * i + j], tensor, f"HF state {i}/{j}")
    return {
        "rows": rows,
        "tokens": expected,
        "exact_logits_and_mixers": len(expected),
        "exact_final_state_tensors": len(state.tensors),
        "replays": decoder.counts["replay"] if decoder else 0,
    }


def continuous(original, model, decoder, ids):
    _, primary = original.extend(ids)
    _, control = model.extend(ids)
    decoder.begin(control)
    decoder.counts.clear()
    for step in range(96):
        token = ids[:, step % ids.size(1)].reshape(1, 1)
        expected, primary = original.extend(token, primary)
        actual, control = model.extend(token, control)
        same(actual, expected, "long eager logits")
        same(decoder.step(token), expected, "long graph logits")
    same_cache(primary, control, "long eager state")
    same_cache(primary, decoder.snapshot(), "long graph state")
    check(decoder.counts == {"replay": 96}, "expected 96 actual replays")
    return dict(decoder.counts)


def benchmark(original, active, tokenizer, mode):
    ids = encode(tokenizer, PROMPTS[1])
    eos = stop_tokens(tokenizer, original.c)
    expected = original.generate(ids, 20, eos)
    inputs = torch.tensor(expected[:-1], device=ids.device).view(-1, 1, 1).unbind()
    _, prefix = original.extend(ids)
    samples = {name: {"step_ms": [], "generation_ms": []} for name in active}
    names = list(active)
    for iteration in range(-3, 12):
        offset = iteration % len(names)
        for name in names[offset:] + names[:offset]:
            model, decoder = active[name]
            if decoder:
                decoder.begin(prefix)
                decoder.counts.clear()
            before = model.decay_calls.copy()
            cache = prefix
            chain = []
            for token in inputs:
                if decoder:
                    _, ms = timed(decoder.step, token)
                else:
                    (_, cache), ms = timed(model.extend, token, cache)
                chain.append(ms)
            generated, elapsed = timed(model.generate, ids, 20, eos, decoder=decoder)
            check(generated == expected, "generation changed during timing")
            if decoder:
                check(decoder.counts == {"replay": 2 * len(inputs)}, "graph unexpectedly fell back")
            else:
                check(
                    model.decay_calls - before == {name: 36 * len(inputs)},
                    "unverified eager implementation",
                )
            if iteration >= 0:
                samples[name]["step_ms"].extend(chain)
                samples[name]["generation_ms"].append(elapsed)
    for name, row in samples.items():
        row["step"] = distribution(row["step_ms"])
        row["generation"] = distribution(row["generation_ms"])
        print(mode, name, row["step"], row["generation"], flush=True)
    return {"warmup": 3, "repeat": 12, "rows": ids.size(1), "tokens": expected, "samples": samples}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for this one run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "device": device_info(),
        "model": MODEL,
        "revision": REVISION,
        "validation": {},
        "latencies": {},
    }
    original = Executor(*load(args.model))
    tokenizer, hf = load_reference(args.model)
    prompts = [encode(tokenizer, p) for p in PROMPTS]
    oracles = [hf_trace(hf, ids, stop_tokens(tokenizer, original.c), 20) for ids in prompts]
    check(sum(len(ref.logits) for ref, _ in oracles) == 28, "reference fixture changed")
    options = Candidates(original, prompts[1], args.output)
    result.update(candidates=options.records, bindings=options.bindings, mlp=original.dispatch[None][1])

    def save():
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    save()
    for mode in ("eager", "graph"):
        active = {}
        checks = result["validation"][mode] = {}
        for name in BACKENDS:
            model = options.bind(name, mode)
            if model.decay["selected"] != name:
                checks[name] = {"rejected": model.decay["reason"]}
                continue
            try:
                decoder = DecodeSession(model) if mode == "graph" else None
                if decoder:
                    for cap in decoder.buckets:
                        decoder.prepare(cap)
                    check(
                        model.decay_calls == {name: 2 * 4 * 18}, "unexpected adapter during warmup/capture"
                    )
                cases = [
                    differential(model, decoder, ids, *oracle)
                    for ids, oracle in zip(prompts, oracles, strict=True)
                ]
                row = {"cases": cases, "calls": dict(model.decay_calls)}
                if decoder:
                    row["preparation"] = decoder.preparation
                    row["segments"] = {cap: len(bucket.graphs) for cap, bucket in decoder.ready.items()}
                    row["continuous"] = continuous(original, model, decoder, prompts[0])
                checks[name] = row
                active[name] = model, decoder
                print("PASS", mode, name, "28 tokens and states", flush=True)
            except Exception as exc:
                if name == "torch":
                    raise
                reason = f"model validation failed: {type(exc).__name__}: {exc}"
                options.records[name]["error" if mode == "eager" else "graph_error"] = reason
                if mode == "graph":
                    options.records[name]["replay_ok"] = False
                checks[name] = {"rejected": reason}
                print("REJECT", mode, name, reason, flush=True)
            save()
        auto_model = options.bind("auto", mode)
        choice = auto_model.decay
        check(choice["selected"] in active, "selection with no validated candidate")
        check(
            auto_model.bound[1] == active[choice["selected"]][0].bound[1],
            "auto selected a different MLIR binding",
        )
        auto_decoder = DecodeSession(auto_model) if mode == "graph" else None
        tokens = auto_model.generate(
            prompts[1], 20, stop_tokens(tokenizer, original.c), decoder=auto_decoder
        )
        check(tokens == oracles[1][0].sequences[0, prompts[1].size(1) :].tolist(), "auto greedy generation")
        if auto_decoder:
            check(auto_decoder.counts == {"replay": len(tokens) - 1}, "auto replay fell back")
        else:
            check(
                auto_model.decay_calls == {choice["selected"]: 18 * (len(tokens) - 1)},
                "auto eager fell back",
            )
        choice["generation"] = {
            "tokens": tokens,
            "calls": dict(auto_model.decay_calls),
            "decode": dict(auto_decoder.counts) if auto_decoder else {},
        }
        print("AUTO", choice, flush=True)
        result[mode + "_auto"] = choice
        result["latencies"][mode] = benchmark(original, active, tokenizer, mode)
        save()
    result["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
    save()


if __name__ == "__main__":
    main()
