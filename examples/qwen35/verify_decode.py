"""GPU regression of graph state, cache capacity, and the independent HF reference."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from decode_graph import WATCH, DecodeSession
from executor import Executor
from generate import device_info, encode, stop_tokens
from hf_import import load
from reference import PROMPTS, load_reference
from verify import check, check_cache, diff, hf_trace


def same(a, b, what):
    if not torch.equal(a, b):
        raise AssertionError(f"{what}: {diff(a, b)}")


def same_cache(a, b, what):
    check(a.length == b.length, "length mismatch")
    for i, (x, y) in enumerate(zip(a.tensors, b.tensors, strict=True)):
        same(x, y, f"{what} layer {i // 2} state {i % 2}")


def padding_probe(block):
    """Hold Q and the valid prefix fixed, changing only the reduction length."""
    errors = []
    for q, k, v, exact in block.bridges:
        repeat = q.size(1) // k.size(1)
        scores = q @ k.repeat_interleave(repeat, 1).transpose(-1, -2) * q.size(-1) ** -0.5
        scores[..., block.valid :] = -torch.inf
        padded = scores.float().softmax(-1).to(q.dtype) @ v.repeat_interleave(repeat, 1)
        errors.append((padded.float() - exact.float()).abs().max().item())
    return errors


def boundaries(runner, ids, graph, static):
    _, initial = runner.extend(ids)
    eager = initial
    graph.begin(initial)
    static.begin(initial)
    graph.counts.clear()
    static.counts.clear()
    passed = []
    probe = None
    # Drive a fixed continuation through the last slot in both buckets and
    # into fallback. The same input token is fed to all three implementations.
    for i in range(132 - initial.length):
        token = ids[:, i % ids.size(1)].view(1, 1)
        expected, eager = runner.extend(token, eager)
        actual = graph.step(token)
        control = static.step(token)
        if i == 0:
            retained = actual
            first = actual.clone()
        if not torch.equal(expected, actual):
            print(
                "mismatch at",
                eager.length,
                "static",
                diff(control, expected),
                "graph",
                diff(actual, expected),
            )
            same_cache(graph.snapshot(), eager, "graph vs eager")
        same(actual, expected, f"graph logits at {eager.length}")
        same(control, expected, f"static logits at {eager.length}")
        if eager.length == 28:
            probe = padding_probe(graph.active)
        if eager.length in (63, 64, 65, 127, 128, 129, 132):
            same_cache(graph.snapshot(), eager, "graph boundary")
            same_cache(static.snapshot(), eager, "static boundary")
            passed.append(eager.length)
    same(retained, first, "previous logits alias current replay")
    replayed = 128 - initial.length
    check(graph.counts == {"replay": replayed, "fallback_capacity": 4}, str(graph.counts))
    check(static.counts == {"static": replayed, "fallback_capacity": 4}, str(static.counts))
    check(len(graph.ready) == 2, "expected exactly two graph buckets")
    _, fresh = runner.extend(ids)
    same_cache(initial, fresh, "capture or decode mutated prefix")
    graph.begin(initial)
    same_cache(graph.snapshot(), initial, "reset")
    try:
        graph.intermediates()
    except RuntimeError:
        pass
    else:
        raise AssertionError("reset exposed a different request's intermediates")
    try:
        graph.begin(replace(initial, owner=object()))
    except ValueError:
        pass
    else:
        raise AssertionError("foreign cache was accepted")
    # Invalid device inputs must fail before writing a slot.
    try:
        graph.step(ids)
    except ValueError:
        pass
    else:
        raise AssertionError("multi-token input was accepted")
    same_cache(graph.snapshot(), initial, "bad input mutated state")
    return {
        "matched_lengths": passed,
        "counts": dict(graph.counts),
        "initial": initial.length,
        "padded_context_max_abs_at_28": probe,
    }


def compare(runner, graph, tok, hf, prompt):
    ids = encode(tok, prompt)
    eos = stop_tokens(tok, runner.c)
    reference, mixers = hf_trace(hf, ids, eos, 20)
    truth = reference.sequences[0, ids.size(1) :].tolist()
    graph.counts.clear()
    eager, generated, errors = None, [], []
    for i, expected in enumerate(truth):
        watched = {}

        def observe(site, args, result, out=watched):
            if site in WATCH:
                out[site] = result[0]

        logits, eager = runner.extend(ids, eager, observe)
        if i == 0:
            graph.begin(eager)
            actual, observed = logits, watched
        else:
            actual, observed = graph.step(ids), graph.intermediates()
        same(actual, logits, f"eager logits {i}")
        same(actual[:, -1], reference.logits[i], f"HF logits {i}")
        for site in WATCH:
            same(observed[site], watched[site], f"eager {site} at {i}")
            same(observed[site], mixers[site][i], f"HF {site} at {i}")
        errors.append(
            {
                "position": eager.length,
                "logits": diff(actual[:, -1], reference.logits[i])["max_abs"],
                **{k: diff(observed[k], mixers[k][i])["max_abs"] for k in WATCH},
            }
        )
        ids = actual[:, -1].argmax(-1, keepdim=True)
        generated.append(ids.item())
        check(generated[-1] == expected, "token divergence")
    final = graph.snapshot()
    check_cache(runner.c, final, eager.length)
    same_cache(final, eager, "final state")
    for i, kind in enumerate(runner.c.layer_types):
        layer = reference.past_key_values.layers[i]
        pair = (
            (layer.conv_states[0], layer.recurrent_states[0])
            if kind == "linear_attention"
            else (layer.keys, layer.values)
        )
        for j, value in enumerate(pair):
            same(final.tensors[2 * i + j], value, f"HF state {i}/{j}")
    check(graph.counts == {"replay": len(truth) - 1}, f"unexpected fallback {graph.counts}")
    print("HF exact", prompt, generated, graph.counts)
    return {
        "prompt": prompt,
        "tokens": generated,
        "replays": graph.counts["replay"],
        "output": tok.decode(generated, skip_special_tokens=True),
        "errors": errors,
        "state_tensors_equal": len(final.tensors),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    info = device_info()
    print(info)
    runner = Executor(*load(args.model))
    graph, static = DecodeSession(runner), DecodeSession(runner, "static")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    long_run = boundaries(runner, encode(tokenizer, PROMPTS[0]), graph, static)
    print("capacity", long_run, "prepare", graph.preparation)
    graphs = [id(g) for bucket in graph.ready.values() for g in bucket.graphs]
    tok, hf = load_reference(args.model)
    cases = [compare(runner, graph, tok, hf, text) for text in PROMPTS]
    check(
        graphs == [id(g) for bucket in graph.ready.values() for g in bucket.graphs], "unexpected recapture"
    )
    check(sum(len(case["tokens"]) for case in cases) == 28, "fixture changed")
    record = {"device": info, "cases": cases, "long_run": long_run, "prepare": graph.preparation}
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print("PASS Graph/eager/HF exact")


if __name__ == "__main__":
    main()
