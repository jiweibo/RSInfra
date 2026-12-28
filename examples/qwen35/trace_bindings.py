"""Trace which CUDA kernels the six forced implementation plans actually launch."""

import json
import tempfile
from pathlib import Path

import torch
from decay_backends import BACKENDS, Candidates
from decode_graph import DecodeSession
from fusion import FUSED, SPLIT, prepare


def trace_bindings(runner, prompt, info, output, steps=3):
    with tempfile.TemporaryDirectory() as directory:
        options = Candidates(runner, prompt, Path(directory) / "decay")
        pair = prepare(runner, prompt, Path(directory) / "fusion")
        if pair["record"]["selected"] != FUSED:
            raise ValueError(pair["record"])
        plans = []
        for mode in ("eager", "graph"):
            for name in (*BACKENDS, SPLIT, FUSED):
                if name in BACKENDS:
                    model = options.bind(name, mode)
                    if model.decay["selected"] != name:
                        raise ValueError(model.decay)
                else:
                    model = pair["split" if name == SPLIT else "model"]
                decoder = DecodeSession(model) if mode == "graph" else None
                plans.append((f"rsi.binding.{mode}.{name}", model, decoder))

        logits, initial = runner.extend(prompt)
        first = logits[:, -1].argmax(-1, keepdim=True)

        def run(label, model, decoder):
            tokens, state, ids = [], initial, first
            if decoder:
                decoder.begin(state)
                decoder.counts.clear()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(label):
                for _ in range(steps):
                    if decoder:
                        logits = decoder.step(ids)
                    else:
                        logits, state = model.extend(ids, state)
                    ids = logits[:, -1].argmax(-1, keepdim=True)
                    tokens.append(ids.item())
            if decoder and decoder.counts != {"replay": steps}:
                raise AssertionError(f"unexpected fallback at {label}")
            return tokens

        expected = run("baseline", runner, None)
        for plan in plans:
            if run(*plan) != expected:
                raise AssertionError(f"warmup mismatch at {plan[0]}")
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            results = {plan[0]: run(*plan) for plan in plans}
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        if any(tokens != expected for tokens in results.values()):
            raise AssertionError("profiling changed tokens")
        output.write_text(json.dumps({"device": info, "steps": steps, "tokens": results}, indent=2) + "\n")
