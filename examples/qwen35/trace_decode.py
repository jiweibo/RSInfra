"""Process-local NVTX capture. Warm-up and loading are outside the capture window."""

import argparse
import json
from pathlib import Path

import torch
from decode_graph import DecodeSession
from executor import Executor
from generate import device_info, encode
from hf_import import load
from reference import PROMPTS
from transformers import AutoTokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=("eager", "graph", "bindings"), default="eager")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = device_info()
    runner = Executor(*load(args.model))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    prompt = encode(tokenizer, PROMPTS[1])
    if args.mode == "bindings":
        from trace_bindings import trace_bindings

        trace_bindings(runner, prompt, info, args.output)
        return
    decoder = DecodeSession(runner) if args.mode == "graph" else None

    def generate():
        state, ids, tokens = None, prompt, []
        for step in range(args.steps + 1):
            label = "rsi.prefill" if step == 0 else f"rsi.decode.{step:02d}"
            with torch.cuda.nvtx.range(label):
                if step == 0 or decoder is None:
                    logits, state = runner.extend(ids, state, nvtx=True)
                    if decoder is not None:
                        with torch.cuda.nvtx.range("rsi.cache_init"):
                            decoder.begin(state)
                else:
                    logits = decoder.step(ids, nvtx=True)
                with torch.cuda.nvtx.range("rsi.sample"):
                    ids = logits[:, -1].argmax(-1, keepdim=True)
                    tokens.append(ids.item())
        return tokens

    for _ in range(2):
        expected = generate()
    if decoder is not None:
        decoder.counts.clear()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        generated = generate()
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    if generated != expected:
        raise AssertionError("capture changed generation")
    if decoder is not None and decoder.counts != {"replay": args.steps}:
        raise AssertionError(f"trace must have only real graph replays: {decoder.counts}")
    report = {
        "device": info,
        "mode": args.mode,
        "warmup": 2,
        "steps": args.steps,
        "rows": prompt.shape[1],
        "tokens": generated,
        "bindings": runner.dispatch[None][1],
        "replays": args.steps if decoder else 0,
    }
    print(json.dumps(report))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
