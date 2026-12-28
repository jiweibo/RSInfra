# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Run a bounded greedy schedule. A second prompt arrives on the first decode step."""

import argparse
import json
from pathlib import Path

import torch
from engine_ir import PROGRAM, Engine, Work
from generate import device_info, encode, stop_tokens
from hf_import import load
from packed_model import PackedModel
from transformers import AutoTokenizer


def generate(engine, prompts, limit, chunk, stop):
    if not 1 <= len(prompts) <= 2 or limit < 1 or chunk < 1 or any(not p for p in prompts):
        raise ValueError("expected one or two prompts and positive limits")
    if any(len(p) + limit - 1 > engine.model.c.max_position_embeddings for p in prompts):
        raise ValueError("context limit")
    emitted = {}
    active = {}
    for i, prompt in enumerate(prompts):
        name = str(i)
        engine.store.open(name)
        emitted[name] = []
        active[name] = tuple(prompt)
    while active:
        work, readouts = [], []
        end = 0
        for name, remaining in active.items():
            if name == "1" and not emitted["0"]:
                continue
            ids = remaining[:chunk]
            work.append(Work(engine.store.view(name), ids))
            end += len(ids)
            if len(ids) == len(remaining):
                readouts.append(end - 1)
        outputs = engine.step(work, readouts)
        if len(outputs) != len(work):
            raise RuntimeError("the selected step did not publish all requested sequences")
        for item in work:
            name = item.view.seq
            tail = active[name][len(item.tokens) :]
            if tail:
                active[name] = tail
                continue
            token = outputs[name][0].argmax().item()
            emitted[name].append(token)
            if token in stop or len(emitted[name]) == limit:
                del active[name]
            else:
                active[name] = (token,)
    return emitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--program", type=Path, default=PROGRAM)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == "cuda":
        device_info()
    model = PackedModel(*load(args.model, args.device))
    engine = Engine(model, args.program.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    inputs = [encode(tokenizer, p, "cpu")[0].tolist() for p in args.prompt]
    results = generate(engine, inputs, args.limit, args.chunk, stop_tokens(tokenizer, model.c))
    print(
        json.dumps(
            {
                "model": model.digest,
                "engine": engine.digest,
                "calls": model.calls,
                "segments": [r["frame"]["segments"] for r in engine.history],
                "tokens": results,
                "text": [tokenizer.decode(ids, skip_special_tokens=True) for ids in results.values()],
            },
            ensure_ascii=False,
        )
    )
