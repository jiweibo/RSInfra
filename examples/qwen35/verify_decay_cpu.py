# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Optional real-weight CPU regression. This does not validate a CUDA backend."""

import argparse
from copy import copy
from functools import partial
from pathlib import Path

import native
import torch
from decay_backends import collect_inputs, validate
from decay_ir import variants
from decay_kernels import build
from executor import Executor, lower
from generate import encode, stop_tokens
from hf_import import load
from iree.compiler import ir
from reference import PROMPTS, load_reference
from verify import hf_trace
from verify_decode import same, same_cache


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--operands", type=Path, help="optionally save local inputs for the Triton interpreter"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    runner = Executor(*load(args.model, device="cpu"))
    tok, hf = load_reference(args.model, device="cpu")
    from check import compile_cpu

    binary = compile_cpu(Path(__file__).with_name("decay.mlir").read_text())

    def iree_cpu(state, scale):
        result = binary.decay(state.numpy(), scale.numpy()).to_host()
        return torch.from_numpy(result.copy())

    implementations = {"torch": build("torch", None, {}), "iree": iree_cpu}
    models = {}
    with ir.Context(), ir.Location.unknown():
        programs = variants(runner.bound[None])
        for name, op in implementations.items():
            adapters = {
                **runner.adapters,
                "torch.project": partial(native.decode_project, runner.c),
                "torch.finish": partial(native.decode_finish, runner.c),
                name + ".decay": op,
            }
            expanded = copy(runner)
            dispatch = lower(ir.Module.parse(programs[name]), "extend", adapters)
            expanded.dispatch = {**runner.dispatch, 1: (dispatch, {})}
            models[name] = expanded
    baseline_ids = encode(tok, PROMPTS[1], device="cpu")
    inputs = collect_inputs(runner, baseline_ids, programs["torch"])
    if args.operands:
        with args.operands.open("xb") as stream:
            torch.save(inputs, stream)
    for implementation in implementations.values():
        validate(implementation, inputs)
    print("PASS CPU 18 real operands vs FP64 rounded to FP32", flush=True)
    for text in PROMPTS:
        ids = encode(tok, text, device="cpu")
        prompt_rows = ids.shape[1]
        ref, observed = hf_trace(hf, ids, stop_tokens(tok, runner.c), 20)
        tokens = ref.sequences[0, prompt_rows:].tolist()
        states = dict.fromkeys(models)
        baseline = None
        for step, expected in enumerate(tokens):
            logits, baseline = runner.extend(ids, baseline)
            same(logits[:, -1], ref.logits[step], f"CPU HF logits at {step}")
            for name, model in models.items():

                def watch(site, inputs, result, index=step, references=observed):
                    if site in references:
                        same(result[0], references[site][index], f"{site} vs HF")

                result, states[name] = model.extend(ids, states[name], watch)
                same(result, logits, f"{name} vs unexpanded logits")
                same_cache(states[name], baseline, f"{name} vs unexpanded state")
            ids = logits[:, -1].argmax(-1, keepdim=True)
            if ids.item() != expected:
                raise AssertionError("CPU token mismatch")
        print("PASS CPU", prompt_rows, tokens, tok.decode(tokens, skip_special_tokens=True), flush=True)


if __name__ == "__main__":
    main()
