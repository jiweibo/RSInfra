# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Isolate the 11 versus 8+3 reduction change on fixed real GDN inputs."""

import argparse
import json
from pathlib import Path

import native
import torch
from executor import Executor
from generate import device_info, encode
from hf_import import load
from reference import PROMPTS
from transformers import AutoTokenizer
from verify import check
from verify_engine import compare, difference


@torch.inference_mode()
def explain(model, device):
    if device == "cuda":
        device_info()
    torch.set_num_threads(4)
    runner = Executor(*load(model, device))
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    ids = encode(tokenizer, PROMPTS[1], device)[:, :11]

    def capture(part, cache=None):
        layers = []

        def observe(site, args, result):
            if site.endswith(".linear_attention") and len(layers) < 2:
                x, window, state, wqkv, kernel, _, wa, wb, rate, bias, *_ = args
                projections = native.project_delta(runner.c, x, window, wqkv, kernel, wa, wb, rate, bias)
                layers.append((x, projections[:-1], state, result))

        logits, updated = runner.extend(part, cache, observe=observe)
        return layers, logits, updated

    whole, full, _ = capture(ids)
    left, _, saved = capture(ids[:, :8])
    right, chunked, _ = capture(ids[:, 8:], saved)
    report = {"logits": difference(full, chunked), "layers": []}
    for i, (all_rows, first, last) in enumerate(zip(whole, left, right, strict=True)):
        x, projected, initial, (output, window, final) = all_rows

        def join(a, b):
            return torch.cat((a, b), dim=1)

        compare(x, join(first[0], last[0]), "mixer input")
        compare(window, last[3][1], "window")
        for key, p, a, b in zip(
            ("q", "k", "v", "beta", "log_decay"), projected, first[1], last[1], strict=True
        ):
            compare(p, join(a, b), f"layer {i} {key}")
        # Hold projected values constant and change only the cut inside the FP32 rule.
        values, state = native.chunked(*projected, initial)
        v1, s1 = native.chunked(*(p[:, :8] for p in projected), initial)
        v2, s2 = native.chunked(*(p[:, 8:] for p in projected), s1)
        compare(state, final, "one-block matrix")
        compare(s1, first[3][2], "intermediate matrix")
        compare(s2, last[3][2], "two-block matrix")
        split = join(v1, v2)
        report["layers"].append(
            {
                "layer": i,
                "matrix": difference(state, s2),
                "fp32_readout": difference(values, split),
                "bf16_readout": difference(values.bfloat16(), split.bfloat16()),
                "mixer": difference(output, join(first[3][0], last[3][0])),
            }
        )
        if report["layers"][-1]["mixer"]["different"]:
            break
    check(report["layers"], "missing GDN observations")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(explain(args.model, args.device)))
