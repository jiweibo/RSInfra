"""Single real GDN operand for an optional, process-local Nsight Compute collection."""

import sys
from pathlib import Path

import torch
from decay_backends import collect_inputs, variants
from decay_kernels import build
from executor import Executor
from generate import device_info, encode
from hf_import import load
from iree.compiler import ir
from reference import PROMPTS
from transformers import AutoTokenizer


@torch.inference_mode()
def main():
    print(device_info())
    root, output = Path(sys.argv[1]), Path(sys.argv[2])
    runner = Executor(*load(root))
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    with ir.Context(), ir.Location.unknown():
        program = variants(runner.bound[None])["torch"]
    state, scale = collect_inputs(runner, encode(tokenizer, PROMPTS[1]), program)[0]
    launch = build("cuda", output, {})
    reference = state * scale.view(1, 16, 1, 1)
    for _ in range(3):
        if not torch.equal(launch(state, scale), reference):
            raise AssertionError("incorrect CUDA result")
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        launch(state, scale)
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
