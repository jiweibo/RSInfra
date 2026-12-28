"""Optional Triton dependency. Import only while building this candidate."""

import triton
import triton.language as tl


@triton.jit
def rsi_decay_triton(state, scale, output, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    x = tl.load(state + offsets)
    factor = tl.load(scale + offsets // (128 * 128))
    tl.store(output + offsets, x * factor)


def run(state, scale):
    import torch

    output = torch.empty_like(state)
    rsi_decay_triton[(1024,)](state, scale, output, 256)
    return output
