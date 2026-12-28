// Single, out-of-place FP32 state update. All allocation and stream ownership
// remain with PyTorch. This does not compute exp, the correction or the output.
#include <cuda_runtime.h>

extern "C" __global__ void rsi_state_decay(const float *__restrict__ state,
                                const float *__restrict__ scale,
                                float *__restrict__ output) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = __fmul_rn(state[i], scale[i / (128 * 128)]);
}
