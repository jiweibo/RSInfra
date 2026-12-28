// One thread per FP32 state element. Keep the three original rounding points.
// All four inputs are read-only. The caller owns two disjoint outputs.
extern "C" __global__ void rsi_update_readout(const float *__restrict__ decayed,
                                               const float *__restrict__ key,
                                               const float *__restrict__ change,
                                               const float *__restrict__ query,
                                               float *__restrict__ next,
                                               float *__restrict__ weighted) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned hk = i / 128;
  unsigned hv = (i / (128 * 128)) * 128 + i % 128;
  float outer = __fmul_rn(key[hk], change[hv]);
  float updated = __fadd_rn(decayed[i], outer);
  next[i] = updated;
  weighted[i] = __fmul_rn(updated, query[hk]);
}
