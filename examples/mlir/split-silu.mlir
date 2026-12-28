// Decomposition is MLIR. The two calls are new binding sites. SiLU stays in
// f32 across the boundary, so the numerical profile is the same as the fused op.
module {
  func.func private @silu_f32(tensor<?x18944xbf16>) -> tensor<?x18944xf32>
      attributes {rsi.contract = "nn.silu_f32@1"}
  func.func private @mul_up(tensor<?x18944xf32>, tensor<?x18944xbf16>) -> tensor<?x18944xbf16>
      attributes {rsi.contract = "nn.mul_up@1"}

  func.func @silu_mul(%x: tensor<?x37888xbf16>) -> tensor<?x18944xbf16> {
    %c0 = arith.constant 0 : index
    %rows = tensor.dim %x, %c0 : tensor<?x37888xbf16>
    %gate = tensor.extract_slice %x[0, 0] [%rows, 18944] [1, 1]
        : tensor<?x37888xbf16> to tensor<?x18944xbf16>
    %up = tensor.extract_slice %x[0, 18944] [%rows, 18944] [1, 1]
        : tensor<?x37888xbf16> to tensor<?x18944xbf16>
    %s = func.call @silu_f32(%gate) {rsi.site = "silu"}
        : (tensor<?x18944xbf16>) -> tensor<?x18944xf32>
    %out = func.call @mul_up(%s, %up) {rsi.site = "mul"}
        : (tensor<?x18944xf32>, tensor<?x18944xbf16>) -> tensor<?x18944xbf16>
    return %out : tensor<?x18944xbf16>
  }
}
