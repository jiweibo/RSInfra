// Structural fixture: one decoder layer, not an executable model. The private
// declarations are unresolved contracts. The two i64 arguments and the i64
// result stand in for typed state handles, never device pointers.
module @decoder_example {
  func.func private @rms_norm(tensor<?x3584xbf16>, tensor<3584xbf16>)
      -> tensor<?x3584xbf16> attributes {rsi.contract = "nn.rms_norm@1"}
  func.func private @qkv_bias_rope(tensor<?x3584xbf16>, tensor<?xi64>,
      tensor<4608x3584xbf16>, tensor<4608xbf16>)
      -> (tensor<?x28x128xbf16>, tensor<?x4x128xbf16>, tensor<?x4x128xbf16>)
      attributes {rsi.contract = "nn.qkv_bias_rope@1"}
  func.func private @attend_append(tensor<?x28x128xbf16>, tensor<?x4x128xbf16>,
      tensor<?x4x128xbf16>, tensor<?xi32>, tensor<?xi64>, i64, i64)
      -> (tensor<?x3584xbf16>, i64)
      attributes {rsi.contract = "nn.attend_append@1", rsi.mask = "causal"}
  func.func private @out_proj(tensor<?x3584xbf16>, tensor<3584x3584xbf16>)
      -> tensor<?x3584xbf16> attributes {rsi.contract = "nn.linear@1"}
  func.func private @gate_up(tensor<?x3584xbf16>, tensor<37888x3584xbf16>)
      -> tensor<?x37888xbf16> attributes {rsi.contract = "nn.linear@1"}
  func.func private @silu_mul(tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
      attributes {rsi.contract = "nn.silu_mul@1"}
  func.func private @down_proj(tensor<?x18944xbf16>, tensor<3584x18944xbf16>)
      -> tensor<?x3584xbf16> attributes {rsi.contract = "nn.linear@1"}

  // '?' in the activation leading axis denotes packed rows. The front end
  // must check row equality; MLIR's dynamic dimensions alone do not imply it.
  func.func @decoder_layer(
      %x: tensor<?x3584xbf16>, %splits: tensor<?xi32>, %pos: tensor<?xi64>,
      %view: i64, %lease: i64,
      %norm1: tensor<3584xbf16>, %wqkv: tensor<4608x3584xbf16>,
      %bqkv: tensor<4608xbf16>, %wo: tensor<3584x3584xbf16>,
      %norm2: tensor<3584xbf16>, %wgu: tensor<37888x3584xbf16>,
      %wd: tensor<3584x18944xbf16>) -> (tensor<?x3584xbf16>, i64) {
    %a = func.call @rms_norm(%x, %norm1) {rsi.site = "input_norm"}
        : (tensor<?x3584xbf16>, tensor<3584xbf16>) -> tensor<?x3584xbf16>
    %q, %k, %v = func.call @qkv_bias_rope(%a, %pos, %wqkv, %bqkv)
        : (tensor<?x3584xbf16>, tensor<?xi64>, tensor<4608x3584xbf16>,
           tensor<4608xbf16>) -> (tensor<?x28x128xbf16>, tensor<?x4x128xbf16>,
                                  tensor<?x4x128xbf16>)
    %ctx, %delta = func.call @attend_append(%q, %k, %v, %splits, %pos, %view, %lease)
        : (tensor<?x28x128xbf16>, tensor<?x4x128xbf16>, tensor<?x4x128xbf16>,
           tensor<?xi32>, tensor<?xi64>, i64, i64) -> (tensor<?x3584xbf16>, i64)
    %o = func.call @out_proj(%ctx, %wo) : (tensor<?x3584xbf16>,
        tensor<3584x3584xbf16>) -> tensor<?x3584xbf16>
    %r = arith.addf %x, %o : tensor<?x3584xbf16>
    %b = func.call @rms_norm(%r, %norm2) {rsi.site = "post_attention_norm"}
        : (tensor<?x3584xbf16>, tensor<3584xbf16>) -> tensor<?x3584xbf16>
    %gu = func.call @gate_up(%b, %wgu) : (tensor<?x3584xbf16>,
        tensor<37888x3584xbf16>) -> tensor<?x37888xbf16>
    %activated = func.call @silu_mul(%gu) {rsi.site = "mlp.gate_mul"}
        : (tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
    %down = func.call @down_proj(%activated, %wd) : (tensor<?x18944xbf16>,
        tensor<3584x18944xbf16>) -> tensor<?x3584xbf16>
    %y = arith.addf %r, %down : tensor<?x3584xbf16>
    return %y, %delta : tensor<?x3584xbf16>, i64
  }
}
