// A registered, typed, single-transfer boundary for one GQA layer. No commit.
module {
  func.func @append(%q: tensor<?x28x128xbf16>, %k: tensor<?x4x128xbf16>,
      %v: tensor<?x4x128xbf16>, %splits: tensor<?xi32>, %pos: tensor<?xi64>,
      %view: !rsi.view<"g0">, %lease: !rsi.lease<"g0">)
      -> (tensor<?x3584xbf16>, !rsi.delta<"g0">)
      attributes {rsi.contract = "nn.attend_append@1"} {
    %ctx, %pending = rsi.attend_append(%q, %k, %v, %splits, %pos, %view, %lease)
        #rsi.mask<"causal"> {rsi.site = "self_attn.attend_append"}
        : (tensor<?x28x128xbf16>, tensor<?x4x128xbf16>, tensor<?x4x128xbf16>,
           tensor<?xi32>, tensor<?xi64>, !rsi.view<"g0">, !rsi.lease<"g0">)
        -> (tensor<?x3584xbf16>, !rsi.delta<"g0">)
    return %ctx, %pending : tensor<?x3584xbf16>, !rsi.delta<"g0">
  }
}
