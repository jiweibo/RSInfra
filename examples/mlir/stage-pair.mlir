// RFC 0007. Single-group test. The generated @stage checks all 24 pairs.
module {
  func.func @one(%segments: tensor<?xi32>,
      %k: tensor<?x2x256xbf16> {rsi.state = "layer3.k"},
      %v: tensor<?x2x256xbf16> {rsi.state = "layer3.v"},
      %view: !rsi.view<"layer3">, %lease: !rsi.lease<"layer3">)
      -> !rsi.delta<"layer3"> attributes {rsi.contract = "state.pair@1"} {
    %d = rsi.stage_pair(%segments, %k, %v, %view, %lease) #rsi.update<"append">
        as (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>,
           !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
    return %d : !rsi.delta<"layer3">
  }
}
