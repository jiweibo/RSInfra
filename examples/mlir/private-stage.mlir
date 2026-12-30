// RFC 0032. A replacement and a KV append for a host-owned batch, V before K.
module {
  func.func private @write_layer0(index, tensor<?xi32>, tensor<?x48x4xbf16>, tensor<?x2x8x8xf32>) -> index
      attributes {rsi.contract = "state.replace@1", rsi.impl = "host.replace", rsi.native}
  func.func private @write_layer1(index, tensor<?xi32>, tensor<?x1x256xbf16>, tensor<?x1x256xbf16>) -> index
      attributes {rsi.contract = "state.append@1", rsi.impl = "host.append", rsi.native}
  func.func @stage_private(%batch: index, %segments: tensor<?xi32>,
      %conv: tensor<?x48x4xbf16> {rsi.state = "layer0.conv"},
      %rec: tensor<?x2x8x8xf32> {rsi.state = "layer0.recurrent"},
      %k: tensor<?x1x256xbf16> {rsi.state = "layer1.k"},
      %v: tensor<?x1x256xbf16> {rsi.state = "layer1.v"}) -> index
      attributes {rsi.contract = "plan.stage@1", rsi.bank_order = "vk"} {
    %a = func.call @write_layer0(%batch, %segments, %conv, %rec) {
        rsi.site = "layer0", rsi.effect = "write.private",
        rsi.results = array<i64: 1, 2>, rsi.banks = array<i64: -1, -1>}
        : (index, tensor<?xi32>, tensor<?x48x4xbf16>, tensor<?x2x8x8xf32>) -> index
    %b = func.call @write_layer1(%a, %segments, %k, %v) {
        rsi.site = "layer1", rsi.effect = "write.private",
        rsi.results = array<i64: 3, 4>, rsi.banks = array<i64: 1, 0>}
        : (index, tensor<?xi32>, tensor<?x1x256xbf16>, tensor<?x1x256xbf16>) -> index
    return %b : index
  }
}
