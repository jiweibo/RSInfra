// RFC 0005: functional tensor projection of the packed ABI. Only two of the
// 24 groups and the tied weight slot are shown. These imports are declarations.
// The segment -> (sequence, epoch, version) map stays with the caller.
module {
  func.func private @layers(tensor<?xi64>, tensor<?xi64>, tensor<?xi32>,
      tensor<248320x1024xbf16>, tensor<?xi64>,
      tensor<?x6144x4xbf16>, tensor<?x16x128x128xf32>,
      tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
      -> (tensor<?x1024xbf16>, tensor<?x6144x4xbf16>, tensor<?x16x128x128xf32>,
          tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
      attributes {rsi.contract = "example.packed_layers@1"}
  func.func private @head(tensor<?x1024xbf16>, tensor<248320x1024xbf16>)
      -> tensor<?x248320xbf16> attributes {rsi.contract = "example.tied_head@1"}

  func.func @extend(
      %tokens: tensor<?xi64>, %positions: tensor<?xi64>, %segments: tensor<?xi32>,
      %readouts: tensor<?xi32>,
      %embedding: tensor<248320x1024xbf16> {rsi.weight = "model.language_model.embed_tokens.weight"},
      %past_splits: tensor<?xi64>,
      %conv: tensor<?x6144x4xbf16> {rsi.state = "layer0.conv"},
      %rec: tensor<?x16x128x128xf32> {rsi.state = "layer0.recurrent"},
      %k: tensor<?x2x256xbf16> {rsi.state = "layer3.k"},
      %v: tensor<?x2x256xbf16> {rsi.state = "layer3.v"})
      -> (tensor<?x248320xbf16>,
          tensor<?x6144x4xbf16> {rsi.state = "layer0.conv", rsi.update = "replace"},
          tensor<?x16x128x128xf32> {rsi.state = "layer0.recurrent", rsi.update = "replace"},
          tensor<?x2x256xbf16> {rsi.state = "layer3.k", rsi.update = "append"},
          tensor<?x2x256xbf16> {rsi.state = "layer3.v", rsi.update = "append"})
      attributes {rsi.contract = "example.packed_extend@1"} {
    // @layers sees every valid row, and never sees %readouts.
    %hidden, %next_conv, %next_rec, %dk, %dv = func.call @layers(
        %tokens, %positions, %segments, %embedding, %past_splits, %conv, %rec, %k, %v)
        {rsi.site = "decoder"} : (tensor<?xi64>, tensor<?xi64>, tensor<?xi32>,
        tensor<248320x1024xbf16>, tensor<?xi64>, tensor<?x6144x4xbf16>,
        tensor<?x16x128x128xf32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
        -> (tensor<?x1024xbf16>, tensor<?x6144x4xbf16>, tensor<?x16x128x128xf32>,
            tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
    %selected = func.call @select(%hidden, %readouts) {rsi.site = "readout"}
        : (tensor<?x1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
    %scores = func.call @head(%selected, %embedding) {rsi.site = "lm_head"}
        : (tensor<?x1024xbf16>, tensor<248320x1024xbf16>) -> tensor<?x248320xbf16>
    return %scores, %next_conv, %next_rec, %dk, %dv : tensor<?x248320xbf16>,
        tensor<?x6144x4xbf16>, tensor<?x16x128x128xf32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>
  }

  // This closed function also runs on IREE CPU. Validate indices before dispatch.
  func.func @select(%rows: tensor<?x1024xbf16>, %readouts: tensor<?xi32>)
      -> tensor<?x1024xbf16> attributes {rsi.contract = "example.readout@1"} {
    %c0 = arith.constant 0 : index
    %r = tensor.dim %readouts, %c0 : tensor<?xi32>
    %empty = tensor.empty(%r) : tensor<?x1024xbf16>
    %selected = linalg.generic {
        indexing_maps = [affine_map<(i,j) -> (i)>, affine_map<(i,j) -> (i,j)>],
        iterator_types = ["parallel", "parallel"]
    } ins(%readouts : tensor<?xi32>) outs(%empty : tensor<?x1024xbf16>) {
    ^bb0(%id: i32, %unused: bf16):
      %row = arith.index_cast %id : i32 to index
      %col = linalg.index 1 : index
      %x = tensor.extract %rows[%row, %col] : tensor<?x1024xbf16>
      linalg.yield %x : bf16
    } -> tensor<?x1024xbf16>
    return %selected : tensor<?x1024xbf16>
  }
}
