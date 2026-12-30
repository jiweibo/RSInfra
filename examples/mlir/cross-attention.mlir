// RFC 0026. A single residual cross-attention head, not a Qwen layer.
// K and V are the first and last two columns of immutable [M,4] memory.
!query = tensor<?x2xf32>
!memory = tensor<?x4xf32>
!matrix = tensor<?x?xf32>
!mask = tensor<?x?xi1>
!rows = tensor<?xi64>
module {
  func.func private @scores(!query, !memory) -> !matrix
      attributes {rsi.contract = "cross.dot_scaled@1", rsi.impl = "torch.scores", rsi.native}
  func.func private @normalize(!matrix, !mask) -> !matrix
      attributes {rsi.contract = "cross.masked_softmax_zero@1", rsi.impl = "torch.normalize", rsi.native}
  func.func private @context(!matrix, !memory) -> !query
      attributes {rsi.contract = "cross.read_values@1", rsi.impl = "torch.context", rsi.native}
  func.func private @select(!query, !rows) -> !query
      attributes {rsi.contract = "cross.select@1", rsi.impl = "torch.select", rsi.native}
  func.func @cross(%q: !query {rsi.input = "queries"}, %kv: !memory {rsi.input = "read_only_memory"},
                   %allowed: !mask {rsi.input = "visible"}, %rows: !rows {rsi.input = "readouts"})
      -> (!query, !matrix) attributes {rsi.contract = "media.cross@1"} {
    %dot = func.call @scores(%q, %kv) {rsi.site = "scores"} : (!query, !memory) -> !matrix
    %p = func.call @normalize(%dot, %allowed) {rsi.site = "visible_softmax"} : (!matrix, !mask) -> !matrix
    %v = func.call @context(%p, %kv) {rsi.site = "read_memory"} : (!matrix, !memory) -> !query
    %residual = arith.addf %q, %v : !query
    %selected = func.call @select(%residual, %rows) {rsi.site = "readout"} : (!query, !rows) -> !query
    return %selected, %p : !query, !matrix
  }
}
