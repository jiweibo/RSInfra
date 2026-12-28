// RFC 0021. T valid rows, three experts, two unique assignments per row.
!x = tensor<?x4xf32>
!ids = tensor<?x2xi64>
!mass = tensor<?x2xf32>
!gate = tensor<3x4xf32>
!offsets = tensor<4xi64>
!order = tensor<?xi64>
!up = tensor<3x6x4xf32>
!down = tensor<3x4x6xf32>
module {
  func.func private @route(!x, !gate) -> (!ids, !mass)
      attributes {rsi.contract = "moe.stable_top2@1", rsi.impl = "torch.route", rsi.native}
  func.func private @partition(!x, !ids) -> (!x, !offsets, !order)
      attributes {rsi.contract = "moe.partition@1", rsi.impl = "torch.partition", rsi.native}
  func.func private @experts(!x, !offsets, !up, !down) -> !x
      attributes {rsi.contract = "moe.gelu@1", rsi.impl = "torch.experts", rsi.native}
  func.func private @combine(!x, !order, !mass) -> !x
      attributes {rsi.contract = "moe.combine@1", rsi.impl = "torch.combine", rsi.native}

  func.func @moe(%x: !x, %router: !gate {rsi.weight = "router.weight"},
                 %up: !up {rsi.weight = "experts.up"}, %down: !down {rsi.weight = "experts.down"})
      -> (!x, !ids, !mass, !offsets, !order) attributes {rsi.contract = "moe.forward@1"} {
    %id, %mass = func.call @route(%x, %router) {rsi.site = "route"} : (!x, !gate) -> (!ids, !mass)
    %batch, %splits, %order = func.call @partition(%x, %id) {rsi.site = "partition"}
        : (!x, !ids) -> (!x, !offsets, !order)
    %active = func.call @experts(%batch, %splits, %up, %down) {rsi.site = "experts"}
        : (!x, !offsets, !up, !down) -> !x
    %result = func.call @combine(%active, %order, %mass) {rsi.site = "combine"}
        : (!x, !order, !mass) -> !x
    return %result, %id, %mass, %splits, %order : !x, !ids, !mass, !offsets, !order
  }
}
