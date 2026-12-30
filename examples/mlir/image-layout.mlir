// RFC 0025. Static images only. The caller checks T=1, positive dimensions,
// exact divisibility and bounds before invoking these scalar projections.
module {
  func.func @geometry(%h: index, %w: index, %merge: index)
      -> (index, index, index) attributes {rsi.contract = "image.geometry@1"} {
    %patches = arith.muli %h, %w : index
    %rows = arith.divui %h, %merge : index
    %cols = arith.divui %w, %merge : index
    %features = arith.muli %rows, %cols : index
    %advance = arith.maxui %rows, %cols : index
    return %patches, %features, %advance : index, index, index
  }
  func.func @coordinate(%base: index, %i: index, %cols: index)
      -> (index, index, index) attributes {rsi.contract = "image.coordinate@1"} {
    %row = arith.divui %i, %cols : index
    %col = arith.remui %i, %cols : index
    %height = arith.addi %base, %row : index
    %width = arith.addi %base, %col : index
    return %base, %height, %width : index, index, index
  }
}
