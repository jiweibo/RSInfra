// RFC 0029. One language/query segment. All offsets count rows.
// The host checks begin < end and bounds the sum before evaluating index arithmetic.
module {
  func.func @segment(%begin: index, %end: index, %past: index, %limit: index)
      -> (index, i1) attributes {rsi.contract = "model.segment@1"} {
    %rows = arith.subi %end, %begin : index
    %next = arith.addi %past, %rows : index
    %ok = arith.cmpi ule, %next, %limit : index
    return %next, %ok : index, i1
  }
}
