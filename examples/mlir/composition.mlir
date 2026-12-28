// RFC 0022. Acceptance oracle only. These outputs grant no ownership.
// local means the original allocation is directly addressable under the same storage ABI.
// installed means the destination has verified a complete local image.
module {
  func.func @classify(%semantic: i1, %complete: i1, %local: i1, %installed: i1,
                      %permit: i1, %live: i1, %shape: i1, %captured: i1,
                      %address: i1, %version: i1, %resolved: i1) -> (i1, i1, i1, i1, i1)
      attributes {rsi.contract = "composition.classify@1"} {
    %valid = arith.andi %semantic, %complete : i1
    %direct = arith.andi %valid, %local : i1
    %copy = arith.xori %valid, %direct : i1
    %visible = arith.andi %valid, %installed : i1
    %writer = arith.andi %permit, %live : i1
    %write = arith.andi %visible, %writer : i1
    %image = arith.andi %shape, %captured : i1
    %bound = arith.andi %address, %version : i1
    %device = arith.andi %image, %bound : i1
    %graph = arith.andi %write, %device : i1
    %publish = arith.andi %write, %resolved : i1
    return %direct, %copy, %write, %graph, %publish : i1, i1, i1, i1, i1
  }
}
