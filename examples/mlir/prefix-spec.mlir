// RFC 0012. All indices are counts except target and draft which are token IDs.
module {
  func.func @compatible(%model: i1, %weights: i1, %positions: i1, %layout: i1, %state: i1, %numeric: i1)
      -> i1 attributes {rsi.contract = "prefix.compatible@1"} {
    %a = arith.andi %model, %weights : i1
    %b = arith.andi %positions, %layout : i1
    %c = arith.andi %state, %numeric : i1
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    return %ok : i1
  }
  func.func @longer(%length: index, %matched: index, %best: index, %slots: index,
                    %identity: i1, %same_cuts: i1) -> i1 attributes {rsi.contract = "prefix.longer@1"} {
    %all = arith.constant 48 : index
    %complete = arith.cmpi eq, %slots, %all : index
    %covers = arith.cmpi eq, %length, %matched : index
    %longer = arith.cmpi ugt, %length, %best : index
    %abi = arith.andi %identity, %same_cuts : i1
    %safe = arith.andi %abi, %complete : i1
    %candidate = arith.andi %covers, %longer : i1
    %use = arith.andi %safe, %candidate : i1
    return %use : i1
  }
  // Fold from (0,true). The first failure closes acceptance for all remaining rows.
  func.func @compare(%draft: index, %target: index, %accepted: index, %open: i1)
      -> (index, i1) attributes {rsi.contract = "spec.compare@1"} {
    %one = arith.constant 1 : index
    %same = arith.cmpi eq, %draft, %target : index
    %take = arith.andi %open, %same : i1
    %inc = arith.addi %accepted, %one : index
    %count = arith.select %take, %inc, %accepted : index
    return %count, %take : index, i1
  }
  // Result is (publish terminal, replay rows, accepted end, emit next input).
  func.func @resolve(%base: index, %trial: index, %accepted: index, %cancel: i1, %can_replay: i1)
      -> (i1, index, index, i1) attributes {rsi.contract = "spec.resolve@1"} {
    %zero = arith.constant 0 : index
    %valid = arith.cmpi ule, %accepted, %trial : index
    %all = arith.cmpi eq, %trial, %accepted : index
    %empty = arith.cmpi eq, %accepted, %zero : index
    %partial = arith.cmpi ult, %accepted, %trial : index
    %terminal = arith.ori %all, %empty : i1
    %supported = arith.ori %terminal, %can_replay : i1
    %ok = arith.andi %valid, %supported : i1
    %live = arith.select %cancel, %zero, %accepted : index
    %keep = arith.select %ok, %live, %zero : index
    %end = arith.addi %base, %keep : index
    %replay = arith.select %partial, %keep, %zero : index
    %no = arith.cmpi ne, %zero, %zero : index
    %emit = arith.select %cancel, %no, %ok : i1
    %publish = arith.andi %emit, %all : i1
    return %publish, %replay, %end, %emit : i1, index, index, i1
  }
}
