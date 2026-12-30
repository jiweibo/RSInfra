// RFC 0031. Closed interval of jointly recoverable *endpoints*. Input spans are half-open.
// The host owns every proof, the frozen input and the publication capability.
module {
  func.func @recover(%base: index, %target: index, %first: index, %last: index,
                     %same: i1, %ready: i1, %readout: i1, %can_replay: i1)
      -> (i1, i1, index) attributes {rsi.contract = "state.recover@1"} {
    %forward = arith.cmpi ule, %base, %target : index
    %left = arith.cmpi ule, %first, %target : index
    %right = arith.cmpi ule, %target, %last : index
    %range = arith.andi %left, %right : i1
    %covered = arith.andi %range, %readout : i1
    %valid = arith.andi %same, %ready : i1
    %live = arith.andi %valid, %forward : i1
    %exact = arith.andi %live, %covered : i1
    %more = arith.cmpi ult, %base, %target : index
    %yes = arith.constant true
    %missing = arith.xori %covered, %yes : i1
    %allowed = arith.andi %more, %can_replay : i1
    %retry = arith.andi %missing, %allowed : i1
    %replay = arith.andi %live, %retry : i1
    %ok = arith.ori %exact, %replay : i1
    %end = arith.select %ok, %target, %base : index
    return %exact, %replay, %end : i1, i1, index
  }
}
