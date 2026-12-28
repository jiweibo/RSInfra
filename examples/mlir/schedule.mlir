// RFC 0010. One eligible queue item. Counters count target rows and bundles of 12 KV pages.
module {
  func.func @grant(%left: index, %remaining: index, %cap: index, %free: index,
                   %tail: index, %atomic: i1, %busy: i1) -> (index, index, i1, i1)
                   attributes {rsi.contract = "schedule.grant@1"} {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : index
    %slots = arith.muli %free, %four : index
    %reserved = arith.minui %slots, %tail : index
    %room = arith.subi %slots, %reserved : index
    %want = arith.minui %left, %cap : index
    %budgeted = arith.minui %want, %remaining : index
    %fit = arith.minui %room, %budgeted : index
    %short = arith.cmpi ult, %fit, %left : index
    %blocked = arith.andi %atomic, %short : i1
    %skip = arith.ori %blocked, %busy : i1
    %q = arith.select %skip, %zero, %fit : index
    %changed = arith.addi %tail, %q : index
    %cost = arith.ceildivui %changed, %four : index
    %empty = arith.cmpi eq, %q, %zero : index
    %pages = arith.select %empty, %zero, %cost : index
    %row_limited = arith.cmpi ult, %budgeted, %left : index
    %page_limited = arith.cmpi ult, %room, %budgeted : index
    return %q, %pages, %row_limited, %page_limited : index, index, i1, i1
  }
  // A partial prefill may advance without logits. Trial needs every row for verification.
  func.func @read_count(%q: index, %left: index, %trial: i1, %requested: i1) -> index
      attributes {rsi.contract = "schedule.read_count@1"} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %last = arith.cmpi eq, %q, %left : index
    %emit = arith.andi %last, %requested : i1
    %ordinary = arith.select %emit, %one, %zero : index
    %count = arith.select %trial, %q, %ordinary : index
    return %count : index
  }
}
