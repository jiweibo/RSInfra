// RFC 0027. One candidate, a private *complete* output snapshot, and possibly
// one new group allocation. Each KV page belongs to exactly one K or V bank.
module {
  func.func @demand(%patches: index, %bytes: index, %rows: index, %slots: index,
                    %banks: index, %past: index, %page_rows: index, %resident: i1)
      -> (index, index, index, index, index) attributes {rsi.contract = "schedule.media_demand@1"} {
    %zero = arith.constant 0 : index
    %units = arith.select %resident, %zero, %patches : index
    %extra = arith.select %resident, %zero, %bytes : index
    %end = arith.addi %past, %rows : index
    %per_bank = arith.ceildivui %end, %page_rows : index
    %pages = arith.muli %per_bank, %banks : index
    return %units, %extra, %rows, %slots, %pages : index, index, index, index, index
  }

  func.func @fits(%patches: index, %bytes: index, %rows: index, %slots: index, %pages: index,
                  %p: index, %b: index, %r: index, %s: index, %k: index)
      -> (i1, i1, i1, i1, i1) attributes {rsi.contract = "schedule.media_fits@1"} {
    %a = arith.cmpi ule, %patches, %p : index
    %f = arith.cmpi ule, %bytes, %b : index
    %q = arith.cmpi ule, %rows, %r : index
    %v = arith.cmpi ule, %slots, %s : index
    %m = arith.cmpi ule, %pages, %k : index
    return %a, %f, %q, %v, %m : i1, i1, i1, i1, i1
  }

  // Caller supplies a candidate inside [first, end], including the two
  // marker-adjacent cuts. Keep each marker with its nearest merged grid row.
  func.func @boundary(%candidate: index, %first: index, %end: index, %width: index, %atomic: i1)
      -> index attributes {rsi.contract = "schedule.media_boundary@1"} {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : index
    %before = arith.subi %first, %one : index
    %last = arith.subi %end, %one : index
    %at = arith.minui %candidate, %last : index
    %offset = arith.subi %at, %first : index
    %lines = arith.divui %offset, %width : index
    %none = arith.cmpi eq, %lines, %zero : index
    %blocked = arith.ori %atomic, %none : i1
    %size = arith.muli %lines, %width : index
    %stop = arith.addi %first, %size : index
    %cut = arith.select %blocked, %before, %stop : index
    return %cut : index
  }

  // Intersect a slice [lo, hi) with one image, before packing. Empty
  // intersections have no usable indices. base counts preceding group rows.
  func.func @window(%lo: index, %hi: index, %first: index, %end: index, %base: index)
      -> (index, index, index) attributes {rsi.contract = "schedule.media_window@1"} {
    %left = arith.maxui %lo, %first : index
    %right = arith.minui %hi, %end : index
    %stop = arith.maxui %left, %right : index
    %count = arith.subi %stop, %left : index
    %offset = arith.subi %left, %first : index
    %source = arith.addi %base, %offset : index
    %local = arith.subi %left, %lo : index
    return %source, %local, %count : index, index, index
  }
}
