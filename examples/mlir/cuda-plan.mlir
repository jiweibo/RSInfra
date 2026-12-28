// RFC 0020. These are executable device-plan calls inside @invoke, not plan.step@1 traces.
module {
  func.func private @allocate(index) -> index attributes {rsi.contract = "graph.allocate@1", rsi.impl = "cuda.allocate", rsi.native}
  func.func private @warm(index) -> index attributes {rsi.contract = "graph.warm@1", rsi.impl = "cuda.warm", rsi.native}
  func.func private @capture(index) -> index attributes {rsi.contract = "graph.capture@1", rsi.impl = "cuda.capture", rsi.native}
  func.func private @seal(index) -> index attributes {rsi.contract = "graph.seal@1", rsi.impl = "cuda.seal", rsi.native}
  func.func private @update(index) -> index attributes {rsi.contract = "graph.update@1", rsi.impl = "cuda.update", rsi.native}
  func.func private @segment(index) -> index attributes {rsi.contract = "graph.segment@1", rsi.impl = "cuda.segment", rsi.native}
  func.func private @context(index) -> index attributes {rsi.contract = "graph.context@1", rsi.impl = "cuda.context", rsi.native}
  func.func private @record(index) -> index attributes {rsi.contract = "graph.record@1", rsi.impl = "cuda.record", rsi.native}
  func.func private @wait(index) -> index attributes {rsi.contract = "graph.wait@1", rsi.impl = "cuda.wait", rsi.native}

  func.func @prepare(%binding: index) -> index attributes {
      rsi.contract = "graph.prepare@1", rsi.capacity = 16 : i64, rsi.warmup = 3 : i64,
      rsi.page_rows = 4 : i64, rsi.bank_order = "kv"} {
    %buffers = func.call @allocate(%binding) {rsi.site = "allocate"} : (index) -> index
    %warm = func.call @warm(%buffers) {rsi.site = "warm"} : (index) -> index
    %graphs = func.call @capture(%warm) {rsi.site = "capture"} : (index) -> index
    %handle = func.call @seal(%graphs) {rsi.site = "seal"} : (index) -> index
    return %handle : index
  }

  func.func @submit(%lease: index) -> index attributes {rsi.contract = "graph.submit@1"} {
    %ready = func.call @update(%lease) {rsi.site = "update"} : (index) -> index
    %s0 = func.call @segment(%ready) {rsi.site = "segment.0"} : (index) -> index
    %c3 = func.call @context(%s0) {rsi.site = "context.3"} : (index) -> index
    %s1 = func.call @segment(%c3) {rsi.site = "segment.1"} : (index) -> index
    %c7 = func.call @context(%s1) {rsi.site = "context.7"} : (index) -> index
    %s2 = func.call @segment(%c7) {rsi.site = "segment.2"} : (index) -> index
    %c11 = func.call @context(%s2) {rsi.site = "context.11"} : (index) -> index
    %s3 = func.call @segment(%c11) {rsi.site = "segment.3"} : (index) -> index
    %c15 = func.call @context(%s3) {rsi.site = "context.15"} : (index) -> index
    %s4 = func.call @segment(%c15) {rsi.site = "segment.4"} : (index) -> index
    %c19 = func.call @context(%s4) {rsi.site = "context.19"} : (index) -> index
    %s5 = func.call @segment(%c19) {rsi.site = "segment.5"} : (index) -> index
    %c23 = func.call @context(%s5) {rsi.site = "context.23"} : (index) -> index
    %s6 = func.call @segment(%c23) {rsi.site = "segment.6"} : (index) -> index
    %done = func.call @record(%s6) {rsi.site = "record"} : (index) -> index
    %checked = func.call @wait(%done) {rsi.site = "wait"} : (index) -> index
    return %checked : index
  }
}
