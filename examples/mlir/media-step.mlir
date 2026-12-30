// RFC 0027. Tickets are local to one synchronous round. The dispatch adapter
// runs the original image @step and returns only after its private writes and
// publication decisions are complete. The host also drains on exceptions.
module {
  func.func private @reserve(index, index, index, index, index, index) -> index
      attributes {rsi.contract = "media.reserve@1", rsi.impl = "host.reserve", rsi.native}
  func.func private @prepare(index, index) -> index
      attributes {rsi.contract = "media.prepare@1", rsi.impl = "host.prepare", rsi.native}
  func.func private @dispatch(index, index) -> index
      attributes {rsi.contract = "media.dispatch@1", rsi.impl = "host.dispatch", rsi.native}
  func.func private @retire(index, index) -> index
      attributes {rsi.contract = "media.retire@1", rsi.impl = "host.retire", rsi.native}

  func.func @round(%work: index {rsi.input = "work"}, %patches: index {rsi.input = "patches"},
                   %bytes: index {rsi.input = "feature_bytes"}, %rows: index {rsi.input = "language_rows"},
                   %slots: index {rsi.input = "state_slots"}, %pages: index {rsi.input = "kv_pages"})
      -> index attributes {rsi.contract = "engine.media_round@1"} {
    %lease = func.call @reserve(%work, %patches, %bytes, %rows, %slots, %pages)
        {rsi.site = "reserve"} : (index, index, index, index, index, index) -> index
    %prepared = func.call @prepare(%work, %lease) {rsi.site = "prepare"} : (index, index) -> index
    %done = func.call @dispatch(%prepared, %lease) {rsi.site = "dispatch"} : (index, index) -> index
    %result = func.call @retire(%done, %lease) {rsi.site = "retire"} : (index, index) -> index
    return %result : index
  }
}
