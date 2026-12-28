// RFC 0008. Host tickets are invocation-local table indices, never addresses or state tensors.
!ids = tensor<?xi64>
!rows = tensor<?xi32>
!frame = tuple<!ids, !ids, !rows, !rows, !ids>
!scores = tensor<?x?xbf16>
module {
  func.func private @pack(index, !rows) -> !frame
      attributes {rsi.contract = "engine.pack@1", rsi.impl = "host.pack", rsi.native}
  func.func private @acquire(index, !frame) -> index
      attributes {rsi.contract = "engine.acquire@1", rsi.impl = "host.acquire", rsi.native}
  func.func private @invoke(!frame, index) -> (!scores, index)
      attributes {rsi.contract = "engine.invoke@1", rsi.impl = "host.invoke", rsi.native,
                  rsi.entry = "extend", rsi.model = "qwen35.packed_extend@1"}
  func.func private @stage(index) -> index
      attributes {rsi.contract = "engine.stage@1", rsi.impl = "host.stage", rsi.native}
  func.func private @finish(index, !frame, !scores, index) -> index
      attributes {rsi.contract = "engine.finish@1", rsi.impl = "host.finish", rsi.native}

  func.func @step(%work: index, %rows: !rows) -> index attributes {rsi.contract = "engine.step@1"} {
    %frame = func.call @pack(%work, %rows) {rsi.site = "pack"} : (index, !rows) -> !frame
    %lease = func.call @acquire(%work, %frame) {rsi.site = "acquire"} : (index, !frame) -> index
    %scores, %writes = func.call @invoke(%frame, %lease) {rsi.site = "invoke"} : (!frame, index) -> (!scores, index)
    %ready = func.call @stage(%writes) {rsi.site = "stage"} : (index) -> index
    %result = func.call @finish(%work, %frame, %scores, %ready) {rsi.site = "finish"} : (index, !frame, !scores, index) -> index
    return %result : index
  }
}
