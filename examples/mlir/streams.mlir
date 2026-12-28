// RFC 0017. Last result of each device call is a completion event, independent of its data ticket.
!rows = tensor<?xi32>
!frame = tuple<tensor<?xi64>, tensor<?xi64>, !rows, !rows, tensor<?xi64>>
!scores = tensor<?x?xbf16>
module {
  func.func private @pack(index, !rows) -> !frame
      attributes {rsi.contract = "engine.pack@1", rsi.impl = "host.pack", rsi.native}
  func.func private @acquire(index, !frame) -> (index, index)
      attributes {rsi.contract = "engine.acquire@2", rsi.impl = "host.acquire", rsi.native}
  func.func private @invoke(!frame, index, index) -> (!scores, index, index)
      attributes {rsi.contract = "engine.invoke@2", rsi.impl = "host.invoke", rsi.native,
                  rsi.entry = "extend", rsi.model = "qwen35.packed_extend@1"}
  func.func private @stage(index, index) -> (index, index)
      attributes {rsi.contract = "engine.stage@2", rsi.impl = "host.stage", rsi.native}
  func.func private @await(index, index) -> index
      attributes {rsi.contract = "engine.await@1", rsi.impl = "host.await", rsi.native}
  func.func private @finish(index, !frame, !scores, index) -> index
      attributes {rsi.contract = "engine.finish@1", rsi.impl = "host.finish", rsi.native}

  func.func @step(%work: index, %rows: !rows) -> index attributes {rsi.contract = "engine.streams@1"} {
    %frame = func.call @pack(%work, %rows) {rsi.site = "pack"} : (index, !rows) -> !frame
    %lease, %read = func.call @acquire(%work, %frame)
        {rsi.site = "acquire", rsi.stream = "s0", rsi.effect = "read.view"} : (index, !frame) -> (index, index)
    %scores, %writes, %done = func.call @invoke(%frame, %lease, %read)
        {rsi.site = "invoke", rsi.stream = "s1", rsi.effect = "produce.updates"} : (!frame, index, index) -> (!scores, index, index)
    %pending, %stored = func.call @stage(%writes, %done)
        {rsi.site = "stage", rsi.stream = "s0", rsi.effect = "write.private"} : (index, index) -> (index, index)
    %ready = func.call @await(%pending, %stored)
        {rsi.site = "await", rsi.effect = "wait.host"} : (index, index) -> index
    %result = func.call @finish(%work, %frame, %scores, %ready) {rsi.site = "finish"} : (index, !frame, !scores, index) -> index
    return %result : index
  }
}
