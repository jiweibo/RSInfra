// RFC 0018. Host control flow. An index references a local message, never remote storage.
module {
  func.func private @freeze(index) -> index
      attributes {rsi.contract = "transfer.freeze@1", rsi.impl = "pd.freeze", rsi.native}
  func.func private @prepare(index) -> index
      attributes {rsi.contract = "transfer.prepare@1", rsi.impl = "pd.prepare", rsi.native}
  func.func private @grant(index) -> index
      attributes {rsi.contract = "transfer.grant@1", rsi.impl = "pd.grant", rsi.native}
  func.func private @install(index) -> index
      attributes {rsi.contract = "transfer.install@1", rsi.impl = "pd.install", rsi.native}
  func.func private @retire(index) -> index
      attributes {rsi.contract = "transfer.retire@1", rsi.impl = "pd.retire", rsi.native}

  func.func @handoff(%sequence: index) -> index attributes {
      rsi.contract = "state.transfer@1", rsi.wire = "qwen35.logical@1",
      rsi.prefill_rows = 4 : i64, rsi.prefill_order = "kv",
      rsi.decode_rows = 2 : i64, rsi.decode_order = "vk"} {
    %image = func.call @freeze(%sequence)
        {rsi.site = "freeze", rsi.placement = "prefill", rsi.effect = "freeze.writer"} : (index) -> index
    %ready = func.call @prepare(%image)
        {rsi.site = "prepare", rsi.placement = "decode", rsi.effect = "write.private"} : (index) -> index
    %permit = func.call @grant(%ready)
        {rsi.site = "grant", rsi.placement = "prefill", rsi.effect = "cede.writer"} : (index) -> index
    %ack = func.call @install(%permit)
        {rsi.site = "install", rsi.placement = "decode", rsi.effect = "publish.snapshot"} : (index) -> index
    %receipt = func.call @retire(%ack)
        {rsi.site = "retire", rsi.placement = "prefill", rsi.effect = "release.source"} : (index) -> index
    return %receipt : index
  }
}
