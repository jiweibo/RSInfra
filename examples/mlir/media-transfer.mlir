// RFC 0028. Consume @extent's four results at a complete prompt boundary.
// Only independent visual memory remains live. A prediction is not yet a row.
module {
  func.func @resume(%language: index, %advance: index, %memory: index,
                    %feature_bytes: index, %decoded: index) -> (index, index, index)
      attributes {rsi.contract = "media.resume@1"} {
    %zero = arith.constant 0 : index
    %keep = arith.cmpi ne, %memory, %zero : index
    %bytes = arith.select %keep, %feature_bytes, %zero : index
    %causal = arith.addi %language, %decoded : index
    %rotary = arith.addi %advance, %decoded : index
    return %causal, %rotary, %bytes : index, index, index
  }

  // Same five effects as RFC 0018. Zero page rows means no source page table.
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
      rsi.contract = "state.transfer@1", rsi.wire = "qwen35.image@1",
      rsi.prefill_rows = 0 : i64, rsi.prefill_order = "contiguous",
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
