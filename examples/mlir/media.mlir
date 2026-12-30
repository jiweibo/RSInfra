// RFC 0026. All ranges are half-open. The host validates positive strides,
// bounds and products before evaluation. No index is an address or a grant.
module {
  func.func private @inside(%at: index, %first: index, %end: index) -> i1 {
    %lo = arith.cmpi uge, %at, %first : index
    %hi = arith.cmpi ult, %at, %end : index
    %ok = arith.andi %lo, %hi : i1
    return %ok : i1
  }

  // For each feature, select a source row and a destination in the packed frame.
  func.func @route(%segment: index, %owner: index, %ordinal: index, %expected: index,
                   %begin: index, %end: index, %local: index, %source: index, %i: index)
      -> (index, index, i1) attributes {rsi.contract = "media.route@1"} {
    %same = arith.cmpi eq, %segment, %owner : index
    %ordered = arith.cmpi eq, %ordinal, %expected : index
    %belongs = arith.andi %same, %ordered : i1
    %src = arith.addi %source, %i : index
    %start = arith.addi %begin, %local : index
    %dst = arith.addi %start, %i : index
    %bounded = func.call @inside(%dst, %begin, %end) : (index, index, index) -> i1
    %valid = arith.andi %belongs, %bounded : i1
    return %src, %dst, %valid : index, index, i1
  }

  // Query positions are causal row numbers within the owning request.
  func.func @visible(%query_owner: index, %media_owner: index, %position: index,
                     %open: index, %close: index) -> i1 attributes {rsi.contract = "media.visible@1"} {
    %same = arith.cmpi eq, %query_owner, %media_owner : index
    %in = func.call @inside(%position, %open, %close) : (index, index, index) -> i1
    %allow = arith.andi %same, %in : i1
    return %allow : i1
  }

  // Text and control rows exclude the expanded image slots. In memory mode
  // the independent feature matrix is retained across language steps.
  func.func @extent(%text: index, %features: index, %axis_advance: index,
                    %width: index, %bytes: index, %inject: i1)
      -> (index, index, index, index) attributes {rsi.contract = "media.extent@1"} {
    %zero = arith.constant 0 : index
    %extra = arith.select %inject, %features, %zero : index
    %delta = arith.select %inject, %axis_advance, %zero : index
    %rows = arith.addi %text, %extra : index
    %rotary = arith.addi %text, %delta : index
    %memory = arith.select %inject, %zero, %features : index
    %elements = arith.muli %features, %width : index
    %size = arith.muli %elements, %bytes : index
    return %rows, %rotary, %memory, %size : index, index, index, index
  }

  // Descriptive schemas only. Neither contract selects a runnable encoder.
  func.func @later(%previous_us: index, %next_us: index)
      -> i1 attributes {rsi.contract = "media.timestamp@1"} {
    %ordered = arith.cmpi ugt, %next_us, %previous_us : index
    return %ordered : i1
  }
  func.func @video(%frames: index, %temporal_patch: index, %h: index, %w: index,
                   %merge: index) -> (index, index, index) attributes {rsi.contract = "media.video_grid@1"} {
    %groups = arith.ceildivui %frames, %temporal_patch : index
    %area = arith.muli %h, %w : index
    %patches = arith.muli %groups, %area : index
    %block = arith.muli %merge, %merge : index
    %features = arith.divui %patches, %block : index
    return %groups, %patches, %features : index, index, index
  }
  func.func @audio(%valid_samples: index, %window: index, %hop: index)
      -> index attributes {rsi.contract = "media.audio_valid@1"} {
    %one = arith.constant 1 : index
    %remaining = arith.subi %valid_samples, %window : index
    %hops = arith.divui %remaining, %hop : index
    %frames = arith.addi %hops, %one : index
    return %frames : index
  }
}
