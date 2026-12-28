// RFC 0019. Host tickets are scoped to one round. Draft and Target own different caches.
module {
  func.func private @propose(index) -> index
      attributes {rsi.contract = "spec.propose@1", rsi.impl = "host.propose", rsi.native}
  func.func private @score(index, index) -> index
      attributes {rsi.contract = "spec.score@1", rsi.impl = "host.score", rsi.native}
  func.func private @choose(index, index) -> index
      attributes {rsi.contract = "spec.choose@1", rsi.impl = "host.choose", rsi.native}
  func.func private @publish(index, index) -> index
      attributes {rsi.contract = "spec.publish@1", rsi.impl = "host.publish", rsi.native}
  func.func @speculate(%draft: index, %target: index) -> index attributes {
      rsi.contract = "spec.round@1", rsi.max_depth = 4 : i64, rsi.mask = "ancestors+self"} {
    %tree = func.call @propose(%draft) {rsi.site = "propose", rsi.effect = "draft.private"} : (index) -> index
    %rows = func.call @score(%target, %tree) {rsi.site = "score", rsi.effect = "target.branch"} : (index, index) -> index
    %choice = func.call @choose(%tree, %rows) {rsi.site = "choose", rsi.effect = "verify.prefix"} : (index, index) -> index
    %receipt = func.call @publish(%target, %choice) {rsi.site = "publish", rsi.effect = "target.commit"} : (index, index) -> index
    return %receipt : index
  }
  // p and q are nonnegative masses in the same units. draw is uniform in [0,q).
  func.func @accept(%p: index, %q: index, %draw: index) -> i1 attributes {rsi.contract = "spec.accept@1"} {
    %overlap = arith.minui %p, %q : index
    %take = arith.cmpi ult, %draw, %overlap : index
    return %take : i1
  }
  func.func @residual(%p: index, %q: index) -> index attributes {rsi.contract = "spec.residual@1"} {
    %overlap = arith.minui %p, %q : index
    %left = arith.subi %p, %overlap : index
    return %left : index
  }
  // One bit per candidate in topological order. No sibling visibility.
  func.func @visible(%ancestors: i64, %self: i64) -> i64 attributes {rsi.contract = "spec.visible@1"} {
    %mask = arith.ori %ancestors, %self : i64
    return %mask : i64
  }
}
