// RFC 0023. One controller, two ordered CPU ranks. Index tickets never cross processes.
// Cuts partition the named global axis in group order. The packet type describes
// the primary payload, with auxiliary tensors fixed by the operator contract.
module {
  func.func private @post(index) -> index attributes {
    rsi.contract = "plan.post@1", rsi.impl = "host.post", rsi.native}
  func.func private @wait(index) -> index attributes {
    rsi.contract = "plan.wait@1", rsi.impl = "host.wait", rsi.native}

  // Column-parallel GELU projection followed by a row-parallel projection.
  func.func @tp(%work: index) -> index attributes {
    rsi.contract = "plan.distributed@1", rsi.operator = "neox.packed.mlp@1",
    rsi.impl = "cpu.partial_mlp", rsi.target = "cpu", rsi.group = array<i64: 0, 1>,
    rsi.axis = "intermediate", rsi.cuts = array<i64: 0, 256, 512>} {
    %p = func.call @post(%work) {rsi.site = "partial", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %sum = func.call @wait(%p) {rsi.site = "all_reduce.sum", rsi.effect = "wait.exchange",
        rsi.order = 0 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x128xf32>} : (index) -> index
    %b = func.call @post(%sum) {rsi.site = "bias", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %out = func.call @wait(%b) {rsi.site = "complete", rsi.effect = "wait.host",
        rsi.order = 1 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x128xf32>} : (index) -> index
    return %out : index
  }

  // Pythia: the controller retains the first private KV deltas until the tail completes.
  func.func @pp(%work: index) -> index attributes {
    rsi.contract = "plan.distributed@1", rsi.operator = "neox.packed_extend@1",
    rsi.impl = "cpu.layer_range", rsi.target = "cpu", rsi.group = array<i64: 0, 1>,
    rsi.axis = "layer", rsi.cuts = array<i64: 0, 3, 6>} {
    %a = func.call @post(%work) {rsi.site = "first", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0>} : (index) -> index
    %bridge = func.call @wait(%a) {rsi.site = "send_recv", rsi.effect = "wait.exchange",
        rsi.order = 0 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x128xf32>} : (index) -> index
    %b = func.call @post(%bridge) {rsi.site = "last", rsi.effect = "submit.private",
        rsi.placement = array<i64: 1>} : (index) -> index
    %out = func.call @wait(%b) {rsi.site = "complete", rsi.effect = "wait.host",
        rsi.order = 1 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x?xf32>} : (index) -> index
    return %out : index
  }

  // Token owners and expert owners use the same group. The two exchanges are inverse.
  func.func @ep(%work: index) -> index attributes {
    rsi.contract = "plan.distributed@1", rsi.operator = "moe.forward@1",
    rsi.impl = "cpu.routed_experts", rsi.target = "cpu", rsi.group = array<i64: 0, 1>,
    rsi.axis = "expert", rsi.cuts = array<i64: 0, 2, 3>} {
    %p = func.call @post(%work) {rsi.site = "route", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %rows = func.call @wait(%p) {rsi.site = "all_to_allv.dispatch", rsi.effect = "wait.exchange",
        rsi.order = 0 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x4xf32>} : (index) -> index
    %e = func.call @post(%rows) {rsi.site = "experts", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %active = func.call @wait(%e) {rsi.site = "all_to_allv.return", rsi.effect = "wait.exchange",
        rsi.order = 1 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x4xf32>} : (index) -> index
    %c = func.call @post(%active) {rsi.site = "combine", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %out = func.call @wait(%c) {rsi.site = "complete", rsi.effect = "wait.host",
        rsi.order = 2 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x4xf32>} : (index) -> index
    return %out : index
  }

  // One head. The K/V packet has two lanes in that order, along dimension 1.
  func.func @cp(%work: index) -> index attributes {
    rsi.contract = "plan.distributed@1", rsi.operator = "nn.causal_context@1",
    rsi.impl = "cpu.gather_kv", rsi.target = "cpu", rsi.group = array<i64: 0, 1>,
    rsi.axis = "position", rsi.cuts = array<i64: 0, 2, 6>} {
    %p = func.call @post(%work) {rsi.site = "local_kv", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %kv = func.call @wait(%p) {rsi.site = "all_gatherv", rsi.effect = "wait.exchange",
        rsi.order = 0 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x2x4xf32>} : (index) -> index
    %q = func.call @post(%kv) {rsi.site = "causal", rsi.effect = "submit.private",
        rsi.placement = array<i64: 0, 1>} : (index) -> index
    %out = func.call @wait(%q) {rsi.site = "complete", rsi.effect = "wait.host",
        rsi.order = 1 : i64, rsi.peers = array<i64: 0, 1>, rsi.packet = tensor<?x4xf32>} : (index) -> index
    return %out : index
  }
}
