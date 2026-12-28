// Reusable descriptor. Ordinals 0..5 are events. Lifetimes and byte ranges are half open.
module {
  func.func private @event(index) -> index attributes {rsi.contract = "plan.event@1"}
  func.func @plan(%start: index) -> index attributes {
    rsi.contract = "plan.step@1", rsi.target = "torch", rsi.layout = "storage.scatter@1",
    rsi.segments = array<i64: 3, 7, 11, 15, 19, 23>,
    rsi.scratch = [
      {name = "input", space = "device", offset = 0 : i64, bytes = 8192 : i64, begin = 0 : i64, end = 3 : i64},
      {name = "hidden", space = "device", offset = 8192 : i64, bytes = 8192 : i64, begin = 1 : i64, end = 4 : i64},
      {name = "staging", space = "device", offset = 0 : i64, bytes = 8192 : i64, begin = 3 : i64, end = 5 : i64}
    ]} {
    %a = func.call @event(%start) {rsi.site = "reserve", rsi.effect = "acquire.lease"} : (index) -> index
    %b = func.call @event(%a) {rsi.site = "gather", rsi.effect = "read.view"} : (index) -> index
    %c = func.call @event(%b) {rsi.site = "dispatch", rsi.effect = "produce.updates",
        rsi.bind = "decoder.layers[0].mlp", rsi.impl = "torch.mlp", rsi.symbol = "mlp",
        rsi.operator = "qwen35.packed.mlp@1"} : (index) -> index
    %d = func.call @event(%c) {rsi.site = "scatter", rsi.effect = "write.private"} : (index) -> index
    %e = func.call @event(%d) {rsi.site = "complete", rsi.effect = "wait.stream"} : (index) -> index
    %f = func.call @event(%e) {rsi.site = "resolve", rsi.effect = "consume.delta"} : (index) -> index
    return %f : index
  }
  // Decode trace specialization. No padding or masking substitution is allowed.
  func.func @guard(%t: index, %b: index, %r: index, %end: index, %stable: i1, %captured: i1,
                   %compatible: i1) -> i1 attributes {rsi.contract = "plan.guard@1"} {
    %one = arith.constant 1 : index
    %capacity = arith.constant 64 : index
    %x = arith.cmpi eq, %t, %one : index
    %y = arith.cmpi eq, %b, %one : index
    %z = arith.cmpi eq, %r, %one : index
    %fits = arith.cmpi ule, %end, %capacity : index
    %a = arith.andi %x, %y : i1
    %d = arith.andi %a, %z : i1
    %e = arith.andi %fits, %d : i1
    %f = arith.andi %e, %stable : i1
    %g = arith.andi %f, %captured : i1
    %ok = arith.andi %g, %compatible : i1
    return %ok : i1
  }
}
