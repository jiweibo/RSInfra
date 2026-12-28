// Run only on the isolated silu-mul.mlir body. This changes the schedule,
// not the contract. A tile of 128 is illustrative, not a performance claim.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %fn = transform.structured.match ops{["func.func"]}
        attributes {sym_name = "silu_mul"} in %root
        : (!transform.any_op) -> !transform.any_op
    %op = transform.structured.match ops{["linalg.generic"]} in %fn
        : (!transform.any_op) -> !transform.any_op
    %tiled, %loop = transform.structured.tile_using_for %op tile_sizes [0, 128]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
