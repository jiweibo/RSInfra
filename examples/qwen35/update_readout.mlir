// This single parallel region writes the next recurrent matrix and a weighted
// readout in one pass. Reduce the latter with the caller's original torch.sum.
#state = affine_map<(b,h,k,v) -> (b,h,k,v)>
#key = affine_map<(b,h,k,v) -> (b,h,k)>
#value = affine_map<(b,h,k,v) -> (b,h,v)>
module {
  func.func @update_readout(%d: tensor<1x16x128x128xf32>, %k: tensor<1x16x128xf32>,
      %change: tensor<1x16x128xf32>, %q: tensor<1x16x128xf32>)
      -> (tensor<1x16x128x128xf32>, tensor<1x16x128x128xf32>) {
    %a = tensor.empty() : tensor<1x16x128x128xf32>
    %b = tensor.empty() : tensor<1x16x128x128xf32>
    %next, %weighted = linalg.generic {
      indexing_maps = [#state, #key, #value, #key, #state, #state],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%d, %k, %change, %q : tensor<1x16x128x128xf32>, tensor<1x16x128xf32>,
          tensor<1x16x128xf32>, tensor<1x16x128xf32>)
      outs(%a, %b : tensor<1x16x128x128xf32>, tensor<1x16x128x128xf32>) {
    ^bb0(%prior: f32, %key: f32, %delta: f32, %query: f32, %unused0: f32, %unused1: f32):
      // Round the product before adding the prior. Plain mul + add was
      // contracted into a single FMLA by IREE 3.15 on arm64. Positive zero
      // keeps the accumulator separate. The contract compares zeros by value.
      %zero = arith.constant 0.0 : f32
      %outer = math.fma %key, %delta, %zero : f32
      %new = arith.addf %prior, %outer : f32
      %product = arith.mulf %new, %query : f32
      linalg.yield %new, %product : f32, f32
    } -> (tensor<1x16x128x128xf32>, tensor<1x16x128x128xf32>)
    return %next, %weighted : tensor<1x16x128x128xf32>, tensor<1x16x128x128xf32>
  }
}
