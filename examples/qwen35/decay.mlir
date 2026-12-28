// One FP32 multiplication per element. Scale is already exp(log_decay).
#state = affine_map<(b, h, k, v) -> (b, h, k, v)>
#head = affine_map<(b, h, k, v) -> (h)>
module {
  func.func @decay(%state: tensor<1x16x128x128xf32>, %scale: tensor<16xf32>)
      -> tensor<1x16x128x128xf32> {
    %empty = tensor.empty() : tensor<1x16x128x128xf32>
    %out = linalg.generic {
      indexing_maps = [#state, #head, #state],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%state, %scale : tensor<1x16x128x128xf32>, tensor<16xf32>)
      outs(%empty : tensor<1x16x128x128xf32>) {
    ^bb0(%x: f32, %s: f32, %unused: f32):
      %result = arith.mulf %x, %s : f32
      linalg.yield %result : f32
    } -> tensor<1x16x128x128xf32>
    return %out : tensor<1x16x128x128xf32>
  }
}
