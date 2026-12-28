// RFC 0016. Compile separately on IREE CPU. Dimensions are O, I and the exact unpadded rank.
module {
  func.func @merge(%w: tensor<?x?xbf16>, %a: tensor<?x?xf32>, %b: tensor<?x?xf32>,
                   %scale: tensor<f32>) -> tensor<?x?xbf16>
      attributes {rsi.contract = "lora.merge@1"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    %o = tensor.dim %w, %c0 : tensor<?x?xbf16>
    %i = tensor.dim %w, %c1 : tensor<?x?xbf16>
    %buf = tensor.empty(%o, %i) : tensor<?x?xf32>
    %init = linalg.fill ins(%zero : f32) outs(%buf : tensor<?x?xf32>) -> tensor<?x?xf32>
    %ba = linalg.matmul ins(%b, %a : tensor<?x?xf32>, tensor<?x?xf32>)
                        outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
    %out = tensor.empty(%o, %i) : tensor<?x?xbf16>
    %merged = linalg.generic {
      indexing_maps = [affine_map<(m,n)->(m,n)>, affine_map<(m,n)->(m,n)>,
                       affine_map<(m,n)->()>, affine_map<(m,n)->(m,n)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%w, %ba, %scale : tensor<?x?xbf16>, tensor<?x?xf32>, tensor<f32>)
      outs(%out : tensor<?x?xbf16>) {
    ^bb0(%base: bf16, %val: f32, %s: f32, %unused: bf16):
      %f = arith.extf %base : bf16 to f32
      %d = arith.mulf %val, %s : f32
      %r = arith.addf %f, %d : f32
      %y = arith.truncf %r : f32 to bf16
      linalg.yield %y : bf16
    } -> tensor<?x?xbf16>
    return %merged : tensor<?x?xbf16>
  }
}
