#id = affine_map<(row, col) -> (row, col)>
module {
  func.func @silu_f32(%gate: tensor<?x18944xbf16>) -> tensor<?x18944xf32> {
    %c0 = arith.constant 0 : index
    %rows = tensor.dim %gate, %c0 : tensor<?x18944xbf16>
    %init = tensor.empty(%rows) : tensor<?x18944xf32>
    %out = linalg.generic {
        indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]
    } ins(%gate : tensor<?x18944xbf16>) outs(%init : tensor<?x18944xf32>) {
    ^bb0(%g: bf16, %unused: f32):
      %gf = arith.extf %g : bf16 to f32
      %one = arith.constant 1.0 : f32
      %neg = arith.negf %gf : f32
      %exp = math.exp %neg : f32
      %den = arith.addf %one, %exp : f32
      %silu = arith.divf %gf, %den : f32
      linalg.yield %silu : f32
    } -> tensor<?x18944xf32>
    return %out : tensor<?x18944xf32>
  }

  func.func @mul_up(%s: tensor<?x18944xf32>, %up: tensor<?x18944xbf16>) -> tensor<?x18944xbf16> {
    %c0 = arith.constant 0 : index
    %rows = tensor.dim %up, %c0 : tensor<?x18944xbf16>
    %init = tensor.empty(%rows) : tensor<?x18944xbf16>
    %out = linalg.generic {
        indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]
    } ins(%s, %up : tensor<?x18944xf32>, tensor<?x18944xbf16>)
      outs(%init : tensor<?x18944xbf16>) {
    ^bb0(%a: f32, %u: bf16, %unused: bf16):
      %uf = arith.extf %u : bf16 to f32
      %mul = arith.mulf %a, %uf : f32
      %result = arith.truncf %mul : f32 to bf16
      linalg.yield %result : bf16
    } -> tensor<?x18944xbf16>
    return %out : tensor<?x18944xbf16>
  }
}
