// A tensor-level implementation of the @silu_mul declaration in decoder-layer.
// Input row = [gate | up]. This example rounds once at the output, not after
// SiLU; a contract requiring a BF16 intermediate needs a different body.
#id = affine_map<(row, col) -> (row, col)>
module {
  func.func @silu_mul(%x: tensor<?x37888xbf16>) -> tensor<?x18944xbf16> {
    %c0 = arith.constant 0 : index
    %rows = tensor.dim %x, %c0 : tensor<?x37888xbf16>
    %gate = tensor.extract_slice %x[0, 0] [%rows, 18944] [1, 1]
        : tensor<?x37888xbf16> to tensor<?x18944xbf16>
    %up = tensor.extract_slice %x[0, 18944] [%rows, 18944] [1, 1]
        : tensor<?x37888xbf16> to tensor<?x18944xbf16>
    %init = tensor.empty(%rows) : tensor<?x18944xbf16>
    %out = linalg.generic {
        indexing_maps = [#id, #id, #id],
        iterator_types = ["parallel", "parallel"]
    } ins(%gate, %up : tensor<?x18944xbf16>, tensor<?x18944xbf16>)
      outs(%init : tensor<?x18944xbf16>) {
    ^bb0(%g: bf16, %u: bf16, %unused: bf16):
      %gf = arith.extf %g : bf16 to f32
      %uf = arith.extf %u : bf16 to f32
      %one = arith.constant 1.0 : f32
      %neg = arith.negf %gf : f32
      %exp = math.exp %neg : f32
      %den = arith.addf %one, %exp : f32
      %silu = arith.divf %gf, %den : f32
      %mul = arith.mulf %silu, %uf : f32
      %result = arith.truncf %mul : f32 to bf16
      linalg.yield %result : bf16
    } -> tensor<?x18944xbf16>
    return %out : tensor<?x18944xbf16>
  }
}
