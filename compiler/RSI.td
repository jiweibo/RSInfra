include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def RSI_Dialect : Dialect {
  let name = "rsi";
  let cppNamespace = "::rsi";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

class RSI_State<string name, string tag> : TypeDef<RSI_Dialect, name> {
  let mnemonic = tag;
  let parameters = (ins StringRefParameter<"logical KV group">:$group);
  let assemblyFormat = "`<` $group `>`";
}
def RSI_View  : RSI_State<"View", "view">;
def RSI_Lease : RSI_State<"Lease", "lease">;
def RSI_Delta : RSI_State<"Delta", "delta">;

def RSI_Mask : AttrDef<RSI_Dialect, "Mask"> {
  let mnemonic = "mask";
  let parameters = (ins StringRefParameter<"visibility rule">:$kind);
  let assemblyFormat = "`<` $kind `>`";
  let genVerifyDecl = 1;
}

def RSI_Committed : Resource<"::rsi::CommittedKV">;
def RSI_Tentative : Resource<"::rsi::TentativeKV">;

def RSI_AttendAppend : Op<RSI_Dialect, "attend_append"> {
  let summary = "Causal GQA over committed KV and this request's visible new rows";
  let description = [{
    Q and K have already been rotated. Each row sees its own K/V and earlier
    rows of the same request. This op cannot commit, publish or cancel writes.
  }];
  let arguments = (ins RankedTensorOf<[BF16]>:$q, RankedTensorOf<[BF16]>:$k,
      RankedTensorOf<[BF16]>:$v, RankedTensorOf<[I32]>:$splits,
      RankedTensorOf<[I64]>:$positions,
      Arg<RSI_View, "read prefix", [MemRead<RSI_Committed>]>:$view,
      Arg<RSI_Lease, "stage rows", [MemWrite<RSI_Tentative>]>:$lease,
      RSI_Mask:$mask);
  let results = (outs RankedTensorOf<[BF16]>:$output, RSI_Delta:$pending);
  let assemblyFormat = [{
    `(` operands `)` $mask attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}
