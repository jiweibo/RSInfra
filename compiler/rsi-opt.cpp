// Standalone, registered MLIR dialect. No IREE objects are linked into rsi-opt.
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace rsi {
struct CommittedState : SideEffects::Resource::Base<CommittedState> {
  StringRef getName() final { return "rsi.committed_state"; }
};
struct TentativeState : SideEffects::Resource::Base<TentativeState> {
  StringRef getName() final { return "rsi.tentative_state"; }
};
} // namespace rsi

#include "RSIDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "RSITypes.h.inc"
#define GET_ATTRDEF_CLASSES
#include "RSIAttrs.h.inc"
#define GET_OP_CLASSES
#include "RSIOps.h.inc"

#include "RSIDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "RSITypes.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "RSIAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "RSIOps.cpp.inc"

namespace rsi {
void RSIDialect::initialize() {
  addTypes<ViewType, LeaseType, DeltaType>();
  addAttributes<MaskAttr, UpdateAttr>();
  addOperations<AttendAppend, StagePair>();
}

LogicalResult MaskAttr::verify(function_ref<InFlightDiagnostic()> error,
                               StringRef kind) {
  if (kind != "causal")
    return error() << "only causal attention is supported";
  return success();
}

LogicalResult AttendAppend::verify() {
  StringRef group = getView().getType().getGroup();
  if (group.empty() || getLease().getType().getGroup() != group ||
      getPending().getType().getGroup() != group)
    return emitOpError("expected a shared non-empty KV group");
  auto q = getQ().getType(), k = getK().getType(), v = getV().getType();
  auto out = getOutput().getType(), pos = getPositions().getType();
  if (q.getRank() != 3 || k.getRank() != 3 || k != v || out.getRank() != 2 ||
      pos.getRank() != 1 || getSplits().getType().getRank() != 1)
    return emitOpError(
        "expected Q/K/V rank 3, K=V, context rank 2 and vector indices");
  int64_t rows = q.getDimSize(0), heads = q.getDimSize(1),
          dim = q.getDimSize(2);
  int64_t kvHeads = k.getDimSize(1);
  if (heads <= 0 || kvHeads <= 0 || dim <= 0 || heads % kvHeads ||
      k.getDimSize(2) != dim || out.getDimSize(1) <= 0 ||
      out.getDimSize(1) % dim || out.getDimSize(1) / dim != heads)
    return emitOpError("invalid GQA head mapping or output width");
  if (k.getDimSize(0) != rows || pos.getDimSize(0) != rows ||
      out.getDimSize(0) != rows)
    return emitOpError("inconsistent row dimensions");
  return success();
}

LogicalResult UpdateAttr::verify(function_ref<InFlightDiagnostic()> error,
                                 StringRef kind) {
  if (kind != "append" && kind != "replace")
    return error() << "expected append or replace";
  return success();
}

LogicalResult StagePair::verify() {
  StringRef group = getView().getType().getGroup();
  if (group.empty() || group != getLease().getType().getGroup() ||
      group != getPending().getType().getGroup())
    return emitOpError("mismatched state groups");
  auto vector = getSegments().getType();
  if (vector.getRank() != 1 || !vector.isDynamicDim(0))
    return emitOpError("expected dynamic segment vector");
  auto x = getFirst().getType(), y = getSecond().getType();
  auto tail = [](RankedTensorType t, ArrayRef<int64_t> shape) {
    return t.getRank() > 0 && t.isDynamicDim(0) &&
           t.getShape().drop_front() == shape;
  };
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  auto contract = fn ? fn->getAttrOfType<StringAttr>("rsi.contract") : StringAttr();
  bool packed = contract && contract.getValue() == "state.packed@1";
  auto positiveTail = [](RankedTensorType t, int64_t rank) {
    return t.getRank() == rank && t.isDynamicDim(0) &&
           llvm::all_of(t.getShape().drop_front(), [](int64_t n) { return n > 0; });
  };
  if (getUpdate().getKind() == "append") {
    if (x != y || !positiveTail(x, 3))
      return emitOpError("expected a packed KV pair");
  } else if (!x.getElementType().isBF16() || !y.getElementType().isF32() ||
             (packed ? !positiveTail(x, 3) || !positiveTail(y, 4)
                     : !tail(x, {6144, 4}) || !tail(y, {16, 128, 128}))) {
    return emitOpError("expected a GDN window and FP32 recurrence");
  }
  return success();
}

template <typename Op> static LogicalResult verifyEffects(Op op) {
  SmallVector<MemoryEffects::EffectInstance> effects;
  cast<MemoryEffectOpInterface>(op.getOperation()).getEffects(effects);
  auto has = [&](MemoryEffects::Effect *effect, SideEffects::Resource *resource,
                 Value value) {
    return llvm::any_of(effects, [&](const auto &entry) {
      return entry.getEffect() == effect && entry.getResource() == resource &&
             entry.getValue() == value;
    });
  };
  if (effects.size() != 2 ||
      !has(MemoryEffects::Read::get(), CommittedState::get(), op.getView()) ||
      !has(MemoryEffects::Write::get(), TentativeState::get(), op.getLease()))
    return op.emitOpError("incorrect committed read or tentative write");
  return success();
}

// One ordered use of each pair. No casts, hidden consumers, or extra writes.
static LogicalResult verifyStage(func::FuncOp fn, StringRef contract) {
  bool qwen = contract == "qwen35.stage@1", dense = contract == "state.kv@1";
  auto dimension = [&](StringRef key) -> int64_t {
    auto a = fn->getAttrOfType<IntegerAttr>(key);
    return a && a.getType().isInteger(64) ? a.getInt() : -1;
  };
  // The legacy Qwen contract keeps its exact checkpoint constraints.
  bool packed = contract == "state.packed@1";
  unsigned count = (dense || packed) ? fn.getNumResults() : qwen ? 24 : 1;
  if (packed && (!count || dimension("rsi.layers") != count || fn.getName() != "stage"))
    return fn.emitError("invalid packed state signature");
  if (dense && (!count || dimension("rsi.layers") != count ||
                dimension("rsi.heads") <= 0 || dimension("rsi.width") <= 0))
    return fn.emitError("invalid KV dimensions");
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 1 + 4 * count ||
      fn.getNumResults() != count)
    return fn.emitError("incomplete state signature");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret)
    return fn.emitError("expected direct state return");
  auto it = fn.front().begin();
  for (unsigned i = 0; i < count; ++i) {
    auto op = dyn_cast<StagePair>(&*it);
    if (!op)
      return fn.emitError("expected one stage_pair per group");
    ++it;
    StringRef group = op.getView().getType().getGroup();
    bool kv = op.getUpdate().getKind() == "append";
    auto first = op.getFirst().getType();
    if (packed) {
      if (group != "layer" + std::to_string(i) || !first.getElementType().isBF16())
        return op.emitOpError("unexpected packed state group or dtype");
    } else if (dense) {
      if (!kv || group != "layer" + std::to_string(i) || !first.getElementType().isF32() ||
          first.getDimSize(1) != dimension("rsi.heads") || first.getDimSize(2) != dimension("rsi.width"))
        return op.emitOpError("unexpected KV group or layout");
    } else {
      if (qwen && (group != "layer" + std::to_string(i) || kv != (i % 4 == 3)))
        return op.emitOpError("unexpected Qwen state group or update");
      if (kv && (!first.getElementType().isBF16() || first.getDimSize(1) != 2 || first.getDimSize(2) != 256))
        return op.emitOpError("expected a packed KV pair");
    }
    unsigned base = 1 + 4 * i;
    if (op.getSegments() != fn.getArgument(0) ||
        !llvm::equal(op->getOperands().drop_front(), fn.getArguments().slice(base, 4)))
      return op.emitOpError("wrong state argument order");
    for (unsigned j = 0; j < 2; ++j) {
      auto name = fn.getArgAttrOfType<StringAttr>(base + j, "rsi.state");
      StringRef role = kv ? (j ? ".v" : ".k") : (j ? ".recurrent" : ".conv");
      if (!name || name.getValue() != (group + role).str())
        return op.emitOpError("state slot does not match the declared group");
    }
    if (!op.getLease().hasOneUse() || !op.getPending().hasOneUse() ||
        ret.getOperand(i) != op.getPending())
      return op.emitOpError("expected one write and one returned delta per group");
    if (failed(verifyEffects(op)))
      return failure();
  }
  if (&*it != ret.getOperation())
    return fn.emitError("unexpected operation after stage_pair");
  return success();
}

// This first state ABI is a single straight-line entry with one ownership
// transfer. A generic SSA use-count alone would also allow a wrong consumer.
static LogicalResult verifyAttention(func::FuncOp fn, AttendAppend op) {
  if (!fn.getBody().hasOneBlock() || op->getParentOp() != fn ||
      fn.getNumArguments() != 7 || fn.getNumResults() != 2 ||
      !llvm::equal(fn.getArguments(), op->getOperands()))
    return fn.emitError("expected direct attention inputs in a single block");
  if (!op.getLease().hasOneUse())
    return op.emitOpError("lease must be consumed exactly once");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret || !op.getPending().hasOneUse() ||
      !llvm::equal(ret.getOperands(), op->getResults()))
    return op.emitOpError("must return context and the unique pending delta");
  // No opaque calls, additional writes or unmodelled control flow.
  if (&fn.front().front() != op || op->getNextNode() != ret)
    return fn.emitError("unsupported operation in attention boundary");
  return verifyEffects(op);
}

static StringRef tag(Operation *op, StringRef name) {
  auto attr = op->getAttrOfType<StringAttr>(name);
  return attr ? attr.getValue() : StringRef();
}

// The batch-local ticket carries the checked views and exclusive leases. Only
// the host can resolve it. Re-derive every result index and physical bank.
static LogicalResult verifyPrivateStage(func::FuncOp fn) {
  StringRef order = tag(fn, "rsi.bank_order");
  unsigned n = fn.getNumArguments();
  if (tag(fn, "rsi.contract") != "plan.stage@1" || fn.getName() != "stage_private" ||
      (order != "kv" && order != "vk") || !fn.getBody().hasOneBlock() ||
      n < 4 || n % 2 || !fn.getArgument(0).getType().isIndex() ||
      fn.getNumResults() != 1 || !fn.getResultTypes()[0].isIndex())
    return fn.emitError("invalid private stage ABI");
  auto segments = dyn_cast<RankedTensorType>(fn.getArgument(1).getType());
  if (!segments || segments.getRank() != 1 || !segments.isDynamicDim(0) ||
      !segments.getElementType().isSignlessInteger(32))
    return fn.emitError("expected packed segments");
  Value ticket = fn.getArgument(0);
  auto it = fn.front().begin();
  int64_t nextBank = 0;
  for (unsigned base = 2; base < n; base += 2) {
    auto call = dyn_cast<func::CallOp>(&*it);
    if (!call || call.getNumOperands() != 4 || call.getNumResults() != 1 ||
        !call.getResult(0).getType().isIndex() || call.getOperand(0) != ticket ||
        call.getOperand(1) != fn.getArgument(1) || call.getOperand(2) != fn.getArgument(base) ||
        call.getOperand(3) != fn.getArgument(base + 1))
      return fn.emitError("broken private stage dependency");
    ++it;
    auto group = "layer" + std::to_string(base / 2 - 1);
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
    if (!decl || !decl.isExternal() || !decl->hasAttr("rsi.native") ||
        call.getCallee() != "write_" + group || tag(call, "rsi.site") != group ||
        tag(call, "rsi.effect") != "write.private")
      return call.emitOpError("invalid private stage import");
    bool kv = tag(decl, "rsi.contract") == "state.append@1";
    if ((!kv && tag(decl, "rsi.contract") != "state.replace@1") ||
        tag(decl, "rsi.impl") != (kv ? "host.append" : "host.replace"))
      return call.emitOpError("wrong private update");
    auto banks = call->getAttrOfType<DenseI64ArrayAttr>("rsi.banks");
    auto results = call->getAttrOfType<DenseI64ArrayAttr>("rsi.results");
    for (unsigned j = 0; j < 2; ++j) {
      auto slot = fn.getArgAttrOfType<StringAttr>(base + j, "rsi.state");
      StringRef role = kv ? (j ? ".v" : ".k") : (j ? ".recurrent" : ".conv");
      int64_t bank = kv ? nextBank + (j ^ (order == "vk")) : -1;
      auto t = dyn_cast<RankedTensorType>(fn.getArgument(base + j).getType());
      bool fixed = !kv && j;
      if (!slot || slot.getValue() != (group + role).str() || !t ||
          t.getRank() != (fixed ? 4 : 3) || !t.isDynamicDim(0) ||
          !llvm::all_of(t.getShape().drop_front(), [](int64_t d) { return d > 0; }) ||
          (fixed ? !t.getElementType().isF32() : !t.getElementType().isBF16()) ||
          (kv && t != fn.getArgument(base).getType()) ||
          !banks || banks.size() != 2 || banks[j] != bank ||
          !results || results.size() != 2 || results[j] != base + j - 1)
        return call.emitOpError("wrong state result or bank");
    }
    nextBank += kv ? 2 : 0;
    ticket = call.getResult(0);
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != ticket)
    return fn.emitError("expected final private stage ticket");
  return success();
}

// Check resource provenance independently from the family's Python importer.
// This contract is for the unrolled, pre-bufferization form only.
static LogicalResult verifyResources(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock() || fn.getNumResults() < 2)
    return fn.emitError("expected one packed resource boundary");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret)
    return fn.emitError("expected packed return");
  llvm::StringSet<> names;
  unsigned state = 0;
  bool routed = tag(fn, "rsi.contract") == "qwen35.packed_extend@2";
  bool neox = tag(fn, "rsi.contract") == "neox.packed_extend@1";
  Value embedding, head, segments, splits, selector, table, up;
  StringRef targetWeight = "model.language_model.layers.0.mlp.up_proj.weight";
  for (auto arg : fn.getArguments()) {
    unsigned i = arg.getArgNumber();
    auto get = [&](StringRef key) { return fn.getArgAttrOfType<StringAttr>(i, key); };
    auto input = get("rsi.input"), weight = get("rsi.weight"), slot = get("rsi.state");
    auto parameter = get("rsi.parameter");
    if (!!input + !!weight + !!slot + !!parameter != 1)
      return fn.emitError("expected exactly one resource role for argument ") << i;
    if (fn.getArgAttrDict(i).size() != 1)
      return fn.emitError("invalid model resource attributes");
    if (parameter) {
      if (!routed || table || parameter.getValue() != targetWeight ||
          i + 1 != fn.getNumArguments())
        return fn.emitError("wrong effective weight target");
      table = arg;
      continue;
    }
    StringRef name = (input ? input : weight ? weight : slot).getValue();
    if (name.empty() || !names.insert(name).second)
      return fn.emitError("duplicate or empty resource identity ") << name;
    if (weight && name == (neox ? "gpt_neox.embed_in.weight" : "model.language_model.embed_tokens.weight"))
      embedding = arg;
    if (neox && weight && name == "embed_out.weight")
      head = arg;
    if (input && name == "segments")
      segments = arg;
    if (input && name == "past_splits")
      splits = arg;
    if (input && name == "adapter_ids")
      selector = arg;
    if (weight && name == targetWeight)
      up = arg;
    if (!slot)
      continue;
    if (++state >= fn.getNumResults() || !arg.hasOneUse())
      return fn.emitError("missing or duplicated state use ") << name;
    auto id = fn.getResultAttrOfType<StringAttr>(state, "rsi.state");
    auto mode = fn.getResultAttrOfType<StringAttr>(state, "rsi.update");
    auto &use = *arg.getUses().begin();
    auto call = dyn_cast<func::CallOp>(use.getOwner());
    auto result = dyn_cast<OpResult>(ret.getOperand(state));
    unsigned lane = (state - 1) % 2;
    if (!id || id != slot || !call || !result || result.getOwner() != call ||
        use.getOperandNumber() != 3 + lane || result.getResultNumber() != 1 + lane ||
        result.getType() != arg.getType())
      return fn.emitError("state provenance mismatch for ") << name;
    // The per-sequence GDN branch and attention reads depend on the exact
    // segment and history boundaries. Positions and readouts have matching types.
    if (!segments || !splits || call.getOperand(1) != segments || call.getOperand(2) != splits)
      return fn.emitError("wrong segment or history source for ") << name;
    auto target = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
    StringRef kind = target ? tag(target, "rsi.contract") : StringRef();
    bool append = kind == (neox ? "neox.packed.attention@1" : "qwen35.packed.full_attention@1");
    if (neox && !append)
      return fn.emitError("expected NeoX KV producer");
    std::string layer = std::to_string((state - 1) / 2);
    StringRef role = append ? (lane ? ".v" : ".k") : (lane ? ".recurrent" : ".conv");
    if (name != ("layer" + layer + role).str() ||
        tag(call, "rsi.site") != "decoder.layers[" + layer + "]." +
                                    (append ? "full_attention" : "linear_attention"))
      return fn.emitError("wrong state owner for ") << name;
    if (!mode || (!append && kind != "qwen35.packed.linear_attention@1") ||
        mode.getValue() != (append ? "append" : "replace"))
      return fn.emitError("wrong state transition for ") << name;
  }
  if (state + 1 != fn.getNumResults() || state % 2 || !embedding)
    return fn.emitError("incomplete state or weight declaration");
  if (!routed && selector)
    return fn.emitError("dynamic selectors require packed_extend@2");
  if (neox) {
    auto config = fn->getAttrOfType<DictionaryAttr>("rsi.config");
    auto layers = config ? config.getAs<IntegerAttr>("layers") : IntegerAttr();
    auto tied = fn->getAttrOfType<BoolAttr>("rsi.tied");
    if (!layers || !layers.getType().isInteger(64) || layers.getInt() != state / 2 ||
        !tied || tied.getValue() == static_cast<bool>(head))
      return fn.emitError("invalid NeoX layer count or sharing policy");
    if (!tied.getValue()) {
      auto soleUse = [&](Value value, StringRef site) {
        if (!value.hasOneUse())
          return false;
        auto &use = *value.getUses().begin();
        auto op = dyn_cast<func::CallOp>(use.getOwner());
        return op && use.getOperandNumber() == 1 && tag(op, "rsi.site") == site;
      };
      if (!soleUse(embedding, "embedding") || !soleUse(head, "head"))
        return fn.emitError("expected independent embedding and output weights");
      return success();
    }
  }
  if (routed) {
    if (!segments || !up || !selector || !table || !selector.hasOneUse() ||
        !table.hasOneUse() || fn.getArgument(fn.getNumArguments()-2) != selector)
      return fn.emitError("missing or duplicated adapter operands");
    unsigned norms = 0;
    for (auto op : fn.front().getOps<func::CallOp>()) {
      StringRef site = tag(op, "rsi.site");
      if (!site.ends_with("_norm"))
        continue;
      if (op.getCallee() != "segment_rms" || op.getNumOperands() != 3 ||
          op.getOperand(2) != segments)
        return op.emitOpError("expected original segments for normalization");
      ++norms;
    }
    if (norms != state + 1)
      return fn.emitError("incomplete segmented normalization");
    auto route = dyn_cast<func::CallOp>(*selector.getUsers().begin());
    if (!route || route.getNumOperands() != 7 || route.getOperand(2) != up ||
        route.getOperand(4) != segments || route.getOperand(5) != selector ||
        route.getOperand(6) != table || tag(route, "rsi.site") != "decoder.layers[0].mlp")
      return fn.emitError("invalid segment or adapter routing");
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(route, route.getCalleeAttr());
    auto w = dyn_cast<RankedTensorType>(up.getType());
    auto t = dyn_cast<RankedTensorType>(table.getType());
    auto ids = dyn_cast<RankedTensorType>(selector.getType());
    if (!callee || tag(callee, "rsi.contract") != "qwen35.packed.lora_mlp@1" ||
        tag(callee, "rsi.impl") != "torch.lora_mlp" || !w || !t || !ids ||
        ids.getRank() != 1 || !ids.isDynamicDim(0) || !ids.getElementType().isInteger(32) ||
        w.getRank() != 2 || !w.getElementType().isBF16() || t.getRank() != 3 ||
        !t.isDynamicDim(0) || !t.getElementType().isBF16() ||
        t.getShape().drop_front() != w.getShape())
      return fn.emitError("incompatible adapter signature or implementation");
  }
  llvm::StringSet<> users;
  for (auto &use : embedding.getUses()) {
    auto call = dyn_cast<func::CallOp>(use.getOwner());
    if (!call || use.getOperandNumber() != 1 ||
        !users.insert(tag(call, "rsi.site")).second)
      return fn.emitError("unexpected tied weight use");
  }
  if (users.size() != 2 || !users.count("embedding") || !users.count("tied_head"))
    return fn.emitError("embedding and head must share one weight");
  return success();
}

// The executable packed model ABI imports closed tensor operators. A new nested
// region or a call through an unverified helper cannot inherit read authority.
static LogicalResult verifyModelEffects(func::FuncOp fn) {
  for (Operation &op : fn.front()) {
    if (isa<func::ReturnOp>(&op))
      continue;
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
      if (!decl || !decl.isExternal() || !decl->hasAttrOfType<UnitAttr>("rsi.native") ||
          tag(call, "rsi.site").empty() || call->hasAttr("rsi.effect") || decl->hasAttr("rsi.effect") ||
          tag(decl, "rsi.impl").empty() || !call.getNumResults() ||
          !llvm::all_of(call.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); }))
        return op.emitError("unverified model resource effect");
      // Cross imports have their own exact allowlist. The selected MLP may use
      // a specialized name. Registry still verifies the artifact and ABI.
      StringRef contract = tag(fn, "rsi.contract");
      if (contract != "media.cross@1") {
        StringRef name = call.getCallee(), impl = tag(decl, "rsi.impl");
        if (name == "mlp_selected" && decl->hasAttr("rsi.selected_site")) {
          name = contract == "qwen35.packed_extend@2" ? "lora_mlp" :
                 contract == "qwen35.image_extend@1" ? "segment_mlp" : "mlp";
          if (name == "mlp" && impl == "torch.mlp.up_first@1")
            impl = "torch.mlp";
        }
        bool vision = contract == "qwen35.image_encode@1";
        bool neox = contract == "neox.packed_extend@1";
        StringRef prefix = vision ? "qwen35.image." : neox ? "neox.packed." : "qwen35.packed.";
        const StringRef imported[] = {"embed", "rope", "rms", "norm", "attention", "mlp", "head",
                                      "select", "linear_attention", "full_attention", "segment_rms",
                                      "segment_mlp", "lora_mlp", "inject", "mrope", "patch",
                                      "vision_attention", "vision_mlp", "merge"};
        if (!llvm::is_contained(imported, name) || impl != ("torch." + name).str() ||
            tag(decl, "rsi.contract") != (prefix + name + "@1").str())
          return op.emitError("unknown model resource effect");
      }
      continue;
    }
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return op.emitError("unverified model resource effect");
  }
  return success();
}

// Plan offsets are byte intervals. Event lifetimes are also half open.
static LogicalResult verifyScratch(func::FuncOp fn) {
  auto records = fn->getAttrOfType<ArrayAttr>("rsi.scratch");
  if (!records || records.size() != 3)
    return fn.emitError("missing workspace region");
  struct Interval { int64_t start, stop, begin, end; };
  SmallVector<Interval> live;
  llvm::StringSet<> names;
  for (Attribute a : records) {
    auto record = dyn_cast<DictionaryAttr>(a);
    if (!record)
      return fn.emitError("invalid workspace region");
    auto name = record.getAs<StringAttr>("name"), space = record.getAs<StringAttr>("space");
    if (!name || !names.insert(name.getValue()).second || !space || space.getValue() != "device")
      return fn.emitError("invalid workspace identity");
    auto number = [&](StringRef key) -> int64_t {
      auto field = record.getAs<IntegerAttr>(key);
      return field && field.getType().isSignlessInteger(64) ? field.getInt() : -1;
    };
    int64_t start = number("offset"), size = number("bytes"), begin = number("begin"), end = number("end");
    if (start < 0 || start % 256 || size < 8192 || start > INT64_MAX - size ||
        begin < 0 || begin >= end || end > 6)
      return fn.emitError("invalid workspace interval");
    StringRef role = name.getValue();
    if (!((role == "input" && begin == 0 && end >= 3) ||
          (role == "hidden" && begin <= 1 && end >= 4) ||
          (role == "staging" && begin <= 3 && end >= 5)))
      return fn.emitError("premature workspace release or unknown role");
    for (const Interval &other : live)
      if (start < other.stop && other.start < start + size && begin < other.end && other.begin < end)
        return fn.emitError("overlapping live workspace regions");
    live.push_back({start, start + size, begin, end});
  }
  return success();
}

// Index values are only scheduling tokens here. Require the complete effect chain.
static LogicalResult verifyEvents(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 1 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex())
    return fn.emitError("invalid plan entry");
  const StringRef sites[] = {"reserve", "gather", "dispatch", "scatter", "complete", "resolve"};
  const StringRef effects[] = {"acquire.lease", "read.view", "produce.updates",
                               "write.private", "wait.stream", "consume.delta"};
  Value token = fn.getArgument(0);
  auto it = fn.front().begin();
  for (unsigned i = 0; i < 6; ++i) {
    auto call = dyn_cast<func::CallOp>(&*it);
    if (!call || call.getCallee() != "event" || call.getNumOperands() != 1 ||
        call.getNumResults() != 1 || call.getOperand(0) != token ||
        !token.hasOneUse() || !call.getResult(0).getType().isIndex() ||
        tag(call, "rsi.site") != sites[i] || tag(call, "rsi.effect") != effects[i])
      return fn.emitError("broken event dependency at ") << sites[i];
    token = call.getResult(0);
    ++it;
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != token || !token.hasOneUse())
    return fn.emitError("expected resolved completion");
  return success();
}

// A data ticket and the event covering its device writes have the same MLIR
// type. Check both SSA lanes up to the single host join, before any lowering.
static LogicalResult verifyStreams(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 2 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex() ||
      !fn.getResultTypes()[0].isIndex())
    return fn.emitError("invalid stream entry");
  const StringRef names[] = {"pack", "acquire", "invoke", "stage", "await", "finish"};
  const StringRef effects[] = {"", "read.view", "produce.updates", "write.private", "wait.host", ""};
  const unsigned counts[] = {1, 2, 3, 2, 1, 1};
  // Registers 0/1 are the arguments. Each call appends its results.
  const SmallVector<unsigned> inputs[] = {{0, 1}, {0, 2}, {2, 3, 4}, {6, 7}, {8, 9}, {0, 2, 5, 10}};
  SmallVector<Value> values(fn.getArguments());
  auto it = fn.front().begin();
  for (unsigned i = 0; i < 6; ++i, ++it) {
    auto call = dyn_cast<func::CallOp>(&*it);
    if (!call || call.getCallee() != names[i] || tag(call, "rsi.site") != names[i] ||
        call.getNumOperands() != inputs[i].size() || call.getNumResults() != counts[i] ||
        tag(call, "rsi.effect") != effects[i])
      return fn.emitError("invalid stream effect at ") << names[i];
    auto stream = tag(call, "rsi.stream");
    bool device = i >= 1 && i <= 3;
    if (device ? (stream != "s0" && stream != "s1") : call->hasAttr("rsi.stream"))
      return fn.emitError("invalid stream at ") << names[i];
    for (auto [operand, slot] : llvm::zip(call.getOperands(), inputs[i]))
      if (operand != values[slot])
        return fn.emitError("broken stream dependency at ") << names[i];
    for (Value v : call.getResults()) {
      if (i && values.size() != 5 && !v.getType().isIndex())
        return fn.emitError("invalid stream ticket");
      values.push_back(v);
    }
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != values.back())
    return fn.emitError("expected stream resolution");
  return success();
}

// There is no SSA edge between processes. Each local index names a message
// whose bytes, generation and grant are independently checked by the recipient.
static LogicalResult verifyTransfer(func::FuncOp fn) {
  bool image = tag(fn, "rsi.wire") == "qwen35.image@1";
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 1 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex() ||
      !fn.getResultTypes()[0].isIndex() || (!image && tag(fn, "rsi.wire") != "qwen35.logical@1"))
    return fn.emitError("invalid transfer entry");
  auto layout = [&](StringRef width, StringRef banks, bool contiguous = false) {
    auto rows = fn->getAttrOfType<IntegerAttr>(width);
    auto order = tag(fn, banks);
    if (!rows || !rows.getType().isInteger(64))
      return false;
    if (contiguous)
      return rows.getInt() == 0 && order == "contiguous";
    return rows.getInt() >= 1 && rows.getInt() <= 64 && (order == "kv" || order == "vk");
  };
  if (!layout("rsi.prefill_rows", "rsi.prefill_order", image) ||
      !layout("rsi.decode_rows", "rsi.decode_order"))
    return fn.emitError("invalid transfer layout");
  const StringRef sites[] = {"freeze", "prepare", "grant", "install", "retire"};
  const StringRef effects[] = {"freeze.writer", "write.private", "cede.writer",
                               "publish.snapshot", "release.source"};
  Value message = fn.getArgument(0);
  auto it = fn.front().begin();
  for (unsigned i = 0; i < 5; ++i, ++it) {
    auto call = dyn_cast<func::CallOp>(&*it);
    if (!call || call.getCallee() != sites[i] || call.getNumOperands() != 1 ||
        call.getNumResults() != 1 || call.getOperand(0) != message ||
        !message.hasOneUse() || !call.getResult(0).getType().isIndex() ||
        tag(call, "rsi.site") != sites[i] || tag(call, "rsi.effect") != effects[i] ||
        tag(call, "rsi.placement") != (i % 2 ? "decode" : "prefill"))
      return fn.emitError("invalid transfer dependency at ") << sites[i];
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
    if (!decl || !decl.isExternal() || !decl->hasAttr("rsi.native") ||
        tag(decl, "rsi.impl") != ("pd." + sites[i]).str() ||
        tag(decl, "rsi.contract") != ("transfer." + sites[i] + "@1").str())
      return fn.emitError("invalid transfer import at ") << sites[i];
    message = call.getResult(0);
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != message || !message.hasOneUse())
    return fn.emitError("expected transfer receipt");
  return success();
}

// Draft/Target and branch/readout are same-typed tickets with distinct owners.
static LogicalResult verifyRound(func::FuncOp fn) {
  auto depth = fn->getAttrOfType<IntegerAttr>("rsi.max_depth");
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 2 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex() ||
      !fn.getArgument(1).getType().isIndex() || !fn.getResultTypes()[0].isIndex() ||
      tag(fn, "rsi.mask") != "ancestors+self" || !depth ||
      !depth.getType().isInteger(64) || depth.getInt() < 1 || depth.getInt() > 4)
    return fn.emitError("invalid speculation entry");
  const StringRef sites[] = {"propose", "score", "choose", "publish"};
  const StringRef effects[] = {"draft.private", "target.branch", "verify.prefix", "target.commit"};
  const unsigned edges[][2] = {{0, 0}, {1, 2}, {2, 3}, {1, 4}};
  SmallVector<Value> values{fn.getArgument(0), fn.getArgument(1)};
  auto it = fn.front().begin();
  for (unsigned i = 0; i < 4; ++i, ++it) {
    auto call = dyn_cast<func::CallOp>(&*it);
    if (!call || call.getCallee() != sites[i] || call.getNumOperands() != (i ? 2u : 1u) ||
        call.getNumResults() != 1 || !call.getResult(0).getType().isIndex() ||
        tag(call, "rsi.site") != sites[i] || tag(call, "rsi.effect") != effects[i] ||
        call.getOperand(0) != values[edges[i][0]] || (i && call.getOperand(1) != values[edges[i][1]]))
      return fn.emitError("broken round dependency at ") << sites[i];
    values.push_back(call.getResult(0));
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != values.back())
    return fn.emitError("expected round receipt");
  return success();
}

// One linear host ticket crosses all device submissions and the final event fence.
static LogicalResult verifyGraph(func::FuncOp fn, bool prepare) {
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 1 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex() ||
      !fn.getResultTypes()[0].isIndex() || fn.getName() != (prepare ? "prepare" : "submit"))
    return fn.emitError("invalid graph entry");
  if (prepare) {
    auto bounded = [&](StringRef key, int64_t upper) {
      auto value = fn->getAttrOfType<IntegerAttr>(key);
      return value && value.getType().isInteger(64) && value.getInt() >= 1 && value.getInt() <= upper;
    };
    auto order = tag(fn, "rsi.bank_order");
    bool image = tag(fn, "rsi.model") == "qwen35.image_extend@1";
    if ((!image && fn->hasAttr("rsi.model")) || !bounded("rsi.capacity", image ? 128 : 64) ||
        !bounded("rsi.warmup", 16) ||
        !bounded("rsi.page_rows", 64) || (order != "kv" && order != "vk"))
      return fn.emitError("invalid graph layout or warmup");
  }
  const StringRef setup[] = {"allocate", "warm", "capture", "seal"};
  const StringRef submit[] = {"update", "segment.0", "context.3", "segment.1", "context.7",
                              "segment.2", "context.11", "segment.3", "context.15", "segment.4",
                              "context.19", "segment.5", "context.23", "segment.6", "record", "wait"};
  Value token = fn.getArgument(0);
  auto it = fn.front().begin();
  for (auto site : prepare ? ArrayRef<StringRef>(setup) : ArrayRef<StringRef>(submit)) {
    auto call = dyn_cast<func::CallOp>(&*it++);
    auto name = site.split('.').first;
    if (!call || call.getCallee() != name || call.getNumOperands() != 1 ||
        call.getNumResults() != 1 || call.getOperand(0) != token || !token.hasOneUse() ||
        !call.getResult(0).getType().isIndex() || tag(call, "rsi.site") != site)
      return fn.emitError("broken graph dependency at ") << site;
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
    if (!decl || !decl.isExternal() || !decl->hasAttr("rsi.native") ||
        tag(decl, "rsi.impl") != ("cuda." + name).str() ||
        tag(decl, "rsi.contract") != ("graph." + name + "@1").str())
      return fn.emitError("invalid graph import at ") << site;
    token = call.getResult(0);
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != token || !token.hasOneUse())
    return fn.emitError("missing graph fence");
  return success();
}

// A single controller projects this checked order onto all participating ranks.
// Check the entire schedule before constructing any transport or posting work.
static LogicalResult verifyDistributed(func::FuncOp fn) {
  auto group = fn->getAttrOfType<DenseI64ArrayAttr>("rsi.group");
  auto cuts = fn->getAttrOfType<DenseI64ArrayAttr>("rsi.cuts");
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 1 ||
      fn.getNumResults() != 1 || !fn.getArgument(0).getType().isIndex() ||
      !fn.getResultTypes()[0].isIndex() || tag(fn, "rsi.target") != "cpu" ||
      !group || group.size() != 2 ||
      !((group[0] == 0 && group[1] == 1) || (group[0] == 1 && group[1] == 0)))
    return fn.emitError("invalid distributed group or entry");

  struct Pattern {
    StringRef name, axis, contract, impl;
    int64_t extent, width;
    SmallVector<StringRef> sites;
  };
  const Pattern patterns[] = {
      {"tp", "intermediate", "neox.packed.mlp@1", "cpu.partial_mlp", 512, 128,
       {"partial", "all_reduce.sum", "bias", "complete"}},
      {"pp", "layer", "neox.packed_extend@1", "cpu.layer_range", 6, 128,
       {"first", "send_recv", "last", "complete"}},
      {"ep", "expert", "moe.forward@1", "cpu.routed_experts", 3, 4,
       {"route", "all_to_allv.dispatch", "experts", "all_to_allv.return", "combine", "complete"}},
      {"cp", "position", "nn.causal_context@1", "cpu.gather_kv", 6, 4,
       {"local_kv", "all_gatherv", "causal", "complete"}},
  };
  auto p = llvm::find_if(patterns, [&](const Pattern &x) { return x.name == fn.getName(); });
  if (p == std::end(patterns) || tag(fn, "rsi.axis") != p->axis ||
      tag(fn, "rsi.operator") != p->contract || tag(fn, "rsi.impl") != p->impl ||
      !cuts || cuts.size() != 3 || cuts[0] != 0 || cuts[2] != p->extent ||
      cuts[1] <= 0 || cuts[1] >= cuts[2])
    return fn.emitError("invalid distributed binding or partition");

  Value token = fn.getArgument(0);
  auto it = fn.front().begin();
  for (auto [i, site] : llvm::enumerate(p->sites)) {
    bool post = i % 2 == 0, last = site == "complete";
    auto call = dyn_cast<func::CallOp>(&*it++);
    if (!call || call.getCallee() != (post ? "post" : "wait") ||
        call.getNumOperands() != 1 || call.getOperand(0) != token || !token.hasOneUse() ||
        call.getNumResults() != 1 || !call.getResult(0).getType().isIndex() ||
        tag(call, "rsi.site") != site ||
        tag(call, "rsi.effect") != (post ? "submit.private" : last ? "wait.host" : "wait.exchange"))
      return fn.emitError("broken distributed dependency at ") << site;
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
    if (!callee || !callee.isExternal() || !callee->hasAttrOfType<UnitAttr>("rsi.native") ||
        tag(callee, "rsi.contract") != (post ? "plan.post@1" : "plan.wait@1") ||
        tag(callee, "rsi.impl") != (post ? "host.post" : "host.wait"))
      return fn.emitError("invalid distributed import");
    auto members = call->getAttrOfType<DenseI64ArrayAttr>(post ? "rsi.placement" : "rsi.peers");
    auto expected = group.asArrayRef();
    if (post && p->name == "pp")
      expected = expected.slice(i / 2, 1);
    if (!members || members.asArrayRef() != expected)
      return fn.emitError("distributed participant mismatch at ") << site;
    if (!post) {
      auto order = call->getAttrOfType<IntegerAttr>("rsi.order");
      if (!order || !order.getType().isInteger(64) || order.getInt() != int64_t(i / 2))
        return fn.emitError("distributed order mismatch at ") << site;
      auto packet = call->getAttrOfType<TypeAttr>("rsi.packet");
      auto type = packet ? dyn_cast<RankedTensorType>(packet.getValue()) : RankedTensorType();
      SmallVector<int64_t> shape = {ShapedType::kDynamic};
      if (site == "all_gatherv")
        shape.push_back(2);
      shape.push_back(last && p->name == "pp" ? ShapedType::kDynamic : p->width);
      if (!type || !type.getElementType().isF32() || type.getEncoding() ||
          type.getShape() != ArrayRef<int64_t>(shape))
        return fn.emitError("distributed packet mismatch at ") << site;
    }
    token = call.getResult(0);
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != token || !token.hasOneUse())
    return fn.emitError("expected distributed completion");
  return success();
}

// RFC 0030. The role fixes the maximum authority. Numeric instances and live
// owners stay with the issuer. Do not infer either from the spelling of an SSA id.
static LogicalResult verifyAccess(func::FuncOp fn) {
  auto abi = fn->getAttrOfType<DictionaryAttr>("rsi.resources");
  struct Role { StringRef name, owner, generation, unit, borrow, access; };
  const Role roles[] = {
      {"weight", "model", "model", "byte", "shared", "read"},
      {"adapter", "catalog", "version", "byte", "shared", "read"},
      {"feature", "cache", "producer", "row", "shared", "read"},
      {"state", "store", "epoch", "row", "shared", "read"},
      {"private", "store", "allocation", "row", "exclusive", "write"},
      {"workspace", "plan", "submission", "byte", "exclusive", "write"},
  };
  if (!abi || abi.size() != std::size(roles) || fn.getName() != "access" ||
      tag(fn, "rsi.contract") != "resource.access@1" || !fn.getBody().hasOneBlock() ||
      fn.getNumArguments() != 8 || fn.getNumResults() != 1 || !fn.getResultTypes()[0].isInteger(1))
    return fn.emitError("invalid resource access ABI");
  for (auto [i, type] : llvm::enumerate(fn.getArgumentTypes()))
    if (i < 5 ? !type.isIndex() : !type.isInteger(1))
      return fn.emitError("invalid resource access ABI");
  for (const Role &role : roles) {
    auto attrs = abi.getAs<DictionaryAttr>(role.name);
    auto is = [&](StringRef key, StringRef value) {
      auto attr = attrs.getAs<StringAttr>(key);
      return attr && attr.getValue() == value;
    };
    if (!attrs || attrs.size() != 5 || !is("owner", role.owner) ||
        !is("generation", role.generation) || !is("unit", role.unit) ||
        !is("borrow", role.borrow) || !is("access", role.access))
      return fn.emitError("invalid resource declaration for ") << role.name;
  }
  for (Operation &op : fn.front())
    if (!isa<arith::ConstantOp, arith::CmpIOp, arith::AndIOp, arith::OrIOp,
             arith::XOrIOp, func::ReturnOp>(op))
      return op.emitError("unexpected resource guard effect");
  // Accept reassociation, constant hoisting and CSE. All six checks must still
  // reach the return, including the exclusivity test on the write path.
  auto args = fn.getArguments();
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret)
    return fn.emitError("missing resource guard return");
  SmallVector<Value> todo{ret.getOperand(0)};
  llvm::SmallDenseSet<Value> visited;
  bool live = false, same = false, ordered = false, bounded = false, mode = false, permission = false;
  using Pred = arith::CmpIPredicate;
  while (!todo.empty()) {
    Value term = todo.pop_back_val();
    if (!visited.insert(term).second)
      continue;
    if (auto both = term.getDefiningOp<arith::AndIOp>()) {
      todo.push_back(both.getLhs());
      todo.push_back(both.getRhs());
    } else if (auto cmp = term.getDefiningOp<arith::CmpIOp>()) {
      auto p = cmp.getPredicate();
      Value a = cmp.getLhs(), b = cmp.getRhs();
      live |= p == Pred::ugt && a == args[0] && matchPattern(b, m_Zero());
      same |= p == Pred::eq && a == args[0] && b == args[1];
      ordered |= p == Pred::ule && a == args[2] && b == args[3];
      bounded |= p == Pred::ule && a == args[3] && b == args[4];
      mode |= p == Pred::eq && a == args[5] && b == args[6];
    } else if (auto either = term.getDefiningOp<arith::OrIOp>()) {
      auto neg = either.getLhs().getDefiningOp<arith::XOrIOp>();
      permission |= either.getRhs() == args[7] && neg && neg.getLhs() == args[5] &&
                    matchPattern(neg.getRhs(), m_One());
    }
  }
  if (!live || !same || !ordered || !bounded || !mode || !permission)
    return fn.emitError("incomplete resource guard");
  return success();
}

// A helper can be called with different buffers at different sites. Propagate the
// roots of its actual operands, including through subviews and returned aliases.
// Dynamic offsets, distinct allocations and the live lease are checked at dispatch.
static LogicalResult verifyStorage(func::FuncOp entry, bool gather, bool borrow = false) {
  auto vector = [](Type type, bool table) {
    auto t = dyn_cast<MemRefType>(type);
    return t && t.getRank() == 1 && t.isDynamicDim(0) && t.getLayout().isIdentity() &&
           !t.getMemorySpace() &&
           (table ? t.getElementType().isIndex() : t.getElementType().isBF16());
  };
  auto inputs = entry.getFunctionType().getInputs();
  if (borrow) {
    auto bytes = [&](unsigned i) {
      auto t = dyn_cast<MemRefType>(inputs[i]);
      return t && t.getRank() == 1 && t.isDynamicDim(0) && t.getLayout().isIdentity() &&
             !t.getMemorySpace() && t.getElementType().isSignlessInteger(8);
    };
    auto arg = [&](unsigned i, StringRef key, StringRef value) {
      auto attr = entry.getArgAttrOfType<StringAttr>(i, key);
      return attr && attr.getValue() == value;
    };
    if (entry.getName() != "borrow" || inputs.size() != 4 || entry.getNumResults() ||
        !entry.getBody().hasOneBlock() || !bytes(0) || !bytes(3) || !inputs[1].isIndex() ||
        !inputs[2].isIndex() || !arg(0, "rsi.resource", "feature") ||
        !arg(0, "rsi.effect", "read") || !arg(3, "rsi.effect", "write.fresh") ||
        entry.getArgAttrDict(0).size() != 2 || !entry.getArgAttrDict(1).empty() ||
        !entry.getArgAttrDict(2).empty() || entry.getArgAttrDict(3).size() != 1)
      return entry.emitError("invalid resource borrow effects");
  } else if (inputs.size() != 5 || entry.getNumResults() || !vector(inputs[0], true) ||
      !inputs[1].isIndex() || !inputs[2].isIndex() || !vector(inputs[3], false) ||
      !vector(inputs[4], false) || !entry.getBody().hasOneBlock())
    return entry.emitError("invalid storage effect ABI");

  Value source = entry.getArgument(borrow ? 0 : gather ? 3 : 4);
  Value destination = entry.getArgument(gather ? 4 : 3);
  llvm::SmallPtrSet<Operation *, 8> active;
  unsigned copies = 0;
  auto visit = [&](auto &self, func::FuncOp fn, ValueRange actual,
                   SmallVectorImpl<Value> &results) -> LogicalResult {
    if (!fn.getBody().hasOneBlock() || !active.insert(fn).second)
      return fn.emitError("unresolved or recursive storage effect");
    DenseMap<Value, Value> roots;
    for (auto [arg, root] : llvm::zip_equal(fn.getArguments(), actual))
      roots[arg] = root;
    for (Operation &op : fn.front()) {
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        for (Value value : ret.getOperands())
          results.push_back(roots.lookup(value));
        active.erase(fn);
        return success();
      }
      if (auto call = dyn_cast<func::CallOp>(op)) {
        auto target = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        SmallVector<Value> args, returned;
        for (Value value : call.getOperands())
          args.push_back(roots.lookup(value));
        if (!target || failed(self(self, target, args, returned)))
          return failure();
        for (auto [value, root] : llvm::zip_equal(call.getResults(), returned))
          roots[value] = root;
      } else if (auto view = dyn_cast<memref::SubViewOp>(op)) {
        Value base = roots.lookup(view.getSource());
        if ((base != source && base != destination) ||
            view.getStaticStrides() != ArrayRef<int64_t>{1} ||
            view.getOffsets().size() != 1 || view.getSizes().size() != 1)
          return view.emitOpError("unsupported storage effect subview");
        roots[view.getResult()] = base;
      } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (borrow || roots.lookup(load.getMemRef()) != entry.getArgument(0))
          return load.emitOpError("storage effect permits only table loads");
      } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        cast<MemoryEffectOpInterface>(&op).getEffects(effects);
        auto access = [&](MemoryEffects::Effect *effect, Value expected) {
          return llvm::any_of(effects, [&](const auto &item) {
            return item.getEffect() == effect && item.getValue() &&
                   roots.lookup(item.getValue()) == expected;
          });
        };
        if (++copies != 1 || effects.size() != 2 ||
            !access(MemoryEffects::Read::get(), source) ||
            !access(MemoryEffects::Write::get(), destination))
          return copy.emitOpError("illegal storage effect: wrong direction, alias or extra copy");
      } else if (!isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
                      arith::DivUIOp, arith::RemUIOp, arith::CeilDivUIOp,
                      arith::MinUIOp, arith::MaxUIOp, arith::AndIOp, arith::OrIOp,
                      arith::XOrIOp, arith::CmpIOp, arith::SelectOp>(op)) {
        return op.emitError("unsupported storage effect");
      }
    }
    return fn.emitError("missing storage effect return");
  };
  SmallVector<Value> results;
  if (failed(visit(visit, entry, entry.getArguments(), results)))
    return failure();
  if (copies != 1)
    return entry.emitError("missing storage effect: expected one row copy");
  return success();
}

// The tensor shapes alone cannot distinguish token IDs from image destinations.
// The encoder is a separate pure entry whose output may also come from a cache.
// RFC 0029. Only check actual input uses after the family resource checks.
// For example, a valid readout vector has the same type as a segment table.
static func::CallOp singleConsumer(Value value, StringRef callee, StringRef site,
                                   unsigned operand) {
  if (!value.hasOneUse())
    return {};
  auto &use = *value.getUses().begin();
  auto call = dyn_cast<func::CallOp>(use.getOwner());
  if (!call || use.getOperandNumber() != operand || call.getCallee() != callee ||
      tag(call, "rsi.site") != site)
    return {};
  return call;
}

static LogicalResult verifyDecoderInputs(func::FuncOp fn) {
  auto contract = tag(fn, "rsi.contract");
  bool images = contract == "qwen35.image_extend@1";
  bool routed = contract == "qwen35.packed_extend@2";
  bool neox = contract == "neox.packed_extend@1";
  if (fn.getName() != "extend" || fn.getNumArguments() < (images ? 8u : 5u))
    return fn.emitError("incomplete decoder inputs");
  const StringRef names[] = {"tokens", "positions", "segments", "readouts", "past_splits"};
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    auto name = fn.getArgAttrOfType<StringAttr>(i, "rsi.input");
    if (i >= 5) {
      if (name && !(images && i < 8) && !(routed && i + 2 == fn.getNumArguments()))
        return fn.emitError("unexpected decoder input at ") << i;
      continue;
    }
    auto type = dyn_cast<RankedTensorType>(fn.getArgument(i).getType());
    if (!name || name.getValue() != names[i] || !type || type.getRank() != 1 ||
        !type.isDynamicDim(0) || !type.getElementType().isSignlessInteger(i == 2 || i == 3 ? 32 : 64))
      return fn.emitError("wrong decoder field ") << names[i];
  }
  if (!singleConsumer(fn.getArgument(0), "embed", "embedding", 0))
    return fn.emitError("wrong token consumer");
  // On the image ABI the causal vector is checked by the host. Only axes feed M-RoPE.
  if (images ? !fn.getArgument(1).use_empty()
             : !singleConsumer(fn.getArgument(1), "rope", "text_positions", 0))
    return fn.emitError("wrong position consumer");
  auto select = singleConsumer(fn.getArgument(3), "select", "readout", 1);
  if (!select || select.getNumOperands() != 2 || select.getNumResults() != 1)
    return fn.emitError("wrong readout consumer");
  auto source = select.getOperand(0).getDefiningOp<func::CallOp>();
  auto ret = cast<func::ReturnOp>(fn.front().getTerminator());
  auto result = ret.getOperand(0);
  auto scores = dyn_cast<RankedTensorType>(result.getType());
  if (!source || !scores || scores.getRank() != 2 || !scores.isDynamicDim(0) ||
      scores.getDimSize(1) < 1 ||
      !(neox ? scores.getElementType().isF32() : scores.getElementType().isBF16()))
    return fn.emitError("wrong readout source or logits type");
  if (neox) {
    if (source.getCallee() != "head" || result != select.getResult(0))
      return fn.emitError("expected NeoX readout after head");
  } else {
    auto head = singleConsumer(select.getResult(0), "head", "tied_head", 0);
    if (!head || head.getNumResults() != 1 || result != head.getResult(0) ||
        tag(source, "rsi.site") != "final_norm")
      return fn.emitError("expected Qwen readout before tied head");
  }
  return success();
}

static LogicalResult verifyEncoderInputs(func::FuncOp fn) {
  if (fn.getName() != "encode" || !fn.getBody().hasOneBlock() ||
      fn.getNumArguments() < 2 || fn.getNumResults() != 1)
    return fn.emitError("incomplete encoder signature");
  auto pixels = fn.getArgument(0), grid = fn.getArgument(1);
  auto patches = dyn_cast<RankedTensorType>(pixels.getType());
  auto thw = dyn_cast<RankedTensorType>(grid.getType());
  auto features = dyn_cast<RankedTensorType>(fn.getResultTypes()[0]);
  auto matrix = [](RankedTensorType t) {
    return t && t.getRank() == 2 && t.isDynamicDim(0) && t.getDimSize(1) > 0;
  };
  if (!matrix(patches) || !patches.getElementType().isF32() || !matrix(thw) ||
      !thw.getElementType().isSignlessInteger(64) || thw.getDimSize(1) != 3 ||
      !matrix(features) || !features.getElementType().isBF16())
    return fn.emitError("wrong encoder tensor type");
  llvm::StringSet<> names;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    auto role = fn.getArgAttrOfType<StringAttr>(i, i < 2 ? "rsi.input" : "rsi.weight");
    if (!role || fn.getArgAttrDict(i).size() != 1 || role.getValue().empty() ||
        (i == 0 && role.getValue() != "patches") || (i == 1 && role.getValue() != "grid_thw") ||
        !names.insert(role.getValue()).second)
      return fn.emitError("invalid encoder role at ") << i;
  }
  auto patch = singleConsumer(pixels, "patch", "vision.patch", 0);
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!patch || patch.getNumOperands() < 2 || patch.getOperand(1) != grid || !ret)
    return fn.emitError("wrong encoder inputs");
  for (auto &use : grid.getUses()) {
    auto call = dyn_cast<func::CallOp>(use.getOwner());
    if (!call || (call != patch && (call.getCallee() != "vision_attention" || use.getOperandNumber() != 3)))
      return fn.emitError("wrong grid consumer");
  }
  auto merge = ret.getOperand(0).getDefiningOp<func::CallOp>();
  if (!merge || merge.getCallee() != "merge" || tag(merge, "rsi.site") != "vision.merger")
    return fn.emitError("wrong feature producer");
  return success();
}

static LogicalResult verifyImageEntry(func::FuncOp fn) {
  const StringRef inputs[] = {"axes", "image_rows", "features"};
  if (fn.getNumArguments() < 8)
    return fn.emitError("missing image operands");
  for (unsigned i = 5; i < 8; ++i) {
    auto name = fn.getArgAttrOfType<StringAttr>(i, "rsi.input");
    if (!name || name.getValue() != inputs[i - 5])
      return fn.emitError("unexpected image operand at ") << i;
  }
  auto axes = dyn_cast<RankedTensorType>(fn.getArgument(5).getType());
  auto rows = dyn_cast<RankedTensorType>(fn.getArgument(6).getType());
  auto features = dyn_cast<RankedTensorType>(fn.getArgument(7).getType());
  if (!axes || axes.getRank() != 2 || axes.getDimSize(0) != 3 || !axes.isDynamicDim(1) ||
      !axes.getElementType().isInteger(64) || !rows || rows.getRank() != 1 ||
      !rows.isDynamicDim(0) || !rows.getElementType().isInteger(64) || !features ||
      features.getRank() != 2 || !features.isDynamicDim(0) || features.getDimSize(1) < 1 ||
      !features.getElementType().isBF16())
    return fn.emitError("invalid image row or position type");
  func::CallOp embed, inject, rope, first;
  for (auto call : fn.front().getOps<func::CallOp>()) {
    auto site = tag(call, "rsi.site");
    if (site == "embedding") embed = call;
    if (site == "image_injection") inject = call;
    if (site == "image_positions") rope = call;
    if (site == "decoder.layers[0].input_norm") first = call;
    if (site.ends_with(".mlp")) {
      auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
      if (!decl || !decl.isExternal() || call.getNumOperands() != 5 ||
          call.getOperand(4) != fn.getArgument(2) ||
          tag(decl, "rsi.contract") != "qwen35.packed.segment_mlp@1" ||
          tag(decl, "rsi.impl") != "torch.segment_mlp" ||
          (decl->hasAttr("rsi.selected_site") && tag(decl, "rsi.selected_site") != site))
        return call.emitOpError("invalid image MLP binding or segment source");
    }
  }
  if (!embed || embed.getNumResults() != 1 || !embed.getResult(0).hasOneUse() ||
      !inject || inject.getCallee() != "inject" || inject.getNumOperands() != 3 ||
      inject.getNumResults() != 1 || inject.getResult(0).getType() != features ||
      inject.getOperand(0) != embed.getResult(0) || embed.getResult(0).getType() != features ||
      inject.getOperand(1) != fn.getArgument(6) || inject.getOperand(2) != fn.getArgument(7) ||
      !fn.getArgument(6).hasOneUse() || !fn.getArgument(7).hasOneUse() ||
      !first || first.getNumOperands() != 3 || first.getOperand(0) != inject.getResult(0))
    return fn.emitError("invalid image injection provenance");
  if (!rope || rope.getCallee() != "mrope" || rope.getNumOperands() != 1 ||
      rope.getOperand(0) != fn.getArgument(5) || !fn.getArgument(5).hasOneUse() ||
      rope.getNumResults() != 2)
    return fn.emitError("invalid image position source");
  for (auto call : fn.front().getOps<func::CallOp>())
    if (call.getCallee() == "full_attention" &&
        (call.getNumOperands() < 7 || call.getOperand(5) != rope.getResult(0) ||
         call.getOperand(6) != rope.getResult(1)))
      return call.emitOpError("wrong image rotary coordinates");
  return success();
}

// A same-shaped dot matrix must never bypass visibility on its way to the values.
#include "verify-blip.inc"

// Native leaves are trusted read-only contracts. Their inputs may not be cast,
// returned as memory, passed through other calls or projected into a second use.
static LogicalResult verifyCross(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 4 ||
      fn.getNumResults() != 2 || fn.getName() != "cross")
    return fn.emitError("invalid visual memory signature");
  Builder b(fn.getContext());
  constexpr int64_t any = ShapedType::kDynamic;
  auto queryType = RankedTensorType::get({any, 2}, b.getF32Type());
  const Type types[] = {queryType, RankedTensorType::get({any, 4}, b.getF32Type()),
                        RankedTensorType::get({any, any}, b.getI1Type()),
                        RankedTensorType::get({any}, b.getI64Type())};
  if (fn.getResultTypes()[0] != queryType ||
      fn.getResultTypes()[1] != RankedTensorType::get({any, any}, b.getF32Type()))
    return fn.emitError("wrong memory result types");
  const StringRef roles[] = {"queries", "read_only_memory", "visible", "readouts"};
  for (unsigned i = 0; i < 4; ++i) {
    auto role = fn.getArgAttrOfType<StringAttr>(i, "rsi.input");
    if (!role || role.getValue() != roles[i] || fn.getArgAttrDict(i).size() != 1 ||
        fn.getArgument(i).getType() != types[i])
      return fn.emitError("unexpected visual memory role or type");
  }
  auto it = fn.front().begin();
  auto expect = [&](StringRef callee, StringRef contract, Value x, Value y) -> Value {
    auto op = dyn_cast<func::CallOp>(&*it);
    if (!op || op.getNumResults() != 1 || op.getNumOperands() != 2 ||
        op.getCallee() != callee || op.getOperand(0) != x || op.getOperand(1) != y)
      return {};
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, op.getCalleeAttr());
    if (!decl || !decl.isExternal() || !decl->hasAttr("rsi.native") ||
        tag(decl, "rsi.contract") != contract || tag(decl, "rsi.impl") != ("torch." + callee).str())
      return {};
    ++it;
    return op.getResult(0);
  };
  Value query = fn.getArgument(0), memory = fn.getArgument(1);
  Value dot = expect("scores", "cross.dot_scaled@1", query, memory);
  Value prob = expect("normalize", "cross.masked_softmax_zero@1", dot, fn.getArgument(2));
  Value context = expect("context", "cross.read_values@1", prob, memory);
  auto add = dyn_cast<arith::AddFOp>(&*it);
  if (!dot || !prob || !context || !add || add.getLhs() != query || add.getRhs() != context)
    return fn.emitError("broken masked memory dependency");
  ++it;
  Value result = expect("select", "cross.select@1", add.getResult(), fn.getArgument(3));
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!result || !ret || ret.getOperand(0) != result || ret.getOperand(1) != prob)
    return fn.emitError("unexpected cross-attention readout");
  return success();
}

// Budgets and tickets are all index. Check each unit and use before binding
// the four host imports, including the dependency on the completed step.
static LogicalResult verifyMediaRound(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock() || fn.getNumArguments() != 6 ||
      fn.getNumResults() != 1 || !fn.getResultTypes()[0].isIndex() ||
      fn.getName() != "round" || fn.front().getOperations().size() != 5)
    return fn.emitError("invalid media round");
  const StringRef roles[] = {"work", "patches", "feature_bytes", "language_rows",
                             "state_slots", "kv_pages"};
  for (unsigned i = 0; i < 6; ++i) {
    auto role = fn.getArgAttrOfType<StringAttr>(i, "rsi.input");
    if (!fn.getArgument(i).getType().isIndex() || !role || role.getValue() != roles[i])
      return fn.emitError("unexpected media budget unit");
  }
  const StringRef sites[] = {"reserve", "prepare", "dispatch", "retire"};
  auto it = fn.front().begin();
  Value lease, previous = fn.getArgument(0);
  for (unsigned i = 0; i < 4; ++i, ++it) {
    auto op = dyn_cast<func::CallOp>(&*it);
    if (!op || op.getCallee() != sites[i] || tag(op, "rsi.site") != sites[i] ||
        op.getNumResults() != 1 || !op.getResult(0).getType().isIndex() ||
        op.getNumOperands() != (i == 0 ? 6u : 2u))
      return fn.emitError("invalid media call at ") << sites[i];
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, op.getCalleeAttr());
    if (!decl || !decl.isExternal() || !decl->hasAttr("rsi.native") ||
        tag(decl, "rsi.impl") != ("host." + sites[i]).str() ||
        tag(decl, "rsi.contract") != ("media." + sites[i] + "@1").str())
      return fn.emitError("invalid media import");
    if (i == 0) {
      for (unsigned j = 0; j < 6; ++j)
        if (op.getOperand(j) != fn.getArgument(j))
          return fn.emitError("misrouted media budget");
      lease = op.getResult(0);
    } else {
      if (op.getOperand(0) != previous || op.getOperand(1) != lease)
        return fn.emitError("broken media lease at ") << sites[i];
      previous = op.getResult(0);
    }
  }
  auto ret = dyn_cast<func::ReturnOp>(&*it);
  if (!ret || ret.getOperand(0) != previous)
    return fn.emitError("expected retired media receipt");
  return success();
}

// Resume has three independent results. Query rows advance both cursors, but
// only a separate memory retains feature bytes beyond the complete prompt.
static LogicalResult verifyResume(func::FuncOp fn) {
  auto index = [](Type t) { return t.isIndex(); };
  if (fn.getName() != "resume" || tag(fn, "rsi.contract") != "media.resume@1" ||
      !fn.getBody().hasOneBlock() || fn.getNumArguments() != 5 || fn.getNumResults() != 3 ||
      !llvm::all_of(fn.getArgumentTypes(), index) || !llvm::all_of(fn.getResultTypes(), index))
    return fn.emitError("invalid media resume ABI");
  for (Operation &op : fn.front())
    if (!isa<arith::ConstantOp, arith::CmpIOp, arith::AddIOp, arith::SelectOp, func::ReturnOp>(op))
      return op.emitError("unexpected media resume effect");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret)
    return fn.emitError("missing media resume coordinates");
  auto a = fn.getArguments();
  for (unsigned i = 0; i < 2; ++i) {
    auto add = ret.getOperand(i).getDefiningOp<arith::AddIOp>();
    if (!add || !((add.getLhs() == a[i] && add.getRhs() == a[4]) ||
                  (add.getLhs() == a[4] && add.getRhs() == a[i])))
      return fn.emitError("wrong media resume coordinates");
  }
  auto bytes = ret.getOperand(2).getDefiningOp<arith::SelectOp>();
  if (!bytes || bytes.getTrueValue() != a[3] || !matchPattern(bytes.getFalseValue(), m_Zero()))
    return fn.emitError("wrong retained memory");
  auto keep = bytes.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!keep || keep.getPredicate() != arith::CmpIPredicate::ne || keep.getLhs() != a[2] ||
      !matchPattern(keep.getRhs(), m_Zero()))
    return fn.emitError("wrong memory condition");
  return success();
}

// RFC 0031. Pure selection over a host-proven intersection. No handle is an operand.
static LogicalResult verifyRecovery(func::FuncOp fn) {
  if (fn.getName() != "recover" || tag(fn, "rsi.contract") != "state.recover@1" ||
      !fn.getBody().hasOneBlock() || fn.getNumArguments() != 8 || fn.getNumResults() != 3)
    return fn.emitError("invalid recovery ABI");
  for (auto [i, t] : llvm::enumerate(fn.getArgumentTypes()))
    if (i < 4 ? !t.isIndex() : !t.isSignlessInteger(1))
      return fn.emitError("invalid recovery ABI");
  for (auto [i, t] : llvm::enumerate(fn.getResultTypes()))
    if (i == 2 ? !t.isIndex() : !t.isSignlessInteger(1))
      return fn.emitError("invalid recovery ABI");
  for (Operation &op : fn.front())
    if (!isa<arith::ConstantOp, arith::CmpIOp, arith::AndIOp, arith::OrIOp,
             arith::XOrIOp, arith::SelectOp, func::ReturnOp>(op))
      return op.emitError("unexpected recovery effect");
  auto ret = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  if (!ret)
    return fn.emitError("missing recovery decision");
  auto a = fn.getArguments();
  auto end = ret.getOperand(2).getDefiningOp<arith::SelectOp>();
  if (!end || end.getTrueValue() != a[1] || end.getFalseValue() != a[0])
    return fn.emitError("wrong recovery endpoint");
  auto ok = end.getCondition().getDefiningOp<arith::OrIOp>();
  if (!ok || ok.getLhs() != ret.getOperand(0) || ok.getRhs() != ret.getOperand(1))
    return fn.emitError("missing recovery decision");

  // Classify leaves, independent of the association of conjunctions. An unrecognized
  // leaf cannot substitute for an identity, completion, readout or endpoint check.
  enum { Same = 1, Ready = 2, Forward = 4, Left = 8, Right = 16, Row = 32,
         More = 64, Allowed = 128, Missing = 256 };
  constexpr unsigned live = Same | Ready | Forward, covered = Left | Right | Row;
  auto terms = [&](Value root, Value &negated) -> unsigned {
    SmallVector<Value> todo{root};
    llvm::SmallDenseSet<Value> seen;
    unsigned mask = 0;
    while (!todo.empty()) {
      Value v = todo.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto both = v.getDefiningOp<arith::AndIOp>()) {
        todo.push_back(both.getLhs());
        todo.push_back(both.getRhs());
      } else if (auto neg = v.getDefiningOp<arith::XOrIOp>()) {
        if (negated || !matchPattern(neg.getRhs(), m_One()))
          return 0;
        negated = neg.getLhs();
        mask |= Missing;
      } else if (auto cmp = v.getDefiningOp<arith::CmpIOp>()) {
        using P = arith::CmpIPredicate;
        auto matches = [&](P pred, unsigned i, unsigned j) {
          return cmp.getPredicate() == pred && cmp.getLhs() == a[i] && cmp.getRhs() == a[j];
        };
        if (matches(P::ule, 0, 1)) mask |= Forward;
        else if (matches(P::ule, 2, 1)) mask |= Left;
        else if (matches(P::ule, 1, 3)) mask |= Right;
        else if (matches(P::ult, 0, 1)) mask |= More;
        else return 0;
      } else if (v == a[4]) mask |= Same;
      else if (v == a[5]) mask |= Ready;
      else if (v == a[6]) mask |= Row;
      else if (v == a[7]) mask |= Allowed;
      else return 0;
    }
    return mask;
  };
  Value negated;
  if (terms(ret.getOperand(0), negated) != (live | covered) ||
      terms(ret.getOperand(1), negated) != (live | Missing | More | Allowed) ||
      !negated || terms(negated, negated) != covered)
    return fn.emitError("incomplete recovery guard");
  return success();
}

static LogicalResult verifyFunction(func::FuncOp fn) {
  auto contract = tag(fn, "rsi.contract");
  if (contract.starts_with("state.recover@") || fn.getName() == "recover")
    return verifyRecovery(fn);
  if (contract == "resource.access@1" || fn->hasAttr("rsi.resources"))
    return verifyAccess(fn);
  if (contract.starts_with("resource.") || fn.getName() == "borrow") {
    if (contract != "resource.borrow@1")
      return fn.emitError("unknown resource borrow version");
    return verifyStorage(fn, false, true);
  }
  if (contract == "engine.media_round@1" && failed(verifyMediaRound(fn)))
    return failure();
  if (fn->hasAttr("rsi.contract") && contract.empty())
    return fn.emitError("expected a non-empty rsi.contract");
  if ((contract == "storage.gather@1" || contract == "storage.scatter@1") &&
      failed(verifyStorage(fn, contract == "storage.gather@1")))
    return failure();
  if (contract == "model.segment@1" &&
      (fn.getName() != "segment" || !fn.getBody().hasOneBlock() || fn.getNumArguments() != 4 ||
       !llvm::all_of(fn.getArgumentTypes(), [](Type t) { return t.isIndex(); }) ||
       fn.getNumResults() != 2 || !fn.getResultTypes()[0].isIndex() ||
       !fn.getResultTypes()[1].isSignlessInteger(1)))
    return fn.emitError("invalid model segment signature");
  bool decoder = contract == "neox.packed_extend@1" || contract == "qwen35.packed_extend@1" ||
                 contract == "qwen35.packed_extend@2" || contract == "qwen35.image_extend@1";
  if (decoder) {
    if (failed(verifyResources(fn)) ||
        (contract == "qwen35.image_extend@1" && failed(verifyImageEntry(fn))) ||
        failed(verifyDecoderInputs(fn)))
      return failure();
  } else if (contract == "blip.image_encode@1" || contract == "blip.memory_extend@1") {
    if (failed(verifyBlip(fn, contract == "blip.image_encode@1")))
      return failure();
  } else if (contract == "media.cross@1") {
    if (failed(verifyCross(fn)))
      return failure();
  } else if (contract == "qwen35.image_encode@1") {
    if (failed(verifyEncoderInputs(fn)))
      return failure();
  } else if ((fn.getName() == "extend" || fn.getName() == "encode" || fn.getName() == "cross") &&
             fn.getNumArguments() && fn.getArgAttr(0, "rsi.input")) {
    return fn.emitError("unknown model input contract");
  }
  if ((decoder || contract == "qwen35.image_encode@1" || contract == "media.cross@1") &&
      failed(verifyModelEffects(fn)))
    return failure();
  if ((contract == "graph.prepare@1" || contract == "graph.submit@1") &&
      failed(verifyGraph(fn, contract == "graph.prepare@1")))
    return failure();
  if (fn->hasAttr("rsi.group") && fn->hasAttr("rsi.cuts") && contract != "plan.distributed@1")
    return fn.emitError("expected distributed plan contract");
  if (contract == "plan.distributed@1" && failed(verifyDistributed(fn)))
    return failure();
  if (contract == "spec.round@1" && failed(verifyRound(fn)))
    return failure();
  if (contract.starts_with("media.resume@") || fn.getName() == "resume")
    return verifyResume(fn);
  if (contract.starts_with("state.transfer@") || fn.getName() == "handoff" || fn->hasAttr("rsi.wire")) {
    if (contract != "state.transfer@1" || fn.getName() != "handoff")
      return fn.emitError("invalid transfer entry");
    return verifyTransfer(fn);
  }
  if (contract == "engine.streams@1" && failed(verifyStreams(fn)))
    return failure();
  if (contract == "plan.step@1" && (failed(verifyEvents(fn)) || failed(verifyScratch(fn))))
    return failure();
  if (contract == "state.pair@1" || contract == "qwen35.stage@1" ||
      contract == "state.kv@1" || contract == "state.packed@1")
    return verifyStage(fn, contract);
  if (contract.starts_with("plan.stage@") || fn.getName() == "stage_private")
    return verifyPrivateStage(fn);
  if (contract == "qwen35.linear_attention@1" && !fn.isExternal()) {
    // This expansion explicitly extracts one row in decode_project. The
    // original unexpanded import still permits multi-token prefill.
    auto rows = fn->getAttrOfType<IntegerAttr>("rsi.rows");
    if (!rows || !rows.getType().isInteger(64) || rows.getInt() != 1)
      return fn.emitError("expected one-row decode expansion");
  }
  if (fn->hasAttr("rsi.selected_site")) {
    auto rows = fn->getAttrOfType<DenseI64ArrayAttr>("rsi.rows");
    if (!fn.isExternal() || !fn->hasAttr("rsi.native") || !rows ||
        tag(fn, "rsi.selected_site").empty() || tag(fn, "rsi.impl").empty() ||
        tag(fn, "rsi.target").empty() || tag(fn, "rsi.artifact").size() != 64 ||
        (contract != "qwen35.packed.mlp@1" && contract != "qwen35.packed.lora_mlp@1" &&
         contract != "qwen35.packed.segment_mlp@1"))
      return fn.emitError("incomplete packed binding");
    if (contract == "qwen35.packed.segment_mlp@1") {
      auto type = fn.getFunctionType();
      if (rows.size() != 1 || rows[0] != 1 || type.getNumInputs() != 5 ||
          type.getNumResults() != 1 || type.getInput(0) != type.getResult(0) ||
          tag(fn, "rsi.impl") != "torch.segment_mlp" ||
          tag(fn, "rsi.selected_site") != "decoder.layers[0].mlp")
        return fn.emitError("invalid single-row image binding");
    }
    int64_t last = 0;
    for (int64_t row : rows.asArrayRef()) {
      if (row <= last || row >= (int64_t{1} << 31))
        return fn.emitError("invalid packed row domain");
      last = row;
    }
  }
  if (contract == "nn.silu_mul@1") {
    auto isMatrix = [](Type t, int64_t width) {
      auto m = dyn_cast<RankedTensorType>(t);
      return m && m.getRank() == 2 && m.isDynamicDim(0) &&
             m.getDimSize(1) == width && m.getElementType().isBF16();
    };
    auto type = fn.getFunctionType();
    if (type.getNumInputs() != 1 || type.getNumResults() != 1 ||
        !isMatrix(type.getInput(0), 37888) ||
        !isMatrix(type.getResult(0), 18944))
      return fn.emitError("incorrect nn.silu_mul@1 signature");
  }
  llvm::StringSet<> sites;
  AttendAppend attention;
  auto result = fn.walk([&](Operation *op) -> WalkResult {
    if (isa<StagePair>(op)) {
      op->emitError("stage_pair outside a state contract");
      return WalkResult::interrupt();
    }
    if (auto append = dyn_cast<AttendAppend>(op)) {
      if (attention) {
        append.emitOpError("only one lease consumption supported");
        return WalkResult::interrupt();
      }
      attention = append;
    } else if (!op->hasAttr("rsi.site")) {
      return WalkResult::advance();
    }
    auto site = tag(op, "rsi.site");
    if (site.empty() || !sites.insert(site).second) {
      op->emitError("expected a unique non-empty rsi.site");
      return WalkResult::interrupt();
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && callee->hasAttr("rsi.selected_site") &&
          tag(callee, "rsi.selected_site") != site) {
        op->emitError("specialized implementation at wrong site");
        return WalkResult::interrupt();
      }
      if (!callee || tag(callee, "rsi.contract").empty()) {
        call.emitOpError("tagged calls require a contracted callee");
        return WalkResult::interrupt();
      }
    } else if (!isa<AttendAppend>(op)) {
      op->emitError("unsupported rsi.site owner");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  auto state = [](Type t) { return isa<ViewType, LeaseType, DeltaType>(t); };
  if (contract == "nn.attend_append@1" || attention ||
      llvm::any_of(fn.getArgumentTypes(), state) ||
      llvm::any_of(fn.getResultTypes(), state)) {
    if (contract != "nn.attend_append@1" || !attention)
      return fn.emitError(
          "expected typed rsi.attend_append with nn.attend_append@1");
    return verifyAttention(fn, attention);
  }
  return success();
}

struct VerifyProgram : PassWrapper<VerifyProgram, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyProgram)
  StringRef getArgument() const final { return "rsi-verify-program"; }
  StringRef getDescription() const final {
    return "Verify RSI sites and state ownership";
  }
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      if (failed(verifyFunction(fn)))
        return signalPassFailure();
  }
};
} // namespace rsi

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<rsi::RSIDialect, func::FuncDialect, affine::AffineDialect,
                  arith::ArithDialect, linalg::LinalgDialect, math::MathDialect,
                  memref::MemRefDialect, tensor::TensorDialect, scf::SCFDialect>();
  PassRegistration<rsi::VerifyProgram>();
  registerTransformsPasses();
  return failed(MlirOptMain(argc, argv, "RSI model verifier\n", registry));
}
