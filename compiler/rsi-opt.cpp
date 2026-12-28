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
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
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
  if (getUpdate().getKind() == "append") {
    if (x != y || !tail(x, {2, 256}))
      return emitOpError("expected a packed KV pair");
  } else if (!tail(x, {6144, 4}) || !tail(y, {16, 128, 128}) ||
             !y.getElementType().isF32()) {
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
static LogicalResult verifyStage(func::FuncOp fn, bool full) {
  unsigned count = full ? 24 : 1;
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
    if (full && (group != "layer" + std::to_string(i) || kv != (i % 4 == 3)))
      return op.emitOpError("unexpected Qwen state group or update");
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

static LogicalResult verifyFunction(func::FuncOp fn) {
  auto contract = tag(fn, "rsi.contract");
  if (fn->hasAttr("rsi.contract") && contract.empty())
    return fn.emitError("expected a non-empty rsi.contract");
  if (contract == "state.pair@1" || contract == "qwen35.stage@1")
    return verifyStage(fn, contract == "qwen35.stage@1");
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
        contract != "qwen35.packed.mlp@1")
      return fn.emitError("incomplete packed binding");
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
