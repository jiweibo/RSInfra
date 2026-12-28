// Standalone, registered MLIR dialect. No IREE objects are linked into rsi-opt.
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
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
struct CommittedKV : SideEffects::Resource::Base<CommittedKV> {
  StringRef getName() final { return "rsi.committed_kv"; }
};
struct TentativeKV : SideEffects::Resource::Base<TentativeKV> {
  StringRef getName() final { return "rsi.tentative_kv"; }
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
  addAttributes<MaskAttr>();
  addOperations<AttendAppend>();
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
      !has(MemoryEffects::Read::get(), CommittedKV::get(), op.getView()) ||
      !has(MemoryEffects::Write::get(), TentativeKV::get(), op.getLease()))
    return op.emitOpError("incorrect committed read or tentative write");
  return success();
}

static StringRef tag(Operation *op, StringRef name) {
  auto attr = op->getAttrOfType<StringAttr>(name);
  return attr ? attr.getValue() : StringRef();
}

static LogicalResult verifyFunction(func::FuncOp fn) {
  auto contract = tag(fn, "rsi.contract");
  if (fn->hasAttr("rsi.contract") && contract.empty())
    return fn.emitError("expected a non-empty rsi.contract");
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
    return "Verify RSI sites and KV ownership";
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
                  tensor::TensorDialect, scf::SCFDialect>();
  PassRegistration<rsi::VerifyProgram>();
  registerTransformsPasses();
  return failed(MlirOptMain(argc, argv, "RSI model verifier\n", registry));
}
