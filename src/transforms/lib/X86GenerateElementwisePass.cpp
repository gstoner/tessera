//===- X86GenerateElementwisePass.cpp - generated x86 elementwise kernels -===//
//
// X86-ISA-TIER-1 V2 (first family): the x86 Target IR calls the hand-written
// AVX-512 C kernels `tessera_x86_avx512_unary_f32` / `..._binary_f32`. With a
// declared x86-64 level, this pass gives each such call a compiler-generated
// definition instead: a function with the same C ABI, specialized to the call's
// `kind`, whose body is an MLIR vector loop of the level's f32 width plus a
// scalar tail. LLVM then compiles it for that level (llc -mcpu=<level>), so the
// same Tile kernel runs on hosts without AVX-512 -- one lowering path, the
// level an attribute (Decision #19 amended, #31).
//
// The `tessera_x86.abi_call` marker of each rewritten call records
// abi = "tessera_x86_generated" and the level, so the arbiter (Decision #28)
// can tell generated work from delegated shim work.
//
// Semantics follow the C kernels' vector body exactly (the differential is
// tests/unit/test_x86_generated_elementwise.py). One known difference: the C
// kernel computes `mod` with a fused multiply-add in its 16-lane body but an
// unfused expression in its scalar tail; the generated kernel fuses
// everywhere, so it matches the C kernel's body, not its tail.
//
// `tessera-x86-generated-to-llvm` keeps only the generated functions and
// lowers them to the LLVM dialect for translation.
//
//===----------------------------------------------------------------------===//

#include "Tessera/Transforms/Passes.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

#include <algorithm>
#include <optional>

using namespace mlir;

namespace {

constexpr llvm::StringLiteral kUnarySymbol = "tessera_x86_avx512_unary_f32";
constexpr llvm::StringLiteral kBinarySymbol = "tessera_x86_avx512_binary_f32";
constexpr llvm::StringLiteral kGeneratedAttr = "tessera_x86.generated";
constexpr llvm::StringLiteral kLevelAttr = "tessera_x86.level";

/// f32 lanes per vector register at each named level: SSE (x86-64, -v2),
/// AVX2 (-v3), AVX-512 (-v4).
std::optional<int64_t> levelWidth(StringRef level) {
  return llvm::StringSwitch<std::optional<int64_t>>(level)
      .Case("x86-64", 4)
      .Case("x86-64-v2", 4)
      .Case("x86-64-v3", 8)
      .Case("x86-64-v4", 16)
      .Default(std::nullopt);
}

// Kind numbering is the C ABI's (TileToX86Pass / avx512_{unary,binary}_f32).
std::optional<StringRef> unaryKind(int64_t kind) {
  switch (kind) {
  case 0: return StringRef("sqrt");
  case 1: return StringRef("rsqrt");
  case 2: return StringRef("reciprocal");
  case 3: return StringRef("abs");
  case 5: return StringRef("sign");
  case 6: return StringRef("floor");
  case 7: return StringRef("ceil");
  case 8: return StringRef("trunc");
  case 9: return StringRef("round");
  default: return std::nullopt;
  }
}

std::optional<StringRef> binaryKind(int64_t kind) {
  switch (kind) {
  case 0: return StringRef("sub");
  case 1: return StringRef("div");
  case 2: return StringRef("maximum");
  case 3: return StringRef("minimum");
  case 4: return StringRef("add");
  case 5: return StringRef("mul");
  case 6: return StringRef("mod");
  case 7: return StringRef("floor_div");
  default: return std::nullopt;
  }
}

/// A float constant of `type` (f32 or a vector of f32).
Value floatConstant(OpBuilder &b, Location loc, Type type, double value) {
  if (auto vec = dyn_cast<VectorType>(type))
    return b.create<arith::ConstantOp>(
        loc, vec, DenseElementsAttr::get(vec, b.getF32FloatAttr(value)));
  return b.create<arith::ConstantOp>(loc, type, b.getF32FloatAttr(value));
}

/// The elementwise operation, on f32 or on a vector of f32. No fast-math
/// flags: the result must equal the C kernel's IEEE result.
Value emitOp(OpBuilder &b, Location loc, bool binary, StringRef kind,
             Type type, Value x, Value y) {
  if (!binary) {
    if (kind == "sqrt") return b.create<math::SqrtOp>(loc, x);
    if (kind == "rsqrt")
      return b.create<arith::DivFOp>(loc, floatConstant(b, loc, type, 1.0),
                                     b.create<math::SqrtOp>(loc, x));
    if (kind == "reciprocal")
      return b.create<arith::DivFOp>(loc, floatConstant(b, loc, type, 1.0), x);
    if (kind == "abs") return b.create<math::AbsFOp>(loc, x);
    if (kind == "sign") {
      // Ordered compares, so NaN -> 0 (the C kernel's contract).
      Value zero = floatConstant(b, loc, type, 0.0);
      Value pos = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, x, zero);
      Value neg = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, zero);
      Value negOrZero = b.create<arith::SelectOp>(
          loc, neg, floatConstant(b, loc, type, -1.0), zero);
      return b.create<arith::SelectOp>(loc, pos, floatConstant(b, loc, type, 1.0),
                                       negOrZero);
    }
    if (kind == "floor") return b.create<math::FloorOp>(loc, x);
    if (kind == "ceil") return b.create<math::CeilOp>(loc, x);
    if (kind == "trunc") return b.create<math::TruncOp>(loc, x);
    if (kind == "round") return b.create<math::RoundEvenOp>(loc, x);
    return {};
  }
  if (kind == "sub") return b.create<arith::SubFOp>(loc, x, y);
  if (kind == "div") return b.create<arith::DivFOp>(loc, x, y);
  if (kind == "add") return b.create<arith::AddFOp>(loc, x, y);
  if (kind == "mul") return b.create<arith::MulFOp>(loc, x, y);
  // IEEE-754-2019 maximum/minimum: NaN propagates, -0.0 < +0.0 -- the C
  // kernels' fleet contract (2026-08-23).
  if (kind == "maximum") return b.create<arith::MaximumFOp>(loc, x, y);
  if (kind == "minimum") return b.create<arith::MinimumFOp>(loc, x, y);
  if (kind == "floor_div")
    return b.create<math::FloorOp>(loc, b.create<arith::DivFOp>(loc, x, y));
  if (kind == "mod") {
    // a - floor(a/b)*b, fused as the C kernel's vector body computes it.
    Value q = b.create<math::FloorOp>(loc, b.create<arith::DivFOp>(loc, x, y));
    return b.create<math::FmaOp>(loc, b.create<arith::NegFOp>(loc, q), y, x);
  }
  return {};
}

/// Define `name` with the C ABI of the unary or binary kernel:
///   unary  (x: ptr, n: i64, out: ptr, kind: i32)
///   binary (a: ptr, b: ptr, n: i64, out: ptr, kind: i32)
/// `kind` is part of the ABI and ignored: the body is specialized to `kind`.
func::FuncOp defineKernel(ModuleOp module, StringRef name, bool binary,
                          StringRef kind, StringRef level, int64_t width) {
  MLIRContext *ctx = module.getContext();
  Location loc = module.getLoc();
  OpBuilder b(ctx);
  b.setInsertionPointToEnd(module.getBody());
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i64 = b.getI64Type();
  Type i32 = b.getI32Type();
  Type f32 = b.getF32Type();
  SmallVector<Type> args = binary ? SmallVector<Type>{ptr, ptr, i64, ptr, i32}
                                  : SmallVector<Type>{ptr, i64, ptr, i32};
  auto fn = b.create<func::FuncOp>(loc, name, FunctionType::get(ctx, args, {}));
  fn->setAttr(kGeneratedAttr, b.getUnitAttr());
  fn->setAttr(kLevelAttr, b.getStringAttr(level));
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);

  Value inA = entry->getArgument(0);
  Value inB = binary ? entry->getArgument(1) : Value();
  Value n = entry->getArgument(binary ? 2 : 1);
  Value out = entry->getArgument(binary ? 3 : 2);

  Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  Value step = b.create<arith::ConstantIntOp>(loc, width, 64);
  Value bulk = b.create<arith::SubIOp>(loc, n, b.create<arith::RemSIOp>(loc, n, step));

  // Body over `[lo, hi)` in steps of `stride`, on values of `type`.
  auto loop = [&](Value lo, Value hi, Value stride, Type type) {
    auto forOp = b.create<scf::ForOp>(loc, lo, hi, stride);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(forOp.getBody());
    Value i = forOp.getInductionVar();
    auto load = [&](Value base) -> Value {
      Value address = b.create<LLVM::GEPOp>(loc, ptr, f32, base, ValueRange{i});
      return b.create<LLVM::LoadOp>(loc, type, address, /*alignment=*/4);
    };
    Value x = load(inA);
    Value y = binary ? load(inB) : Value();
    Value result = emitOp(b, loc, binary, kind, type, x, y);
    Value address = b.create<LLVM::GEPOp>(loc, ptr, f32, out, ValueRange{i});
    b.create<LLVM::StoreOp>(loc, result, address, /*alignment=*/4);
  };
  loop(zero, bulk, step, VectorType::get({width}, f32));
  loop(bulk, n, one, f32);
  b.create<func::ReturnOp>(loc);
  return fn;
}

struct X86GenerateElementwisePass
    : PassWrapper<X86GenerateElementwisePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(X86GenerateElementwisePass)

  X86GenerateElementwisePass() = default;
  explicit X86GenerateElementwisePass(StringRef level) { levelOpt = level.str(); }
  X86GenerateElementwisePass(const X86GenerateElementwisePass &other)
      : PassWrapper(other) {}

  Option<std::string> levelOpt{
      *this, "level",
      llvm::cl::desc("x86-64 level to generate for: x86-64, x86-64-v2, "
                     "x86-64-v3 or x86-64-v4"),
      llvm::cl::init("")};

  StringRef getArgument() const final { return "tessera-x86-generate-elementwise"; }
  StringRef getDescription() const final {
    return "Give x86 unary/binary f32 kernel calls generated definitions at a "
           "declared x86-64 level";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect,
                    math::MathDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::optional<int64_t> width = levelWidth(levelOpt);
    if (!width) {
      module.emitError("tessera-x86-generate-elementwise: level '")
          << levelOpt << "' is not x86-64, x86-64-v2, x86-64-v3 or x86-64-v4";
      return signalPassFailure();
    }
    std::string levelTag = levelOpt;
    std::replace(levelTag.begin(), levelTag.end(), '-', '_');

    SmallVector<func::CallOp> calls;
    module.walk([&](func::CallOp call) {
      if (call.getCallee() == kUnarySymbol || call.getCallee() == kBinarySymbol)
        calls.push_back(call);
    });
    if (calls.empty()) {
      module.emitError("tessera-x86-generate-elementwise found no x86 unary or "
                       "binary f32 kernel call to generate");
      return signalPassFailure();
    }

    llvm::StringMap<func::FuncOp> defined;
    for (func::CallOp call : calls) {
      bool binary = call.getCallee() == kBinarySymbol;
      Value kindValue = call.getOperands().back();
      auto kindConst = kindValue.getDefiningOp<arith::ConstantIntOp>();
      if (!kindConst) {
        call.emitError("generated x86 elementwise kernel needs a constant kind");
        return signalPassFailure();
      }
      int64_t kindNumber = kindConst.value();
      std::optional<StringRef> kind =
          binary ? binaryKind(kindNumber) : unaryKind(kindNumber);
      if (!kind) {
        call.emitError("generated x86 elementwise kernel has no definition for ")
            << (binary ? "binary" : "unary") << " kind " << kindNumber;
        return signalPassFailure();
      }
      std::string name = ("tessera_x86_gen_" + levelTag + "_" +
                          (binary ? "binary_" : "unary_") + *kind + "_f32").str();
      if (!defined.count(name))
        defined[name] = defineKernel(module, name, binary, *kind, levelOpt, *width);
      StringRef original = call.getCallee();
      // Retarget the shim marker for this call, if present just before it.
      if (Operation *prev = call->getPrevNode()) {
        if (prev->getName().getStringRef() == "tessera_x86.abi_call") {
          auto symbol = prev->getAttrOfType<StringAttr>("symbol");
          if (symbol && symbol.getValue() == original) {
            OpBuilder b(prev);
            prev->setAttr("symbol", b.getStringAttr(name));
            prev->setAttr("abi", b.getStringAttr("tessera_x86_generated"));
            prev->setAttr("level", b.getStringAttr(levelOpt));
          }
        }
      }
      call.setCallee(name);
    }

    // Drop the now-unused shim declarations.
    for (StringRef shim : {StringRef(kUnarySymbol), StringRef(kBinarySymbol)}) {
      auto decl = module.lookupSymbol<func::FuncOp>(shim);
      if (decl && decl.isExternal() &&
          SymbolTable::symbolKnownUseEmpty(decl, module))
        decl.erase();
    }
    module->setAttr(kLevelAttr, StringAttr::get(&getContext(), levelOpt));
  }
};

/// Keep only the generated kernel definitions, so the module lowers to LLVM
/// without the Target IR's launch wrapper and markers.
struct X86KeepGeneratedKernelsPass
    : PassWrapper<X86KeepGeneratedKernelsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(X86KeepGeneratedKernelsPass)

  StringRef getArgument() const final { return "tessera-x86-keep-generated-kernels"; }
  StringRef getDescription() const final {
    return "Erase everything but tessera_x86.generated functions";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<Operation *> erase;
    unsigned kept = 0;
    for (Operation &op : module.getBody()->getOperations()) {
      auto fn = dyn_cast<func::FuncOp>(op);
      if (fn && fn->hasAttr(kGeneratedAttr) && !fn.isExternal()) {
        ++kept;
        continue;
      }
      erase.push_back(&op);
    }
    if (kept == 0) {
      module.emitError("no tessera_x86.generated kernel to lower");
      return signalPassFailure();
    }
    for (Operation *op : erase)
      op->erase();
    // Module attributes name dialects (tessera.*) the LLVM translation does not
    // know; the kernels carry their own level attribute.
    for (NamedAttribute attr : llvm::to_vector(module->getAttrs()))
      if (attr.getName().strref().starts_with("tessera"))
        module->removeAttr(attr.getName());
  }
};

} // namespace

namespace tessera {

std::unique_ptr<Pass> createX86GenerateElementwisePass(StringRef level) {
  return std::make_unique<X86GenerateElementwisePass>(level);
}

void registerX86GeneratedKernelPasses() {
  ::mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return std::make_unique<X86GenerateElementwisePass>();
  });
  ::mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return std::make_unique<X86KeepGeneratedKernelsPass>();
  });
  ::mlir::PassPipelineRegistration<>(
      "tessera-x86-generated-to-llvm",
      "Lower generated x86 kernels (tessera_x86.generated) to the LLVM dialect",
      [](OpPassManager &pm) {
        pm.addPass(std::make_unique<X86KeepGeneratedKernelsPass>());
        pm.addPass(createSCFToControlFlowPass());
        pm.addPass(createConvertMathToLLVMPass());
        pm.addPass(createArithToLLVMConversionPass());
        pm.addPass(createConvertControlFlowToLLVMPass());
        pm.addPass(createConvertFuncToLLVMPass());
        pm.addPass(createReconcileUnrealizedCastsPass());
      });
}

} // namespace tessera
