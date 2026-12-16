//===- X86GenerateElementwisePass.cpp - generated x86 elementwise kernels -===//
//
// X86-ISA-TIER-1 V2: the x86 Target IR calls hand-written AVX-512 C
// elementwise kernels (`tessera_x86_avx512_{unary,binary,predicate,compare}
// _f32`, `..._logical_i8`, `..._bitwise_i32`, `..._where_f32`). With a
// declared x86-64 level, this pass gives each such call a compiler-generated
// definition instead: a function with the same C ABI, specialized to the
// call's `kind`, whose body is an MLIR vector loop plus a scalar tail. The
// lane count is the level's register width over the kernel's widest element
// (16/16/32/64 bytes for x86-64/-v2/-v3/-v4). LLVM then compiles it for that
// level (llc -mcpu=<level>), so the same Tile kernel runs on hosts without
// AVX-512 -- one lowering path, the level an attribute (Decision #19
// amended, #31).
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
// The approximated families (transcendental, pow, silu_mul) are generated from
// math ops that tessera-x86-approximate-generated-math replaces with MLIR's
// polynomial approximations. Their contract is the C kernels' error budget
// (libm within atol/rtol 2e-5), not bit equality. lgamma and digamma have no
// math op and are refused.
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
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Approximation.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

#include <algorithm>
#include <limits>
#include <optional>

using namespace mlir;

namespace {

constexpr llvm::StringLiteral kGeneratedAttr = "tessera_x86.generated";
constexpr llvm::StringLiteral kLevelAttr = "tessera_x86.level";
/// Marks a libm declaration a generated kernel calls on its guarded slow path.
constexpr llvm::StringLiteral kLibmAttr = "tessera_x86.libm";
/// Marks a generated kernel whose family is approximated (an error budget,
/// not bit equality), so its fma/floor/roundeven may be rewritten for levels
/// without the instruction.
constexpr llvm::StringLiteral kApproximatedAttr = "tessera_x86.approximated";
/// Above this |x| the f32 trig range reduction degrades; the C kernel
/// recomputes such lanes with libm, and so does the generated kernel.
constexpr double kTrigReduceLimit = 8192.0;

/// Vector register bytes at each named level: SSE (x86-64, -v2), AVX2 (-v3),
/// AVX-512 (-v4). A kernel's lane count is this over its widest element.
std::optional<int64_t> levelRegisterBytes(StringRef level) {
  return llvm::StringSwitch<std::optional<int64_t>>(level)
      .Case("x86-64", 16)
      .Case("x86-64-v2", 16)
      .Case("x86-64-v3", 32)
      .Case("x86-64-v4", 64)
      .Default(std::nullopt);
}

/// The C ABI a hand-written kernel exposes (TileToX86Pass emits these calls).
enum class Abi {
  Unary,  // (x: ptr, n: i64, out: ptr, kind: i32)
  Binary, // (a: ptr, b: ptr, n: i64, out: ptr, kind: i32); b may be null
  Where,  // (cond: ptr, a: ptr, b: ptr, n: i64, out: ptr)
  Pair,   // (a: ptr, b: ptr, n: i64, out: ptr); one kernel per symbol
};

enum class Elem { F32, I8, I32 };

/// One hand-written elementwise kernel this pass can replace. Kind numbering
/// is the C ABI's (TileToX86Pass / avx512_<family>_<suffix>.cpp).
struct Family {
  StringRef symbol;
  StringRef name;   // family name in the generated symbol
  StringRef suffix; // storage suffix in the generated symbol
  Abi abi;
  Elem in;
  Elem out;
  ArrayRef<StringRef> kinds; // index = kind number; "" = no such kind
};

const StringRef kUnaryKinds[] = {"sqrt", "rsqrt", "reciprocal", "abs", "",
                                 "sign", "floor", "ceil",       "trunc", "round"};
const StringRef kBinaryKinds[] = {"sub", "div", "maximum", "minimum",
                                  "add", "mul", "mod",     "floor_div"};
const StringRef kPredicateKinds[] = {"isnan", "isinf", "isfinite"};
const StringRef kCompareKinds[] = {"eq", "ne", "lt", "le", "gt", "ge"};
const StringRef kLogicalKinds[] = {"and", "or", "xor", "not"};
const StringRef kBitwiseKinds[] = {"and", "or", "xor", "not", "popcount"};
const StringRef kWhereKinds[] = {"where"};
// lgamma and digamma have no math op and no MLIR approximation; their slots
// stay empty, so a call for them is refused.
const StringRef kTranscendentalKinds[] = {
    "exp",  "log",   "tanh", "sigmoid", "silu", "gelu",  "erf",
    "softplus", "expm1", "log1p", "cos", "tan", "sinh",  "cosh",
    "asin", "acos",  "atan", "erfc",    "sin",  "",      ""};
const StringRef kPowKinds[] = {"pow"};
const StringRef kSiluMulKinds[] = {"silu_mul"};

const Family kFamilies[] = {
    {"tessera_x86_avx512_unary_f32", "unary", "f32", Abi::Unary, Elem::F32,
     Elem::F32, kUnaryKinds},
    {"tessera_x86_avx512_binary_f32", "binary", "f32", Abi::Binary, Elem::F32,
     Elem::F32, kBinaryKinds},
    {"tessera_x86_avx512_predicate_f32", "predicate", "f32", Abi::Unary,
     Elem::F32, Elem::I8, kPredicateKinds},
    {"tessera_x86_avx512_compare_f32", "compare", "f32", Abi::Binary, Elem::F32,
     Elem::I8, kCompareKinds},
    {"tessera_x86_avx512_logical_i8", "logical", "i8", Abi::Binary, Elem::I8,
     Elem::I8, kLogicalKinds},
    {"tessera_x86_avx512_bitwise_i32", "bitwise", "i32", Abi::Binary, Elem::I32,
     Elem::I32, kBitwiseKinds},
    {"tessera_x86_avx512_where_f32", "where", "f32", Abi::Where, Elem::F32,
     Elem::F32, kWhereKinds},
    {"tessera_x86_avx512_transcendental_f32", "transcendental", "f32",
     Abi::Unary, Elem::F32, Elem::F32, kTranscendentalKinds},
    {"tessera_x86_avx512_pow_f32", "pow", "f32", Abi::Pair, Elem::F32,
     Elem::F32, kPowKinds},
    {"tessera_x86_avx512_silu_mul_f32", "silu_mul", "f32", Abi::Pair,
     Elem::F32, Elem::F32, kSiluMulKinds},
};

/// Whether the family's ABI carries no kind argument (one kernel per symbol).
bool fixedKind(const Family &family) {
  return family.abi == Abi::Where || family.abi == Abi::Pair;
}

const Family *familyFor(StringRef symbol) {
  for (const Family &family : kFamilies)
    if (family.symbol == symbol)
      return &family;
  return nullptr;
}

Type elemType(MLIRContext *ctx, Elem elem) {
  switch (elem) {
  case Elem::F32: return Float32Type::get(ctx);
  case Elem::I8: return IntegerType::get(ctx, 8);
  case Elem::I32: return IntegerType::get(ctx, 32);
  }
  llvm_unreachable("elem");
}

int64_t elemBytes(Elem elem) { return elem == Elem::I8 ? 1 : 4; }

/// Kinds of a binary-ABI family that read only `a` (the C kernel is passed a
/// null `b` for them and must not load it).
bool readsOnlyA(const Family &family, StringRef kind) {
  return (family.name == "logical" && kind == "not") ||
         (family.name == "bitwise" && (kind == "not" || kind == "popcount"));
}

/// `type` with the element type of `scalar`, keeping any vector shape.
Type like(Type type, Type scalar) {
  if (auto vec = dyn_cast<VectorType>(type))
    return VectorType::get(vec.getShape(), scalar);
  return scalar;
}

/// A splat constant of `type` (a scalar or a vector type).
Value constant(OpBuilder &b, Location loc, Type type, Attribute scalar) {
  if (auto vec = dyn_cast<VectorType>(type))
    return b.create<arith::ConstantOp>(loc, vec, DenseElementsAttr::get(vec, scalar));
  return b.create<arith::ConstantOp>(loc, type, cast<TypedAttr>(scalar));
}

Value floatConstant(OpBuilder &b, Location loc, Type type, double value) {
  return constant(b, loc, type, b.getF32FloatAttr(value));
}

Value intConstant(OpBuilder &b, Location loc, Type type, int64_t value) {
  Type scalar = getElementTypeOrSelf(type);
  return constant(b, loc, type, b.getIntegerAttr(scalar, value));
}

/// i1 (or a vector of i1) -> 0/1 bytes, the C kernels' bool storage.
Value toByte(OpBuilder &b, Location loc, Value predicate) {
  return b.create<arith::ExtUIOp>(
      loc, like(predicate.getType(), b.getIntegerType(8)), predicate);
}

/// `approx` (the polynomial result for x) with the lanes where |x| exceeds
/// kTrigReduceLimit, or is NaN, recomputed by libm `libm`, as the C kernel
/// does for the large ones. The libm
/// call sits behind a branch taken only when some lane is out of range, so
/// the common case stays vector code.
Value trigWithLibmFallback(OpBuilder &b, Location loc, Value x, Value approx,
                           StringRef libm) {
  auto module = b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  Type f32 = b.getF32Type();
  if (!module.lookupSymbol<func::FuncOp>(libm)) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    auto decl = b.create<func::FuncOp>(loc, libm, b.getFunctionType({f32}, {f32}));
    decl.setPrivate();
    decl->setAttr(kLibmAttr, b.getUnitAttr());
  }
  Type type = x.getType();
  // Unordered: NaN lanes take libm too (and come out NaN); the polynomial
  // path reduced 0 in their place.
  Value big = b.create<arith::CmpFOp>(
      loc, arith::CmpFPredicate::UGT, b.create<math::AbsFOp>(loc, x),
      floatConstant(b, loc, type, kTrigReduceLimit));
  auto vec = dyn_cast<VectorType>(type);
  Value anyBig = vec ? b.create<vector::ReductionOp>(loc, vector::CombiningKind::OR, big)
                           .getResult()
                     : big;
  auto ifOp = b.create<scf::IfOp>(loc, TypeRange{type}, anyBig, /*withElse=*/true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&ifOp.getThenRegion().front());
    Value exact;
    if (vec) {
      exact = approx;
      for (int64_t lane = 0; lane < vec.getNumElements(); ++lane) {
        Value element = b.create<vector::ExtractOp>(loc, x, lane);
        Value result = b.create<func::CallOp>(loc, libm, TypeRange{f32}, element)
                           .getResult(0);
        exact = b.create<vector::InsertOp>(loc, result, exact, lane);
      }
      exact = b.create<arith::SelectOp>(loc, big, exact, approx);
    } else {
      exact = b.create<func::CallOp>(loc, libm, TypeRange{f32}, x).getResult(0);
    }
    b.create<scf::YieldOp>(loc, exact);
    b.setInsertionPointToStart(&ifOp.getElseRegion().front());
    b.create<scf::YieldOp>(loc, approx);
  }
  return ifOp.getResult(0);
}

/// (sin x, cos x) for |x| up to kTrigReduceLimit: Cody-Waite reduction by
/// pi/2 with Cephes's three-part constant (the first part has 8 significant
/// bits, so k * part is exact for every k this range needs; no FMA, which
/// x86-64 and -v2 lack), then the polynomial on |r| <= pi/4 and a quadrant
/// select. MLIR's own sin/cos reduction loses ~4e-4 by |x| ~ 8e3.
std::pair<Value, Value> reducedSinCos(OpBuilder &b, Location loc, Value x) {
  Type type = x.getType();
  // Reduce 0 in place of a lane the libm path answers (|x| > limit, inf,
  // NaN): converting a NaN or huge k to i32 below would be poison.
  Value inRange = b.create<arith::CmpFOp>(
      loc, arith::CmpFPredicate::OLE, b.create<math::AbsFOp>(loc, x),
      floatConstant(b, loc, type, kTrigReduceLimit));
  x = b.create<arith::SelectOp>(loc, inRange, x, floatConstant(b, loc, type, 0.0));
  Value k = b.create<math::RoundEvenOp>(
      loc, b.create<arith::MulFOp>(loc, x, floatConstant(b, loc, type, 0.6366197723675814)));
  Value r = x;
  for (double part : {1.5703125, 4.837512969970703125e-4, 7.54978995489188216e-8})
    r = b.create<arith::SubFOp>(
        loc, r, b.create<arith::MulFOp>(loc, k, floatConstant(b, loc, type, part)));
  Value s = b.create<math::SinOp>(loc, r);
  Value c = b.create<math::CosOp>(loc, r);
  Type i32 = like(type, b.getI32Type());
  Value q = b.create<arith::AndIOp>(loc, b.create<arith::FPToSIOp>(loc, i32, k),
                                    intConstant(b, loc, i32, 3));
  auto is = [&](int64_t value) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, q,
                                   intConstant(b, loc, i32, value));
  };
  Value ns = b.create<arith::NegFOp>(loc, s);
  Value nc = b.create<arith::NegFOp>(loc, c);
  auto pick = [&](Value q0, Value q1, Value q2, Value q3) -> Value {
    return b.create<arith::SelectOp>(
        loc, is(0), q0,
        b.create<arith::SelectOp>(loc, is(1), q1,
                                  b.create<arith::SelectOp>(loc, is(2), q2, q3)));
  };
  return {pick(s, c, ns, nc), pick(c, ns, nc, s)};
}

/// The operation on scalars or vectors. `type` is the f32-or-vector type of
/// the f32 operands where there are any. No fast-math flags: results must
/// equal the C kernels' IEEE results.
Value emitOp(OpBuilder &b, Location loc, const Family &family, StringRef kind,
             ArrayRef<Value> in) {
  StringRef name = family.name;
  Value x = in[0];
  Value y = in.size() > 1 ? in[1] : Value();
  Type type = x.getType();
  if (name == "unary") {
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
  if (name == "binary") {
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
  if (name == "predicate") {
    using P = arith::CmpFPredicate;
    if (kind == "isnan")
      return toByte(b, loc, b.create<arith::CmpFOp>(loc, P::UNO, x, x));
    Value magnitude = b.create<math::AbsFOp>(loc, x);
    Value inf = constant(b, loc, type,
                         b.getF32FloatAttr(std::numeric_limits<float>::infinity()));
    // |x| == inf; |x| < inf (ordered, so NaN is not finite).
    P predicate = kind == "isinf" ? P::OEQ : P::OLT;
    if (kind != "isinf" && kind != "isfinite") return {};
    return toByte(b, loc, b.create<arith::CmpFOp>(loc, predicate, magnitude, inf));
  }
  if (name == "compare") {
    // The C kernel's predicates: ordered, except `ne` (NaN != x is true).
    std::optional<arith::CmpFPredicate> predicate =
        llvm::StringSwitch<std::optional<arith::CmpFPredicate>>(kind)
            .Case("eq", arith::CmpFPredicate::OEQ)
            .Case("ne", arith::CmpFPredicate::UNE)
            .Case("lt", arith::CmpFPredicate::OLT)
            .Case("le", arith::CmpFPredicate::OLE)
            .Case("gt", arith::CmpFPredicate::OGT)
            .Case("ge", arith::CmpFPredicate::OGE)
            .Default(std::nullopt);
    if (!predicate) return {};
    return toByte(b, loc, b.create<arith::CmpFOp>(loc, *predicate, x, y));
  }
  if (name == "logical") {
    // Any nonzero byte is true; the result is 0/1.
    Value zero = intConstant(b, loc, type, 0);
    using P = arith::CmpIPredicate;
    if (kind == "not")
      return toByte(b, loc, b.create<arith::CmpIOp>(loc, P::eq, x, zero));
    Value tx = b.create<arith::CmpIOp>(loc, P::ne, x, zero);
    Value ty = b.create<arith::CmpIOp>(loc, P::ne, y, zero);
    if (kind == "and") return toByte(b, loc, b.create<arith::AndIOp>(loc, tx, ty));
    if (kind == "or") return toByte(b, loc, b.create<arith::OrIOp>(loc, tx, ty));
    if (kind == "xor") return toByte(b, loc, b.create<arith::XOrIOp>(loc, tx, ty));
    return {};
  }
  if (name == "bitwise") {
    if (kind == "and") return b.create<arith::AndIOp>(loc, x, y);
    if (kind == "or") return b.create<arith::OrIOp>(loc, x, y);
    if (kind == "xor") return b.create<arith::XOrIOp>(loc, x, y);
    if (kind == "not")
      return b.create<arith::XOrIOp>(loc, x, intConstant(b, loc, type, -1));
    if (kind == "popcount") return b.create<math::CtPopOp>(loc, x);
    return {};
  }
  if (name == "where") {
    // in = (cond: i8, a: f32, b: f32); any nonzero byte selects `a`.
    Value cond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, in[0],
                                         intConstant(b, loc, in[0].getType(), 0));
    return b.create<arith::SelectOp>(loc, cond, in[1], in[2]);
  }
  if (name == "transcendental") {
    // math ops here are approximated by MLIR's polynomial patterns in
    // tessera-x86-generated-to-llvm, so they vectorize at the level; the
    // contract is the C kernel's: libm within atol/rtol 2e-5.
    Value one = floatConstant(b, loc, type, 1.0);
    Value half = floatConstant(b, loc, type, 0.5);
    auto neg = [&](Value v) { return b.create<arith::NegFOp>(loc, v); };
    auto sigmoid = [&](Value v) -> Value {
      return b.create<arith::DivFOp>(
          loc, one, b.create<arith::AddFOp>(loc, one, b.create<math::ExpOp>(loc, neg(v))));
    };
    if (kind == "exp") return b.create<math::ExpOp>(loc, x);
    if (kind == "log") return b.create<math::LogOp>(loc, x);
    if (kind == "tanh") return b.create<math::TanhOp>(loc, x);
    if (kind == "sigmoid") return sigmoid(x);
    if (kind == "silu") return b.create<arith::MulFOp>(loc, x, sigmoid(x));
    if (kind == "gelu") {
      // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), the C kernel's
      // tanh approximation (unfused here: the budget, not the bits, is the
      // contract, and x86-64/-v2 have no FMA instruction).
      Value x3 = b.create<arith::MulFOp>(loc, b.create<arith::MulFOp>(loc, x, x), x);
      Value inner = b.create<arith::MulFOp>(
          loc, floatConstant(b, loc, type, 0.7978845608028654),
          b.create<arith::AddFOp>(
              loc, b.create<arith::MulFOp>(loc, floatConstant(b, loc, type, 0.044715), x3),
              x));
      return b.create<arith::MulFOp>(
          loc, b.create<arith::MulFOp>(loc, half, x),
          b.create<arith::AddFOp>(loc, one, b.create<math::TanhOp>(loc, inner)));
    }
    if (kind == "erf") return b.create<math::ErfOp>(loc, x);
    if (kind == "erfc") return b.create<math::ErfcOp>(loc, x);
    if (kind == "softplus") {
      // log1p(e^-|x|) + max(x, 0): overflow-stable, as the C kernel.
      Value e = b.create<math::ExpOp>(loc, neg(b.create<math::AbsFOp>(loc, x)));
      return b.create<arith::AddFOp>(
          loc, b.create<math::Log1pOp>(loc, e),
          b.create<arith::MaxNumFOp>(loc, x, floatConstant(b, loc, type, 0.0)));
    }
    if (kind == "expm1") return b.create<math::ExpM1Op>(loc, x);
    if (kind == "log1p") return b.create<math::Log1pOp>(loc, x);
    if (kind == "sin" || kind == "cos" || kind == "tan") {
      auto [sine, cosine] = reducedSinCos(b, loc, x);
      Value approx = kind == "sin"   ? sine
                     : kind == "cos" ? cosine
                                     : b.create<arith::DivFOp>(loc, sine, cosine).getResult();
      return trigWithLibmFallback(b, loc, x, approx,
                                  kind == "sin" ? "sinf" : kind == "cos" ? "cosf" : "tanf");
    }
    if (kind == "sinh" || kind == "cosh") {
      // Small |x|: expm1 keeps sinh accurate near 0, 0.5 (expm1(x) -
      // expm1(-x)); cosh is 0.5 (e^x + e^-x). Large |x|: e^|x| overflows
      // before the halving while sinh/cosh still fit (up to |x| ~ 89.4), so
      // use (0.5 e^(|x|/2)) e^(|x|/2); e^-|x| is below f32 resolution there.
      Value small;
      if (kind == "sinh")
        small = b.create<arith::MulFOp>(
            loc, half,
            b.create<arith::SubFOp>(loc, b.create<math::ExpM1Op>(loc, x),
                                    b.create<math::ExpM1Op>(loc, neg(x))));
      else
        small = b.create<arith::MulFOp>(
            loc, half,
            b.create<arith::AddFOp>(loc, b.create<math::ExpOp>(loc, x),
                                    b.create<math::ExpOp>(loc, neg(x))));
      Value ax = b.create<math::AbsFOp>(loc, x);
      Value h = b.create<math::ExpOp>(loc, b.create<arith::MulFOp>(loc, ax, half));
      Value large = b.create<arith::MulFOp>(loc, b.create<arith::MulFOp>(loc, half, h), h);
      if (kind == "sinh")
        large = b.create<math::CopySignOp>(loc, large, x);
      // Ordered: NaN keeps the small-path result (NaN).
      Value isLarge = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, ax,
                                              floatConstant(b, loc, type, 80.0));
      return b.create<arith::SelectOp>(loc, isLarge, large, small);
    }
    if (kind == "asin") return b.create<math::AsinOp>(loc, x);
    if (kind == "acos") return b.create<math::AcosOp>(loc, x);
    if (kind == "atan") return b.create<math::AtanOp>(loc, x);
    return {};
  }
  if (name == "pow")
    // exp(b log a): the C kernel's positive-base contract.
    return b.create<math::ExpOp>(
        loc, b.create<arith::MulFOp>(loc, y, b.create<math::LogOp>(loc, x)));
  if (name == "silu_mul") {
    Value one = floatConstant(b, loc, type, 1.0);
    Value sigmoid = b.create<arith::DivFOp>(
        loc, one,
        b.create<arith::AddFOp>(
            loc, one, b.create<math::ExpOp>(loc, b.create<arith::NegFOp>(loc, x))));
    return b.create<arith::MulFOp>(loc, b.create<arith::MulFOp>(loc, x, sigmoid), y);
  }
  return {};
}

/// Define `name` with `family`'s C ABI, specialized to `kind`: a vector loop
/// of `width` lanes and a scalar tail. A `kind` argument, where the ABI has
/// one, is ignored -- the body is already specialized. Null if emitOp has no
/// definition for `kind`.
func::FuncOp defineKernel(ModuleOp module, StringRef name, const Family &family,
                          StringRef kind, StringRef level, int64_t width) {
  MLIRContext *ctx = module.getContext();
  Location loc = module.getLoc();
  OpBuilder b(ctx);
  b.setInsertionPointToEnd(module.getBody());
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i64 = b.getI64Type();
  Type i32 = b.getI32Type();
  SmallVector<Type> args;
  switch (family.abi) {
  case Abi::Unary: args = {ptr, i64, ptr, i32}; break;
  case Abi::Binary: args = {ptr, ptr, i64, ptr, i32}; break;
  case Abi::Where: args = {ptr, ptr, ptr, i64, ptr}; break;
  case Abi::Pair: args = {ptr, ptr, i64, ptr}; break;
  }
  auto fn = b.create<func::FuncOp>(loc, name, FunctionType::get(ctx, args, {}));
  fn->setAttr(kGeneratedAttr, b.getUnitAttr());
  fn->setAttr(kLevelAttr, b.getStringAttr(level));
  if (family.name == "transcendental" || family.name == "pow" ||
      family.name == "silu_mul")
    fn->setAttr(kApproximatedAttr, b.getUnitAttr());
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);

  // (pointer, element type) of each input the kernel reads.
  SmallVector<std::pair<Value, Type>> inputs;
  Value n, out;
  Type inElem = elemType(ctx, family.in);
  switch (family.abi) {
  case Abi::Unary:
    inputs = {{entry->getArgument(0), inElem}};
    n = entry->getArgument(1);
    out = entry->getArgument(2);
    break;
  case Abi::Binary:
    inputs = {{entry->getArgument(0), inElem}};
    if (!readsOnlyA(family, kind))
      inputs.push_back({entry->getArgument(1), inElem});
    n = entry->getArgument(2);
    out = entry->getArgument(3);
    break;
  case Abi::Where:
    inputs = {{entry->getArgument(0), b.getIntegerType(8)},
              {entry->getArgument(1), inElem},
              {entry->getArgument(2), inElem}};
    n = entry->getArgument(3);
    out = entry->getArgument(4);
    break;
  case Abi::Pair:
    inputs = {{entry->getArgument(0), inElem}, {entry->getArgument(1), inElem}};
    n = entry->getArgument(2);
    out = entry->getArgument(3);
    break;
  }
  Type outElem = elemType(ctx, family.out);

  Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  Value step = b.create<arith::ConstantIntOp>(loc, width, 64);
  Value bulk = b.create<arith::SubIOp>(loc, n, b.create<arith::RemSIOp>(loc, n, step));

  // Body over `[lo, hi)` in steps of `stride`, `lanes` elements at a time
  // (0 = scalar).
  auto loop = [&](Value lo, Value hi, Value stride, int64_t lanes) -> bool {
    auto forOp = b.create<scf::ForOp>(loc, lo, hi, stride);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(forOp.getBody());
    Value i = forOp.getInductionVar();
    auto shaped = [&](Type scalar) -> Type {
      return lanes ? Type(VectorType::get({lanes}, scalar)) : scalar;
    };
    SmallVector<Value> values;
    for (auto [base, elem] : inputs) {
      Value address = b.create<LLVM::GEPOp>(loc, ptr, elem, base, ValueRange{i});
      values.push_back(b.create<LLVM::LoadOp>(loc, shaped(elem), address,
                                              /*alignment=*/elem.getIntOrFloatBitWidth() / 8));
    }
    Value result = emitOp(b, loc, family, kind, values);
    if (!result)
      return false;
    Value address = b.create<LLVM::GEPOp>(loc, ptr, outElem, out, ValueRange{i});
    b.create<LLVM::StoreOp>(loc, result, address,
                            /*alignment=*/outElem.getIntOrFloatBitWidth() / 8);
    return true;
  };
  if (!loop(zero, bulk, step, width) || !loop(bulk, n, one, 0)) {
    fn.erase();
    return nullptr;
  }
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
    return "Give x86 elementwise kernel calls (unary, binary, predicate, "
           "compare, logical, bitwise, where) generated definitions at a "
           "declared x86-64 level";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect,
                    math::MathDialect, scf::SCFDialect, vector::VectorDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::optional<int64_t> registerBytes = levelRegisterBytes(levelOpt);
    if (!registerBytes) {
      module.emitError("tessera-x86-generate-elementwise: level '")
          << levelOpt << "' is not x86-64, x86-64-v2, x86-64-v3 or x86-64-v4";
      return signalPassFailure();
    }
    std::string levelTag = levelOpt;
    std::replace(levelTag.begin(), levelTag.end(), '-', '_');

    SmallVector<std::pair<func::CallOp, const Family *>> calls;
    module.walk([&](func::CallOp call) {
      if (const Family *family = familyFor(call.getCallee()))
        calls.push_back({call, family});
    });
    if (calls.empty()) {
      module.emitError("tessera-x86-generate-elementwise found no x86 elementwise "
                       "kernel call it generates (unary, binary, predicate, "
                       "compare, logical, bitwise, where, transcendental, "
                       "pow, silu_mul)");
      return signalPassFailure();
    }

    llvm::StringMap<func::FuncOp> defined;
    llvm::SmallSetVector<StringRef, 4> replaced;
    for (auto [call, family] : calls) {
      StringRef kind = family->kinds.front();
      if (!fixedKind(*family)) {
        Value kindValue = call.getOperands().back();
        auto kindConst = kindValue.getDefiningOp<arith::ConstantIntOp>();
        if (!kindConst) {
          call.emitError("generated x86 elementwise kernel needs a constant kind");
          return signalPassFailure();
        }
        int64_t number = kindConst.value();
        kind = number >= 0 && number < static_cast<int64_t>(family->kinds.size())
                   ? family->kinds[number]
                   : StringRef();
        if (kind.empty()) {
          call.emitError("generated x86 elementwise kernel has no definition for ")
              << family->name << " kind " << number;
          return signalPassFailure();
        }
      }
      int64_t widest = std::max(elemBytes(family->in), elemBytes(family->out));
      int64_t width = *registerBytes / widest;
      std::string name =
          fixedKind(*family)
              ? ("tessera_x86_gen_" + levelTag + "_" + family->name + "_" +
                 family->suffix).str()
              : ("tessera_x86_gen_" + levelTag + "_" + family->name + "_" + kind +
                 "_" + family->suffix).str();
      if (!defined.count(name)) {
        func::FuncOp fn = defineKernel(module, name, *family, kind, levelOpt, width);
        if (!fn) {
          call.emitError("generated x86 elementwise kernel has no definition for ")
              << family->name << " kind " << kind;
          return signalPassFailure();
        }
        defined[name] = fn;
      }
      StringRef original = family->symbol;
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
      replaced.insert(original);
    }

    // Drop the now-unused shim declarations.
    for (StringRef shim : replaced) {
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
      if (fn && fn->hasAttr(kLibmAttr) && fn.isExternal())
        continue;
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

/// roundeven(x) (or floor(x)) without SSE4.1, exactly: for |x| < 2^23,
/// (x + c) - c with c = copysign(2^23, x) rounds to nearest-even under the
/// default rounding mode; larger |x|, inf and NaN are already integral and
/// pass through. The sign of a zero result is x's. floor subtracts 1 where
/// the rounded value exceeds x.
Value exactRound(OpBuilder &b, Location loc, Value x, bool floor) {
  Type type = x.getType();
  Value two23 = floatConstant(b, loc, type, 8388608.0);
  Value c = b.create<math::CopySignOp>(loc, two23, x);
  Value r = b.create<arith::SubFOp>(loc, b.create<arith::AddFOp>(loc, x, c), c);
  if (floor) {
    Value over = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, r, x);
    r = b.create<arith::SelectOp>(
        loc, over, b.create<arith::SubFOp>(loc, r, floatConstant(b, loc, type, 1.0)), r);
  }
  r = b.create<math::CopySignOp>(loc, r, x);
  Value small = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT,
                                        b.create<math::AbsFOp>(loc, x), two23);
  return b.create<arith::SelectOp>(loc, small, r, x);
}

/// Replace transcendental math ops in the generated kernels with MLIR's
/// polynomial approximations, so they vectorize at the level instead of
/// becoming per-element libm calls. Any transcendental math op left after the
/// patterns has no approximation: refuse rather than call libm silently.
struct X86ApproximateGeneratedMathPass
    : PassWrapper<X86ApproximateGeneratedMathPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(X86ApproximateGeneratedMathPass)

  StringRef getArgument() const final {
    return "tessera-x86-approximate-generated-math";
  }
  StringRef getDescription() const final {
    return "Approximate transcendental math ops in generated x86 kernels with "
           "MLIR polynomial patterns; refuse any left over";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    RewritePatternSet patterns(&getContext());
    populateMathPolynomialApproximationPatterns(
        patterns, [](StringRef) { return true; });
    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      return signalPassFailure();

    for (auto fn : module.getOps<func::FuncOp>()) {
      // Exact families (the fused `mod`, the floor/round kinds) keep their
      // ops: their contract is bit equality with the C kernels.
      auto level = fn->getAttrOfType<StringAttr>(kLevelAttr);
      if (!level || !fn->hasAttr(kApproximatedAttr))
        continue;
      bool hasFma = level.getValue() == "x86-64-v3" || level.getValue() == "x86-64-v4";
      bool hasSse41 = level.getValue() != "x86-64";
      SmallVector<Operation *> rewrite;
      fn.walk([&](Operation *op) {
        if ((isa<math::FmaOp>(op) && !hasFma) ||
            (isa<math::FloorOp, math::RoundEvenOp>(op) && !hasSse41))
          rewrite.push_back(op);
      });
      for (Operation *op : rewrite) {
        OpBuilder b(op);
        Location loc = op->getLoc();
        Value result;
        if (auto fma = dyn_cast<math::FmaOp>(op)) {
          // No FMA instruction: a multiply and an add, not an fmaf call.
          result = b.create<arith::AddFOp>(
              loc, b.create<arith::MulFOp>(loc, fma.getA(), fma.getB()), fma.getC());
        } else {
          result = exactRound(b, loc, op->getOperand(0), isa<math::FloorOp>(op));
        }
        op->getResult(0).replaceAllUsesWith(result);
        op->erase();
      }
    }

    // Ops that lower to an instruction (or, below SSE4.1, a libm rounding
    // call the C kernels' scalar tails make too) are kept.
    WalkResult result = module.walk([&](Operation *op) {
      if (op->getDialect() != getContext().getLoadedDialect<math::MathDialect>())
        return WalkResult::advance();
      if (isa<math::SqrtOp, math::AbsFOp, math::FloorOp, math::CeilOp,
              math::TruncOp, math::RoundEvenOp, math::FmaOp, math::CtPopOp,
              math::CopySignOp>(op))
        return WalkResult::advance();
      op->emitError("generated x86 kernel: no polynomial approximation for ")
          << op->getName() << "; refusing a per-element libm call";
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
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
  ::mlir::registerPass([]() -> std::unique_ptr<Pass> {
    return std::make_unique<X86ApproximateGeneratedMathPass>();
  });
  ::mlir::PassPipelineRegistration<>(
      "tessera-x86-generated-to-llvm",
      "Lower generated x86 kernels (tessera_x86.generated) to the LLVM dialect",
      [](OpPassManager &pm) {
        pm.addPass(std::make_unique<X86KeepGeneratedKernelsPass>());
        pm.addPass(std::make_unique<X86ApproximateGeneratedMathPass>());
        pm.addPass(createSCFToControlFlowPass());
        pm.addPass(createConvertVectorToLLVMPass());
        pm.addPass(createConvertMathToLLVMPass());
        pm.addPass(createArithToLLVMConversionPass());
        pm.addPass(createConvertControlFlowToLLVMPass());
        pm.addPass(createConvertFuncToLLVMPass());
        pm.addPass(createReconcileUnrealizedCastsPass());
      });
}

} // namespace tessera
