// X86-ISA-TIER-1 V2: approximated elementwise kernels at a declared level.
// math ops are replaced by MLIR's polynomial approximations
// (tessera-x86-approximate-generated-math) so they vectorize; on levels
// without FMA the approximation's fma becomes a multiply and an add rather
// than an fmaf call, and trig takes libm only for |x| > 8192, behind a branch.
// RUN: tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v3})' %s | FileCheck %s --check-prefix=V3
// RUN: tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64},tessera-x86-generated-to-llvm)' %s | FileCheck %s --check-prefix=BASE
// RUN: tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v4},tessera-x86-generated-to-llvm)' %s | FileCheck %s --check-prefix=V4
// REQUIRES: tessera-x86-target-ir

module {
  llvm.func @exp(%x: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %x, %o, %n {
      family = "transcendental", kind = "exp", storage = "f32",
      output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: call @tessera_x86_gen_x86_64_v3_transcendental_exp_f32
// V3-NOT: tessera_x86_avx512_transcendental_f32
// V3: func.func @tessera_x86_gen_x86_64_v3_transcendental_exp_f32
// V3-SAME: tessera_x86.approximated
// V3: math.exp {{.*}} : vector<8xf32>

// BASE: llvm.func @tessera_x86_gen_x86_64_transcendental_exp_f32
// BASE-NOT: llvm.intr.fma
// BASE-NOT: llvm.intr.floor
// BASE-NOT: llvm.intr.exp
// BASE-NOT: @expf
// BASE: llvm.return

// V4: llvm.func @tessera_x86_gen_x86_64_v4_transcendental_exp_f32
// V4: llvm.intr.fma({{.*}}) : (vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>
// V4-NOT: llvm.intr.exp

// -----

module {
  llvm.func @sin(%x: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %x, %o, %n {
      family = "transcendental", kind = "sin", storage = "f32",
      output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: func.func private @sinf(f32) -> f32 attributes {tessera_x86.libm}
// V3: func.func @tessera_x86_gen_x86_64_v3_transcendental_sin_f32
// V3: vector.reduction <or>
// V3: scf.if
// V3: call @sinf

// BASE: llvm.func @sinf(f32) -> f32
// BASE: llvm.func @tessera_x86_gen_x86_64_transcendental_sin_f32
// BASE-NOT: llvm.intr.roundeven
// BASE-NOT: llvm.intr.sin

// V4: llvm.func @tessera_x86_gen_x86_64_v4_transcendental_sin_f32
