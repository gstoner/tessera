// X86-ISA-TIER-1 V2: with a declared x86-64 level, the elementwise kernel call
// gets a compiler-generated definition (vector loop of the level's f32 width +
// scalar tail) instead of calling the prebuilt AVX-512 shim.
// RUN: tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v3})' %s | FileCheck %s --check-prefix=V3
// RUN: tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v4},tessera-x86-generated-to-llvm)' %s | FileCheck %s --check-prefix=LLVM
// RUN: not tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v5})' %s 2>&1 | FileCheck %s --check-prefix=BADLEVEL
// RUN: not tessera-opt --split-input-file --pass-pipeline='builtin.module(tessera-x86-executable{family=softmax input=tile output=target arch=x86_64_avx512 level=x86-64-v3})' %s 2>&1 | FileCheck %s --check-prefix=FAMILY
// REQUIRES: tessera-x86-target-ir

module {
  llvm.func @binary(%a: !llvm.ptr, %b: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %a, %b, %o, %n {
      family = "binary", kind = "maximum", storage = "f32",
      output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: module attributes
// V3-SAME: tessera.pipeline.backend_codegen = "generated_llvm"
// V3-SAME: tessera.pipeline.x86_level = "x86-64-v3"
// V3: tessera_x86.abi_call {abi = "tessera_x86_generated", level = "x86-64-v3", symbol = "tessera_x86_gen_x86_64_v3_binary_maximum_f32"}
// V3: call @tessera_x86_gen_x86_64_v3_binary_maximum_f32
// V3-NOT: tessera_x86_avx512_binary_f32
// V3: func.func @tessera_x86_gen_x86_64_v3_binary_maximum_f32
// V3-SAME: tessera_x86.generated
// V3: scf.for
// V3: llvm.load {{.*}} -> vector<8xf32>
// V3: arith.maximumf {{.*}} : vector<8xf32>
// V3: scf.for
// V3: arith.maximumf {{.*}} : f32

// LLVM: llvm.func @tessera_x86_gen_x86_64_v4_binary_maximum_f32
// LLVM: llvm.intr.maximum({{.*}}) : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>
// LLVM-NOT: tile.elementwise_kernel
// LLVM-NOT: tessera_x86.abi_call

// BADLEVEL: level 'x86-64-v5' is not x86-64, x86-64-v2, x86-64-v3 or x86-64-v4

// FAMILY: generated kernels at a declared level exist only for the elementwise family

// -----

module {
  llvm.func @unary(%x: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %x, %o, %n {
      family = "unary", kind = "round", storage = "f32",
      output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: func.func @tessera_x86_gen_x86_64_v3_unary_round_f32
// V3: math.roundeven {{.*}} : vector<8xf32>
// LLVM: llvm.func @tessera_x86_gen_x86_64_v4_unary_round_f32
// LLVM: llvm.intr.roundeven
