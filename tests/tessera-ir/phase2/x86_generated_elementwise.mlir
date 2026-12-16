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

// -----

// Logical i8: the lane count is the register width over the widest element,
// so v3 runs 32 bytes per step; `not` reads only its first operand.
module {
  llvm.func @logical_not(%a: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %a, %o, %n {
      family = "logical", kind = "not", storage = "i8",
      output_storage = "i8"
    } : !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: tessera_x86.abi_call {abi = "tessera_x86_generated", level = "x86-64-v3", symbol = "tessera_x86_gen_x86_64_v3_logical_not_i8"}
// V3-NOT: tessera_x86_avx512_logical_i8
// V3: func.func @tessera_x86_gen_x86_64_v3_logical_not_i8
// V3: llvm.load {{.*}} -> vector<32xi8>
// V3-NEXT: arith.constant dense<0> : vector<32xi8>
// V3-NEXT: arith.cmpi eq, {{.*}} : vector<32xi8>
// V3-NEXT: arith.extui {{.*}} : vector<32xi1> to vector<32xi8>
// LLVM: llvm.func @tessera_x86_gen_x86_64_v4_logical_not_i8
// LLVM: llvm.icmp "eq" {{.*}} : vector<64xi8>

// -----

// where: (cond i8, a f32, b f32) -> f32; lanes follow the f32 operands.
module {
  llvm.func @where(%c: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %c, %a, %b, %o, %n {
      family = "where", kind = "where", storage = "f32",
      condition_storage = "i8", output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// V3: call @tessera_x86_gen_x86_64_v3_where_f32
// V3-NOT: tessera_x86_avx512_where_f32
// V3: func.func @tessera_x86_gen_x86_64_v3_where_f32
// V3: llvm.load {{.*}} -> vector<8xi8>
// V3: arith.select {{.*}} : vector<8xi1>, vector<8xf32>
// LLVM: llvm.func @tessera_x86_gen_x86_64_v4_where_f32
// LLVM: llvm.select {{.*}} : vector<16xi1>, vector<16xf32>
