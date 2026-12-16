// X86-ISA-TIER-1 V2: lgamma has no math op and no MLIR approximation, so a
// declared level refuses it rather than calling libm per element.
// RUN: not tessera-opt --pass-pipeline='builtin.module(tessera-x86-executable{family=elementwise input=tile output=target arch=x86_64_avx512 level=x86-64-v3})' %s 2>&1 | FileCheck %s
// REQUIRES: tessera-x86-target-ir

module {
  llvm.func @lgamma(%x: !llvm.ptr, %o: !llvm.ptr, %n: i64) {
    tile.elementwise_kernel %x, %o, %n {
      family = "transcendental", kind = "lgamma", storage = "f32",
      output_storage = "f32"
    } : !llvm.ptr, !llvm.ptr, i64
    llvm.return
  }
}

// CHECK: generated x86 elementwise kernel has no definition for transcendental kind 19
