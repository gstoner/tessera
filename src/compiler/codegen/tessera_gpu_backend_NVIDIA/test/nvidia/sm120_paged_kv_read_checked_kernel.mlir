// RUN: %tnv --tessera-lower-to-nvidia-sm120 %s | FileCheck %s
//
// AR-DECODE-PROGRAM-1 S2a: the program-member read checks every physical page
// on the device (no host step validates the table inside a frame). A negative
// or out-of-range entry skips the element and sets the status word.

module {
  llvm.func @paged_read_checked(%pages: !llvm.ptr, %table: !llvm.ptr, %out: !llvm.ptr,
                                %status: !llvm.ptr, %p: i64, %lp: i64, %ps: i64,
                                %h: i64, %d: i64, %start: i64, %tokens: i64) attributes {nvvm.kernel} {
    tile.paged_kv_read_kernel %pages, %table, %out, %status, %p, %lp, %ps, %h, %d, %start, %tokens {
      storage = "f32", table_storage = "i32", route = "checked"
    } : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64
    llvm.return
  }
}

// CHECK-LABEL: llvm.func @paged_read_checked
// CHECK: nvvm.read.ptx.sreg.ctaid.x
// CHECK: scf.if
// The table entry is sign-extended so a negative page fails the unsigned bound.
// CHECK: llvm.load {{.*}} : !llvm.ptr -> i32
// CHECK: arith.extsi {{.*}} : i32 to i64
// CHECK: arith.cmpi ult, %{{.*}}, %arg4 : i64
// CHECK: scf.if
// CHECK: llvm.load {{.*}} : !llvm.ptr -> f32
// CHECK: llvm.store {{.*}} : f32, !llvm.ptr
// CHECK: } else {
// CHECK: llvm.store %{{.*}}, %arg3 {{.*}} : i32, !llvm.ptr
// CHECK-NOT: tile.paged_kv_read_kernel
