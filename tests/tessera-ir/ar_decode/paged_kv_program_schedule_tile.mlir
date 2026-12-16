// RUN: tessera-opt --tessera-graph-to-schedule %s | FileCheck %s --check-prefix=SCHED
// RUN: tessera-opt --tessera-graph-to-schedule --tessera-schedule-to-tile %s | FileCheck %s --check-prefix=TILE
//
// AR-DECODE-PROGRAM-1 S2a: an append and the read that depends on it form one
// sm_120 native program (frame schema 4). The pages root is updated in place
// (readwrite, no copy) and returned; each member owns a trailing i32 status
// word; the read is the device-checked member variant.

module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  func.func @append_read(%pages: tensor<4x16x2x16xf32>, %table: tensor<2xi32>,
                         %values: tensor<2x2x16xf32>, %position: tensor<1xi32>)
      -> (tensor<17x2x16xf32>, tensor<4x16x2x16xf32>) {
    %updated = tessera.paged_kv_write %pages, %table, %values, %position
      : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<2x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    %keys = tessera.paged_kv_read %updated, %table {start = 0 : i64, end = 17 : i64}
      : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<17x2x16xf32>
    return %keys, %updated : tensor<17x2x16xf32>, tensor<4x16x2x16xf32>
  }
}

// SCHED: tessera.native.tensor_program = 4 : i64
// SCHED: func.func @append_read(%[[P:.*]]: memref<4x16x2x16xf32>, %[[T:.*]]: memref<2xi32>, %[[V:.*]]: memref<2x2x16xf32>, %[[POS:.*]]: memref<1xi32>) -> (memref<17x2x16xf32>, memref<4x16x2x16xf32>)
// SCHED: %[[S0:.*]] = memref.alloc() : memref<1xi32>
// SCHED: tile.program_invoke %[[P]], %[[T]], %[[V]], %[[POS]], %[[S0]]
// SCHED-SAME: operand_access = ["readwrite", "read", "read", "read", "status"]
// SCHED: %[[S1:.*]] = memref.alloc() : memref<1xi32>
// SCHED: %[[K:.*]] = memref.alloc() : memref<17x2x16xf32>
// SCHED: tile.program_invoke %[[P]], %[[T]], %[[K]], %[[S1]]
// SCHED-SAME: operand_access = ["read", "read", "write", "status"]
// No pages-sized copy exists: the only pages buffer is the root itself.
// SCHED-NOT: memref.alloc() : memref<4x16x2x16xf32>
// SCHED: return %[[K]], %[[P]]
// SCHED: module @tensor_stage_0
// SCHED: schedule.paged_kv_write
// SCHED: module @tensor_stage_1
// SCHED: schedule.paged_kv_read
// SCHED-SAME: refusal = "i32_status_word"
// SCHED-SAME: table_bounds = "kernel_checked_status_word"

// TILE: tessera.native.tensor_program_frame_json
// TILE: tile.program_invoke {{.*}}callee = @tensor_stage_0::@tessera_tile_paged_kv_write_f32_direct
// TILE-SAME: geometry = array<i64: 1, 1, 1, 256, 1, 1>
// TILE-SAME: scalars = array<i64: 4, 2, 16, 2, 16, 2>
// TILE: tile.program_invoke {{.*}}callee = @tensor_stage_1::@tessera_tile_paged_kv_read_f32_checked
// TILE-SAME: geometry = array<i64: 3, 1, 1, 256, 1, 1>
// TILE-SAME: scalars = array<i64: 4, 2, 16, 2, 16, 0, 17>
// TILE: llvm.func @tessera_tile_paged_kv_read_f32_checked(%{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: i64
// TILE: tile.paged_kv_read_kernel
// TILE-SAME: route = "checked"
