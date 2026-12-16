// RUN: tessera-opt %s -split-input-file -verify-diagnostics --tessera-graph-to-schedule
//
// AR-DECODE-PROGRAM-1 S2a: in-place storage is derived from SSA. A paged
// program the compiler cannot prove safe to update in place is refused, never
// silently copied.

module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  // expected-error @+1 {{an in-place write needs sole ownership of its pages}}
  func.func @stale_reader(%p: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %v: tensor<1x2x16xf32>, %pos: tensor<1xi32>)
      -> (tensor<16x2x16xf32>, tensor<4x16x2x16xf32>) {
    %k = tessera.paged_kv_read %p, %t {start = 0 : i64, end = 16 : i64} : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<16x2x16xf32>
    %u = tessera.paged_kv_write %p, %t, %v, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<1x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    return %k, %u : tensor<16x2x16xf32>, tensor<4x16x2x16xf32>
  }
}

// -----

module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  // expected-error @+1 {{the final updated pages of each written chain must be a program result}}
  func.func @hidden_update(%p: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %v: tensor<1x2x16xf32>, %pos: tensor<1xi32>)
      -> tensor<17x2x16xf32> {
    %u = tessera.paged_kv_write %p, %t, %v, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<1x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    %k = tessera.paged_kv_read %u, %t {start = 0 : i64, end = 17 : i64} : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<17x2x16xf32>
    return %k : tensor<17x2x16xf32>
  }
}

// -----

module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  // expected-error @+1 {{page tables, values and positions must be program roots}}
  func.func @produced_values(%p: tensor<4x16x2x16xf32>, %q: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %pos: tensor<1xi32>)
      -> tensor<4x16x2x16xf32> {
    %k = tessera.paged_kv_read %q, %t {start = 0 : i64, end = 1 : i64} : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<1x2x16xf32>
    %u = tessera.paged_kv_write %p, %t, %k, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<1x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    return %u : tensor<4x16x2x16xf32>
  }
}

// -----

module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  // expected-error @+1 {{every member result must be read or returned}}
  func.func @dead_read(%p: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %v: tensor<1x2x16xf32>, %pos: tensor<1xi32>)
      -> tensor<4x16x2x16xf32> {
    %u = tessera.paged_kv_write %p, %t, %v, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<1x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    %k = tessera.paged_kv_read %u, %t {start = 0 : i64, end = 1 : i64} : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<1x2x16xf32>
    return %u : tensor<4x16x2x16xf32>
  }
}
