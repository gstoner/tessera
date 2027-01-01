---
status: Normative
classification: Normative
authority: Tensor layout and explicit data movement guidance; defers memory ordering to docs/spec/MEMORY_MODEL_SPEC.md
last_updated: 2027-01-01
---

# Tessera Tensor Layout And Data Movement Guide

Tessera treats tensor layout and data movement as first-class compiler objects.
Layouts are part of tensor types and operator contracts. Movement is an explicit
effect that Schedule IR owns before Tile IR lowers it to backend instructions.

**Verification (2027-01-01).** Every layout name, dtype name, op name, op syntax,
target-profile property and diagnostic code in this guide was re-read against
`python/tessera/dtype.py`, `python/tessera/compiler/gpu_target.py`,
`src/transforms/lib/LayoutLegalityPass.cpp`,
`src/compiler/programming_model/ir/schedule/ScheduleMeshPipelineOps.td`,
`src/compiler/ir/include/Tessera/Dialect/Tile/TileOps.td` and the lit fixture
`tests/tessera-ir/phase2/tile_async_hardware_ops.mlir` at that date (host: Mac
M1 Max). Statements the code no longer matched carry a dated **Corrected
2027-01-01** banner. This guide carries no per-device execution claims: which
ops, dtypes and layouts execute natively on which device is owned by the
generated [`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26). Canonical dtype names and the storage-vs-accumulator split are
normative in [`tessera_tensor_attributes.md`](../reference/tessera_tensor_attributes.md).

## 1. Layout Model

Every tensor has:

| Field | Meaning |
|-------|---------|
| Shape | Static or symbolic dimensions. |
| Dtype | Storage dtype such as `bf16`, `fp8_e4m3`, `fp6_e2m3`, or `nvfp4`. |
| Layout | Logical-to-physical mapping. |
| Distribution | Optional mesh placement and sharding. |
| Alignment | Required byte alignment for vector, TMA, or MMA access. |

Canonical layouts:

| Layout | Use |
|--------|-----|
| `row_major` | Dense matrices and default tensors. |
| `col_major` | Transposed GEMM operands and Fortran-style dense tensors. |
| `nhwc` / `nchw` | Image and convolution tensors. |
| `nld` / `blh` | Sequence tensors. |
| `tile(BM, BN, BK)` | Schedule/Tile IR view for MMA kernels. |
| `fragment(m, n, k, layout)` | Tensor Core fragment shape. |
| `bsr(block_m, block_n, mask)` | Block-sparse matrices. |
| `paged(page_size, order)` | KV cache and long-context state. |
| `swizzled(kind)` | Shared-memory bank-conflict avoidance. |

Operators must either accept the input layout or request an explicit
layout conversion. Hidden layout changes are not allowed in normative examples.

**Corrected 2027-01-01 — what the compiler enforces today.** The table above is
the layout *vocabulary*, spread across levels; it is not one enumerated set.
The Graph IR `tessera.layout` string attribute is checked by
`--tessera-layout-legality` (`src/transforms/lib/LayoutLegalityPass.cpp`)
against the accept-set `{row_major, col_major, nhwc, nchw, bhsd, tile, bsr,
packed}` (`LAYOUT_LEGALITY_UNKNOWN_LAYOUT`); `nld` / `blh`, `fragment(...)`,
`paged(...)` and `swizzled(...)` are not names in that set. Fragments are the
`!tile.fragment<m, n, k, elem, acc, role, layout, family>` Tile IR type, swizzles
are part of the structured Tile IR layout (`#tile.layout`, the C1 `TileLayout`
algebra), and paged KV state is carried by `KVCacheHandle` (`page_size`) and the
`schedule.paged_kv_read` / `schedule.paged_kv_write` contracts. **No
`layout_cast` op is registered at any level**: the explicit Graph IR layout
conversion is `tessera.cast` carrying a `tessera.layout` attribute, and a
`tessera.matmul` / `tessera.batched_gemm` operand whose producer layout is not
`row_major`/`col_major` fails with `LAYOUT_LEGALITY_PRODUCER_CONSUMER_MISMATCH`.
`layout_cast` below names the conversion concept, not an op spelling.

## 2. Dtype And Layout Interaction

Low-precision types are normally packed. Layout metadata must say how logical
elements map to storage lanes.

| Dtype | Layout considerations |
|-------|-----------------------|
| `fp8_e4m3`, `fp8_e5m2` | Usually vectorized and scaled by tensor or channel. |
| `fp6_e2m3`, `fp6_e3m2` | Packed lanes; alignment must be declared. |
| `fp4_e2m1`, `nvfp4` | Packed 4-bit lanes plus scale metadata. |
| `int8`, `int4` | Quantized storage with per-tensor/per-channel scale policy. |
| `bf16`, `fp16` | Common Tensor Core storage; usually FP32 accumulation. |

All names above are in the canonical dtype set (`tessera.dtype.canonical_dtypes()`).
The accumulator is never part of the dtype: it lives in `numeric_policy`
(`storage=bf16, accum=fp32`), and TF32 is `math_mode="tf32"` on `fp32`, not a
storage dtype (Decision #15a). Block-scaled MX formats (`mxfp4`, `mxfp6`,
`mxfp8`) are planned/gated dtypes, not first-class ones. A low-precision scale
*operand* must carry a `scale_layout` attribute on `tessera.grouped_gemm` /
`tessera.moe_swiglu_block` (`LAYOUT_LEGALITY_SCALE_WITHOUT_LAYOUT`).

SM_120 target note: `GPUTargetProfile(isa=ISA.SM_120)` targets RTX 50-series
consumer Blackwell (GB20x, compute capability 12.0). Its profile reports Tensor
Core dtype support (`supports_tensor_core_dtype`) for `nvfp4`, `fp4_e2m1`, FP8,
FP6, INT8, INT4, FP16, BF16, TF32 and FP64, reports `supports_mbarrier`, and
does **not** report `supports_wgmma`. That is profile metadata, not an
execution claim.

**Corrected 2027-01-01:** the earlier note called SM_120 "a real,
hardware-verified target (RTX 5070 Ti)". The fleet's sm_120 device is the RTX
5070 (the RTX 5070 Ti box has been dormant since 2026-08-25), and which ops and
dtypes actually execute there is recorded per row in
`docs/audit/generated/runtime_execution_matrix.md`, not asserted here. The dtype
list also omitted INT4, which the profile reports.

## 3. Movement Effects

Movement is represented in Schedule IR before Tile IR. The Schedule IR form of
a prefetch names the destination space and the overlap policy:

```mlir
%staged = schedule.prefetch %cache {into = "shared", overlap = "compute"}
    : tensor<...> -> tensor<...>
```

**Corrected 2027-01-01:** the earlier example was a Python
`with prefetch(cache, into="shared", overlap="compute"):` block. No such Python
API exists (there is no `tessera.prefetch` or `tessera.ops.prefetch`); movement
is produced by the Schedule IR planners (`compiler/schedule_ir.py`), not written
by the user.

Canonical movement operations:

| Operation | Effect | Meaning |
|-----------|--------|---------|
| `schedule.prefetch` | `movement` | Request data placement (`into`, `overlap`, optional `stage` / `vector`) before compute. |
| `schedule.async_copy` / `schedule.await_movement` | `movement` | Schedule-level async movement and its wait at the true use site. |
| `schedule.pipeline.region` | `movement` + schedule metadata | Overlap copies and compute. |
| `tessera.cast` with `tessera.layout` | `movement` when materialized | Convert layout for producer/consumer compatibility (see §1 banner). |
| `tile.async_copy` | `movement` | Backend-independent async copy; typed form returns a `!tile.async_token`. |
| `tile.tma.copy_async` | `movement` | Descriptor-driven async copy bound to an mbarrier slot. |
| `tile.mbarrier.*` | synchronization | Transaction tracking for async movement on `supports_mbarrier` targets. |
| `tile.wait_async` | synchronization | Completion edge before consumer reads. |

(Corrected 2027-01-01: `schedule.layout_cast` and `schedule.pipeline` are not
registered ops; the registered names are in `ScheduleMeshPipelineOps.td`.)

## 4. Hopper+ Mbarrier Movement Pattern

For NVIDIA targets whose profile reports `supports_mbarrier` (the Hopper+
transaction-count form; sm_90, sm_100 and sm_120 all report it), Tensor Memory
Accelerator movement should use mbarrier transaction tracking when the copy
completion is consumed by another warp role or phase. Gate on the feature flag,
never on an ISA ordering (Decision #1).

```mlir
%bar = tile.mbarrier.init {slots = 1 : i64, phase_bits = 2 : i64} : !tile.mbarrier
%copy = tile.tma.copy_async %desc, %bar {
  operandSegmentSizes = array<i32: 1, 1, 0>,
  mbarrier_slot = 0 : i64, expect_tx = 8192 : i64
} : (!tile.tma_descriptor, !tile.mbarrier) -> !tile.async_token
%tok = tile.mbarrier.arrive_expect_tx %bar {slot = 0 : i64, bytes = 8192 : i64}
  : !tile.mbarrier -> !tile.mbarrier_token
%ready = tile.mbarrier.try_wait %bar, %tok {slot = 0 : i64}
  : !tile.mbarrier, !tile.mbarrier_token
```

(Adapted from `tests/tessera-ir/phase2/tile_async_hardware_ops.mlir`.
**Corrected 2027-01-01:** the earlier example used a `tile.mbarrier.alloc` op
and `count` / `scope` / `semantics` attributes that the Tile dialect does not
declare. The barrier is created by `tile.mbarrier.init` — optionally `with` its
`!tile.role` operands — and carries `slots` / `phase_bits`; arrive and wait name
a `slot`. `tile.mbarrier.wait` must gate on either the arrive token or an
`!tile.async_token`, and the verifier fails closed on a wait that gates on
nothing.)

Rules:

- mbarrier use requires `target.supports_mbarrier`
- initialization must dominate arrival and wait
- transaction byte counts must correspond to associated async movement
- producer/consumer pipelines should use separate ready/filled barriers or
  equivalent phase tracking
- consumer reads must be dominated by a successful wait

## 5. Layout Casts

`layout_cast` may be metadata-only or materialized:

| Case | Behavior |
|------|----------|
| Producer can emit requested layout | Fold into producer. |
| Consumer accepts source layout | Fold into consumer. |
| Layout changes physical order | Materialize copy and mark `movement`. |
| Distributed layout changes shard ownership | Lower through collectives or all-to-all. |

Materialized layout casts must appear in schedule artifacts and replay manifests.

## 6. KV Cache And Paged Layouts

KV cache state uses `paged` or `rolling_window` layouts:

```text
Cache["B","H","S_max","D_h", bf16] @rolling_window @layout=paged(256)
```

(Illustrative notation, not parsed syntax: no frontend accepts this spelling.
The Python handle is `tessera.cache.KVCacheHandle(num_heads, head_dim, max_seq,
dtype, page_size=…)`, and its `page_size` is recorded but does not yet
physically page storage — see `python/tessera/cache/handle.py`.)

Movement plan:

1. append new K/V into the logical cache
2. map logical sequence positions to pages or ring slots
3. prefetch active pages into shared memory
4. use mbarrier/TMA completion when available
5. prune or evict according to the cache policy

The Graph IR object owns cache semantics. Schedule IR owns movement. Tile IR
owns the actual copy, barrier, and wait instructions.

## 7. Schedule Artifact Requirements

Any tuned layout/movement plan must include:

- logical shape and physical layout
- dtype and numeric policy
- target architecture
- alignment and vector width
- swizzle and bank-padding policy
- movement graph
- mbarrier stages and transaction byte counts where used
- tile knobs and schedule hash

## 8. Validation Checklist

- every operator declares accepted layouts
- every physical layout change is explicit
- packed dtypes declare lane packing and scale metadata
- vector and TMA accesses satisfy alignment
- shared-memory swizzles match MMA/ldmatrix access patterns
- async copies have completion edges before use
- mbarrier plans are only emitted for targets whose profile reports
  `supports_mbarrier`
- distributed layout changes lower through typed collectives
