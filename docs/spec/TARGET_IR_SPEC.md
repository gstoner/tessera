---
status: Normative
classification: Normative
last_updated: 2027-01-01
---

# Tessera Target IR Specification
**Status:** Normative — grounded in `src/compiler/tile_opt_fa4/`, `src/compiler/programming_model/ir/schedule/`, and `src/compiler/codegen/tessera_gpu_backend_NVIDIA/` Phase 2–8 implementations
**Last updated:** January 1, 2027
**Cross-references:** `docs/spec/GRAPH_IR_SPEC.md`, `docs/spec/LOWERING_PIPELINE_SPEC.md`, `docs/spec/VALUE_TARGET_IR_CONTRACT.md`

**Verification (2027-01-01).** Every dialect name, op mnemonic, pass name,
pipeline name, file path and test named here was re-read against the tree at
that date: the Target IR ODS files
(`src/compiler/codegen/tessera_gpu_backend_NVIDIA/include/tessera/gpu/IR/TesseraNVIDIADialect.td`,
`src/compiler/codegen/Tessera_ROCM_Backend/include/TesseraROCM/IR/TesseraROCM{Dialect,Ops}.td`,
`src/compiler/codegen/Tessera_Apple_Backend/include/Tessera/Target/Apple/TesseraAppleOps.td`,
`src/compiler/codegen/tessera_x86_backend/include/TesseraX86/IR/TesseraX86{Dialect,Ops}.td`,
and `Tessera_CPUReferenceOp` in `src/compiler/ir/TesseraOps.td`), the Tile
dialect ODS (`src/compiler/ir/include/Tessera/Dialect/Tile/TileOps.td`), the
`tessera_attn` and `schedule` ODS, the NVIDIA lowering passes, the Python
emitter `python/tessera/compiler/target_ir.py`,
`python/tessera/compiler/value_target_contract.py`, and
`tests/unit/test_target_ir_contract.py` (real parse + dialect load + verify of
every emitter and golden). Stale statements found are corrected in place with
dated banners. This spec defines IR contracts only; it carries no per-device
execution status. Which ops, dtypes and shapes execute natively on which
device is owned by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26), and evidence never transfers between architectures (gfx1151
and gfx1201 are separate proof lanes; `nvidia_sm120` proof is the RTX 5070
only). How many Target IR ops *require* the contract they carry is measured in
the generated
[`target_ir_membership.md`](../audit/generated/target_ir_membership.md) —
read the count there, not here.

**Why this layer exists (Decision #19, amended 2026-08-30).** `tessera_<backend>`
Target IR is **toolchain-free** (parseable, verifiable and lit-testable without
nvcc/hipcc/xcrun or the device) and **contract-carrying**: it is the last level
where Tessera's own contracts — `accum`, `math_mode`, `layout`,
`distribution`, arbiter provenance — still exist. Ops may, and for machine
primitives should, name the machine. An op belongs here only if it carries at
least one contract the upstream dialect (`vector`, `x86vector`, NVVM, ROCDL,
LLVM) cannot express, and its description must name which. "Hardware-free",
used in older sections below, means toolchain-free in this sense.

---

## Fusion descriptors (normative, 2026-06-11)

Apple Target IR fusion is now **descriptor-driven and self-describing**
(commit `27f91c8`, the flagship slice of Architecture Decision #19 —
make the fusion decision first-class in Target IR rather than re-deriving
it). All 7 Apple fusion passes (matmul→softmax→matmul, matmul→softmax,
matmul→gelu, matmul→rmsnorm, plus the swiglu / mla_decode /
native_sparse_attn composite passes) now:

- **Emit** a descriptor on the fused call: `tessera.fusion.kernel` (the
  kernel name, e.g. `"matmul_softmax_matmul"`) and `tessera.fusion.source`
  ∈ `{"descriptor", "rediscovered", "composite_op"}` — so the IR records
  *which* kernel was chosen and *whether* the compiler's intent drove it
  vs. a structural re-walk.
- **Consume** an upstream `tessera.fusion.intent` on the chain's tail op.
  The Python frontend stamps it via
  `canonical_compile.stamp_fusion_intents(module)` from the canonical
  `_KNOWN_FUSION_CHAINS`, auto-wired into `driver.compile_graph_module`
  for `apple_gpu`/`apple_cpu`. Present → descriptor-driven; absent →
  structural re-discovery (back-compat).
- On a descriptor/IR disagreement (intent set but the structure doesn't
  match) emit a **Decision-#21 warning naming the op** instead of silently
  falling back.

The descriptor is backend-agnostic; only Apple consumes it today, and it
extends to other backends as they grow Target IR fusion consumers.
Locked by `tests/tessera-ir/phase8/apple_gpu_fusion_descriptor.mlir` (lit)
+ `tests/unit/test_apple_fusion_descriptor.py` +
`tests/unit/test_fusion_intent_emitter.py` (emit↔consume contract guard).

---

## Documentation refresh (2026-05-22)

The 2026-05-06 audit asked Target IR to clarify (a) the debug-marker
elision contract and (b) the role of compile-artifact metadata. It
also flagged the source-only / scaffolded status of several backends.
Resolution:

### Marker elision contract (normative)

Python object-model debug markers (`tile.debug_artifact`,
`tile.debug_barrier`, plus Schedule-IR carriers) are **dropped before
Target IR codegen** by `python/tessera/compiler/target_ir.py`. This is
a normative contract — no Target IR consumer (NVIDIA, Apple MSL,
ROCm WMMA/MFMA, x86) is permitted to depend on
marker presence. The elision is the op-name filter on
`{"tile.debug_artifact", "tile.debug_barrier"}` in each backend lowering of
`target_ir.py`.

**Corrected 2027-01-01:** this paragraph previously cited
`tests/unit/test_target_ir.py::test_debug_markers_elided_before_target` as the
verifying test. No such test exists; `tests/unit/test_tile_ir.py` only proves
the markers *reach* Tile IR. The Target-IR elision is currently unpinned by a
dedicated test (open test gap, not a behaviour change).

### Compile-artifact metadata

`tessera-mlir --mode=compile_artifact --symbol=name` reads a JIT
artifact's `RuntimeArtifact` (defined in
`python/tessera/runtime.py`) which includes per-op metadata (op_count,
accelerate_op_count, accelerate_ops, fallback_path) for multi-op
programs. This is **developer-tooling metadata**, not part of the C
runtime ABI. Use `RUNTIME_ABI_SPEC.md` for the C ABI contract.

### Per-backend status table

| Backend | Hardware-free Target IR | Real-runtime execution | Notes |
|---------|-------------------------|------------------------|-------|
| x86 AVX-512 (AMX IR contract only) | ✅ `tessera_x86.*` (dialect `tessera_x86`: value-carrying `amx_*` tile ops over `!tessera_x86.tile`, directives `abi_call` / `kernel` / `kv_cache_read` / `unsupported` / `profiler_probe`) | ✅ supported x86 runtime rows | Exact ABI/JIT proof is tracked per row; native proof is AVX-512. AMX is a retired target (ACE supersedes it) — its ops stay as an IR contract with no `amx.*` lowering |
| Apple CPU | ✅ `tessera_apple.cpu.*` | ✅ Phase 8.2 (Accelerate cblas + BNNS f16/bf16) | bf16 GEMM via BNNS |
| Apple GPU | ✅ `tessera_apple.gpu.*` — dispatch containers (`msl_kernel`, `mps_matmul`, `dispatch`, `kernel_call`, `package_call`), Apple7 machine primitives (`simdgroup_{fill,load,matmul,store}` over `!tessera_apple.simdgroup_matrix`, `threadgroup_alloc`, `threadgroup_barrier`; producer `MatmulToAppleSimdgroup.cpp`), and Metal 4 cooperative-tensor `tensor_view` / `matmul2d` / `matmul2d_epilogue` (producer `CanonicalGemmToAppleMatmul2d.cpp`) — plus packaged-kernel binding contracts | ✅ MPS, MPSGraph, custom MSL, additive Metal 4 lanes, and PK1–PK7 packaged `.mtlpackage` lifecycle on capable Darwin hosts | Metal buffer pool, Metal 4 capability gates, `AppleTensorBindingSpec` / `AppleKernelBindingSpec` reflection validation |
| NVIDIA GPU family | ✅ `tessera_nvidia.*` ODS (dialect off by default in the build), NVVM contracts, and CUDA runtime routes | ✅ supported `nvidia_sm120` CUDA rows; other SM-specific contracts are artifact-only until exact-device proof | Consumer Blackwell uses `mma.sync`; Hopper WGMMA and datacenter TCGEN05/TMEM are not inferred from that proof |
| AMD ROCm family | ✅ `tessera_rocm.*` ODS, ROCDL contracts, and HIP runtime routes | ✅ rows proven on `rocm_gfx1151` and, separately, on `rocm_gfx1201` (see the execution matrix); other CDNA/RDNA targets are artifact-only until exact-device proof | gfx1151 is RDNA 3.5 and gfx1201 is RDNA4, both Wave32 **WMMA** (gfx1201 adds `swmmac` 2:4 sparse and FP8/BF8 WMMA); neither is a CDNA MFMA proxy, and the generic `rocm` name inherits no proof. `tessera_rocm.mfma` is a CDNA (hardware-gated) contract |

Architecture Decision #21 (CLAUDE.md): when a backend cannot lower an
op, it must emit a **stable diagnostic** naming the op and target —
never silently no-op. Per-target KV-cache coverage matrix is in
`docs/audit/coverage/COVERAGE_AUDIT.md`.

### Historical toolchain pre-work (2026-05-11)

The G-5 / H-2 / G-6/7/8 / H-6/7/8 / G-9 / H-8 pre-work landed
hardware-free toolchain pins, lit fixtures, and pre-execution validators
under `cmake/TesseraToolchainPins.cmake` and
`scripts/validate_{nvcc,hipcc}_compile.py`. It describes toolchain and lit
readiness only; it is superseded for execution status by the exact-target
runtime rows above. NCCL/RCCL multi-rank readiness remains a distinct
distributed-runtime concern.

---

## 1. Overview

The Target IR layer sits at the bottom of the four-layer IR stack, immediately above backend code generation:

```
Schedule IR  (schedule dialect — mesh regions, pipeline stages)
     │  [TileIRLoweringPass, WarpSpecializationPass]
     ▼
Tile IR      (tile.* ops — async copy, MMA, barriers; tessera_attn.* FA-4 ops)
     │  [AsyncCopyLoweringPass, NVWGMMALoweringPass, NVTMADescriptorPass]
     ▼
Target IR    (tessera.cpu.reference, tessera_x86.*, tessera_nvidia.*, tessera_rocm.*, tessera_apple.*)
     │  [NVFlashAttnKernelEmitter → LLVM NVPTX backend]
     ▼
PTX / binary
```

**Corrected 2027-01-01:** the diagram previously listed `tessera.tma.*` and
"mbarrier ops" as Target IR. No `tessera.tma.*` op exists; TMA descriptors,
TMA copies and mbarriers are registered **Tile** dialect ops
(`tile.tma.descriptor`, `tile.tma.copy_async`, `tile.tma.store`,
`tile.mbarrier.{init,arrive_expect_tx,wait,try_wait}` in `TileOps.td`), which
`AsyncCopyLoweringPass` produces and `NVTMADescriptorPass` hoists. See §6.

This document specifies the following layers that together constitute the
Target IR and the levels directly above it:

1. **Schedule dialect** — mesh and pipeline region structure (Schedule IR layer)
2. **`tessera.attn` dialect** — FA-4 FlashAttention ops (Tile IR layer, Phase 3)
3. **`tessera.queue` dialect** — DELETED 2026-08-10, Decisions #29/#31 (§4 records the disposition)
4. **`tile.*` ops** — generic tile async copy and MMA primitives (Tile IR layer)
5. **`tessera_nvidia` dialect** — hardware-free Hopper/Blackwell Target IR contracts
6. **`tessera.cpu.reference`, `tessera_x86`, `tessera_rocm`, and `tessera_apple` contracts** — toolchain-free CPU reference, x86, AMD, and Apple Target IR contracts, with execution determined by an exact target/runtime row

The active Python compiler has verifier-backed object models for Schedule IR,
Tile IR, and CPU/NVIDIA/Apple/ROCm Target IR in `python/tessera/compiler/`.
The x86 C-ABI shim path is modelled in Target IR by `tessera_x86.abi_call`
(so Decision #28's arbiter can tell compiler-generated work from delegated
work) and is documented further in
`docs/architecture/tessera_target_ir_usage_guide.md`. The portable `cpu` lane
emits the single declared `tessera.cpu.reference` node (plus
`tessera.cpu.profiler_probe` / `tessera.cpu.msa_block_sparse`), not one op name
per source op.

Apple packaged ML artifacts sit adjacent to Target IR rather than replacing it:
`BackendKernelEntry(status="packaged")` points at a `.mtlpackage`, while
`AppleKernelBindingSpec` / `AppleTensorBindingSpec` record the compiler-side
tensor ABI contract. Runtime reflection via `tessera.apple_mlpkg` extracts an
`ArgumentLayout` and validates buffer indices, dtype, rank, and shape before a
packaged artifact is treated as executable.

Developer debug markers such as `tile.debug_artifact` and `tile.debug_barrier`
are metadata-only Tile IR aids. Target IR lowering elides them; correlation is
preserved through compile-bundle metadata, artifact hashes, Chrome trace events,
and replay manifests rather than executable target ops.

### Composed-layout materialization boundary

`tile.materialize_composed_layout` and its tuple-product form are proof-bearing
Tile-to-Target inputs, not physical-layout suggestions. A backend consumer must
re-run the shared C++ layout authority before emitting address arithmetic.
Scalar maps use exact i64 mixed-radix quotient/remainder evaluation; a tuple
codomain is preserved only as a product of independently proven scalar maps.
Non-affine and non-separable tuple maps fail closed.

NVIDIA, ROCm, and x86 implement this boundary for their documented admitted
sets. The x86 consumer additionally emits runtime assertions that coordinates
are within their outer extents, dynamic extents are positive, and dynamic
strides are nonnegative before lowering to LLVM arithmetic. These CPU guards
do not transfer to GPU execution models, and Apple remains without a physical
consumer.

### 1.1 NVIDIA Hopper And Blackwell Contracts

The NVIDIA backend accepts Tile IR and emits `tessera_nvidia.*` Target IR contracts before lowering to LLVM/NVVM artifact calls. These contracts are toolchain-free and are valid without CUDA hardware. The table lists the contracts this section specifies; the dialect (`TesseraNVIDIADialect.td`) also declares `mma_fused`, `mma_attention`, `fpquant`, `nvfp4_block_scale_mma`, `mx_block_scale_mma`, `training_kernel`, `philox`, `cuda_math_kernel`, `control_{for,if,while,scan}`, `func`, `kernel_call`, `inline_ptx`, `row_region_kernel`, `program_invoke` and `profiler_probe`.

| Contract op | Target | Meaning |
| --- | --- | --- |
| `tessera_nvidia.wgmma` | Hopper SM90+ | WGMMA matmul contract with shape, dtype, accumulator dtype, and warpgroup metadata. |
| `tessera_nvidia.tma_async_copy` | Hopper SM90+ | TMA global-to-shared async movement contract. |
| `tessera_nvidia.mbarrier` | Hopper SM90+ | Async transaction barrier contract. |
| `tessera_nvidia.wmma` | Ampere/Ada fallback | Legacy WMMA contract. |
| `tessera_nvidia.mma_sync` | Blackwell consumer SM120 | Warp-level `mma.sync` matmul contract (shape, dtype, accumulator dtype). Consumer Blackwell has no tcgen05/TMEM and no Hopper wgmma; FP4 goes through `mma.sync.aligned...block_scale`. |
| `tessera_nvidia.block_coordinate` | Blackwell consumer SM120 | Pure two-result i64 macro-tile origin. The only valid contract is `arch=sm_120`, `tile_m=16`, `tile_n=8`, `grid_order=column_major_xy`; NVIDIA lowering alone maps it to `(ctaid.y*16, ctaid.x*8)`. |
| `tessera_nvidia.macro_cta_matmul` | Blackwell consumer SM120 | Exact four-warp 32x32 CTA GEMM contract for f16/bf16 input and f32 accumulation. Exactly 128 threads cooperatively fill A[32,16]+B[16,32] shared panels and assign each warp one 16x16 quadrant as two m16n8k16 instructions. With no leading-dimension operands, the required protocol is two alternating 2 KiB slots, `staging=cp_async_shared_ab_16bit`, `stages=2`, and `completion=wait_group_0_cta_barrier`; M/N tails use source-size-zero async copies. With exactly three i64 `LDA/LDB/LDD` operands, the required protocol is `staging=masked_scalar_shared_ab_16bit`, `stages=1`, and `completion=cta_barrier`, so arbitrary runtime strides do not imply 16-byte alignment. Other leading-dimension arities or mixed protocols are invalid. K tails are masked or zero-filled under `bounds=zero_fill_mnk_tail`. Grid order is `column_major_xy`, and the operation does not reinterpret the `block_coordinate` ABI. |
| `tessera_nvidia.tcgen05_mma` | Blackwell datacenter SM100 | TCGEN05 MMA contract with TMEM accumulation (datacenter sm_100a only — NOT consumer sm_120). |
| `tessera_nvidia.tmem_alloc/load/store` | Blackwell datacenter SM100 | Tensor Memory allocation and movement contracts (datacenter sm_100a only — NOT consumer sm_120). |
| `tessera_nvidia.cuda_kernel` | Optional runtime | CUDA/NVRTC runtime artifact marker. |

**Corrected 2027-01-01:** this table previously listed a
`tessera_nvidia.diagnostic` op. No such op is declared or emitted anywhere in
the tree; NVIDIA lowering reports unsupported features as MLIR errors from the
lowering passes (`emitError` in `lib/Conversion/NVIDIALowering.cpp`), which is
the Decision #21 stable-diagnostic contract.

Named pipelines (registered in
`src/compiler/codegen/tessera_gpu_backend_NVIDIA/lib/Conversion/NVIDIALowering.cpp`):
- `tessera-lower-to-nvidia`
- `tessera-lower-to-hopper`
- `tessera-lower-to-blackwell`
- `tessera-lower-to-nvidia-sm90` / `-sm100` / `-sm120` (the per-arch names
  `python/tessera/compiler/pipeline_registry.py` selects)

### 1.2 Backend-Neutral Value Target IR Contract

Apple's value lane is the reference proof, but the contract is backend-neutral:

```text
Graph IR op
  -> registered Tile op
  -> value Target IR call
  -> backend executor adapter
  -> numerical proof
```

The value Target IR call has the same required attrs on every backend:
`op_kind`, `symbol`, `status`, `abi`, `dtype`, and `framework`. Backend
dialects use backend-specific mnemonics:

| Backend | Value call op | Executor ownership |
| --- | --- | --- |
| Apple GPU | `tessera_apple.gpu.kernel_call` | Metal / MPSGraph / package executor adapters |
| NVIDIA | `tessera_nvidia.kernel_call` | CUDA/NVRTC/CUBIN executor adapter, not Apple runtime |
| ROCm | `tessera_rocm.kernel_call` | HIP/ROCDL executor adapter, not Apple runtime |

`tessera_apple.gpu.kernel_call` and `tessera_nvidia.kernel_call` are declared
in their dialects' ODS. `tessera_rocm.kernel_call` is, as of 2027-01-01, only
the mnemonic reserved by `python/tessera/compiler/value_target_contract.py`
(with no executor id): it is not declared in `TesseraROCMOps.td`, so no ROCm
value call can be parsed or executed yet.

NVIDIA/ROCm may keep existing artifact ops (`wgmma`, `mfma`, async-copy,
descriptor, diagnostic) while their value lane is being built. A value call is
not executable until a backend adapter consumes the shared tuple and a numerical
proof on that backend flips `status` to `"executable"`.

---

## 2. Schedule Dialect

**TableGen:** `src/compiler/programming_model/ir/schedule/ScheduleMeshPipelineOps.td`
**Dialect name:** `schedule`
**C++ namespace:** `::tessera::schedule`

The Schedule dialect bridges Graph IR and Tile IR by expressing **where** computation runs (mesh placement) and **when** (pipeline staging) without committing to hardware-specific tile ops.

---

### 2.1 `schedule.mesh.define`

Declares a logical device mesh. Must appear before any `schedule.mesh.region` that references it.

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$dims` | `ArrayAttr` | Axis sizes, e.g. `[4, 2]` for a 4×2 mesh. |
| `$axis_names` | `ArrayAttr` | Axis name strings, e.g. `["dp", "tp"]`. Must have same length as `$dims`. |

**Has verifier:** Yes — checks that `dims` and `axis_names` have matching lengths and all sizes are positive.

**MLIR text:**
```mlir
schedule.mesh.define {dims = [4, 2], axis_names = ["dp", "tp"]}
```

---

### 2.2 `schedule.mesh.region`

Defines a region of computation that executes within one axis of a logical mesh. The region body is replicated across all ranks along the named axis.

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$mesh` | `SymbolRefAttr` | Reference to the mesh defined by `schedule.mesh.define`, e.g. `@dp`. |
| `$axis` | `StrAttr` | The axis name this region is distributed over, e.g. `"dp"`. |

**Regions:** `$body` — `AnyRegion`. Must be terminated by `schedule.yield`.

**Has verifier:** Yes — checks that the referenced mesh symbol exists and `axis` is a valid axis name in that mesh.

**MLIR text:**
```mlir
schedule.mesh.region {mesh = @dp, axis = "dp"} {
  %0 = tessera.matmul %A, %B : (tensor<128x256xbf16>, tensor<256x256xbf16>) -> tensor<128x256xf32>
  schedule.yield
}
```

---

### 2.3 `schedule.pipeline.region`

Defines a pipeline-parallel region. The region body contains multiple `schedule.stage` ops, each mapped to a device subset. Phase 4 introduces the pass that lowers this.

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$schedule` | `StrAttr` | Pipeline schedule strategy. Valid values: `"1f1b"` (one-forward-one-backward), `"interleaved"`. |
| `$micro_batches` | `I32Attr` | Number of micro-batches. For `"interleaved"`, must be `>= 2 * num_stages`. |

**Regions:** `$body` — contains `schedule.stage` ops.

**Has verifier:** Yes.

**MLIR text:**
```mlir
schedule.pipeline.region {schedule = "1f1b", micro_batches = 8 : i32} {
  schedule.stage {devices = [0, 1]} {
    %0 = tessera.matmul %x, %W0 : ...
    schedule.yield %0
  }
  schedule.stage {devices = [2, 3]} {
    %1 = tessera.matmul %prev, %W1 : ...
    schedule.yield %1
  }
}
```

---

### 2.4 `schedule.stage`

One stage in a pipeline-parallel region. Defines the devices responsible for this stage and the computation it performs.

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$devices` | `ArrayAttr` | Device (rank) indices assigned to this stage. |

**Regions:** `$body` — computation ops + `schedule.yield` terminator.

**Has verifier:** Yes.

---

### 2.5 `schedule.yield`

Terminator for all `schedule.*` region bodies. Returns zero or more values from the region.

**Traits:** `Pure`, `Terminator`, `ReturnLike`

**Arguments:** `$values : Variadic<AnyType>`

**MLIR text:**
```mlir
// Zero-value yield (most common in mesh regions)
schedule.yield

// Value-returning yield (pipeline stages)
schedule.yield %result : tensor<128x256xf32>
```

---

## 3. `tessera.attn` Dialect — FA-4 FlashAttention Ops

**TableGen:** `src/compiler/tile_opt_fa4/include/tessera/Dialect/Attn/Attn.td` (v2.0)
**Dialect name:** `tessera_attn` (ops are spelled `tessera_attn.*`; the section heading keeps the historical dotted name)
**C++ namespace:** `::tessera::attn`
**Phase:** 3

These ops implement the FA-2 online softmax algorithm at the tile level. They are emitted by `TileIRLoweringPass` when lowering `tessera.flash_attn` (Graph IR) to Tile IR.

The FA-2 algorithm structure in Tile IR:

```
Outer loop over Q tiles:
  init running_m = -inf, running_l = 0, acc_out = 0
  Inner loop over KV tiles:
    %scores = tessera_attn.scaled_dot_product Q_tile, K_tile
    [%masked = tessera_attn.causal_mask %scores ...]       ← if causal=true
    [%masked = tessera_attn.dropout_mask %masked ...]      ← if dropout_p > 0
    %new_acc, %new_m, %new_l = tessera_attn.online_softmax %masked, %running_m, %running_l, %acc_out
    update running_m, running_l, acc_out
  End inner loop
  %output, %lse = tessera_attn.lse_accumulate %acc_out, %running_m, %running_l
  tessera_attn.lse.save %scores → %lse_saved   ← for backward pass
```

---

### 3.1 `tessera_attn.lse.save`

Saves the per-row log-sum-exp (LSE) values from the forward attention pass. LSE values are consumed by the backward pass.

**Traits:** None (has side effect — writes to LSE buffer)
**Has verifier:** Yes (shape-aware check in `AttnOps.cpp`)

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$scores` | `AnyType` | Score tensor. Shape: `[tile_q, tile_kv]`. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$lse` | `AnyType` | Per-row log-sum-exp values. Shape: `[tile_q]`. |

**MLIR text:**
```mlir
%lse = tessera_attn.lse.save %scores : tensor<64x64xf32> -> tensor<64xf32>
```

---

### 3.2 `tessera_attn.lse.load`

Loads saved LSE values for the backward pass.

**Traits:** `Pure`

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$lse` | `AnyType` | Per-row LSE values. Shape: `[tile_q]`. |

**MLIR text:**
```mlir
%lse = tessera_attn.lse.load : tensor<64xf32>
```

---

### 3.3 `tessera_attn.scaled_dot_product`

Computes `Q_tile · K_tile^T * scale` for one (Q-tile, K-tile) pair. This is the innermost operation of the flash attention inner loop.

The `scale` attribute is constant-folded at lowering time from `head_dim` on the parent `tessera.flash_attn` op. The Phase 5 autotuner stores `tile_q` and `tile_kv` as op attributes so it can retile without re-emitting Graph IR.

**Traits:** `Pure`
**Has verifier:** Yes

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$query` | `AnyType` | Q tile. Shape: `[tile_q, d_k]`. |
| `$key` | `AnyType` | K tile. Shape: `[tile_kv, d_k]`. |
| `$scale` | `F32Attr` | Attention scale factor: `1/sqrt(d_k)`. Constant at lowering time. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$scores` | `AnyType` | Raw attention scores. Shape: `[tile_q, tile_kv]`. |

**Assembly format:**
```
$query , $key scale = $scale attr-dict : type($query) , type($key) -> type($scores)
```

**MLIR text:**
```mlir
%scores = tessera_attn.scaled_dot_product %q_tile, %k_tile scale = 0.125 : f32
    : tensor<64x64xbf16>, tensor<64x64xbf16> -> tensor<64x64xf32>
```

---

### 3.4 `tessera_attn.online_softmax`

Implements the FA-2 online (incremental) softmax. Processes one score tile and updates the running statistics needed to correctly normalise the accumulated output.

The two-pass online algorithm:
1. `new_m = max(running_m, rowmax(scores))`
2. Correction factor: `alpha = exp(running_m - new_m)`
3. `new_acc = alpha * acc_out + exp(scores - new_m) @ V_tile`
4. `new_l = alpha * running_l + rowsum(exp(scores - new_m))`

**Traits:** None (updates accumulator in-place conceptually — not `Pure`)
**Has verifier:** Yes

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$scores` | `AnyType` | Current score tile (after optional causal/dropout masking). Shape: `[tile_q, tile_kv]`. |
| `$running_m` | `AnyType` | Per-row running maximum from previous iterations. Shape: `[tile_q]`. |
| `$running_l` | `AnyType` | Per-row running sum from previous iterations. Shape: `[tile_q]`. |
| `$acc_out` | `AnyType` | Accumulated output from previous iterations. Shape: `[tile_q, d_v]`. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$new_acc` | `AnyType` | Updated output accumulator. Shape: `[tile_q, d_v]`. |
| `$new_m` | `AnyType` | Updated per-row running maximum. Shape: `[tile_q]`. |
| `$new_l` | `AnyType` | Updated per-row running sum. Shape: `[tile_q]`. |

**MLIR text:**
```mlir
%new_acc, %new_m, %new_l = tessera_attn.online_softmax
    %scores, %running_m, %running_l, %acc_out
    : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64x64xf32>
```

---

### 3.5 `tessera_attn.lse_accumulate`

Finalises the FA-2 two-pass algorithm after all KV tiles have been processed. Divides the accumulated output by the final running sum and computes the true LSE value.

Operations: `output = acc / running_l`,  `lse = log(running_l) + running_m`

**Traits:** `Pure`

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$acc` | `AnyType` | Final accumulated output. Shape: `[tile_q, d_v]`. |
| `$running_m` | `AnyType` | Final per-row running maximum. Shape: `[tile_q]`. |
| `$running_l` | `AnyType` | Final per-row running sum. Shape: `[tile_q]`. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$output` | `AnyType` | Normalised attention output. Shape: `[tile_q, d_v]`. |
| `$lse` | `AnyType` | Log-sum-exp values for backward. Shape: `[tile_q]`. |

**MLIR text:**
```mlir
%output, %lse = tessera_attn.lse_accumulate %acc, %final_m, %final_l
    : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>
```

---

### 3.6 `tessera_attn.dropout_mask`

Generates a stochastic binary dropout mask for attention scores. Only emitted when `@jit` has `seed` set and the parent `tessera.flash_attn` has `dropout_p > 0`. On SM_90 WGMMA kernels, dropout is handled in the fused epilogue instead.

**Traits:** None (calls RNG — side-effecting)

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$scores` | `AnyType` | Score tile to mask. Shape: `[tile_q, tile_kv]`. |
| `$dropout_p` | `F32Attr` | Drop probability in `[0, 1)`. |
| `$seed` | `I64Attr` | RNG seed. Required — no default. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$masked_scores` | `AnyType` | Scores with dropout applied. Same shape as input. |

**Assembly format:**
```
$scores p = $dropout_p seed = $seed attr-dict
```

**MLIR text:**
```mlir
%masked = tessera_attn.dropout_mask %scores p = 0.100000 seed = 42 : tensor<64x64xf32>
```

---

### 3.7 `tessera_attn.causal_mask`

Applies a lower-triangular causal mask to the score tile. Emitted when `tessera.flash_attn(..., causal=True)`. The mask is structurally zero cost: it becomes a scalar comparison in the tiling loop and is folded into the WGMMA epilogue on SM_90.

**Traits:** `Pure`

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$scores` | `AnyType` | Score tile. Shape: `[tile_q, tile_kv]`. |
| `$q_offset` | `I64Attr` | Row offset of this Q tile in the full sequence (for correct causal boundary). |
| `$kv_offset` | `I64Attr` | Column offset of this KV tile in the full sequence. |

**Results:**

| Result | Type | Description |
|--------|------|-------------|
| `$masked_scores` | `AnyType` | Causally-masked scores. Same shape. Positions where `kv_col > q_row` are set to `-inf`. |

**Assembly format:**
```
$scores q_off = $q_offset kv_off = $kv_offset attr-dict
```

**MLIR text:**
```mlir
%masked = tessera_attn.causal_mask %scores q_off = 0 kv_off = 64
    : tensor<64x64xf32>
```

---

## 4. `tessera.queue` Dialect — DELETED (2026-08-10)

The Sprint V8 `tessera.queue` MLIR dialect (ops `create`/`push`/`pop`, types
`!tessera.queue.type` / `!tessera.queue.token`) was deleted under Decisions
#29/#31: no pass ever produced or consumed its ops (`WarpSpecializationPass`
synchronizes warp roles through `!tile.pipeline_state` + `!tile.async_token`
SSA chains instead — see `LOWERING_PIPELINE_SPEC.md` §3.7), and the
dotted-name type syntax could not be parsed from standalone lit IR.

The queue *vocabulary* survives only in the Python tile IR reference spine:
`lower_schedule_to_tile_ir` emits textual
`tessera.queue.{create,push,pop,barrier}` ops with `queue_id`/`depth`/`stage`
attributes, verified by `tile_ir.py` and `memory_verifier.py`. Any MLIR
revival must use a parseable single-segment dialect name and ship a real
producer plus a passing fixture (see
`tests/unit/test_mlir_verifier_sprint.py::test_queue_mlir_dialect_stays_deleted`).

**Corrected 2027-01-01:** the Python spine no longer carries the queue
vocabulary either. Async ordering there is SSA token lineage, and the Python
Tile IR verifier (`python/tessera/compiler/tile_ir.py`) rejects any
`tessera.queue.*` op with `TILE_IR_LEGACY_QUEUE`. `tessera.queue.*` exists at
no layer.

---

## 5. `tile.*` Ops — Generic Tile Primitives

**Corrected 2027-01-01:** this section previously said these ops were
string-named `OperationState` ops "validated by convention rather than a
verifier". They are now ops of the registered `tile` dialect
(`src/compiler/ir/include/Tessera/Dialect/Tile/TileOps.td`: `Tile_AsyncCopyOp`,
`Tile_WaitAsyncOp`, `Tile_MMAOp`), each with a C++ verifier in `TileOps.cpp`.
Their ODS signature is deliberately open (`Variadic<AnyType>` in and out,
`functional-type` assembly) so the value lane can stage tensors and the ROCm
lane memrefs/buffers; the contract is carried by the verifier and by
`!tile.async_token` SSA lineage rather than by operand types. The argument
tables below describe the conventional operands, not ODS-declared ones. Some
intermediate ops (`tile.cp_async.copy_row` / `commit_group` / `wait_all` from
`AsyncCopyLoweringPass`) are still string-named.

---

### 5.1 `tile.async_copy`

Initiates an asynchronous copy of a tile from global memory into shared/L1 memory. Does not block — `tile.wait_async` must be called before the result is used. **Typed form (production):** the last result is a `!tile.async_token` that `tile.wait_async` / `tile.mma` consume, so the dependency lives in SSA. **Legacy form:** no token; the dependency is carried by `tile.barrier_id` / `tile.depends_on` (ROCm wave-LDS lane) or an integer `stage`. `tile_rows` / `tile_cols` / `tile.layout` are optional performance keys.

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `src` | `TensorType` | Source tensor (global memory). |
| `tile_rows` | `I64Attr` | Number of rows in the tile. |
| `tile_cols` | `I64Attr` | Number of columns in the tile. |

**Results:** Same tensor type as `src` (tile-shaped).

**MLIR text:**
```mlir
%q_tile, %tok = tile.async_copy %Q {tile_rows = 64 : i64, tile_cols = 64 : i64}
    : (tensor<512x64xbf16>) -> (tensor<64x64xbf16>, !tile.async_token)
```

---

### 5.2 `tile.wait_async`

Waits on outstanding `tile.async_copy` operations. Typed form: every `!tile.async_token` operand must derive from a `tile.async_copy` through SSA (including `scf.if`/`scf.for` results and CFG forwarding). Legacy form: no token operand; the wait retires copies matched by its grouping key, and a key-less wait retires everything outstanding.

**Arguments:** zero or more `!tile.async_token` values (typed form)
**Results:** None

**MLIR text:**
```mlir
tile.wait_async %tok : (!tile.async_token) -> ()
```

---

### 5.3 `tile.mma`

Performs a tile-granularity matrix multiply accumulate. On NVIDIA, `NVWGMMALoweringPass` lowers it to a `func.call` into a backend symbol (`tessera_nvidia_wgmma_mma_async_{bf16,f16}_m64n64k16` on SM_90+, `tessera_nvidia_wmma_mma_sync_bf16_m16n16k16` below). Other backends select their own MMA (ROCm RDNA: WMMA; sm_120: `mma.sync` through `tessera_nvidia.mma_sync`).

**Arguments:**

| Arg | Type | Description |
|-----|------|-------------|
| `$a` | `TensorType` | A tile. Shape: `[M_tile, K_tile]`. |
| `$b` | `TensorType` | B tile. Shape: `[K_tile, N_tile]`. |

**Results:** `$c : TensorType` — output accumulator. Shape: `[M_tile, N_tile]`.

**MLIR text:**
```mlir
%c_tile = tile.mma %a_tile, %b_tile
    : (tensor<64x64xbf16>, tensor<64x64xbf16>) -> tensor<64x64xf32>
```

---

## 6. Target IR: NVIDIA-Specific Ops

**Corrected 2027-01-01 — the table below is historical; none of its op names
exists in the tree.** A grep of `src/`, `python/` and `tests/tessera-ir/` finds
no `tessera.tma.*`, `tessera.cp_async.*`, `tessera.mbarrier.*` or
`tessera.nvgpu.wmma.*` op (`tessera.nvgpu.wgmma.*` survives only in a stale
header comment of `NVWGMMALoweringPass.cpp`). What the passes emit today:

| Pass | Emits |
|------|-------|
| `AsyncCopyLoweringPass` (`src/compiler/tile_opt_fa4/lib/`) | SM_90+: registered Tile ops `tile.tma.descriptor` + `tile.tma.copy_async` with mbarrier completion (`tile.mbarrier.*`); SM < 90: string-named `tile.cp_async.copy_row` / `tile.cp_async.commit_group` / `tile.cp_async.wait_all` |
| `NVTMADescriptorPass` (`src/compiler/codegen/tessera_gpu_backend_NVIDIA/`) | Hoists `tile.tma.descriptor` to the kernel preamble (Decision #9) and rewires `tile.tma.copy_async` / `tile.mbarrier.wait` to it |
| `NVWGMMALoweringPass` | `func.call` into `tessera_nvidia_wgmma_mma_async_*` / `tessera_nvidia_wmma_mma_sync_*` backend symbols |

The Target IR contracts for this hardware are the `tessera_nvidia.*` ops in
§1.1 (`tma_async_copy`, `mbarrier`, `wgmma`, `wmma`, `mma_sync`, …).

Historical table (pre-typed-Tile-dialect design; kept for provenance only):

| Op | Description | Phase |
|----|-------------|-------|
| `tessera.tma.make_descriptor` | Creates a TMA tensor descriptor from a global tensor. Hoisted to kernel preamble by `NVTMADescriptorPass`. | 3 |
| `tessera.tma.bulk_copy` | `cp.async.bulk.tensor` — copies a tile from global to shared memory using the TMA descriptor. | 3 |
| `tessera.tma.wait_async` | Waits for TMA async copies to complete (replaces `tile.wait_async` after `AsyncCopyLoweringPass`). | 3 |
| `tessera.cp_async.cg` | `cp.async.cg` — 16-byte async copy to shared memory for SM_80/86/89 fallback. | 3 |
| `tessera.cp_async.wait_group` | Barrier for `cp.async` groups on SM_80/86/89. | 3 |
| `tessera.mbarrier.init` | Initialises an mbarrier with a thread count. | 3 |
| `tessera.mbarrier.arrive` | Signals mbarrier arrival (from producer warp). | 3 |
| `tessera.mbarrier.wait` | Waits on mbarrier (from consumer warp). Includes phase bit. | 3 |
| `tessera.nvgpu.wgmma.mma_async` | `wgmma.mma_async.sync.aligned` PTX — SM_90+ WGMMA MMA. | 3 |
| `tessera.nvgpu.wmma.mma` | Legacy WMMA — SM_80/86/89 fallback path. | 3 |

---

## 7. Complete Tile IR Example

A minimal FA-4 attention kernel in Tile IR before NVIDIA-specific lowering.

**Corrected 2027-01-01:** this example is illustrative pseudo-IR and does not
parse. It still uses the deleted `tessera.queue.*` ops (§4) for the
producer→consumer handoff; current IR threads that dependency through
`!tile.async_token` / `!tile.pipeline_state` SSA chains
(`LOWERING_PIPELINE_SPEC.md` §3.7), and `tile.async_copy` uses the
`functional-type` form of §5.1. For parseable Tile IR read the lit fixtures
under `tests/tessera-ir/`.

```mlir
module @flash_attn_sm90 attributes {tessera.version = "1.0", tessera.target_sm = 90 : i32} {

  func.func @flash_attn_fwd(
      %Q: tensor<2x8x512x64xbf16>,
      %K: tensor<2x8x512x64xbf16>,
      %V: tensor<2x8x512x64xbf16>
  ) -> tensor<2x8x512x64xbf16> attributes {tessera.effect = "pure", nvvm.kernel} {

    // Queue for producer→consumer tile handoff
    %kv_queue = tessera.queue.create : !tessera.queue.type

    // Producer warp: async tile prefetch
    tessera.schedule.warp {role = "producer"} {
      %q_tile = tile.async_copy %Q {tile_rows = 64 : i64, tile_cols = 64 : i64}
                  : tensor<512x64xbf16> -> tensor<64x64xbf16>
      %k_tile = tile.async_copy %K {tile_rows = 64 : i64, tile_cols = 64 : i64}
                  : tensor<512x64xbf16> -> tensor<64x64xbf16>
      tile.wait_async
      %tok_k = tessera.queue.push %kv_queue, %k_tile
                  : !tessera.queue.type, tensor<64x64xbf16>
    }

    // Consumer warp: compute
    tessera.schedule.warp {role = "consumer"} {
      %k_tile = tessera.queue.pop %kv_queue, %dep_tok
                  : !tessera.queue.type, !tessera.queue.token -> tensor<64x64xbf16>

      // Scaled dot product
      %scores = tessera_attn.scaled_dot_product %q_tile, %k_tile scale = 0.125 : f32
                  : tensor<64x64xbf16>, tensor<64x64xbf16> -> tensor<64x64xf32>

      // Causal mask (causal=true)
      %masked = tessera_attn.causal_mask %scores q_off = 0 kv_off = 0 : tensor<64x64xf32>

      // Online softmax update
      %new_acc, %new_m, %new_l = tessera_attn.online_softmax
          %masked, %running_m, %running_l, %acc_out
          : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64x64xf32>

      // LSE finalisation (after inner loop)
      %output, %lse = tessera_attn.lse_accumulate %new_acc, %new_m, %new_l
                        : tensor<64x64xf32>, tensor<64xf32>, tensor<64xf32>

      // Save LSE for backward
      %lse_saved = tessera_attn.lse.save %scores : tensor<64x64xf32> -> tensor<64xf32>
    }

    return %output : tensor<2x8x512x64xbf16>
  }

}
```

---

## 8. IR Contract and Execution Scope

The design lineage records when a contract entered the compiler; it is not a
runtime readiness label. Native execution is established only by an exact
`(target, compiler_path)` row in the generated execution matrix.

| Dialect / Op | Design lineage | Compiler contract | Native-execution interpretation |
|--------------|----------------|-------------------|---------------------------------|
| `schedule.mesh.define` | Phase 2 | implemented / verifier-backed / lit-tested | Schedule metadata only; not an independently executable operation. |
| `schedule.mesh.region` | Phase 2 | implemented / verifier-backed / lit-tested | Compiler region container; backend execution comes from its lowered body. |
| `schedule.pipeline.region` | Phase 4 | implemented / verifier-backed / lit-tested | Pipeline scheduling container; multi-rank execution remains separately validated. |
| `schedule.stage` | Phase 4 | implemented / verifier-backed / lit-tested | Stage metadata/container; not a standalone runtime dispatch. |
| `schedule.yield` | Phase 2 | implemented / verifier-backed / lit-tested | Region terminator only; no independent runtime meaning. |
| `tessera_attn.lse.save` | Phase 1 (v1.3) | implemented / dialect + lit-tested | Intermediate attention state; native behavior is part of a selected backend attention composite. |
| `tessera_attn.lse.load` | Phase 1 (v1.3) | implemented / dialect + lit-tested | Intermediate attention state; native behavior is part of a selected backend attention composite. |
| `tessera_attn.scaled_dot_product` | Phase 3 (v2.0) | implemented / dialect + Tile-IR lowering + lit-tested | Reaches native execution only through a proven target-specific attention route. |
| `tessera_attn.online_softmax` | Phase 3 (v2.0) | implemented / dialect + Tile-IR lowering + lit-tested | Stateless forms may reuse a backend softmax lane; streaming-state support remains envelope-specific. |
| `tessera_attn.lse_accumulate` | Phase 3 (v2.0) | implemented / dialect + Tile-IR lowering + lit-tested | Attention-composite intermediate; not a standalone native ABI claim. |
| `tessera_attn.dropout_mask` | Phase 3 (v2.0) | implemented / dialect + lit-tested | Native use depends on the target attention/RNG envelope and its proof row. |
| `tessera_attn.causal_mask` | Phase 3 (v2.0) | implemented / dialect + Tile-IR lowering + lit-tested | Usually folded into a selected attention kernel; no universal standalone dispatch claim. |
| `tessera.queue.create/push/pop` | Phase 3 | **deleted 2026-08-10** (Decisions #29/#31); rejected by the Python verifier with `TILE_IR_LEGACY_QUEUE` | None — synchronization is `!tile.async_token` SSA lineage. *(Corrected 2027-01-01: this row previously read "implemented / verifier-backed / lit-tested".)* |
| `tile.async_copy` | Phase 3 | implemented / verifier-backed / lit-tested | Lowers to a target-specific movement primitive (for example TMA, cp.async, or ROCm LDS flow) only within its legal target envelope. |
| `tile.wait_async` | Phase 3 | implemented / verifier-backed / lit-tested | Synchronizes a target-specific async-copy contract; not itself a device-runtime proof. |
| `tile.mma` | Phase 3 | implemented / verifier-backed / lit-tested | Selects target MMA lowering; native proof is specific to the selected architecture and dtype/layout envelope. |
| `tile.tma.*` / `tile.mbarrier.*` (formerly listed as `tessera.tma.*`) | Phase 3 | registered Tile ops, verifier-backed / lit-tested SM90 contract | No native TMA proof is implied, and it does not describe the proven consumer-Blackwell sm120 `mma.sync` lane. |
| `tessera_nvidia.wgmma` (formerly listed as `tessera.nvgpu.wgmma.*`) | Phase 3 | lit-tested SM90 Target-IR contract | No native WGMMA proof is implied; Hopper execution requires matching-device evidence. |
| `tessera_nvidia.wmma` (formerly listed as `tessera.nvgpu.wmma.*`) | Phase 3 | lit-tested target artifact | Native behavior is target-specific; it is not inherited from a sibling architecture. |
| NCCL/RCCL native collectives | Phase 4 | lowering/adapters plus mock/local contracts | Production multi-rank execution remains separately validated; one-device routes do not prove distributed transport. |
| ROCm Target IR / HIP runtime path | Phase 6+ | implemented / lit-tested (the `check-tessera-rocm` suite runs locally only — CI does not run it) | Rows execute through HIP with exact `rocm_gfx1151` (RDNA 3.5) or `rocm_gfx1201` (RDNA4) evidence, each per row in the execution matrix; evidence never transfers between the two, and CDNA targets require their own proof. |
| Apple CPU/GPU artifact and packaged-kernel paths | Phase 8 + Metal 4 + PK1–PK7 | implemented / lit-tested | Supported rows execute on capable Darwin hosts; unsupported envelopes retain explicit fallback behavior. |

## 9. Backend Status Appendix

Target IR status is reported separately from native runtime status:

| Backend | Semantic compiler behavior | Target artifact generation | Mock/runtime fallback | Native hardware runtime |
|---------|----------------------------|----------------------------|-----------------------|-------------------------|
| CPU/x86 | `tessera.cpu.reference` portable lane (one node per source op, `source` attr required) and `tessera_x86.*` contracts | implemented / lit-testable | NumPy-backed CPU execution for supported ops | AVX-512 hardware-runtime path for supported kernels (AMX is retired — IR contract only; see Corrected banner below) |
| NVIDIA | CUDA/FA-4, WGMMA/TMA, and consumer-Blackwell mma.sync contracts | implemented / lit-testable | explicit artifact/reference fallback outside the native envelope | supported `nvidia_sm120` rows execute through CUDA; SM90/SM100 specialized paths require their own proof |
| ROCm | RDNA WMMA (incl. gfx1201 `swmmac`) and CDNA MFMA (hardware-gated)/async-copy contracts | implemented / lit-testable | explicit artifact/reference fallback outside the native envelope | rows execute through HIP with `rocm_gfx1151` or `rocm_gfx1201` evidence per row; other architectures require their own proof |
| Apple | CPU/GPU target contracts, Metal 4 lanes, and packaged `.mtlpackage` ABI contracts | implemented / lit-testable | artifact inspection plus CPU fallback where applicable | hardware-runtime on capable Darwin hosts through Accelerate/BNNS, MPS/MPSGraph/custom MSL, Metal 4, and packaged-kernel validation |

**Corrected 2027-01-01 (appendix):** the CPU/x86 row previously claimed an
"AMX/AVX-512 hardware-runtime path" and the NVIDIA row listed "queue"
contracts. AMX is not a Tessera target (CLAUDE.md Decisions #1/#19; ACE
supersedes it) and no fleet host has it; the `tessera.queue` dialect was
deleted 2026-08-10. Per-row native status lives in
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md).
