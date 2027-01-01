---
status: Normative
classification: Normative
last_updated: 2027-01-01
---

# Tessera Lowering Pipeline Specification
**Status:** Normative — grounded in `src/transforms/lib/`, `src/compiler/tile_opt_fa4/lib/`, `src/compiler/codegen/tessera_gpu_backend_NVIDIA/`, and the per-backend `Passes.cpp` pipeline registrations
**Last updated:** January 1, 2027
**Cross-references:** `docs/spec/COMPILER_REFERENCE.md` §2 "Named Pipelines And Target Paths" and §3 "Core Pass Registry", `docs/spec/GRAPH_IR_SPEC.md`, `docs/spec/TARGET_IR_SPEC.md`

**Verification (2027-01-01).** Every pipeline name, pass name, CLI flag, pass
option and default, source path, emitted op name, and Python entry point in
this document was re-read against the tree at that date
(`src/transforms/lib/Passes.cpp`, the pass sources cited per section, the
backend `Passes.cpp` / `NVIDIALowering.cpp` registrations,
`tools/tessera-opt/tessera-opt.cpp`, `python/tessera/compiler/{driver,capabilities,canonical_compile,target_ir}.py`).
Stale items were fixed in place; stale *architectural* statements carry a
dated **Corrected 2027-01-01** banner. This document does **not** carry
per-device execution status: which ops, dtypes and shapes execute natively on
which device is owned by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26). Where the two disagree, the matrix wins, and a device claim
never transfers to a sibling architecture (gfx1151 and gfx1201 are separate
proof lanes; sm_120 proof is the RTX 5070 only).

---

## Current status and proof taxonomy

This specification separates a registered/lit-tested compiler pipeline from
native execution. A family name never inherits hardware proof from a different
architecture: the generated execution matrix is the authority for the exact
`(target, compiler_path)` proof row.

- `rocm` is the family selector and inherits no proof. The fleet's ROCm parts
  are RDNA (**gfx1151**, RDNA 3.5; **gfx1201**, RDNA4) and use **WMMA**; MFMA is
  CDNA-only and hardware-gated. gfx1151 and gfx1201 are separate proof lanes —
  read each `rocm_<arch>` row in the matrix; evidence never transfers.
- `nvidia_sm120` (consumer Blackwell; fleet part = RTX 5070) has native CUDA
  rows in the matrix. SM80, SM90, and SM100 pipeline contracts and the
  specialized WGMMA/TCGEN05 paths remain separately scoped until they have
  matching-device evidence.
- An artifact-only row is an unsupported or unproven *row*, not a statement
  that the complete ROCm or NVIDIA backend cannot execute.

> **Corrected 2027-01-01.** Earlier revisions said "the current native HIP
> evidence is for `rocm_gfx1151`" only. That omitted gfx1201 (commissioned
> 2026-09-13) and restated per-device status this spec does not own; the
> matrix is now the only source for it.

See [`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
and [`rocm_target_map.md`](../audit/generated/rocm_target_map.md) for current
per-op proof, fallback, and exact-device scope.

### Shipped named lowering pipelines (canonical truth)

CLAUDE.md Architecture Decision #19 + #20 are normative for these. Pipelines
are registered by the library that owns them and linked into `tessera-opt`
(`tools/tessera-opt/tessera-opt.cpp` registers only the Apple `-full` spines
directly); the registration site is listed per row. The Status column states
compiler behavior only — native execution per op/dtype/device is in
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md).

| Pipeline | Registered in | Target | Phase | Status |
|----------|---------------|--------|-------|--------|
| `tessera-lower-to-x86` | `src/transforms/lib/Passes.cpp` | x86 (AVX-512 runtime ABI; see §3.5 for the retired AMX symbol) | 2 | ✅ implemented / lit-testable; requires `TESSERA_BUILD_X86_BACKEND=ON` for the `tessera_x86` Target IR |
| `tessera-x86-executable` | `src/transforms/lib/Passes.cpp` | x86 typed family-plugin pipeline, Tile IR → native-ABI `tessera_x86` Target IR (`family=`, `arch=x86_64_avx512\|x86_64_base`, optional `level=` for generated kernels) | 2+ | ✅ implemented / lit-testable |
| `tessera-lower-to-gpu` | `src/transforms/lib/Passes.cpp` | NVIDIA SM_90 chain (the pipeline's own description: "Full Phase 3 lowering chain to NVIDIA SM_90 GPU backend") | 3 | ✅ implemented / lit-testable |
| `tessera-nvidia-pipeline` / `tessera-nvidia-pipeline-{sm90,sm100,sm120}` | `src/transforms/lib/Passes.cpp` (`addCUDA13PipelineForSM`) | NVIDIA per-SM Graph → typed-carrier composition (default = SM_90) | 3+ | ✅ registered / lit-testable; SM100/SM120 stop at architecture-owned typed carriers (no Hopper WGMMA/FA emitter) |
| `tessera-lower-to-nvidia` / `-hopper` / `-blackwell` / `-nvidia-sm{90,100,120}` | `src/compiler/codegen/tessera_gpu_backend_NVIDIA/lib/Conversion/NVIDIALowering.cpp` | NVIDIA Tile IR → NVVM/PTX artifact contracts (exact-SM variants) | 3+ | ✅ registered when the NVIDIA backend is built |
| `tessera-lower-to-rocm` | `src/compiler/codegen/Tessera_ROCM_Backend/lib/Conversion/Passes.cpp` | Compatibility alias of `tessera-rocm-backend`: typed `tessera_rocm` Target IR | 8 | ✅ implemented / lit-testable (`tessera-rocm-opt`, `check-tessera-rocm`) |
| `tessera-rocm-executable` | same | Typed family-plugin ROCm pipeline, Graph/Tile → Target IR or HSACO | 8+ | ✅ implemented / lit-testable |
| `tessera-lower-to-apple_cpu` | `src/compiler/codegen/Tessera_Apple_Backend/lib/Target/Apple/Passes.cpp` | Apple Silicon CPU Target IR (Accelerate artifact) | 8.1 | ✅ lit-testable |
| `tessera-lower-to-apple_cpu-runtime` | same | Apple Silicon CPU runtime calls (Accelerate) | 8.2 | ✅ implemented / lit-testable |
| `tessera-lower-to-apple_gpu` | same | Apple Silicon GPU Target IR (Metal artifact) | 8.1 | ✅ lit-testable |
| `tessera-lower-to-apple_gpu-runtime` | same | Apple Silicon GPU runtime (MPS, MPSGraph, custom MSL, Metal 4 lanes) | 8.3 → Metal 4 | ✅ implemented / lit-testable |
| `tessera-lower-to-apple_{cpu,gpu}-full` | `tools/tessera-opt/tessera-opt.cpp` | Value-preserving Graph→Schedule→Tile→Target Apple spines | 8+ | ✅ registered / lit-testable |
| `tessera-spectral-pipeline` | `src/solvers/spectral/tools/ts-spectral-opt.cpp` | Spectral solver end-to-end | 5 | ✅ via `ts-spectral-opt` |
| `tpp-space-time` | `src/solvers/tpp/lib/InitTPP.cpp` | Tensor Parallel Primitives | 5 | ✅ via `tessera-opt` (fixtures under `src/solvers/tpp/test/TPP/`) |

> **Corrected 2027-01-01.** (1) The table used to say every pipeline is
> registered in `tools/tessera-opt/tessera-opt.cpp`; registration lives in the
> owning libraries. (2) `tessera-lower-to-x86` was labelled "x86 AMX/AVX-512":
> **AMX is a retired target** (superseded by ACE, Decision #19); x86 native
> proof means AVX-512. (3) `tessera-lower-to-rocm` was described as a "CDNA
> MFMA and RDNA WMMA" lowering with gfx1151-only proof; it is a compatibility
> alias producing typed `tessera_rocm` Target IR, the fleet's RDNA parts use
> WMMA, and per-arch proof is in the matrix. (4) Status cells no longer
> restate per-device execution.

The §1 table below lists only the original x86 / GPU canonical pair to
keep that section focused on Phase 2–3 contract; the full inventory
above is the current truth.

**Fusion-intent stamping in the compile path (2026-06-11).** For Apple
targets, `driver.compile_graph_module` now calls
`canonical_compile.stamp_fusion_intents(module)` before rendering Graph
IR, tagging each recognized linear chain's terminal op with
`tessera.fusion.intent` from the canonical `_KNOWN_FUSION_CHAINS`. The
Apple Target IR fusion passes consume that intent (descriptor-driven
fusion) and fall back to structural re-discovery when it is absent — see
[`TARGET_IR_SPEC.md`](TARGET_IR_SPEC.md) §"Fusion descriptors" for the
emit/consume contract and the `tessera.fusion.{kernel,source}` attributes.

### Apple packaged-kernel path

The packaged-kernel sprint (PK1–PK7) adds a runtime/compiler-adjacent path
beside source-generated Target IR:

```text
BackendKernelEntry(status="packaged", packaged_pipeline_path=...)
  + AppleKernelBindingSpec(entries=AppleTensorBindingSpec(...))
  -> tessera.apple_mlpkg.compile_mlpackage(...)
  -> reflection extraction / validate_bindings(...)
  -> ArgumentLayout / packaged dispatch
```

This is not a new MLIR pass pipeline. It is a packaged Apple ML artifact
execution path with compiler-emitted tensor-binding contracts and runtime
reflection validation. Production packaged kernels live in
`python/tessera/compiler/apple_packaged_manifest.py`; the checked-in Apple
matrix-multiplication package is a fixture proving the lifecycle, not a
Tessera-authored production kernel.

### Python driver lowering paths

`python/tessera/compiler/jit.py::JitFn` accepts `target=` as either a
`GPUTargetProfile` or a string alias. Strings normalize through
`compiler/capabilities.py::normalize_target` (aliases in `_ALIASES`, the
accepted set in `TARGET_CAPABILITIES`; an unknown string raises
`ValueError`), and `compiler/matmul_pipeline.py::normalize_target_kind`
wraps it for dispatch. The Python object-model lowering passes (preserve
debug markers across Schedule and Tile lowering, drop them at Target IR) are
in `python/tessera/compiler/{schedule_ir,tile_ir,target_ir}.py`. Source
of truth for marker elision is `target_ir.py` (`tile.debug_artifact` /
`tile.debug_barrier` lower to nothing; `TILE_METADATA_OPS` markers are
flattened); lit fixtures verify the contract under `tests/tessera-ir/`.
The deleted `tessera.queue.*` dialect is refused by `tile_ir.py` with
`TILE_IR_LEGACY_QUEUE`.

> **Corrected 2027-01-01.** This paragraph used to list the valid string
> targets as only `"rocm"`, `"apple_cpu"`, `"apple_gpu"` (Decision #20's
> original list). The accepted set is now `TARGET_CAPABILITIES` —
> `cpu`, `x86`, `nvidia_sm{80,90,100,120}`, `rocm` plus exact
> `rocm_gfx*` targets, `apple_cpu`, `apple_gpu` — with vendor and part-name
> aliases (e.g. `sm_120`, `gfx1151`, `gfx1201`). Read the set from code, not
> from this line. A target being accepted is not a claim that it executes.

### Halo + spectral pass-order matrices

The halo (stencil → bc-lower → halo-mesh-integration → halo-transport)
and spectral (LegalizeSpectral → SpectralMXP → TransposePlan → Autotune
→ LowerToTargetIR → DistributedFFT) pass-order contracts shipped under
`tests/tessera-ir/` lit fixtures and Layer-6 execute-and-compare lanes
(`tests/unit/test_halo_execution_lane.py`,
`tests/unit/test_spectral_solver_passes.py`). They are documented
end-to-end in `docs/audit/compiler/COMPILER_AUDIT.md`.

---

## 1. Overview

Tessera has multiple named lowering pipelines. The two foundational chains
below explain the x86 and NVIDIA Tile-IR lineage; Apple and ROCm have their own
registered target pipelines listed above. Pipeline registration does not itself
claim universal native execution.

| Pipeline | CLI flag | Target | Phase |
|----------|----------|--------|-------|
| `tessera-lower-to-x86` | `--tessera-lower-to-x86` | CPU (x86 AVX-512 runtime ABI) | 2 |
| `tessera-lower-to-gpu` | `--tessera-lower-to-gpu` | NVIDIA SM_90 chain (per-SM variants: `tessera-nvidia-pipeline-{sm90,sm100,sm120}`) | 3 |

Both pipelines start from the same Graph IR input (emitted by `@tessera.jit`) and produce different backend-specific IR. The principal stages are below; §2 lists every pass the registered pipelines add, including the legality/verification passes omitted here:

```
Graph IR (tessera dialect)
  → [Graph IR pre-lowering]        EffectAnnotation, CanonicalizeTesseraIR,
                                   attention/SwiGLU/training-step fusion,
                                   upstream canonicalize + CSE
  → [LowerControlFlowToSCFPass]    tessera.control_* → scf.*
  → [DistributionLoweringPass]     tessera.shard → schedule.mesh.*
  → [layout / dtype / contract legality]
  → [TilingPass]                   tessera.matmul → scf.for + tensor slices   ← x86 only
  → [TileToX86Pass]                tiled ops → func.call @tessera_x86_* +
                                   tessera_x86.abi_call markers                ← x86 only
  → [TileIRLoweringPass]           schedule.mesh.region → tile.* + tessera_attn.*  ← GPU only
  → [WarpSpecializationPass]       schedule.warp producer/consumer regions     ← GPU only
  → [AsyncCopyLoweringPass]        tile.async_copy → tile.tma.* / tile.cp_async.*  ← GPU only
  → [NVWGMMALoweringPass]          tile.mma → func.call @tessera_nvidia_wgmma_* ← GPU (SM_90) only
  → [NVTMADescriptorPass]          TMA descriptor hoisting + mbarrier init     ← GPU only
  → [NVFlashAttnKernelEmitter]     FA-4 kernel finalisation                    ← GPU (SM_90) only
```

---

## 1.1 Python Object-Model Lowering Path

In addition to the C++ pass pipelines, the active Python compiler exposes a
hardware-free object-model lowering path through `compile_graph_module`:

```text
GraphIRModule
  -> ScheduleIRModule
  -> TileIRModule
  -> TargetIRModule / RuntimeArtifact
```

This path constructs IR objects directly, runs verifier checks before textual
artifact emission, and records graph/schedule/tile/target hashes in compile
bundle metadata (`python/tessera/compiler/driver.py::compile_graph_module`).
It supports CPU/x86, NVIDIA, Apple CPU/GPU, and ROCm targets. Which rows
execute natively on which device is recorded only in
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md);
unsupported dtype/layout/shape combinations and unproven sibling
architectures remain explicit artifact or reference-fallback cases.

Debug switches:

| Variable | Behavior |
|----------|----------|
| `TESSERA_DEBUG_IR=1` | Write Graph/Schedule/Tile/Target artifact text. |
| `TESSERA_DUMP_STATE=1` | Write compile metadata and Chrome trace JSON. |
| `TESSERA_DUMP_DIR=...` | Select artifact output root. |

These switches are developer-tool contracts, not semantic lowering passes.

---

## 2. Named Pipelines

Pipeline status is split by behavior type:

| Pipeline | Semantic compiler behavior | Target artifact generation | Mock/runtime fallback | Native hardware runtime |
|----------|----------------------------|----------------------------|-----------------------|-------------------------|
| `tessera-lower-to-x86` | implemented / lit-testable | x86/CPU call artifacts + `tessera_x86.abi_call` markers | NumPy-backed CPU fallback for supported ops | AVX-512 hardware-runtime lane; per-op rows in the execution matrix |
| `tessera-lower-to-gpu` | implemented / lit-testable | NVIDIA target artifacts | explicit artifact/reference fallback outside the native envelope | per-SM rows in the execution matrix (sm_120 = RTX 5070 only) |
| `tessera-lower-to-rocm` | implemented / lit-testable | typed ROCm Target IR (HSACO via `tessera-rocm-executable`) | explicit artifact/reference fallback outside the native envelope | per-arch `rocm_<gfx>` rows in the execution matrix (gfx1151 and gfx1201 never share proof) |

All named Graph-entry pipelines share `addGraphIRPreLoweringPasses`
(`src/transforms/lib/Passes.cpp`): `tessera-effect-annotation`,
`tessera-canonicalize`, then the SwiGLU, MLA, native-sparse-attention,
hybrid-attention, Lightning-attention, Delta-attention-chunking,
lookahead-sparse-attention and training-step fusion passes, then upstream
`canonicalize` and `cse`. Bracketed passes below are option-gated
(`assign-layouts` / `legalize-dtypes` pipeline options or the target's
dtype-legalization defaults; layout assignment defaults on for `x86` and
`nvidia_*`).

> **Corrected 2027-01-01.** §2.1/§2.2 used to list five and nine passes as the
> complete "registered pass sequence". The registered pipelines now also run
> the shared fusion prologue, control-flow lowering/guards, layout / dtype /
> IR-contract / symbolic-dim legality, the Decision #32 metadata bracket
> (`RecordMetadata` / `VerifyMetadataObligation`), and the tile dataflow
> legality gates. The original passes keep their relative order.

### 2.1 `tessera-lower-to-x86`

Registered pass sequence (executed in this order):

1. Graph IR pre-lowering prologue (above)
2. `LowerControlFlowToSCFPass`
3. `ControlFlowTargetGuardPass("x86")`
4. `tessera-distribution-lowering`
5. [`LayoutAssignmentPass`]
6. `LayoutLegalityPass`
7. [`X86GraphLayoutMaterializationPass`]
8. [`ComputeLegalizePass`]
9. `IRContractLegalityPass`
10. `SymbolicDimEqualityPass`
11. `tessera-tiling`
12. `tessera-tile-to-x86`
13. [`StorageLegalizePass("x86")`]

### 2.2 `tessera-lower-to-gpu`

Registered pass sequence (executed in this order):

1. Graph IR pre-lowering prologue (above)
2. `LowerControlFlowToSCFPass`
3. `tessera-distribution-lowering`
4. [`LayoutAssignmentPass`]
5. `LayoutLegalityPass`
6. [`NVIDIAGraphLayoutMaterializationPass`]
7. [`ComputeLegalizePass`]
8. `IRContractLegalityPass`
9. `SymbolicDimEqualityPass`
10. `RecordMetadataPass`
11. `tessera-tile-ir-lowering`
12. `VerifyMetadataObligationPass`
13. `ControlFlowTargetGuardPass("nvidia_sm90")`
14. `tessera-warp-specialization`
15. `TileDataflowLegalityPass(PreLowering)`
16. `tessera-async-copy-lowering`
17. `tessera-nvwgmma-lowering`
18. `tessera-nvtma-descriptor` (nested on `func.func`)
19. `TileDataflowLegalityPass(Final)`
20. `tessera-nvflash-attn-emitter`
21. [`StorageLegalizePass("nvidia_sm90")` + `StoragePackConsumePass`]

The per-SM `tessera-nvidia-pipeline-{sm90,sm100,sm120}` builders
(`addCUDA13PipelineForSM`) follow the same shape with the SM threaded into
`TileIRLowering` / `AsyncCopyLowering`. Differences: SM120 runs
`TileIRLowering(canonical-recovery-only)` before the prologue and
`PMV11Verifier` → `GraphToSchedule` → `ScheduleToTile` → `canonicalize` before
`TileIRLowering`; `NVWGMMALowering` and `NVFlashAttnKernelEmitter` run **only
for SM_90** — SM100 and SM120 retain typed MMA/attention carriers for their
architecture-owned backend pipelines.

---

## 3. Pass Specifications

Each pass entry covers: purpose, CLI flag, input IR contract, output IR contract, invariants, pass options, and an IR before/after example.

---

### 3.1 `EffectAnnotationPass`

**File:** `src/transforms/lib/EffectAnnotationPass.cpp`  
**CLI flag:** `--tessera-effect-annotation`  
**Pipeline position:** first pass of the shared Graph IR pre-lowering prologue (both pipelines; see §2)

#### Purpose

Derives the side-effect class of each `func.func` in the module from registered operation semantics and attaches `tessera.effect` as a string function attribute. This annotation is consumed downstream by `GPUCollectiveInsertionPass` / `AdjointCollectiveInsertionPass` (gradient-tensor collective insertion), differentiation, and scheduling legality. Python-side `@jit(deterministic=True)` validation is a separate decoration-time check (`EffectLattice.check_deterministic`, Decision #5).

> **Corrected 2027-01-01.** Earlier revisions described inference as an
> op-name table (`tessera.flash_attn` with `dropout_p`, `rng.*`,
> `tessera_collective.*`, …) and named `DistributionLoweringPass` as the
> consumer. Since W2.2 the pass never matches on op-name substrings: it reads
> each op's registered `tessera.effect_kind` or its MLIR
> `MemoryEffectOpInterface`, fails closed to `top` on anything unregistered,
> and summarizes internal calls to a fixed point
> (`src/transforms/lib/EffectAnnotationPass.cpp`,
> `src/transforms/lib/SemanticEffects.cpp`). `DistributionLoweringPass` does
> not read `tessera.effect`.

#### Input IR contract

- Valid `ModuleOp` containing `func.func` operations.
- `tessera.*` ops may appear in function bodies; Graph ops carry the catalog-emitted `tessera.effect_kind` attribute.
- Some functions may already have a `tessera.effect` attribute (set by `GraphIRBuilder` for `deterministic=True` functions).

#### Output IR contract

- Every `func.func` in the module has a `tessera.effect` string attribute.
- Attribute value is one of the `SemanticEffectLevel` lattice names: `"pure"` < `"random"` < `"movement"` < `"state"` < `"collective"` < `"memory"` < `"io"` < `"top"`.
- No ops are modified or reordered.

#### Effect derivation rules

The result is the lattice join over the function body:

| Source | Effect level |
|--------|--------------|
| Op with a `tessera.effect_kind` attribute | that level (an unparseable value → `top`; a `pure` claim on an op that is not memory-effect-free → `top`) |
| Op without `tessera.effect_kind` that is memory-effect-free (incl. the `Pure` trait) | `pure` |
| Op implementing `MemoryEffectOpInterface` with effects | `memory` |
| Any other op | `top` (fail closed) |
| Argument with `tessera.effect = "write"` or `"reduce_*"` | `memory` |
| `func.call` to a declaration or an unresolved symbol | `io` |
| `func.call` to a defined function in the module | that callee's summary (fixed point over the call graph, so recursion and cycles converge) |

The `tessera_collective` Target dialect also owns the rank-local one-sided
sequence `window.register` → `put_signal`/`signal`/`wait_signal` →
`window.deregister`. These operations carry an SSA window resource and exact
buffer extent, dtype, peer, offset, signal-index, and RMA-context attributes.
They are legal only inside an RCCL `gin_rma` artifact with symmetric windows,
strict ordering, a matching communicator digest, host-RMA support, and a
nonzero GIN type. Package verification rejects duplicate registration,
use-before-registration, and leaked windows before runtime dispatch.

#### Invariants

- **Declared `pure`:** if a function already carries `tessera.effect = "pure"` and its body derives anything higher, the pass emits an error and signals pipeline failure. This enforces the `@jit(deterministic=True)` contract on the MLIR side.
- **Declared non-`pure`:** a pre-existing value is **joined** with the derived effect, never used to skip derivation; an unparseable declared value joins as `top`.
- The pass does not modify any ops — it is annotation-only.

#### IR example

**Before:**
```mlir
func.func @stable_fwd(%x: tensor<128x256xbf16>) -> tensor<128x256xbf16> {
  %r = tessera.matmul %x, %x : (tensor<128x256xbf16>, tensor<128x256xbf16>) -> tensor<128x256xf32>
  return %r : tensor<128x256xf32>
}
```

**After:**
```mlir
func.func @stable_fwd(%x: tensor<128x256xbf16>) -> tensor<128x256xbf16>
    attributes {tessera.effect = "pure"} {
  %r = tessera.matmul %x, %x : (tensor<128x256xbf16>, tensor<128x256xbf16>) -> tensor<128x256xf32>
  return %r : tensor<128x256xf32>
}
```

---

### 3.2 `CanonicalizeTesseraIRPass`

**File:** `src/transforms/lib/CanonicalizeTesseraIR.cpp`  
**CLI flag:** `--tessera-canonicalize`  
**Pipeline position:** second pass of the shared prologue, before the fusion passes (both pipelines)

#### Purpose

Applies greedy rewrite patterns to simplify and fuse Graph IR ops via `applyPatternsGreedily` — patterns may fire repeatedly until fixed point (non-convergence is reported as a warning, not a failure). The set is: `tessera.transpose`'s ODS canonicalization patterns; the four patterns in the table below plus `TransposeThroughPointwise` (sinks a transpose under a single-use unary pointwise op) and `EraseIdentityCast` (drops an attribute-free same-type `tessera.cast`; a cast carrying `tessera.layout` is a layout marker and is kept); the shared composite decompositions from `CompositeDecomposition.h` (e.g. `target_verify` → softmax, `ntk_rope` → rope); and, only with `--ann-reassociate` (default `false`), `ComposeConstantANN`.

#### Input IR contract

- Valid tessera dialect ops in `func.func` bodies.
- `tessera.effect` attributes already set (by pass 3.1).

#### Output IR contract

- All `tessera.transpose → tessera.matmul` chains replaced by `tessera.matmul` with `transposeA`/`transposeB` flags.
- All `tessera.matmul → tessera.add → tessera.gelu` chains replaced by `tessera.fused_epilogue {Gelu}`.
- All `tessera.conv2d_nhwc → tessera.relu` chains replaced by `tessera.conv2d_nhwc {epilogue=Relu}`.
- All `tessera.flash_attn` ops with `dropout_p = 0.0` have the `dropout_p` attribute removed.
- No `tessera.transpose` ops remain whose consumers are `tessera.matmul`.

#### Patterns (see `GRAPH_IR_SPEC.md §5` for full details)

| Pattern | Benefit | Match | Result |
|---------|---------|-------|--------|
| `FuseMatmulBiasGELU` | 2 | `gelu(add(matmul(A,B), bias))` | `fused_epilogue(A,B,bias, Gelu)` |
| `FuseConvRelu` | 2 | `relu(conv2d_nhwc(...))` | `conv2d_nhwc(..., epilogue=Relu)` |
| `DropoutZeroSimplify` | 1 | `flash_attn {dropout_p=0.0}` | `flash_attn` without `dropout_p` |
| `TransposeIntoMatmul` | 1 | `matmul(transpose(A), B)` or `matmul(A, transpose(B))` | `matmul(A, B, transposeA/B=true)` |

#### Invariants

- Idempotent: running the pass twice produces the same result.
- Does not change the mathematical semantics of any op.

---

### 3.3 `DistributionLoweringPass`

**File:** `src/transforms/lib/DistributionLoweringPass.cpp`  
**CLI flag:** `--tessera-distribution-lowering`  
**Pass options:** `--mesh-axes=<str>`, `--mesh-sizes=<str>`  
**Pipeline position:** after `LowerControlFlowToSCFPass` (both pipelines; §2.1 step 4, §2.2 step 3)

#### Purpose

Converts `tessera.shard` argument attributes on `func.func` arguments into `schedule.mesh.define` + `schedule.mesh.region` ops that wrap the function body. Bridges from Graph IR (tessera dialect) to Schedule IR (schedule dialect).

#### Pass options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--mesh-axes` | `string` | `""` | Comma-separated mesh axis names, e.g. `"dp,tp"`. Overrides per-arg shard attrs. |
| `--mesh-sizes` | `string` | `""` | Comma-separated axis sizes matching `--mesh-axes`, e.g. `"4,2"`. |

If a function has no `tessera.shard` attributes and no pass options are provided, the function is left unchanged.

#### Input IR contract

- `func.func` arguments may carry `tessera.shard = {axes = [...], dims = [...]}` attributes (set by `GraphIRBuilder`).

#### Output IR contract

- `tessera.shard` attributes removed from all function arguments.
- `schedule.mesh.define` emitted at the top of the function body.
- Original function body wrapped in `schedule.mesh.region` with a `schedule.yield` terminator.
- Function body ops unchanged.

#### Invariants

- Only processes functions with at least one `tessera.shard` argument attribute (or explicit pass options).
- Does not modify the ops inside the mesh region.
- The `schedule.mesh.define` dims and axis_names must reflect all unique axes found in the function's shard attributes.

#### IR example

**Before:**
```mlir
func.func @step(
    %a: tensor<128x256xbf16> {tessera.shard = {axes = ["dp"], dims = [0]}}
) attributes {tessera.effect = "memory"} {
  %0 = tessera.matmul %a, %a : (tensor<128x256xbf16>, tensor<128x256xbf16>) -> tensor<128x256xf32>
  return
}
```

**After:**
```mlir
func.func @step(%a: tensor<128x256xbf16>) attributes {tessera.effect = "memory"} {
  schedule.mesh.define {dims = [4], axis_names = ["dp"]}
  schedule.mesh.region {mesh = @dp, axis = "dp"} {
    %0 = tessera.matmul %a, %a : (tensor<128x256xbf16>, tensor<128x256xbf16>) -> tensor<128x256xf32>
    schedule.yield
  }
  return
}
```

---

### 3.4 `TilingPass`

**File:** `src/transforms/lib/TilingPass.cpp`  
**CLI flag:** `--tessera-tiling`  
**Pass options:** `--tile-m=<int>`, `--tile-n=<int>`, `--tile-k=<int>`, `--value-mode=<bool>`  
**Pipeline position:** §2.1 step 11 (x86 pipeline only)

#### Purpose

Tiles `tessera.matmul` ops into `scf.for` loop nests over M, N, and the K
reduction. The K loop carries an FP32 or INT32 accumulator and an SSA pipeline
state. Static logical shapes are zero-padded to physical tile multiples, making
ragged M/N/K tails explicit and every physical slice in-bounds. Dynamic,
transposed, or unsupported accumulator forms are left unchanged for a later
target-specific gate.

#### Pass options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--tile-m` | `int` | `16` | M-dimension tile size (rows per outer loop step). |
| `--tile-n` | `int` | `16` | N-dimension tile size (cols per outer loop step). |
| `--tile-k` | `int` | `16` | K-reduction tile size (lanes per reduction step). |
| `--value-mode` | `bool` | `false` | Preserve strict value-executable envelopes as registered Tile IR instead of expanding to artifact tiling. |

#### Input IR contract

- `tessera.matmul` ops in function bodies (inside or outside `schedule.mesh.region`).
- Operands must be non-transposed, statically-shaped rank-2 tensors.
- The result element type must be FP32 or INT32.

#### Output IR contract

- Each `tessera.matmul %A, %B : tensor<MxKxeT>, tensor<KxNxeT> -> tensor<MxNxeT>` replaced by:
  ```mlir
  %init = arith.constant dense<0> : tensor<MpadxNpadxaccT>
  %Cpad = scf.for %i = 0 to Mpad step tile_m iter_args(%acc0 = %init) {
    %C1 = scf.for %j = 0 to Npad step tile_n iter_args(%acc1 = %acc0) {
      %state = tile.pipeline_init {...} : !tile.pipeline_state
      %C2, %next_state = scf.for %k = 0 to Kpad step tile_k
          iter_args(%acc2 = %acc1, %s = %state)
          -> (tensor<MpadxNpadxaccT>, !tile.pipeline_state) {
        %a_sl = tensor.extract_slice %Apad[%i, %k][tile_m, tile_k][1, 1]
        %b_sl = tensor.extract_slice %Bpad[%k, %j][tile_k, tile_n][1, 1]
        %partial = tessera.matmul %a_sl, %b_sl
        %next = tessera.add %old, %partial
        %acc3 = tensor.insert_slice %next into %acc2[...]
        %s2 = tile.pipeline_advance %s, %next
        scf.yield %acc3, %s2
      }
      scf.yield %C2
    }
    scf.yield %C1
  }
  %C = tensor.extract_slice %Cpad[0, 0][M, N][1, 1]
  ```
- `tessera.matmul` ops with dynamic shapes are left unchanged.
- Ops other than `tessera.matmul` (for example `tessera.flash_attn` and
  `tessera.fused_epilogue`) are untouched by the canonical GEMM expansion.
  `TileIRLoweringPass` owns the separate FlashAttention KV-loop expansion.

#### Invariants

- All statically-shaped `tessera.matmul` ops have been expanded into tiled loops.
- Physical tile sizes divide padded dimensions; zero padding is the explicit
  boundary policy for ragged M/N/K.
- Inner matmul steps carry `tessera.tile_m/n/k`,
  `tessera.canonical_k_step`, and `tessera.ragged_zero_pad`.

---

### 3.5 `TileToX86Pass`

**File:** `src/transforms/lib/TileToX86Pass.cpp`  
**CLI flag:** `--tessera-tile-to-x86`  
**Pass options:** `--prefer-amx=<bool>`, `--architecture=avx512|base`  
**Pipeline position:** §2.1 step 12 (x86 pipeline only); also the core of `tessera-x86-executable` with `prefer-amx=false`

#### Purpose

Replaces `tessera.matmul` and `tessera.fused_epilogue` ops (with static BF16 input tensors) — and, beyond GEMM, the registered x86 op families (KV-cache create/append/prune/read and `tessera.cache.commit`/`rollback` through the handle ABI, reductions, softmax, norms, attention, elementwise and the other `tessera_x86_avx512_*` / `tessera_x86_base_*` symbols in the pass) — with `func.call` to tessera x86 backend C functions. Every such call is then paired with a registered `tessera_x86.abi_call {symbol, abi = "tessera_x86_c"}` marker so the Target boundary stays visible to verification and hashing (Decision #19). The pass fails with a diagnostic unless the build has the `tessera_x86` Target IR (`TESSERA_BUILD_X86_BACKEND=ON`).

> **Corrected 2027-01-01.** This section used to present AMX and AVX-512 as
> peer execution targets and to accept F16 GEMM operands. **AMX is a retired
> target** (ACE supersedes it; no fleet hardware, none planned): the
> `tessera_x86_amx_gemm_bf16` symbol survives only as an IR-level contract.
> Note the code fact that `--prefer-amx` still **defaults to `true`** and the
> named `tessera-lower-to-x86` pipeline constructs the pass with that default,
> so it emits the AMX symbol name for BF16 GEMM; `tessera-x86-executable`
> passes `prefer-amx=false`. F16 GEMM operands are now **refused** with a
> diagnostic (the bf16-only symbol would have decoded them as bf16), as are
> mixed-dtype operands and epilogues other than none/GELU (Decision #21).

#### Pass options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--prefer-amx` | `bool` | `true` | If `true`, GEMM lowers to the retired `tessera_x86_amx_gemm_bf16` symbol; if `false`, to `tessera_x86_avx512_gemm_bf16`. |
| `--architecture` | `string` | `avx512` | `avx512` or `base`. `base` selects the portable `tessera_x86_base_*` symbols and skips GEMM/epilogue lowering; any other value is an error. |

#### x86 backend C functions called (GEMM path)

| Function | Signature | Description |
|----------|-----------|-------------|
| `tessera_x86_amx_gemm_bf16` | `(i64 aPtr, i64 bPtr, i64 cPtr, i64 M, i64 N, i64 K, f32 beta)` | Retired AMX BF16 GEMM symbol (IR contract only) |
| `tessera_x86_avx512_gemm_bf16` | same | AVX-512 BF16 GEMM |
| `tessera_x86_epilogue_bias_fp32` | `(i64 cPtr, i64 biasPtr, i64 M, i64 N)` | Bias add |
| `tessera_x86_epilogue_bias_gelu_fp32` | same | Bias add + GELU |

#### Input IR contract

- `tessera.matmul` ops with static ranked BF16 input tensors of one shared element type (typically tiled by `TilingPass`).
- `tessera.fused_epilogue` ops with static shapes and epilogue none or GELU.

#### Output IR contract

For each `tessera.matmul %A, %B : tensor<MxKxbf16>, tensor<KxNxbf16> -> tensor<MxNxf32>`:

1. `bufferization.to_memref %A` → `memref<MxKxbf16>`
2. `bufferization.to_memref %B` → `memref<KxNxbf16>`
3. `memref.alloc()` → `memref<MxNxf32>`
4. External C function declaration added to the module (once per unique function name).
5. `memref.extract_aligned_pointer_as_index` + `arith.index_cast` to extract raw `i64` pointers.
6. `func.call @tessera_x86_{amx,avx512}_gemm_bf16(aPtr, bPtr, cPtr, M, N, K, beta)` (per `--prefer-amx`)
7. `bufferization.to_tensor %C_buf` → `tensor<MxNxf32>`
8. A `tessera_x86.abi_call {symbol = "...", abi = "tessera_x86_c"}` marker beside every `tessera_x86_*` call.

For `tessera.fused_epilogue`: same GEMM lowering, followed by the appropriate epilogue C function call.

#### Invariants

- After this pass, no `tessera.matmul` or `tessera.fused_epilogue` ops remain for static BF16 types; any GEMM configuration the pass cannot lower (F16, mixed dtype, unsupported epilogue) fails with a named diagnostic rather than being left behind.
- All required external C function declarations are present exactly once in the module.

---

### 3.6 `TileIRLoweringPass`

**File:** `src/transforms/lib/TileIRLoweringPass.cpp`  
**CLI flag:** `--tessera-tile-ir-lowering`  
**Pass options:** `--tile-q=<int>`, `--tile-kv=<int>`, `--sm=<int>`, `--canonical-recovery-only=<bool>`  
**Pipeline position:** §2.2 step 11 (GPU pipelines only)

#### Purpose

Lowers `schedule.mesh.region` bodies containing `tessera.flash_attn` into FA-4 Tile IR ops. For `--sm` below 120 it also handles `tessera.matmul` (and K-reduction `tessera.add`) inside `mesh.region` bodies by emitting the `tile.async_copy` + `tile.mma` + `tile.wait_async` GPU tiling sequence; for SM120 the matmul producers arrive already typed through `GraphToSchedule` / `ScheduleToTile` (§2.2), and an untyped SM120 `tessera.matmul` is refused.

#### Pass options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--tile-q` | `int` | `64` | Q tile rows. Must match the GPU WGMMA tile granularity. |
| `--tile-kv` | `int` | `64` | KV tile cols. |
| `--sm` | `int` | `90` | Target SM version as integer. Stamped as `sm` on emitted `tile.mma`; selects the SM<120 matmul lowering vs. the SM120 canonical-recovery path. |
| `--canonical-recovery-only` | `bool` | `false` | Verify/recover canonical SM120 tensor reductions into Graph IR without lowering (the SM120 builder runs this first). |

> **Corrected 2027-01-01.** The `--sm` row used to say it "controls whether
> `CausalMaskOp` and `DropoutMaskOp` are emitted". No such ops exist in the
> pass; causal/window masking is `tessera_attn.boundary_mask` and dropout is
> `tessera_attn.block_dropout`, both driven by the op's attributes (below).

#### Input IR contract

- `schedule.mesh.region` bodies containing `tessera.flash_attn` ops.
- `tessera.flash_attn` ops may carry `tessera.tile_q`, `tessera.tile_kv`, and `causal` attributes.
- `tessera.matmul` ops inside mesh regions.

#### Output IR contract

For a statically shaped rank-2 `tessera.flash_attn(Q, K, V)`:

```mlir
%q_tile, %q_token = tile.async_copy %Q ... {layout = #tile.layout<...>}
%q_ready = tile.wait_async %q_token
%producer = tile.pipeline_init {role = "producer", phase = 1}
%consumer = tile.pipeline_init {role = "consumer", phase = 0}
%acc0 = arith.constant dense<0.0> : tensor<QxDvxf32>
%m0 = arith.constant dense<0xFF800000> : tensor<Qxf32>
%l0 = arith.constant dense<0.0> : tensor<Qxf32>

%acc, %m, %l, %producer_final, %consumer_final, %boundary_final =
  scf.for %kv = %c0 to %padded_sk step %tile_kv
      iter_args(%acc_i = %acc0, %m_i = %m0, %l_i = %l0,
                %p_i = %producer, %c_i = %consumer,
                %boundary_i = %c0) {
    %k_slice = tensor.extract_slice %K[%kv, 0] ...
    %v_slice = tensor.extract_slice %V[%kv, 0] ...
    %k_tile, %kt = tile.async_copy %k_slice, %kv, %c0 ...
        {coordinate_count = 2, layout = #tile.layout<...>}
    %v_tile, %vt = tile.async_copy %v_slice, %kv, %c0 ...
        {coordinate_count = 2, layout = #tile.layout<...>}
    %deps = tile.wait_async %kt, %vt
    %p_next = tile.pipeline_advance %p_i, %deps
    %scores = tessera_attn.scaled_dot_product %q_tile, %k_tile ...
    %bounded = tessera_attn.boundary_mask %scores, %c0, %boundary_i
        {causal = true, window_left = -1, window_right = -1}
    %acc_next, %m_next, %l_next =
        tessera_attn.streaming_update %bounded, %v_tile,
            %m_i, %l_i, %acc_i
    %c_next = tile.pipeline_advance %c_i, %acc_next
    %next_boundary = arith.addi %boundary_i, %tile_kv
    scf.yield %acc_next, %m_next, %l_next,
              %p_next, %c_next, %next_boundary
  }

%output, %lse = tessera_attn.lse_accumulate %acc, %m, %l
```

The copy descriptor retains the unpadded logical K/V source extent. Dynamic
slice coordinates are explicit index operands, so the target copy consumer can
zero-fill the final ragged KV block without inventing a computed base pointer.
`boundary_mask` carries causal and sliding-window policy with absolute Q/KV
offsets. Non-zero dropout uses `block_dropout`, keyed by the absolute KV offset
**and a per-instance `stream_offset`**, and requires an explicit seed. The
stream offset is the second counter axis: a rank-4 attention is distributed
into `B*H` rank-2 instances whose KV offsets each restart at 0, so without it
every instance would replay one identical mask (Decision #18). The producer
passes `(b*H + h) * Sq * Sk_padded` — a disjoint counter block per instance —
and an attention that was never distributed passes 0.

For `tessera.matmul` inside a mesh region:
```mlir
%a_tile = tile.async_copy %A {tile_rows = 64, tile_cols = 64}
%b_tile = tile.async_copy %B {tile_rows = 64, tile_cols = 64}
tile.wait_async
%c_tile = tile.mma %a_tile, %b_tile : ...
```

#### Invariants

- Supported static rank-2 `tessera.flash_attn` ops inside
  `schedule.mesh.region` are fully replaced by a KV-block `scf.for` carrying
  output accumulation, running maximum, running normalization sum,
  producer/consumer pipeline state, and boundary offset.
- Rank-4 distributed batch/head attention and dynamic shapes are not
  represented by the rank-2 contract: the pattern declines them, and the
  pass then **fails** with a `[TILE_IR_LOWERING]` diagnostic naming the op
  and `sm_<N>` rather than reporting a partially lowered module (Decision #21).
  The same residual check covers `tessera.matmul`, `tessera.control_*`,
  `tessera_attn.backward` and `schedule.prefetch`.
- Deterministic NVIDIA backward launch descriptors must declare
  `workspace_owner = "output_element"`; split-workspace ownership remains an
  architecture-owned runtime contract.
- For `--sm` < 120, `tessera.matmul` ops are fully replaced by `tile.async_copy` + `tile.mma`.

> **Corrected 2027-01-01.** Earlier revisions said unsupported rank-4/dynamic
> attention is "retained … for a later distribution-owned lowering" and that
> `tessera.flash_attn` outside `schedule.mesh.region` is "left unchanged". The
> pass now refuses any surviving supported source op with a hard error, and
> the flash-attention pattern matches on operand rank/shape, not on an
> enclosing mesh region.

---

### 3.7 `WarpSpecializationPass`

**File:** `src/compiler/tile_opt_fa4/lib/WarpSpecializationPass.cpp`  
**CLI flag:** `--tessera-warp-specialization`  
**Pipeline position:** §2.2 step 14 (GPU pipelines only)

#### Purpose

Assigns producer/consumer warp roles to the FA-4 Tile IR ops and synchronizes
the roles through `!tile.pipeline_state` + `!tile.async_token` SSA chains
(`tile.pipeline_init` / `tile.pipeline_advance`). This is required for the
WGMMA warp specialization model on SM_90+.

> **Spec correction (2026-08-10).** Earlier revisions of this section claimed
> the pass inserts `tessera.queue.create/push/pop` ops. It never did; the
> `tessera.queue` MLIR dialect was deleted under Decisions #29/#31. The
> pipeline-state SSA contract below is what the pass actually emits.

#### Input IR contract

- FA-4 Tile IR ops (`tile.async_copy`, `tile.wait_async`, `tessera_attn.*`, `tile.mma`) inside function bodies.

#### Output IR contract

- Function body split into registered `schedule.warp` regions whose `role`
  property is `"producer"` / `"consumer"`, each stamped with a shared
  `tile.pipeline` id. The producer region yields its copied tiles and
  `!tile.async_token`s as results, which the consumer region consumes.
- A `tile.mbarrier.init` carrying both logical roles is created ahead of the
  regions, with the `tile.alloc` SMEM/TMEM buffers; `tile.cta_sync` and the
  matching `tile.dealloc`s follow them.
- Each warp region owns a `tile.pipeline_init` SSA value
  (`!tile.pipeline_state`, with `depth`/`stage`/`phase`/`role` attributes);
  cross-role ordering flows through `tile.pipeline_advance` operands.
- `tile.async_copy` and `tile.wait_async` ops enclosed in the `producer` region.
- `tessera_attn.*` compute ops and `tile.mma` ops enclosed in the `consumer` region.

> **Corrected 2027-01-01.** The region op was documented as
> `tessera.schedule.warp {tile.warp_role = ...}`. The pass emits
> `schedule.warp` with a `role` property and deliberately does not duplicate
> the role as a `tile.warp_role` marker
> (`WarpSpecializationPass.cpp::stampPipelineMarkers`; lit evidence
> `tests/tessera-ir/phase3/warpspec_async_token.mlir`).

#### Key design contract

Warp role separation is **structural, not advisory**. The backend allocates separate register files and barrier (mbarrier) slots per role. Producer warps are dedicated to TMA prefetch; consumer warps run WGMMA MMA ops. They never execute the other role's code.

#### IR example

**Before:**
```mlir
%q_tile = tile.async_copy %Q {tile_rows = 64, tile_cols = 64}
tile.wait_async
%scores = tessera_attn.scaled_dot_product %q_tile, %k_tile scale = 0.125 : ...
```

**After:**
```mlir
%mbar = tile.mbarrier.init with %producer_role, %consumer_role {tile.pipeline = "warpspec.0", ...}
%prod:2 = "schedule.warp"() <{role = "producer"}> ({
  %ps = tile.pipeline_init {role = "producer", phase = 1, ...} : !tile.pipeline_state
  %q_tile, %tok = tile.async_copy %Q {tile_rows = 64, tile_cols = 64} ...
  %ps1 = tile.pipeline_advance %ps, %tok : !tile.pipeline_state
  schedule.yield %q_tile, %tok
}) {tile.pipeline = "warpspec.0"}
"schedule.warp"() <{role = "consumer"}> ({
  %ps = tile.pipeline_init {role = "consumer", phase = 0, ...} : !tile.pipeline_state
  %scores = tessera_attn.scaled_dot_product %prod#0, %k_tile scale = 0.125 : ...
  %ps1 = tile.pipeline_advance %ps, %scores : !tile.pipeline_state
  schedule.yield
}) {tile.pipeline = "warpspec.0"}
```

---

### 3.8 `AsyncCopyLoweringPass`

**File:** `src/compiler/tile_opt_fa4/lib/AsyncCopyLoweringPass.cpp`  
**CLI flag:** `--tessera-async-copy-lowering`  
**Pipeline position:** §2.2 step 16 (GPU pipelines only)

#### Purpose

Lowers `tile.async_copy` / `tile.wait_async` to Tile-dialect TMA ops (`--sm` ≥ 90) or to the `tile.cp_async.*` row-copy fallback (`--sm` < 90). The SM version comes from the pass's `--sm` option (default `90`); the per-SM pipeline builders thread their SM into it (§2.2). It does not read a module attribute.

> **Corrected 2027-01-01.** §3.8–§3.11 used to document output ops that the
> passes do not emit (`tessera.tma.async_copy`, `tessera.cp_async.cg`,
> `tessera.nvgpu.wgmma.mma_async`, `tessera.tma.make_descriptor`,
> `tessera.mbarrier.*`, `nvvm.kernel`) and an SM selection read from a
> `tessera.target_sm` module attribute. The ops below are the registered
> `tile.*` ODS ops (`src/compiler/ir/include/Tessera/Dialect/Tile/TileOps.td`)
> and legal `func.call` boundaries the passes actually produce; SM selection
> is the `--sm` pass option (or the `sm` attribute `TileIRLowering` stamps on
> `tile.mma`).

#### Input IR contract

- `tile.async_copy` ops inside warp-specialized producer regions.

#### Output IR contract

**For `--sm` ≥ 90:**
```mlir
%desc = tile.tma.descriptor %src {tile_rows = 64, tile_cols = 64, source_shape = ...} : !tile.tma_descriptor
%tile, %tok = tile.tma.copy_async %desc, %barrier, %coords... {mbarrier_slot = 0, expect_tx = ..., coordinate_count = 2}
tile.mbarrier.wait ...   // replaces tile.wait_async
```

**For `--sm` < 90:**
```mlir
tile.cp_async.copy_row ...
tile.cp_async.commit_group
tile.cp_async.wait_all   // replaces tile.wait_async
```

#### Invariants

- All `tile.async_copy` ops are replaced.
- `tile.wait_async` ops are replaced by `tile.mbarrier.wait` (TMA path) or `tile.cp_async.wait_all` (cp.async path).

---

### 3.9 `NVWGMMALoweringPass`

**File:** `src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVWGMMALoweringPass.cpp`  
**CLI flag:** `--tessera-nvwgmma-lowering`  
**Pass options:** `--sm=<int>` (default `90`)  
**Pipeline position:** §2.2 step 17 (SM_90 GPU pipelines only)

#### Purpose

Lowers `tile.mma` ops to a legal `func.call` boundary naming the WGMMA backend symbol (SM ≥ 90) or the legacy WMMA symbol (SM < 90). The call is kept until a real NVVM/NVGPU WGMMA op model is registered, so no unregistered pseudo target op escapes the pipeline. The SM is the `sm` attribute on the `tile.mma` (stamped by `TileIRLoweringPass`), else the `--sm` option. The per-SM builders run this pass only for SM_90.

#### Input IR contract

- `tile.mma` ops inside warp-specialized consumer regions, with two or three data operands.

#### Output IR contract

**SM ≥ 90 (WGMMA):**
```mlir
%c = func.call @tessera_nvidia_wgmma_mma_async_bf16_m64n64k16(%a, %b, ...)   // _f16_ for f16 operands
    {tessera.nvidia.shape = "m64n64k16", tessera.nvidia.dtype_ab = "bf16", tessera.nvidia.dtype_c = "f32"}
```

**SM < 90 (WMMA fallback):**
```mlir
%c = func.call @tessera_nvidia_wmma_mma_sync_bf16_m16n16k16(%a, %b, ...)
    {tessera.nvidia.shape = "m16n16k16", tessera.nvidia.dtype_ab = "bf16"}
```

#### Invariants

- All matched `tile.mma` ops are replaced by the backend `func.call`; a private declaration is added once per symbol.
- SM version gating is strict: no WGMMA symbol is emitted for SM < 90.

---

### 3.10 `NVTMADescriptorPass`

**File:** `src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVTMADescriptorPass.cpp`  
**CLI flag:** `--tessera-nvtma-descriptor` (runs nested on `func.func`)  
**Pipeline position:** §2.2 step 18 (GPU pipelines only)

#### Purpose

Hoists TMA descriptor setup to the kernel preamble and assigns mbarrier slots. TMA descriptors describe how global memory tiles are staged into shared memory. They must be constructed once per kernel launch (not once per tile loop iteration).

#### Key design contract

TMA descriptors are generated **once per kernel**, not once per tile (Decision #9). The pass collects `tile.tma.descriptor` ops, deduplicates them by `(src, tile_rows, tile_cols)`, and hoists one descriptor per unique key to the entry block; `tile.tma.copy_async` in the tile loop references the hoisted descriptor and does not rebuild it. Hoisting requires a kernel entry-block argument as the descriptor source and fails with a diagnostic otherwise.

#### Input IR contract

- `tile.tma.descriptor` / `tile.tma.copy_async` ops emitted by `AsyncCopyLoweringPass`.

#### Output IR contract

- One hoisted descriptor per unique key in the kernel preamble, with `tile.mbarrier.init` for its slots.
- Each TMA barrier site (init and arrive for one slot) stamped with the same typed `#tile.barrier` (kind `tma`, transaction byte count `expect`) and `tile.barrier_id`, which `TileDataflowLegalityPass(Final)` checks for kind consistency and arrival-count == init-count.

**Kernel preamble example:**
```mlir
// Preamble (hoisted by NVTMADescriptorPass)
tile.mbarrier.init ... {slots = 2}

// In tile loop (after hoisting)
tile.tma.copy_async %Q_desc {mbarrier_slot = 0, expect_tx = 8192}
```

---

### 3.11 `NVFlashAttnKernelEmitter`

**File:** `src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVFlashAttnKernelEmitter.cpp`  
**CLI flag:** `--tessera-nvflash-attn-emitter`  
**Pass options:** `--sm` (default `90`), `--tile-q` (`64`), `--tile-kv` (`64`), `--warps` (`4`)  
**Pipeline position:** §2.2 step 20 (SM_90 GPU pipelines only)

#### Purpose

Finalises the SM_90 FA-4 kernel. Resolves the attention scale sentinel (replaces the `scale = -1.0` placeholder on `tessera_attn.scaled_dot_product` with `1/sqrt(d_k)` when `d_k` is static), emits the mbarrier arrive/wait sequence between produce/consume, and attaches launch-bound metadata.

#### Input IR contract

- Full warp-specialized, descriptor-hoisted FA-4 kernel with `tessera_attn.*` ops.
- `scale = -1.0` sentinel value indicating "auto-compute from head_dim".

#### Output IR contract

- `scale` sentinel resolved to a concrete `1 / sqrt(d_k)` f32 constant when the query's `d_k` dimension is static; for a dynamic `d_k` the sentinel is left for the runtime to resolve.
- mbarrier arrive/wait synchronisation sequence present for the double-buffer stages.
- `nvvm.maxntidx = warps * 32` and `nvvm.minctasm = 1` attached to the kernel function.
- `tessera.nvidia.kernel` unit attribute marks kernel intent. `nvvm.kernel` is **not** set here: the function is still tensor-valued, and NVVM kernel annotations are valid only on LLVM functions after executable ABI materialization.

#### Invariants

- No statically shaped `tessera_attn.scaled_dot_product` retains a sentinel scale.
- All FA-4 attn ops are enclosed in a complete mbarrier synchronisation region.
- The output is still Tessera Tile/Target IR, not NVVM; PTX is produced only by the NVIDIA backend's later executable lowering.

---

## 4. Pass Ordering Constraints

The following ordering constraints are hard requirements (violating them produces incorrect IR):

| Constraint | Reason |
|-----------|--------|
| `EffectAnnotation` before `GPUCollectiveInsertion` | Collective insertion reads `tessera.effect` to identify gradient tensors needing `reduce_scatter`. (**Corrected 2027-01-01:** this row named `DistributionLowering` as the reader; that pass does not read `tessera.effect`. `EffectAnnotation` still runs first in every named pipeline.) |
| `CanonicalizeTesseraIR` before `TilingPass` | Transpose flags must be folded before tiling to avoid tiling transposed ops incorrectly. |
| `DistributionLowering` before `TileIRLowering` | Tile IR lowering operates on `schedule.mesh.region` bodies — these must exist before Tile IR lowering. |
| `TileIRLowering` before `WarpSpecialization` | Warp specialization assigns roles to tile ops — these ops don't exist until after Tile IR lowering. |
| `WarpSpecialization` before `AsyncCopyLowering` | Async copy lowering converts `tile.async_copy` inside producer regions — the regions must exist first. |
| `AsyncCopyLowering` before `NVTMADescriptor` | TMA descriptor hoisting operates on `tile.tma.descriptor` / `tile.tma.copy_async` ops — these are emitted by async copy lowering. |
| `NVWGMMALowering` before `NVFlashAttnKernelEmitter` | Kernel emitter finalises mbarrier slots, which depend on the WGMMA op structure. |
| `WarpSpecialization` before `TileDataflowLegality(PreLowering)`; `NVTMADescriptor` before `TileDataflowLegality(Final)` | The legality gates check the warp-spec markers and the typed `#tile.barrier` markers those passes emit. |

---

## 5. IR Layer Transitions Summary

| Transition | From | To | Pass |
|-----------|------|----|------|
| Graph IR → Graph IR + effects | `tessera.*` | `func.func {tessera.effect}` | `EffectAnnotationPass` |
| Graph IR → canonicalised Graph IR | `tessera.*` chains | fused `tessera.*` | `CanonicalizeTesseraIRPass` |
| Graph IR → Schedule IR | `tessera.shard` attrs | `schedule.mesh.*` | `DistributionLoweringPass` |
| Schedule IR → Tiled Graph IR (x86) | `tessera.matmul` | `scf.for + tensor.*` | `TilingPass` |
| Tiled Graph IR → x86 calls | `tessera.matmul/fused_epilogue` + registered x86 families | `func.call @tessera_x86_*` + `tessera_x86.abi_call` | `TileToX86Pass` |
| Schedule IR → Tile IR (GPU) | `schedule.mesh.region + tessera.flash_attn` | `tile.* + tessera_attn.*` | `TileIRLoweringPass` |
| Tile IR → Warp-specialised IR | `tile.*` | `schedule.warp {role}` + `tile.pipeline_*` SSA + `tile.mbarrier.init` | `WarpSpecializationPass` |
| Warp IR → TMA/cp.async IR | `tile.async_copy` | `tile.tma.*` or `tile.cp_async.*` | `AsyncCopyLoweringPass` |
| TMA IR → WGMMA call boundary | `tile.mma` | `func.call @tessera_nvidia_{wgmma,wmma}_*` | `NVWGMMALoweringPass` |
| WGMMA IR → kernel IR | `tile.tma.*` scattered | hoisted descriptors + mbarriers | `NVTMADescriptorPass` |
| Kernel IR → finalised SM_90 kernel IR | sentinel scale, partial barriers | concrete values + full mbarrier seq + launch bounds | `NVFlashAttnKernelEmitter` |
