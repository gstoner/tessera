# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> This is the operational reference. Read it before touching code.
> **For current status, finished/open work, and what to do next, start at
> [`docs/audit/MASTER_AUDIT.md`](docs/audit/MASTER_AUDIT.md) (Decision #26).**
> Since 2026-09-04 the cross-backend work is organized as the **foundation
> program** (`INTEGRATED_COMPILER_PLAN.md#foundation-program`, sync key
> `IR-NATIVE-FOUNDATION-1`); MASTER_AUDIT §1 names its seven programs.
> `AGENTS.md` at the repo root is the sibling instruction file (Codex-facing);
> see **AGENTS.md — sibling instruction file** below for how the two relate.
> Counts (entries, tests, symbols) live in `docs/audit/generated/` — do not
> trust or copy numeric snapshots written into prose anywhere, including here.
> Build pin: matched LLVM/MLIR 23.

---

## How to Read This File

**Most of what follows is a default, not a law.** Depart from a default when the
code, a test, or a device result says you should — and say so in the PR. What
makes a default worth keeping is that it encodes a reason someone already paid
for; what makes it a default is that the reason can stop applying.

Two kinds of item are **not** defaults, because departing from them silently
does damage that lands on someone else:

| Tier | What it means | Examples |
|---|---|---|
| **Default** | Depart with a recorded reason. Judgment is expected; scale the effort to the blast radius. | Which gates to run for a given change; explore via graphify before grepping; how far to read the backend queues |
| **Hard — claim integrity** | Never assert more than the evidence supports. A false claim gets acted on downstream, and the cost is paid by whoever believes it. | Device work runs on the box with that device (the sandbox has no CUDA/ROCm, and a missing device *skips* rather than errors); native execution proven separately from the `reference_cpu` lane; no parity claim for a target without *that* hardware's proof; no green report over a red lane (Decisions #19, #25, #26) |
| **Hard — destructive / not yours** | Ask first. These are irreversible or belong to the repo owner, and an agent lacks the context to judge the cost. | Deleting branches, rewriting history, discarding unrelated dirty work, force-push (see **Working Rules**) |

This taxonomy mirrors what the code already does: Decision #21a splits attributes
into *semantic keys* that fail closed on absence and *performance keys* that may
fall back with a diagnostic. Same idea, applied to the prose.

**The asymmetry is deliberate.** A rule can be a default for the repo owner and
a hard constraint for an agent working in it. You can rewrite a branch because
you know what is on it; an agent reasoning from a partial view does not, and the
cost of being wrong is not symmetric.

---

## What Tessera Is

Tessera is a **pre-alpha, standalone, tile-centric programming model and
compiler** for deep learning and HPC. Tiles, explicit memory spaces, numerical
precision, and parallelism are **first-class IR objects** — not runtime
heuristics. "Standalone" means runtime-independent of PyTorch / JAX / Flax
(Decision #23); those are reference vocabularies only.

Target hardware: NVIDIA (SM90 Hopper, SM100 Blackwell), AMD ROCm,
x86 AMX/AVX512, Apple M-series CPU/GPU.

**Execution reality (updated 2026-09-15; see the 2026-10-11 addendum below):** the **x86 AVX-512** backend and
**Apple CPU (Accelerate) + GPU (MPS/MSL/MPSGraph + Metal 4 MPP `matmul2d`)**
backends execute natively. Since 2026-09-16 the EBM Langevin loop's compiler-derived gradient runs *inside* one cooperative kernel on gfx1151, gfx1201 and sm_120 through the row-program emitter (`tessera-row-program-to-gpu`), bit-exact with the CPU JIT lane's policy — a correctness lane, not a promotion. **ROCm** executes on two RDNA parts: **gfx1151**
(Strix Halo, RDNA 3.5, `Princess-Luna`) has broad native execution across the
attention family, norms/activations, matmul compositions, MoE transport, SSM,
EBM and warp-shuffle lanes; **gfx1201** (RX 9070 XT, RDNA4, `Tajasarus`, added
2026-09-13) has replay-verified scheduled packages (f32 softmax / reductions,
static f16 matmul, f16/bf16 forward attention), public fp16/bf16 GQA
`native_backward`, the 2:4 sparse `tessera_rocm.swmmac` stack, and the full
RDNA4 WMMA datatype audit incl. FP8/BF8 — proofs never transfer between the two
(`docs/audit/backend/rocm/ROCM_AUDIT.md`: the generic `rocm` name inherits no
proof). **NVIDIA sm_120** executes a broad compiled family on the **RTX 5070
(`The-Super-Bear`, WSL2)** — every sm_120 result since 2026-08-30 is from that
box, not the RTX 5070 Ti — and since 2026-09-05 its unary, softmax, reduction,
norm, forward-attention and scheduled-matmul families lower **natively through
Schedule → Tile IR** with the Python Graph constructors retired to test
baselines. **Apple GPU on macOS 27 / Metal 4.1 executes FP8 E4M3/E5M2 and FP4
E2M1 `matmul2d` operands with fp32 accumulation — emulated, at 0.77–0.93× fp16,
not an acceleration claim.** Datacenter archs (ROCm CDNA/MI300; NVIDIA Hopper
sm_90 / datacenter sm_100) stay hardware-gated (Phase G/H) — **future features,
not compiler gates (owner, 2026-09-25): the goal is a fully functional
end-to-end compiler on the parts the fleet runs today.** **No NVIDIA or ROCm
performance promotion has cleared its margin since 2026-08-30**, and one set of
NVIDIA allocation/token-memref evidence was withdrawn (2026-09-09) because the
harness recorded a different lowerer than it measured — profiler attribution on
both WSL2 ROCm boxes was blocked (no `/dev/kfd`, `rocprofv3` returned no
records); **since 2026-12-13 standalone `rocprofv3` trace, counters and ATT
work on both under ROCm 10.2 with the patched librocdxg**
(`ROCM_10_2_WSL2_ROOT_CAUSE.md` §11.4), but no Tessera row records profiler
counters yet. Everything else produces IR/artifacts until a hardware-gated proof row
says otherwise — read `docs/audit/generated/runtime_execution_matrix.md` for
what is actually proven, never counts copied into prose (Decision #26). See
[`docs/audit/backend/BACKEND_AUDIT.md`](docs/audit/backend/BACKEND_AUDIT.md).

**Addendum 2026-10-11 — what moved since 09-27 (≈640 commits to `main`).** The
center of gravity shifted from per-family lowering to **public native AD and
resident tensor programs**: `tessera.autodiff.jvp` now projects explicit native
JIT requests into an independent native Graph AD owner (`native_public_jvp.py`;
plan `docs/audit/compiler/native_public_jvp_integration_plan.md`, sync key
`PUBLIC-NATIVE-JVP-20261009`, state `landing`), with public native scaled JVP
proven on gfx1201; resident SM120 attention forward/reverse/JVP run through
native owned snapshots; two-sided SM120 tensor DAGs execute with
compiler-owned intermediates; bounded-row **NVFP4** native programs landed on
ROCm (gfx1201-paired proof) with NVFP4 tensor modules on the SM120 path; and public JIT accepts resident tensor roots with ordered
native output. Every item is device-claim-limited exactly as before — gfx1201
evidence is not gfx1151 evidence, SM120 evidence is the RTX 5070 only — and
none closes E2E-REAL-6; read the plan's own "does not close" line. Active AD
scope: `docs/audit/compiler/AUTODIFF_EXECUTION_PLAN.md`. The root audit
(`MASTER_AUDIT.md`, `last_updated: 2026-09-27`) lags this paragraph; trust
`generated/compiler_progress.md` and the integrated plan's live queue first.

**"Executes natively" is a runtime claim, not a compiler-maturity claim — read
this before scoping Apple work (reviewed 2026-07-28).** The Apple GPU op
envelope is delivered by the *runtime*, not by generated code:
`runtime/apple_gpu_runtime.mm` is ~27k lines (≈69% of the whole Apple backend)
holding ~123 **hand-written** MSL kernels as raw-string literals, reached by
Python `runtime.launch()` → ctypes. The MLIR side is much smaller than the op
counts suggest: the value-preserving Target-IR lane executes **9 GPU op kinds**
(`runtime.py::_execute_apple_value_target_ir_gpu_artifact`), the lowering passes
emit `func.call` to a C symbol rather than generated kernels, and
`tessera_apple.gpu.msl_kernel` — the op that would carry compiler-synthesized
MSL — has **no C++ producer at all** (only Python `compiler/target_ir.py` sets
`msl_source`). Do not read "native" as "the MLIR pipeline generated it."

**But the synthesizer is not missing — it is on the other side of a seam.**
Decision #28 tier 1/2 *is* built, in Python under
[`python/tessera/compiler/emit/`](python/tessera/compiler/emit/):
`apple_msl.py` is the worked reference (matmul-epilogue plain/tiled/**coopmat
`simdgroup_matrix`**, norm-chain, pointwise-graph, pointwise-reduce, attention
incl. online-softmax, gated-matmul), alongside `nvidia_cuda.py`,
`rocm_hip.py`, `x86_llvm.py`, over the arch-agnostic regions in
`compiler/fusion_core.py` (one level up from `emit/`) and the
`KernelEmitter`/`compile_fn`/`KernelRunner` seams in `emit/kernel_emitter.py` +
`emit/kernel_cache.py`. The Workstream C handoff is archived at
`docs/audit/compiler/archive/WORKSTREAM_C_HANDOFF.md`; route current compiler
work through [`docs/audit/compiler/README.md`](docs/audit/compiler/README.md).

**So the real Apple gap is not "no emitter" — it is that the Python synthesizer
and the C++ MLIR pipeline are two disconnected compilers.** The MLIR lane
lowers to `func.call` on hand-written runtime symbols and never consults the
synthesizer; the synthesizer emits and caches source without going through
Target IR. Anyone scoping Apple work should be closing that seam, not writing a
second MSL emitter.

**Updated 2026-09-15 — the seam is narrower, and it moved.** The dialect now
declares Apple7 machine primitives (`!tessera_apple.simdgroup_matrix`,
`gpu.simdgroup_{fill,load,matmul,store}`, `gpu.threadgroup_alloc`,
`gpu.threadgroup_barrier`) **with a producer**
(`lib/Target/Apple/Lowering/MatmulToAppleSimdgroup.cpp`), so "the MLIR pipeline
cannot express an Apple kernel" is no longer true; the simdgroup op carries the
program's accumulator (fp32 or fp16 since APPLE-ACCUM-1, 2026-09-26; bf16
refused as measured-unfaithful) and a storage attribute limited to f16/bf16/f32. What
the pipeline still cannot express is the **fastest** Apple GEMM lane, Metal 4
MetalPerformancePrimitives cooperative-tensor `matmul2d` — measured 1.34–1.45×
the simdgroup kernel and the only lane carrying FP8/FP4 (macOS 27) — which is
reachable only from Python `runtime.*` ctypes. The next up-level is a
cooperative-tensor op family (strided `tensor_view` carrying Apple's 128-byte
stride/offset quantum, `matmul2d` with a *storage pair* incl. half × fp8 and
fp32 accumulate, epilogue-on-cooperative-tensor), first lowered to the runtime
symbol as a Decision #31-clean delegate, then emitted as compiler-owned MSL
(Decision #26a). Apple status: `docs/audit/backend/apple/todo.md` §"macOS 27 /
Metal 4.1 low-precision validation".

---

## Four-Layer IR Stack

```
Python API  (@jit, Region[...], tessera.domain, index_launch)
     │
     ▼
Graph IR    (tessera dialect — TesseraOps.td, mathematical ops, effects, shapes)
     │
     ▼
Schedule IR (schedule.* dialect — mesh regions, pipeline stages, optimizer sharding)
     │
     ▼
Tile IR     (tile_opt_fa4 — warp specialization, TMEM, async copy, KV cache)
     │
     ▼
Target IR   (per-backend: NVIDIA, ROCm, Apple, x86)
```

New backends MUST expose a hardware-free Target IR dialect before
hardware-specific lowering (Decision #19) — never lower Tile IR directly to
PTX/HIP/Metal source.

---

## Phase Status (high level)

| Phase | Status | Scope |
|-------|--------|-------|
| 1–6 | ✅ Complete | Python frontend → C++ lowering → NVIDIA backend IR → distributed training → solver passes/autotuner → runtime wrapper + CUDA/HIP backends |
| 7 | 🟢 Lit-verified | Neighbors (halo/stencil) dialect; real HW gated on Phase G/H |
| 8 | 🟢 Apple operational | Toolchain-free Target IR; `@jit(target="rocm"/"apple_cpu"/"apple_gpu")`; Apple CPU (Accelerate) + GPU (MPS + MSL + MPSGraph + Metal 4 MPP `matmul2d` f16/bf16/**FP8/FP4 on macOS 27**) execute natively |
| S-series | 🟢 In progress | Standalone-compiler track — primitive contract registry + S2–S15 Python reference surface + reasoning-model attention/RL; `backend_kernel` axis is the long-pole gate (Phase G/H) |
| W-series | 🟢 In progress | Compiler-contract track — W0 governance landed; **W1.1 typed Tile IR: ROCm steps 1–4 + typed performance closure landed (typed route is now the canonical gfx1151 selection; NVIDIA producers + permissive-branch deletion open)**; W2.1 `GraphDataflowAnalysis` and W2.2 IR-derived effects **closed** (2026-08-10/11). **Since 2026-09-04 the umbrella is the foundation program `IR-NATIVE-FOUNDATION-1`** (cuts F0–F5 in `INTEGRATED_COMPILER_PLAN.md#foundation-program`; F0 entry = E2E-REAL-6F route census; **E2E-REAL-6, one compiler authority**, sits in F2 — `_OpExtractor` still exists, retired only after differential proof). NVIDIA producers landed as native scheduled contracts (2026-09-05→09-10); gfx1201 scheduled packages landed 09-13. Owner of E2E-REAL-6/6F: `MLIR_NATIVE_FOUNDATION_SURVEY.md`. MASTER_AUDIT §1 names seven programs; numbering is theme, not priority |
| RubinCPX | 📦 Archived | Retired 2026-06-08 with TPU/Metalium/Cerebras (focus = x86 + Apple + NVIDIA + ROCm); material under `archive/`, no build target |

Per-phase deliverables and the open-work priority queue live in
`docs/audit/MASTER_AUDIT.md` and the theme audits.

---

## Key Source Locations

### Python package (`python/tessera/`)

| Module | Purpose |
|--------|---------|
| `__init__.py` | Top-level exports: `jit`, `kernel`, `Region`, `domain`, `dist`, `array`, `index_launch`, `constraint`, `ops`, `Tensor`, `dtype`. `train` is lazily bound via PEP 562 `__getattr__`. |
| `dtype.py` | Canonical dtype enforcement + `Dtype` typed object + promotion lattice (`canonicalize_dtype`, `result_type`, `is_canonical_dtype`, …). Canonical 15-name set; aliases normalize at API boundaries; `tf32` rejected as storage dtype (use `numeric_policy.math_mode`). See Decision #15a. |
| `compiler/jit.py` | `@jit`/`@kernel` decorators; routes to x86, GPU, or string-target pipeline. Call-time constraint re-check via `JitFn._enforce_call_time_constraints`. **In migration (E2E-REAL-6):** family selection / package construction is moving out of `JitFn` into the tracer as the one compiler authority; the AST `_OpExtractor` is deleted only after differential execution covers each migrated family — see `MASTER_AUDIT.md` §1. **Fail-closed on dropped ops (2026-10-11, `JIT-UNLOWERED-OP-2026-10-11`):** `@jit(target=<native>)` raises `JIT_UNLOWERED_OP_NATIVE_TARGET` at decoration when the body calls a `tessera.ops` callable the AST front end dropped (no `op_catalog` OpSpec, or an unresolved spelling; resolved by object identity, so aliases count; recorded on `GraphIRModule.frontend_unlowered_calls` so cache hits still refuse). Before, the call left an empty `func.func` body and `JitFn.__call__` silently returned eager numpy. No target / `target="cpu"` keep the eager path. **Any other dropped call (raw numpy, a user helper) — 2026-10-23, `JIT-DROPPED-CALL-EAGER-2026-10-23`:** the default and `apple_cpu` lanes used to *execute the truncated graph* (`relu(x); return np.exp(y)` returned `relu(x)`); once every native route has declined, `JitFn.__call__` runs the original function and records `FallbackReason.FRONTEND_UNLOWERED_CALL`, raising under `native_required=True` or a differentiation request. **Corrected 2026-10-24 (`JIT-DROPPED-CALL-GUARD-PLACEMENT-2026-10-24`):** the first placement checked before the native routes, which re-trace the live function, and pre-empted them -- 7 gfx1201 and 36 sm_120 device tests regressed until the guard moved to just before the AST-executing lanes (CPU plan, Apple fast paths). |
| `compiler/op_catalog.py` | Canonical op-name catalog — "what we accept today" across all IR layers. |
| `compiler/primitive_coverage.py` | **Audit truth** (Decision #24) — standalone primitive contract registry over 12 axes; consults `autodiff.vjp._VJPS`/`jvp._JVPS` so registered (V/J)VPs auto-flip to complete. Renders `docs/audit/standalone_primitive_coverage.md`. |
| `compiler/backend_manifest.py` | Per-op × per-target × per-dtype kernel manifest synthesizer; `BackendKernelEntry` + statuses `fused`/`reference`/`compileable`/`artifact_only`/`planned`. |
| `compiler/gpu_target.py` / `rocm_target.py` | Target profiles + feature matrices. **Toolchain pins (measured on the fleet; NVIDIA bumped 2026-12-13): NVIDIA CUDA 13.5 / PTX ISA 9.5 / driver 621.47; AMD ROCm 10.2 / HIP 7.17** (ROCm bumped 2026-12-12). The same values live in `cmake/TesseraToolchainPins.cmake` and `src/collectives/.../AdapterVersionPin.h`, drift-gated together by `runtime_abi_audit.py`. **The driver is pinned separately (corrected 2026-09-17):** driver 610.88 implements the CUDA **13.3** driver API (`cuDriverGetVersion` 13030) and its JIT accepts PTX **≤ 9.3**, so every kernel handed to `cuModuleLoadDataEx` is stamped `driver_jit_ptx_isa()` (derived from the loaded driver, capped at the toolkit ISA) and nvcc-emitted PTX is re-stamped at registration; the 9.4 pin is the *toolkit's* number and reading it as the driver's cost the sm_120 Lion lane a week of opaque `rc=3`. The per-SM / per-arch *feature matrices* were evaluated under CUDA 13.3 / ROCm 7.2.x and not re-evaluated; the `cuda_13_3` / `rocm_7_2_3` capability markers record that evaluation baseline, not the pin. |
| `compiler/{constraints,effects,graph_ir}.py` | `ConstraintSolver` (decoration-time), `EffectLattice` (`pure<random<memory<io<top`, derived from registered traced Graph IR since W2.2 — see Decision #5), Python→Graph IR emission. |
| `compiler/{autotune_v2,attn_lower,matmul_pipeline,checkpoint,solver_config,distributed_planner,pipeline_planner}.py` | Bayesian autotuner; FA-4 lowering config; multi-target matmul dispatch; checkpoint extension; solver/ZeRO/resilience config; dp/tp/pp + 1F1B planners. |
| `compiler/evaluator.py` + `conformance_evaluator.py` + `ptx_emit.py` + `flywheel{,_autotune}.py` + `compiler_grader.py` + `attention_tasks.py` + `magellan.py` + `alphaevolve.py` | **Evaluator program** — execution-derived, rung-aware scoring engine; four oracles (vertical/horizontal/metamorphic/DESIL cross-path), conformance re-derivation, NVIDIA WGMMA PTX emission, device-keyed autotuning records, anti-cheat scored-environment search. See `docs/audit/compiler/EVALUATOR_PLAN.md` §9.5. |
| `rng.py` / `state/` / `control.py` / `sharding.py` | S4 RNG (Philox `RNGKey` + samplers); S3 pytrees + 8-collection state taxonomy; S5 control flow + autodiff transforms; S6 `shard_map`/collectives + `MemoryShardSpec`. |
| `losses.py` / `rl.py` / `optim.py` / `quantization.py` | S11 losses (since 2026-10 incl. calibration metrics and proper scoring rules for calibrated decision heads, each with a reference backend owner); RL PPO/GRPO/CISPO; S10 optimizers + schedules + grad transforms; S9 int8/int4 quant + fake-quant + observers. |
| `data.py` / `aot.py` / `custom.py` / `memory.py` | S15 `Dataset` + tokenizers; S14 AOT export + compilation cache; S13 `@custom_primitive`; S7 Titans/Atlas memory primitives. |
| `nn/{module,layers,functional,utils}.py` | Complete stateful `nn.*` surface — `Module`/`Parameter`/`Buffer`, layers, attention, KV cache, conv, LSTM. `functional.py` decomposes through `ops.*` so autodiff sees every step. |
| `autodiff/{tape,vjp,jvp,mixed_precision,rematerialize}.py` | Tape-based numpy-reference reverse/forward mode; `tape()`/`reverse()`/`custom_rule()`; autocast + GradScaler + remat. See `docs/spec/AUTODIFF_SPEC.md`. |
| `cache/` | `KVCacheHandle` (paged, optional int8 quant, sliding-window) + `MemoryStateHandle` (persistent Titans/Atlas state ABI). |
| `dflash*.py` / `models/` | DFlash block-diffusion speculative decoding (rides `attn_bias` substrate; greedy spec-decode == greedy AR proven); `tessera.models` DiffusionGemma graph + native block-diffusion runtime. |
| `runtime.py` / `diagnostics.py` / `debug.py` / `cli/` | `TesseraRuntime` ctypes ABI wrapper; `ErrorReporter` + stable diagnostic codes + source-loc; full debug surface (`check_grad`, `check_determinism`, replay); `tessera-mlir`/`tessera-translate` console scripts. |
| `distributed/{region,domain,shard,array,launch,moe}.py` | `Region` annotations, `Rect`/`Block`/`Cyclic`/`Replicated`, `ShardSpec`/`MeshSpec`, `DistributedArray`, `index_launch`, MoE routing. |
| `compiler/native_{unary,storage,attention}_contract.py`, `native_attention_program.py`, `scheduled_{absolute,checkpoint,paged_kv,ssd}.py` (+ `src/compiler/programming_model/lib/Native{Absolute,Checkpoint,PagedKV,SSD,Sparse}.h`) | **Native scheduled contracts** (foundation F2/F3, 2026-09): a Schedule-IR contract serialized from the Graph op, replayed and projected into the package, so bindings/shape/layout/numeric policy come from IR rather than a Python Tile constructor. Replay is mandatory and fails closed. |
| `compiler/native_{device,persistent}_tape.py`, `native_tape_products.py`, `native_hvp.py`, `native_{attention,storage}_jvp.py`, `src/transforms/lib/NativeTapeToGPUPass.cpp`, `src/compiler/ir/AttentionADContract.h` | **Native tapes / resident GPU AD**: the AD tape as a compiler-owned, IR-serialized, GPU-resident record with ordered status dependencies; forward + VJP packages keep saved values and gradients device-resident under a scoped lifetime (`value_and_grad`). |
| `compiler/native_{public_jvp,scaled_jvp_call,attention_jvp_artifact,attention_jvp_runtime,attention_vjp_artifact,attention_vjp_runtime,vmap}.py`, `native_scaled_program.py`, `native_sm120_tensor_program.py`, `nvidia_tensor_{dag,lhs,rhs}.py`, `resident_nvidia_tensor.py`, `prepared_{attention_forward,attention_vjp,nvidia_lhs,nvidia_matmul,rocm_movement}.py`, `{rocm_,native_}nvfp4*.py`, `nvfp4_tensor.py`, `rocm_{mxfp4,mxfp8,fp8}_*.py` | **Public native AD + resident tensor programs (2026-10)**: public `jvp` → native Graph AD owner, scaled/continuous-product SSA through native primal and AD programs, SM120 two-sided tensor DAGs with owned intermediates, NVFP4/MXFP4/MXFP8 block-scale storage and programs on ROCm/SM120. Evidence is per-device; see the JVP integration plan. |
| `compiler/resident_{ssd,attention,trace,gated_pool,incremental_pool,object_pool,pool_snapshot,gradient_sum,rocm_attention}.py`, `gpu_exception_heap.py`, `heap_{barrier_contract,async_receipt,finalization,protocol_model,writer_model}.py`, `native_exception_{arena,ir,producer}.py`, `apple_native_arena.py` | **Resident storage / arenas / gated heaps**: `TileBufferArenaPass` dynamic GPU arenas (RTX 5070 + gfx1151 exact checks), opt-in `ResidentGatedPool` where every metadata op passes an owner-injected gate, exception-carrying heaps. |
| `compiler/native_driver_isolation.py`, `native_isolated_ann.py`, `native_{module,reader}_retirement.py`, `native_stream_epoch.py`, `isolated_rocm_attention.py` | **Isolated recovery**: out-of-process CUDA/HIP workers; a replacement is admitted only after confirmed predecessor death plus a re-run numerical health probe; explicit device ordinals; retryable retirement. |
| `compiler/rocm_sparse_{logical,packing,runtime}.py`, `sparse_capture.py` | 2:4 sparse stack for gfx1201: logical row-major producer → packed values/indices → `tessera_rocm.swmmac` (public Graph sparse admission still closed). |
| `compiler/{bootstrap_prune_audit,primitive_route_map,target_ir_membership,frontend_authority_audit}.py` | Audit generators behind the 2026-09 dashboards `bootstrap_prune_gap.md` (which `package_*` families would lose their only lowering under #31), `primitive_route_map.md`, `target_ir_membership.md` (Decision #19 membership measured: how many Target IR ops *require* the contract they carry — read the count there, not here), and the `_OpExtractor` retirement gate. |
| `testing/mock_collective.py` | Thread-based fake ranks for multi-rank tests (no NCCL/MPI dep). |

### C++ (`src/`)

| Path | Purpose |
|------|---------|
| `compiler/ir/TesseraOps.td` | Graph IR ODS — `MatmulOp`, `Conv2DNHWCOp`, `FlashAttnOp` (+ optional `attn_bias`), TilingInterface |
| `compiler/programming_model/ir/schedule/ScheduleMeshPipelineOps.td` | Schedule IR ODS — mesh, pipeline, yield |
| `compiler/tile_opt_fa4/include/tessera/Dialect/Attn/*.td` | FA-4 Attn Tile IR dialect (the dead `Queue` dialect was deleted 2026-08-10 per Decisions #29/#31) |
| `compiler/codegen/tessera_x86_backend/` | AMX BF16 + AVX512 GEMM — **works end-to-end** |
| `compiler/codegen/Tessera_Apple_Backend/` | Apple CPU + GPU — **operational**. CPU: `MatmulToAppleCPU` + Accelerate shim. GPU: 17-pass Tile→Apple lowering + Objective-C++ runtime (`apple_gpu_runtime.mm`) with MPS/MSL/MPSGraph lanes. |
| `compiler/codegen/{tessera_gpu_backend_NVIDIA,Tessera_ROCM_Backend}/` | Per-target backends (IR/artifact; HW execution gated where noted). RubinCPX/TPU/Metalium/Cerebras backends are retired to `archive/` (2026-06-08) |
| `compiler/tessera_neighbors/` | Halo/stencil neighbor-exchange dialect (Phase 7) |
| `transforms/lib/*.cpp` | Pass bodies — Canonicalize/Verify/Migrate (P1), Distribution/Effect/Tiling/TileToX86 (P2), TileIRLowering/WarpSpec/AsyncCopy/WGMMA/TMA (P3), Collective/PipelineStage (P4), `AttentionFamilyPasses.cpp` (reasoning-model attention) |
| `solvers/` | Core (11 passes), linalg, scaling-resilience, spectral (6 pass bodies + `ts-spectral-opt`), TPP (7 passes + `tpp-space-time`) |
| `collectives/` | `CollectiveOps.td`, `NCCLAdapter`/`RCCLAdapter` (+ mock paths), `ExecRuntime` chunk submit + `TokenLimiter`; the overlap scheduler is an unimplemented draft (`src/collectives/docs/Tessera_Collectives_Overlap_Design.md` §4) |
| `runtime/src/` | `tessera_runtime.cpp` (C ABI) + CUDA/HIP/CPU backends (real calls) |

### Tools (`tools/`)

| Path | Purpose |
|------|---------|
| `tessera-opt/` | MLIR opt-style driver — all dialects + the registered passes (`tessera-opt --help`) + named lowering pipelines. Build: `ninja -C build tessera-opt`. |
| `tessera-translate/` | C++ `tessera-translate-mlir` (MLIR↔LLVM IR / SPIR-V) + Python `tessera-translate` (StableHLO/GGUF/SafeTensors export) |
| `profiler/` / `roofline_tools/` | tprof runtime + Perfetto export; roofline ingestion + HTML reports |
| `tessera-jit/` / `tessera-target-opt/` | Real MLIR `ExecutionEngine` CPU lane through linalg/vector/SCF/LLVM (the reuse target named by `MLIR_NATIVE_FOUNDATION_SURVEY.md`); Target-IR-level opt driver |
| `scripts/validate.sh` / `check_versions.py` / `check_generated_docs.sh` | CPU validation spine (re-execs under a checkout guard via `validation_tree.py` since 2026-09-04); version-drift check; generated-doc drift gate (pre-commit) |
| `scripts/_rocm_env.sh` / `_nvidia_env.sh` | Toolkit env resolvers — **source before any device pytest**; each is a silent no-op on a host without that device. The NVIDIA twin exists because a bare Super-Bear sweep reported 454 passed / 395 skipped / exit 0 with zero GPU work. |
| `scripts/build_assertions_llvm.sh` / `probe_llvm_assertions.py` / `check_installed_compiler.py` | Build an isolated assertions-ON LLVM/MLIR 23 prefix; prove assertions *execute* (not just the CMake option); relocated-prefix driver smoke |
| `scripts/check_lit_fleet_union.py` / `coverage_evidence.py` / `record_package_route_census.py` / `check_compiler_plan.py` | Lit fleet-union gate (every active fixture must pass in at least one fleet lane); revision-bound coverage artifact (Decision #26 exception); the F0 route census; plan/log routing + anchor drift gate |
| `scripts/probe_rocm_native_host.py` / `record_dtype_codegen_inventory.py` / `trace_apple_telemetry.py` | RDNA4 host commissioning probe (defaults `--expected-gfx gfx1201`); dtype→codegen inventory (NUMPOL-CARRIER-1); opt-in Apple pytest telemetry plugin |

---

## Architecture Decisions — Stable by Default, Amend with Evidence

> Treat these as load-bearing. Do not re-open one because it looks wrong at a
> glance, and never re-litigate from first principles without reading the code
> it governs — that is churn, and it is the main source of contradictory
> direction.
>
> **Do re-open when evidence demands it:** a failing lane, a device result, or a
> code read that contradicts the decision. When you do, amend in place — a dated
> banner (`Corrected YYYY-MM-DD` / `root-caused` / `withdrawn`) or a
> letter-suffixed sub-decision (#10a, #15a, #21a, #26a are the existing ones) —
> so the next reader sees what changed and why. Never silently edit a decision
> to match new behavior; the record of the change is the point.
>
> **A decision the code no longer matches is a bug in this file, not a
> constraint on the code.** As of 2026-08-30 this section carried **20**
> recorded amendments (later ones are the dated banners below, not recounted here): six `Adopted 2026-08-02` entries, four letter-suffixed
> sub-decisions, and ten dated banners. Decision #5 has been amended twice —
> fail-open AST inference was recorded as a correction, then superseded when
> W2.2 made inference IR-derived and fail-closed. That is the protocol
> working, not a defect. It was previously headed "Do Not Revisit," which was
> never true of its own contents.
>
> **The 2026-08-30 sweep re-read every decision against the compiler
> direction (MLIR/LLVM core; prune the Python bootstrap backend path;
> contract-carrying Target IR; measured three-tier arbiter). Six changed:**
>
> | # | What was wrong | Severity |
> |---|---|---|
> | 1 | Named a retired target as the only execution path and gated GPU work behind `>= SM_90`, which excludes the live sm_120 lane | **actively harmful** |
> | 11 | Autotune cache key carries no toolchain/delegate version, so a toolkit upgrade silently invalidates measurements without invalidating the cache | latent stale-baseline bug |
> | 12 | Benchmark rows cannot say which lowering route produced a number, so three competing tiers are not comparable | measurement gap |
> | 19 | Justification was doubly false: "hardware-free" (its own example names AMD hardware) and "makes backends lit-testable" (NVVM/ROCDL are equally host-free). Real value is **contract carriage** | wrong reason for a right rule |
> | 26a | Its "revisit on architectural grounds" trigger arrived — and is answered by up-levelling the Apple dialect, *without* AIR | strengthened, not reversed |
> | 28/31 | Read literally, #31 says to delete every Tier-3 candidate #28 exists to keep | **unresolved conflict** |
>
> The last is the one that mattered most: #31 and #28 had no stated boundary,
> so the bootstrap prune had no principled stopping point. They are now
> reconciled in both places — #31 governs lowering *paths*, #28 governs
> implementation *selection*.

1. **CPU-first, then GPU — historical ordering only. Corrected 2026-08-30: do not apply this as a gate.** As written it said "x86 AMX is the only real execution path" and "GPU ops gated behind `target_profile.isa >= SM_90`". Every clause is now false or harmful: **AMX is a retired target** (superseded by ACE — x86 native proof means AVX-512); **gfx1151 and sm_120 both execute broadly**; and the `>= SM_90` comparison reads as excluding **sm_120**, which is the live NVIDIA lane. Someone applying this literally would gate off working hardware. What survives is only the sequencing fact that CPU came first. For what actually executes, read `docs/audit/generated/runtime_execution_matrix.md` (Decision #26) — never this line.

2. **`Region` is a type annotation, not a runtime wrapper.** `Region["read"]` returns a `RegionType` object. It does NOT wrap tensors at runtime.

3. **Domains and distributions are always separate.** `Rect` = shape. `Block/Cyclic/Replicated` = placement. Never merge them.

4. **`ConstraintSolver` runs at decoration time.** `@jit` inspects annotations and calls `ConstraintSolver.check(signature)` before IR emission. Violations → `TesseraConstraintError`.

5. **Effects are inferred, not declared.** Programmers only declare
   `@jit(deterministic=True)` and `@jit(seed=N)` at the top level.
   **Updated 2026-08-10 — W2.2 closed; inference is IR-derived and fails
   closed.** `EffectLattice` (`python/tessera/compiler/effects.py`) now joins
   registered effects across **traced Graph IR records**: the canonical op
   catalog emits explicit `tessera.effect_kind`, the old Python-AST
   `_EffectVisitor` is **deleted**, and unknown behavior joins to `top`
   (fail-closed) — so RNG reached through an alias, wrapper, `getattr`, or dict
   dispatch no longer slips past `@jit(deterministic=True)`. The generated
   `docs/audit/generated/effect_lattice_audit.md` dashboard tracks how many ops
   sit at the conservative fallback. Separately,
   `src/transforms/lib/EffectAnnotationPass.cpp` computes effects on the MLIR
   side — that is the one `GPUCollectiveInsertionPass` orders against.
   History of the old fail-open AST design:
   [`docs/audit/compiler/COMPILER_ARCHITECTURE_SWEEP.md`](docs/audit/compiler/COMPILER_ARCHITECTURE_SWEEP.md) §F1.
   **Amended 2026-11-07 — inference reads resolved call sites, not a second
   AST lowering, and `deterministic=True` refuses unknown calls at
   decoration (sync `E2E-REAL-6F-effect-scan-2026-11-07`).** "IR-derived"
   above meant the lattice lowered the whole function through the AST
   `_OpExtractor` a second time just to read its records. It now scans the
   body's call sites (`compiler/effect_scan.py`): each call resolves *by
   object identity* to a registered `tessera.ops` callable (its catalog
   effect), a constraint declaration, a pure builtin, or a plain Python
   helper that is scanned through; **anything else — raw numpy, `getattr`
   or dict dispatch, a method on a value, an undefined name — is `top`.**
   Still fail-closed, and it no longer accepts a bare spelling (`cache_commit(...)`
   with no such name in scope used to infer `state`). The scan exists because
   **a trace cannot replace it**: a trace records only operations that touch
   traced values, so `np.random.rand(4)` in a body is invisible to it. That
   blind spot was live — `_jit_analyze_frontend` refused only `random`, the
   call-time certificate read the trace, and `_establish_tracer_authority`
   replaced a `top` effect with the AST body's (which omits dropped calls),
   so an unseeded-host-RNG `@jit(deterministic=True)` program decorated,
   claimed tracer authority and ran. Decoration now calls
   `EffectLattice.check_deterministic`: unresolved calls and host I/O are
   refused even with a `seed` (Tessera's seed does not seed numpy), and a
   registered RNG op without a seed is refused at decoration rather than at
   the first call. In-place tensor writes (`a[:] = ...`, `tessera.copy`) are
   registered `memory`, not unknown, so they stay admissible.

6. **Mock collectives use threads, not processes.** Multi-rank tests run in-process via `MockRankGroup`. No NCCL/MPI dependency in the test suite.

7. **`tessera.array` is not `numpy.ndarray`.** `DistributedArray` carries a `ShardSpec` and logical shape. Physical storage is backend-dependent; on CPU it is a numpy array.

8. **Warp role separation is structural, not advisory.** `WarpSpecializationPass` emits hard `tessera.schedule.warp {role="producer/consumer"}` boundaries. Different register files and barrier slots per role.

9. **TMA descriptors are generated once per kernel, not per tile.** `NVTMADescriptorPass` hoists descriptor setup to kernel preamble.

10. **Recompute insertion is budget-guided.** `InsertRecomputePass` uses `--memory-budget-mb` and a greedy live-set scan. Only pure ops qualify for recomputation.

10a. **An eligibility-marking pass ships a negative fixture.** (Adopted 2026-08-02, W0.8.) Any pass that annotates work as rematerializable, fusable, or pipelineable must gate on a demand/liveness analysis and ship **at least one lit fixture whose correct output is _no annotation_** (`CHECK-NOT`). Marking everything is not a conservative default — it is an unmeasured cost that a downstream pass will believe. Derived from `EBMCheckpointInnerLoop` marking every step of every loop rematerializable with no analysis, contradicting #10's own live-set discipline.

11. **Bayesian autotuner warm-starts from SQLite cache.** Key = `hash(device_class + kernel_id + config)`. v2 schema adds Optuna trial IDs.

    **Amended 2026-08-30 — the key must include the toolchain and delegate identity.** Measured: `autotune_v2` keys on `{op, shape, dtype, arch, layout, numeric_policy, movement}` and **nothing versioned**. Under Decision #28 a cached entry is a *measurement*, and a measurement is only valid for the code that produced it: cuBLAS 12 and 13 differ numerically and in speed, a CUDA/ROCm toolkit upgrade changes generated code, and a Tier-3 delegate is a versioned artifact. Without a version in the key, an upgrade silently invalidates every stored measurement **without invalidating the cache** — the same stale-baseline failure the Krylov ratchet hit on 2026-08-30, latent here instead of in a JSON file. Add the toolchain/library version (and, for a delegate, its ABI hash) to the key, so a stale entry misses rather than lies.

12. **Benchmark JSON schema is stable.** Fields: `backend`, `op`, `shape`, `dtype`, `latency_ms`, `tflops`, `memory_bw_gb_s`, `device`, `tessera_version`. `tools/roofline_tools/` reads this directly — do not change the schema.

    **Amended 2026-08-30 — a latency without its route is not comparable.** None of those fields records *which lowering produced the number*: the compiled Graph→Schedule→Tile→Target route, a Tier-3 delegate, or the bootstrap packager. Under Decision #28 those three compete for the same `(op, shape, dtype, target)`, so two rows that look identical can come from different compilers, and a regression between them reads as a code change. Practice is already ahead of the rule — `benchmarks/e2e_spine/record_sm120_packet.py` stamps `route` from `descriptor.provenance` — so this is a schema gap, not a missing capability. **A row must carry its route.** This is an additive field: `tools/roofline_tools/` keeps reading the existing ones, and the "do not change the schema" rule still bars removing or repurposing any of them. In practice since 2026-09-14 rows also carry `latency_source` / `timing_source` (e.g. `metal4_timestamp_heap`), because a device-clock and a wall-clock latency are not comparable either.

13. **`TesseraShapeError` always includes Python source location.** `ErrorReporter` walks MLIR `loc` chain. Never suppress — emit `"<unknown location>"` if unavailable.

14. **MFMA shapes live in a lookup table.** `MFMAFullCoveragePass` reads `mfma_table.inc` (generated by `scripts/generate_mfma_table.py`). Do not hardcode shapes in pass logic.

    **Corrected 2026-09-25 (code read): no `MFMAFullCoveragePass` exists in `src/`, and nothing includes `mfma_table.inc`** — the table is generated by `scripts/generate_mfma_table.py` and sync-gated by `tests/unit/test_phase_ghi_lane2.py` (its header cites a `test_mfma_table_in_sync.py` that does not exist), but it has no consumer (a Decision #29 unconsumed declaration, kept because CDNA is a planned target). MFMA is **CDNA-only** (gfx90a/942/950, hardware-gated); the fleet's RDNA parts (gfx1151, gfx1201) use **WMMA**, whose shapes are table-driven in Python `_WMMA_VARIANTS` (`rocm_target` → `rocm_mma` / `mma_selector` / `rocm_fragment`). The rule survives — shapes come from a table, not pass logic — but name the WMMA table for fleet work and wire or delete the MFMA one when a CDNA part lands.

15. **Canonical API.** `docs/CANONICAL_API.md` wins all naming conflicts. Decorators are `@tessera.jit` and `@tessera.kernel` — not `@tessera.function`, `@ts.kernel`, etc.

15a. **Canonical tensor attributes & dtypes.** `docs/reference/tessera_tensor_attributes.md` is normative for the six tensor attributes (`shape`, `dtype`, `layout`, `device`/`target`, `distribution`, `numeric_policy`), the canonical dtype name set + aliases, the planned/gated dtype set, and the promotion/casting policy. Three rules that bite:
  - **Storage dtype is on the tensor; accumulator goes in `numeric_policy`** — never compress them into one dtype string. matmul/gemm/einsum/flash_attn use `storage=bf16, accum=fp32`.
  - **TF32 is not a storage dtype.** Model as `math_mode="tf32"` on `fp32` via `numeric_policy`.
  - **Planned/gated dtypes are not first-class.** Entries referencing `uint*`/`complex*`/packed `int4`/`mxfp*`/`bfp*` must declare `metadata.dtype_status = "planned_gated"`.

16. **ZeRO stage 2 only.** `OptimizerShardPass` partitions momentum + variance across `dp` mesh. Stage 3 (parameter sharding) is out of scope.

17. **Pipeline parallelism uses 1F1B by default.** `schedule="interleaved"` requires `micro_batches >= 2 * num_stages`.

18. **RNG streams are deterministically assigned.** `stream_id = global_seed * num_ranks + rank`. Philox counter offsets are non-overlapping for 2^128 elements.

19. **Backends expose a toolchain-free, contract-carrying Target IR before hardware-specific lowering.** Each backend defines an ODS dialect of target ops (`tessera_rocm.mfma`, `tessera_apple.cpu.accelerate_gemm`, `tessera_apple.gpu.metal_kernel`) between Tile IR and final hardware emission. Validated by `test_target_ir_contract.py`.

    **Amended 2026-08-30 — the original justification was wrong, and the corrected one changes what belongs here.** This decision used to read *"hardware-free … the hardware-free layer is what makes backends lit-testable."* Both halves misled:

    * **"Hardware-free" was never true and never required.** This decision's own example, `tessera_rocm.mfma`, names AMD hardware. The accurate property is **toolchain-free**: the layer is parseable, verifiable and lit-testable without nvcc/hipcc/xcrun or the device. Ops may — and for machine primitives should — name the machine.
    * **Lit-testability is not what the layer buys.** NVVM and ROCDL are MLIR dialects too; `mlir-opt` parses and verifies them on any host. Host-free testing comes from *being in MLIR*, not from being in a Tessera dialect. If that were the real reason this layer would be deletable with nothing lost.

    **What it actually buys is contract carriage — and that is load-bearing.** `tessera_<backend>` Target IR is the last level where Tessera's own contracts still exist. NVVM has nowhere to put `accum=fp32`, `math_mode=tf32`, `layout`, `distribution`, or an arbiter's provenance/accuracy/determinism claim. Lower Tile IR straight to NVVM/ROCDL and those drop or ride as discardable attributes — Decision #32's information-loss failure, whose canonical scar (`numeric_policy` vanishing above the MMA) is already recorded there.

    **Membership test.** An op belongs in `tessera_<backend>` when it carries at least one Tessera contract the upstream dialect (`vector`, `x86vector`, NVVM, ROCDL, LLVM) cannot express — and **the op's description must name which**. This is not a bar on duplication: `vector.fma` and a `tessera_x86` FMA may look alike, and the Tessera one earns its place by carrying an accumulator contract, an ISA feature level (`avx10.2`, `ace`), or arbiter metadata that upstream has no field for. An op that names no such contract is Decision #29's unconsumed declaration and should lower straight to upstream instead.

    **Operator expansion is expected, not exceptional.** Apple and x86 in particular are under-built at this level and should grow: Apple GPU currently declares only dispatch containers (`msl_kernel`, `mps_matmul`, `dispatch`) and no machine primitives at all, while its Python synthesizer already models `simdgroup_matrix`, `simdgroup_multiply_accumulate` and `threadgroup_barrier` — the machine vocabulary lives outside the compiler. x86 is inverted: real primitives for the **retired** AMX ISA and a single opaque `avx512_gemm_microkernel` directive for the live one. Growing both is how the ISA-extension axis (AVX10, ACE, AMD DL extensions) becomes an *attribute* rather than a new op family per generation. Name ops by **machine model, not ISA generation** for the same reason.

    **Updated 2026-09-15 — Apple's first machine primitives landed, and the
    membership test is now measured.** `TesseraAppleOps.td` declares
    `simdgroup_{fill,load,matmul,store}`, `threadgroup_alloc` and
    `threadgroup_barrier` over a real `!tessera_apple.simdgroup_matrix` type,
    with `MatmulToAppleSimdgroup.cpp` as producer (Decision #29 sequencing
    honored). The "no machine primitives at all" sentence above is therefore
    historical. The measured gap is Metal 4 cooperative-tensor `matmul2d`
    (see the 2026-09-15 Apple paragraph under **What Tessera Is**).
    `docs/audit/generated/target_ir_membership.md` now scores every Target IR
    op against this decision's membership test — only a minority of ops
    *require* the contract they carry (read the count on the dashboard; a
    "46 of 150" once copied here went stale); `optional-only` carriage is
    flagged as failing open against #32 and #21a by construction.

    **`X86-DIALECT-LOAD-CRASH-2026-08-12` was a build-flag leak, not an IR
    defect — root-caused 2026-08-15.** The dialect and its `TileType`
    registration were always correct. The x86 kernel project applied its
    detected AVX-512/AMX flags with **`add_compile_options`**, which is
    *directory* scoped, and `add_subdirectory(lib/IR)` sat below that call — so
    the hardware-free Target IR dialect was compiled `-mavx512f … -mamx-tile …`
    and the compiler emitted an AVX-512-only encoding into dialect registration
    itself. On a host with AVX-512 that runs fine; on the CI runner it does not,
    and `tessera-opt` died the first time it touched the dialect. **The tell was
    the signal: all 14 fixtures failed with SIGILL (signal 4) at one identical
    address, not SIGSEGV** — an illegal instruction is a build-configuration
    fact, and `Dialect::addType<TileType>()` was merely the first code from that
    translation unit to execute. Flags are now applied per-target to the kernel
    targets only, and `lib/IR/CMakeLists.txt` **fails configure** if any
    host-specific ISA flag is in scope.

    **Standing lesson, because it will recur: a host that has the ISA cannot
    falsify a host-portability claim.** This P0 was closed once on Zen 5 —
    correctly, for that host — and CI reopened it. Decision #19's "lit-testable
    on any host" is only evidenced by a host *without* AVX-512.

    **The same trap, second instance (recorded 2026-08-23): a host without
    LLVM assertions cannot falsify an MLIR contract claim.** The
    `TESSERA_JIT_VECTORIZE` lane's bufferization abort was recorded on the
    Ubuntu box as "no longer reproduces"; it reproduced on the first
    vectorized compile on the Mac. The lane emits `vector.transfer_write`
    into a tensor and only the `tensor` subset-interface external model was
    registered, so the `vector` dialect's promise was unresolved — and MLIR's
    promise check is `#ifndef NDEBUG` (`mlir/IR/OpDefinition.h`,
    `getInterfaceFor`). The apt.llvm.org LLVM 23 is NDEBUG and silently lost
    the interface; the Mac's LLVM 23.1.0-rc1 has assertions on and called
    `report_fatal_error`. **The Mac is currently the only assertions-enabled
    LLVM in the fleet, which makes it the only box that can falsify this class
    of claim** — the mirror image of the AVX-512 case above, and the reason
    the open `TileToX86Pass` item below is invisible to CI. Measured
    2026-08-23 with `llvm-config --assertion-mode` on all three boxes: Mac
    **ON**, Strix Halo OFF, The-Super-Bear OFF; the Strix Halo control run
    passes the same test 27/27 with the defect present. Check that flag before
    trusting a "does not reproduce" result. Detail:
    `docs/audit/backend/apple/todo.md` `APPLE-VECTORIZE-1`.

    **Updated 2026-08-28 — the fleet now has ZERO assertions-enabled LLVMs.**
    The Mac moved to Homebrew's production `llvm` keg 23.1.0
    (`--assertion-mode OFF`), and the manual assertions-ON
    `/opt/homebrew/llvm-23.1.0-rc1` prefix was removed by owner decision
    (production release preferred over the pre-release build). The standing
    lesson above is unchanged — it just has no resident falsifier anymore: an
    MLIR promise/contract claim can currently be falsified on **no** fleet box,
    so treat every "does not reproduce" for that class as provisional until
    checked against an assertions build. To get one back, build upstream
    `release/23.x` with `-DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_RTTI=ON`
    (recipe preserved in `docs/audit/backend/apple/todo.md` §"dedicated
    LLVM/MLIR 23 prefix").

    **Updated 2026-09-15 — the fleet has an assertions-enabled LLVM again.**
    `Tajasarus` (gfx1201 box, commissioned 2026-09-13) runs assertions-ON
    LLVM/MLIR 23.1.1 and its assertion subprocess aborts as required; the active
    lit fixtures (2026-09 count; the tree has since grown) also pass on Super-Bear under an assertions build
    (`INTEGRATED_COMPILER_PLAN.md` foundation program). `scripts/build_assertions_llvm.sh`
    builds such a prefix anywhere and `scripts/probe_llvm_assertions.py` proves
    the assertions execute. MASTER_AUDIT now treats the assertions compiler as
    validated infrastructure. The standing lesson stands; the "no resident
    falsifier" clause above is history. Route MLIR promise/contract claims to
    Tajasarus (or any assertions build) before recording "does not reproduce".

    **A fourth class, and the Mac owns this one (2026-09-19): a host that
    FORKS cannot falsify a claim about a host that SPAWNS.** macOS starts
    multiprocessing children with `spawn`; both WSL2 Linux boxes use
    `forkserver`. A spawned child **re-imports the test module** to unpickle
    its target, so a module-level import that the child's `sys.path` cannot
    resolve kills the worker at startup — and the parent sees `EOFError`
    instead of the refusal under test. Hoisting
    `from tests._support import rocm_isa` to module scope in
    `tests/unit/test_rocm_sparse_runtime.py` did exactly that. It passed in
    isolation, passed with all 541 ROCm unit tests together, passed with
    full-directory collection, and **passed every CI lane**; it failed only in
    a complete macOS `tests/unit/` sweep, 1 of 18,493. Keep a helper import
    function-local in any test module whose functions are pickled into a
    worker, and read a full-sweep failure's *captured stderr* — the child's
    traceback is the evidence, and a summary line is not.

    **Third instance (2026-09-16): the EBM row-program chain ran green on every
    NDEBUG driver in the fleet and aborted twice on Tajasarus's assertions-ON
    driver** — `--inline` builds its interface collection over every loaded
    dialect and the LLVM dialect *promises* a `DialectInlinerInterface` that
    `registerAllExtensions` does not provide (`tessera-opt` now calls
    `LLVM::registerInlinerInterface`), and a pass that parses a textual
    skeleton naming `tile.alloc_shared` had not declared the tile dialect in
    `getDependentDialects` ("Loading a dialect (tile) while in a
    multi-threaded execution context"), nor the Tessera dialect its
    `tessera.*` provenance attributes load. All one-line fixes; all invisible
    without that box. (Separately, sm_120 showed the NVVM arena route's
    `math.sqrt` reaches libdevice's *approximate* `__nv_sqrtf` because MLIR
    never sets the precise-sqrt reflect flag, and `convert-gpu-to-nvvm`
    outlaws `llvm.intr.sqrt` — call libdevice's rounding-explicit
    `__nv_fsqrt_rn` when a result must be IEEE; `docs/audit/backend/nvidia/todo.md`.) Run every new pass through Tajasarus before recording
    "passes" (sync `EBM-NATIVE-GPU-2026-09-16`).

    **Separately, still open: `TileToX86Pass` loads `tessera_x86` from inside
    `runOnOperation()`** (`src/transforms/lib/TileToX86Pass.cpp:1045`, a by-name
    `getOrLoadDialect` used to avoid linking the optional backend). MLIR forbids
    loading a dialect during pass execution; on an **assertions-enabled** LLVM
    this is a hard `LLVM ERROR` that fails 12 of the x86 fixtures, and on an
    NDEBUG build (what CI uses) it is silently undefined behavior. CI cannot see
    it. Fixing it means declaring the dialect in `getDependentDialects()`, which
    couples `TesseraPasses` to the optional `TesseraX86IR` — a layering call.
    Status: [`docs/audit/backend/x86/todo.md`](docs/audit/backend/x86/todo.md) P0.

    **`tessera_x86` now exists — x86 complies (built 2026-08-02, W0.10).** It was previously the one backend with no Target IR dialect at all: `TileToX86Pass` lowered Tile IR to 21 `func::CallOp`s into a hand-written C shim, and the Python emitter named a `tessera_x86.func` op no dialect defined. **No carve-out was granted.** The dialect lives at `src/compiler/codegen/tessera_x86_backend/include/TesseraX86/IR/`, is registered in `tessera-opt`, and splits into value-carrying ops (`amx_tile_load`/`amx_tile_zero`/`amx_dpbf16ps`/`amx_dpbusd`/`amx_tile_store` over a real `!tessera_x86.tile` type, so the verifier rejects a tile dot-product whose operands never came from a tile load) and directives (`avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`, `kernel`, `kv_cache_read`, `unsupported`). `abi_call` **models the C-shim boundary instead of hiding it**, so Decision #28's arbiter can tell compiler-generated work from delegated work. Fixtures: `tests/tessera-ir/phase2/x86_target_ir{,_invalid}.mlir` — including a negative case, since a dialect that only ever accepts proves nothing. **Remaining follow-on is `x86vector.*` (AVX-512) lowering only; the AMX half is not optional but closed** — **confirmed 2026-08-30 (was "expected to be superseded"): AMX is a dead end and is not a Tessera target.** It was Intel-only and has been superseded by **ACE (AI Compute Extensions)**, the matrix-instruction spec agreed jointly by AMD and Intel. The AMX ops stay as the IR-level contract without an `amx.*` lowering, and when a matrix lane is next needed here the target is ACE, not AMX. Read every "AMX not applicable (no fleet hardware)" row in `docs/audit/backend/x86/todo.md` as **closed by direction**, not parked pending a purchase — do not scope AMX enablement, benchmarking, or box acquisition. Corollary that has already bitten once: **never gate a test on `hardware_amx` to mean "x86 hardware"**, because it will skip on the only box that can run it (AVX-512 runs on the primary box; no fleet machine has AMX, and none will).

    **Decision #19 is now checked by MLIR, not by substring (W0.9).** `test_target_ir_contract.py` keeps its `in`-assertions as smoke coverage and adds a real parse + dialect-load + verifier run over every emitter and every committed golden. That gate immediately found that **no** Python-emitted Target IR was valid MLIR — undialect-prefixed module attributes, an invented `<dialect>.func` container, ops emitted with signatures their ODS rejects, and five op names (`tessera_rocm.elementwise`, `tessera_rocm.kv_cache_read`, `tessera_rocm.msa_block_sparse`, `tessera_apple.cpu.kv_cache_read`, `tessera_apple.cpu.moe_solver`) that no dialect declared. All fixed. The portable `cpu` reference lane is closed too: it emitted `tessera.cpu.<source-op>`, one name per Graph IR op, which could never be enumerated in ODS — and that name was redundant, since the CPU verifier already requires a `source` attribute. It now emits the single declared `tessera.cpu.reference` node. **No exclusions remain**: every target whose dialect the build compiles (`cpu`, `x86`, `rocm`, `apple_cpu`, `apple_gpu`) passes a real parse + verify; NVIDIA skips only because its dialect is off by default.

20. **`@jit(target=...)` accepts both `GPUTargetProfile` and string aliases.** Valid strings: `"rocm"`, `"apple_cpu"`, `"apple_gpu"`. Strings dispatch through `matmul_pipeline.py` to `tessera-lower-to-{target}`. Do not invent new string aliases without adding the corresponding pipeline.

21. **Unsupported lowering must emit a stable diagnostic.** When a backend cannot lower an op (e.g., KV-cache on a target without it), emit a diagnostic naming the op and the target — never silently no-op or fall through. See the KV-cache → target lowering for the canonical pattern.

21a. **Semantic keys never default.** (Adopted 2026-08-02, W0.8.) An attribute that selects *semantics* fails **closed** on absence — emit a diagnostic and stop; it may never be silently defaulted. An attribute that selects *performance* may fall back, but must say so with a diagnostic. Semantic keys: `manifold`, `algebra`, `math_mode`, `rounding_mode`, `distribution`, `dtype`. Performance keys: tile sizes, stage depth, `auto_batch`, checkpoint budget. Derived from `EBMCanonicalize` defaulting a missing `manifold` to `"euclidean"` — a first-order-correct Euclidean fallback converges and reports a **wrong** result rather than an error. Corollaries: no `operand_types[0]` shape fallback, and no unvalidated `StrAttr` where an `EnumAttr` states the legal set.

22. **Doc surface is broader than IR/runtime surface — check `docs/guides/` and `docs/programming_guide/` before claiming a feature is missing.** APIs like `tessera.debug.check_grad`/`check_determinism`, replay manifests, and `tessera-mlir` compile-artifact mode are documented and largely implemented but easy to overlook in the source tour.

23. **Tessera is a standalone compiler — no PyTorch / JAX / Flax at runtime.** (S0, locked 2026-05-10.) Torch/aten, jax.lax/jax.numpy/flax/orbax/grain, and equivalents are reference vocabularies only. Nothing in `python/tessera/`, the C++ runtime, or any shipped artifact may import them. Same for data/tokenization (`tf.data`, `torch.utils.data`, `tiktoken`, `tokenizers`, `sentencepiece`). The single concession is *file-format compatibility* (e.g., reading SentencePiece protobufs) — the runtime consuming those bytes must be Tessera's own. Treat "the JAX way" / "torch.optim.AdamW" as vocabulary borrowing: reimplement, don't wrap.

24. **`primitive_coverage.py` is the standalone compiler's audit truth, not `op_catalog.py`.** Catalog = runtime/frontend op acceptor; coverage = audit dashboard (what each primitive must prove across 12 axes). Ship a new primitive → update *both*. The registry auto-flips (V/J)VP axes from registered `_VJPS`/`_JVPS`, and rejects duplicate planned entries. The dashboard is drift-gated.

25. **Registry `partial` ≠ compiler-complete.** Coverage is layered: Python reference, frontend, Graph IR, sharding/transpose/batching, backend manifest, runtime, benchmark proof are separate claims. A row can be useful and still `partial`. The generated dashboards are the **primary current-status evidence** — reconcile them against implementation, tests, and exact-device proof when they conflict or look stale; do not copy numeric snapshots into prose unless a drift gate owns the copy. When a sprint says "shipped", read the generated rows to see what is actually proven vs. `planned`/`partial`/`reference`/`artifact_only`/hardware-gated. **Worked case (2026-10-11):** Graph-less rows claimed `lowering_rule: complete` because the registry consulted a rule nothing exercised; they no longer do, and a dialect lowering row now needs emission evidence (`docs/audit/coverage/COVERAGE_AUDIT.md`).

26. **The audit folder is the canonical "what's done / what's open" surface — follow its flow.** `docs/audit/` = one root audit + theme audits + generated dashboards + theme-local archives:
    1. **Start at `docs/audit/MASTER_AUDIT.md`** — single entry point; do not reconstruct status by grepping. **Restructured 2026-09-12:** §1 is seven named programs under the foundation program (sync key `IR-NATIVE-FOUNDATION-1`), not a P0/P1/P2 queue, and it deliberately owns no copied totals — it routes to `generated/compiler_progress.md` first, then `INTEGRATED_COMPILER_PLAN.md#live-queue`. Program numbering is theme, not priority.
    2. **Drill into the theme audit:** `compiler/COMPILER_AUDIT.md`, `backend/BACKEND_AUDIT.md` (+ `backend/{apple,nvidia,rocm,x86}/` per-backend todo queues), `coverage/COVERAGE_AUDIT.md`, `domain/DOMAIN_AUDIT.md`, `roadmap/ROADMAP_AUDIT.md`. For compiler work specifically, `docs/audit/compiler/README.md` states the **authority chain** (generated dashboards > COMPILER_AUDIT > INTEGRATED_COMPILER_PLAN > scoped plans > backend todos) — the integrated plan is the sole cross-domain compiler queue and wins when a scoped plan proposes a different order.
    3. **`docs/audit/generated/` dashboards are the primary count/status evidence** (script/test-owned, drift-gated). Note what the gate does and does not prove: `check_generated_docs.sh` **byte-compares each committed doc against its generator**, so it catches a stale doc, not a wrong generator model. A dashboard can be green and still overstate reality — Decision #24's registry auto-flips a (V/J)VP axis to complete on *registration of a numpy reference*, which is not a test and not device proof. Reconcile against implementation/tests/device evidence when a row looks stale or contradicts what you read in the code. **Never hand-edit generated docs**; regenerate via their CLI + `scripts/check_generated_docs.sh`. Added since 2026-08-30: `bootstrap_prune_gap.md`, `primitive_route_map.md`, `target_ir_membership.md`, plus `autodiff_connection_ledger.md` and `dtype_flow.md` in the authority chain's generated tier.
    **Coverage exception (2026-09-04, owner-directed):** `test_coverage.{csv,md}` are generated evidence, no longer committed snapshots. The required Validate audit lane generates and checks both, then publishes `coverage-evidence-<tested SHA>-<attempt>` with a manifest binding the source commit, source-tree digest, workflow run, and artifact hashes. Use the artifact for the cited revision; a missing or expired artifact is unavailable evidence, never a green status. CI retains artifacts for 90 days; for older revisions, regenerate from that exact checkout and identify it as regenerated evidence. Local regeneration remains `python -m tessera.compiler.generated_docs --write test_coverage`. Static references remain inventory, not execution or device proof.
    4. **`*/archive/` is provenance only** — not the current status surface. Historical checklists and sprint prose remain useful context for *why* something was built; they are not sufficient on their own to establish that it is done.
    When you finish audit-relevant work, update the theme audit (and `MASTER_AUDIT.md` if the all-up picture shifts); let generated dashboards carry the numbers.

26a. **There *is* an LLVM IR → AIR path to Apple GPUs; it is just not an open
    one (researched 2026-07-28, direction not yet chosen).** Mojo compiles
    Mojo → LLVM IR → **AIR bitcode** → `.metallib` via metal-cpp, requiring
    Xcode 16+ and `xcodebuild -downloadComponent MetalToolchain`. AIR *is* LLVM
    bitcode, so third parties can and do emit it. But the upstream
    [LLVM `air64` backend RFC](https://discourse.llvm.org/t/rfc-add-an-apple-metal-air-backend-target/90936)
    (May 2026) is **stalled** on reverse-engineering/legal exposure, no Apple
    participation, and an AI-disclosure policy violation — and AIR itself is
    undocumented, so any AIR emitter is black-box-derived and needs Apple's
    tools to package the container. Do not write "no LLVM path to Apple GPU"
    (the old claim) and do not treat AIR as a supported one.

    **Decision (2026-07-28): a direct AIR emitter is deferred — add the
    interface when a measured need appears.** SPIR-V → SPIRV-Cross → MSL is
    rejected outright (it cannot express `simdgroup_matrix`, so it caps the
    Apple ceiling the arbiter exists to protect). The shipped lane is
    **MSL synthesis + AOT packaging**: `emit/apple_air.py` compiles synthesized
    MSL through `xcrun metal -c` → `.air` → `xcrun metallib` and loads it with
    `newLibraryWithURL:`, entirely on supported tooling. What killed the
    urgency is the measurement (APPLE-AOT-1): AOT already captures the whole
    front-end saving — cold pipeline creation 29.7 ms → 15.2 ms — and the
    ~15.2 ms that remains is AIR → GPU-ISA, which *any* AIR-based path still
    pays. So direct AIR emission would save **the same ~15 ms and no more**.
    Its remaining case is architectural (sharing LLVM lowering with
    CUDA/ROCm/x86), not performance; revisit on that basis, not on speed.

    **Updated 2026-08-30 — the architectural trigger arrived, and it is answered without AIR.** This decision deferred a direct AIR emitter and said to revisit "on that basis" — architectural, i.e. sharing LLVM lowering with CUDA/ROCm/x86 — "not on speed". That architectural need is now live: the Apple GPU Target IR declares only dispatch containers (`msl_kernel`, `mps_matmul`, `dispatch`) and **no machine primitives at all**, while `emit/apple_msl.py` already models `simdgroup_matrix`, `simdgroup_multiply_accumulate` and `threadgroup_barrier` — so Apple's machine vocabulary lives outside the compiler entirely. But the fix is to **up-level the Apple dialect** (Decision #19, amended) so the MLIR pipeline can *express* an Apple kernel, not to emit AIR: NVVM and ROCDL sit *above* LLVM IR too, so the dialect would be wanted even if AIR opened up. That **strengthens this deferral rather than reversing it** — the architectural gap turns out not to be an LLVM gap. The measured case is unchanged: AIR would still save the same ~15 ms and no more.

    **Updated 2026-09-15 — the up-level began.** The Apple dialect now has the
    simdgroup machine primitives with a producer (Decision #19's 2026-09-15
    note), so "the machine vocabulary lives outside the compiler" is partly
    closed. What remains outside is Metal 4 cooperative-tensor `matmul2d`,
    which is the faster lane and the only FP8/FP4 lane; the AIR verdict is
    unchanged by it (an MSL emitter produces that kernel too).

    This is the fast-path pattern the whole fleet converges on — a precompiled
    artifact plus a content-addressed cache — but **do not read Apple as the
    leader here.** Counted 2026-07-28: ROCm's dominant lane is already
    precompiled hsaco built by `tessera-opt` itself (`convert-gpu-to-rocdl` →
    `rocdl-attach-target` → `gpu-module-to-binary`, ~601 references in
    `runtime.py`), with a smaller HIPRTC-at-load WMMA lane; NVIDIA's device code
    is NVRTC-compiled at load with no cubin lane in `runtime.py`. So ROCm is
    *ahead* of Apple on AOT, NVIDIA is closest to Apple's JIT-dominant position,
    and Apple's `.metallib` is one kernel old **and shelled out to `xcrun` from
    Python rather than produced by the compiler** — which is the real
    architectural gap, and the strongest remaining argument for an MLIR → AIR
    path. Every backend has both a JIT and a precompiled capability; an earlier
    claim here that NVIDIA/ROCm "have no JIT lane" was inferred from
    `nvrtc`/`hiprtc` being absent from two Python files and is withdrawn.
    When ROCm or CUDA reach the same AOT-vs-JIT question, reuse
    `benchmarks/apple_gpu/benchmark_aot_vs_jit.py` **including its cache
    control**: measure a never-before-compiled kernel per sample, or you will
    measure the vendor's shader cache instead of your compile strategy.

27. **Ground every Metal / Apple GPU API claim in a real source before declaring it possible or "blocked."** Authoritative sources, in reliability order: **(1) on-machine SDK headers** — `xcrun --show-sdk-path` → `…/System/Library/Frameworks/{Metal,MetalPerformanceShaders,MetalPerformanceShadersGraph,MetalPerformancePrimitives}.framework/Headers/`; **(2) user-provided doc dumps**; **(3) the `apple-metal-docs-urls` memory file**. **WebFetch caveat:** developer.apple.com is a JS-rendered SPA — `WebFetch` returns only the page title, not the API body — so it is NOT a reliable Metal-doc source. Anti-pattern: writing a "blocked / no API path" conclusion from absence of evidence in one source.

28. **The forward compiler direction is the three-tier / measured-arbiter model — leads set the ceiling, the generic framework raises the floor.** (North star, 2026-07-02.) Kernels come from three tiers: **(1)** a generic synthesizer (arch-agnostic region-IR + F4 oracle + synth→compile→cache→launch loop), **(2)** a per-arch codegen plugin (`KernelEmitter`/`TargetPlugin`: MSL / PTX / AMDGCN / C-LLVM), **(3)** hand-tuned kernels. A **measured, accuracy-budgeted arbiter** picks the fastest *in-budget* candidate per `(op, shape-bucket, dtype, target)`. **ROCm and CUDA are the lead performance targets: shared infra must never cap their ceiling** — hand-emitted `wgmma`/`mma.sync`/MFMA/WMMA stay first-class arbiter candidates, displaced only when a compiled kernel is both faster and in accuracy budget. The synthesizer/plugin interface is **symbolic-dim-aware from day one** (`static | bucket | dynamic` policy; first impls bucket-specialize) so dynamic shapes never force an API break. **Reconciled with Decision #31 on 2026-08-30.** #31 allows one production lowering per boundary; this decision keeps three tiers competing for the same op. They do not conflict once the axes are named: **#31 governs lowering *paths* (how IR descends a level), #28 governs implementation *selection* (which kernel runs for one op at one level).** A Tier-3 delegate reached through a declared, verified, arbitrated Target IR op is one lowering path with several measured implementations behind it. Cite #31 against a *second lowering authority*, never against an arbiter candidate — see #31's own banner. Full model: [`docs/audit/compiler/COMPILER_THEORY_OF_OPERATION.md`](docs/audit/compiler/COMPILER_THEORY_OF_OPERATION.md); execution: [`docs/audit/compiler/COMPILER_REFACTOR_PLAN.md`](docs/audit/compiler/COMPILER_REFACTOR_PLAN.md). These are *direction*; MASTER_AUDIT + generated dashboards stay the primary status evidence.

29. **A declaration must have a consumer.** (Adopted 2026-08-02, W0.8.) If the compiler declares metadata — an ODS type or attribute, a `primitive_coverage` axis, a coverage claim — a **named pass or code path must consume it**, or the declaration is deleted. A declaration with no consumer is worse than a missing one: it reads as a closed contract in review and in the dashboards while carrying nothing. **Sequencing corollary for operator expansion (added 2026-08-30).** Decision #19's amendment invites Apple (~12 ops) and x86 (~8) to grow their Target IR. This decision is what keeps that honest: **add each op only when its producer and its consumer land with it.** Landing an op family ahead of the passes that emit and read it manufactures exactly the unconsumed declaration described here — twenty ops that read in review as a closed contract and carry nothing. One op proven end-to-end beats twelve declared. Drift-gated by `tests/unit/test_governance_declarations.py`. Derived from seven independent instances (`manifold` reaching no backend; `MultivectorSpec.grades` ignored by `geometric_product`; a closed `batching_rule` axis whose `vmap` is a Python for-loop; a closed `shape_rule` axis whose inference is a five-case if-chain; nine declared `!tile.*` types alongside 70 `Variadic<AnyType>`; `numeric_policy` with no carrier below Graph IR; `TilingInterface` unused by `fusion_core.py`).

29a. **A declared debt is exempt from deletion, not from being marked.** (Adopted 2026-09-19.) #29 offers two remedies — consume it or delete it — and a third state exists in practice where deleting destroys value: a model that is *built, tested, and recorded as pending wiring*, where the wiring is genuinely wanted. **Worked case:** `rocm_tiling.split_k_required` has a producer, a serializer, a unit test, and `ROCM_PATTERNS_FROM_AMD_ECOSYSTEM.md` naming the wiring as future work. The gfx1201 router-gate shape (M≤16, K=2048, N=256 — 16 tiles on 32 CUs, weight read dominating A by 16×) then showed split-K is genuinely needed, so applying #29's delete remedy would have discarded work about to become load-bearing. This is #31's ordering caveat in #29's clothing: **do not collapse a declaration before the surviving path can carry what it carried.**

    **The same case is why the exemption must stay narrow, because it caused #29's stated harm anyway.** The declaration read as "we model split-K" and cost a session's worth of checking to learn it never runs — and the model that exists is **wrong**: `split_k_required = k > 4096` returns `False` at K=2048, the shape that most needs it, because the real trigger is occupancy (tiles < CUs), not K magnitude. So an unwired model is not merely inert. **It can be wrong, and its wrongness is invisible precisely because nothing runs it** — the one failure mode a live path cannot have. Never cite this exemption to mean an unwired model is harmless.

    **Four conditions, all required.** (1) The declaration is marked **at the site** as unwired, naming the queue item that owns the wiring — a reader must not have to grep to learn it never runs. (2) That owning item exists in a queue with a gate, not in a comment. (3) Its test asserts the model's *behaviour*, not merely that the field is set: an unwired model's only defence against silent wrongness is a test that would fail if the model were wrong. (4) It stays counted in the declaration audit, so the exemption is visible rather than quiet. **Absent any one of these it is an ordinary #29 unconsumed declaration and the remedy is deletion.** This exemption does not touch #29's sequencing corollary: landing an op family ahead of its producer and consumer is still forbidden, because a declared op is a contract offered to callers, where an unwired internal model is not.

30. **Derive, don't ask.** (Adopted 2026-08-02, W0.8.) A pass that needs a program fact — purity, activity, liveness, fusion legality, shape equality, sharding — **queries the analysis layer**; it does not accept the fact syntactically and it does not hand-roll an eighth bespoke walker. New ad-hoc analyses are rejected in review. Told-not-derived facts are wrong at the edges and **fail open** — the canonical scar is the old AST-based `EffectLattice` letting an aliased RNG call pass `@jit(deterministic=True)` (fixed by W2.2, see Decision #5). **The analysis layer now exists:** W2.1's `GraphDataflowAnalysis` (closed 2026-08-11) runs shape/alias product lattices + liveness on MLIR `DataFlowSolver`, derives value-scoped memory dependence from registered effects/resources, and exposes reverse activity, with explicit `invalidate`/`recompute`. Query it. A fact it cannot derive still fails closed (treat unprovable as unsafe), never the permissive answer.

31. **One implementation per boundary.** (Adopted 2026-08-02, W0.8.) Each IR level boundary has exactly **one production lowering**. A second implementation is either (a) a **declared oracle** with a differential test against the production path, or (b) deleted. Same rule for frontends and AD engines. Drift-gated by `tests/unit/test_governance_declarations.py`. **Ordering caveat:** do not collapse a duplication before the surviving path can carry what the deleted one carried — that is the documented way this fails; see the W0→W1→W2→W3 ordering in `INTEGRATED_COMPILER_PLAN.md`.

    **Reconciled with Decision #28 on 2026-08-30 — read the two together or you will delete the arbiter.** #28 keeps three tiers of kernels (synthesized / per-arch emitted / hand-tuned) *deliberately competing* for the same op. Read literally, every Tier-3 candidate is a second implementation this decision says to delete, and the delegation contract (`tessera_nvidia.kernel_call` / `inline_ptx`) sits exactly on the ambiguity. The line:

    > **#31 governs lowering *paths* — how IR descends a level. #28 governs implementation *selection* — which kernel runs for one op at one level.**

    A delegate reached through a **declared, verified, arbitrated Target IR op** is **one** lowering path with several measured implementations behind it, not a duplicate lowering authority. What #31 still forbids is unchanged, and is the thing that actually bites: two ways for IR to get *down a level* — a Python packager emitting target code beside the compiled route, a second frontend, a second AD engine. The test is not "how many kernels exist" but **"how many authorities decide what the next level looks like."** Without this distinction the bootstrap prune has no principled stopping point: #31 could be cited to delete the entire Tier-3 population, which is precisely the ceiling #28 exists to protect. **Measured consumer (2026-09):** `docs/audit/generated/bootstrap_prune_gap.md` enumerates which `package_*` families would lose their only lowering under this decision's ordering caveat — read it before deleting a bootstrap path.

32. **Information loss across a level boundary must be declared.** (Adopted 2026-08-02, W0.8.) A lowering either carries each Decision #15a attribute (`layout`, `numeric_policy`, `distribution`, …) forward, or **records a named reason it dropped it**. A boundary verifier fails on silent loss. Derived from `numeric_policy` vanishing above the MMA — the accumulator contract is stated at Graph IR and no longer exists by the time codegen picks an instruction.

---

## Key Design Contracts

**Region privileges.** Modes: `"read"`, `"write"`, `"reduce_sum"`, `"reduce_max"`, `"reduce_min"`. Two annotated args on overlapping storage where either is `write`, or both are reductions with different ops → `TesseraPrivilegeError` (a `TesseraConstraintError`, code `REGION_PRIVILEGE_CONFLICT`): at decoration for aliasing defaults, at call time before any lowering for aliasing arguments (aliasing of two distinct parameters is only knowable from the bound values). `reduce_*` may safely overlap with `read`. Rule: `PYTHON_API_SPEC.md` §3.

**Domain & distribution** (always separate, Decision #3):
```python
D    = tessera.domain.Rect((B, S, D_model))    # shape only
dist = tessera.dist.Block(mesh_axes=("dp",))   # partition dim-0 over dp axis
X    = tessera.array.from_domain(D, dtype="bf16", distribution=dist)
# X.shard_spec → ShardSpec(partition=(0,), mesh_axes=("dp",)); X.parts("dp") → per-rank slices
```
`Cyclic.parts("dp")` → element `i` on rank `i % dp_size`. Cyclic + Block requires `all_to_all` rebalance (emitted by `distributed_planner.py`).

**FA-4 tile sizes (SM_90).** Default `tile_q=64, tile_kv=64, pipeline_stages=2`, stored as `tessera.tile_q`/`tessera.tile_kv` attrs so the autotuner can sweep them.

**Collective insertion order.** `GPUCollectiveInsertionPass` must run **after** `EffectAnnotationPass` — it reads `tessera.effect = "memory"` on write-region args to find gradient tensors needing `reduce_scatter`.

---

## GPU-Only Tier — Never Implement on CPU

Gate all of these on the target profile's **feature flags**, never on an ISA
ordering — Decision #1's correction: `isa >= SM_90` reads as excluding sm_120,
the live NVIDIA lane, and sm_120 has *neither* `wgmma` nor `tcgen05` while
being newer than sm_90. Each item below names the profiles that actually have it:

- `tessera.schedule.warp` role assignments (FA-4 warp specialization) — sm_90 / sm_100
- `tile.tcgen05.mma` (Blackwell TMEM MMA) — datacenter sm_100 only; the mnemonic is `tcgen05.mma`, not `mma.tcgen05`; the latter spelling came from a parallel `tile` ODS deleted in W0.6 that nothing compiled
- `tile.async_copy` / `tile.wait_async` stage indexing — sm_90 / sm_100 / sm_120 (TMA descriptor lifetimes are now checked by `TileBarrierReuseLegalityPass`; unknown descriptor origins fail closed)
- `tessera.schedule.policy "persistent"` (persistent CTA scheduling) — sm_90+ incl. sm_120
- `tcgen05.mma` PTX inline asm — sm_100 only; sm_120 uses `mma.sync`

(The `tessera.queue.*` tile-queue dialect that used to sit in this list was
deleted 2026-08-10 as dead IR — Decisions #29/#31.)

---

## Working Rules

Tiered per **How to Read This File**. The hard ones are hard *for an agent*
specifically — they are irreversible, or they make a claim someone else acts on.

### Hard — ask first (destructive / not yours)

- **Never delete a branch, rewrite history, force-push, or discard unrelated
  dirty work without explicit approval.** This includes `git branch -d` after a
  merge, `rebase`, `reset --hard`, `commit --amend` on pushed work, and
  `stash`/`clean` over changes you did not make. All of these look cheap from
  inside a single session and are judged with a partial view of what they
  destroy. Ask, and say what you are about to remove.
- **Preserve unrelated dirty work.** If the tree has changes you did not make,
  leave them. Do not stash them to get a clean run; branch from where you are,
  or ask. If you must stash, say so before and restore it after.
- **Keep changes focused.** One concern per PR. Adjacent problems you notice go
  in the PR description or a follow-up, not in the diff.

### Hard — claim integrity

- **Run device work on the box that has the device.** The sandbox has **no CUDA
  and no ROCm**; the Mac has no CUDA and no ROCm either. Route by hardware, not
  by convenience:

  | Need | Box |
  |---|---|
  | ROCm / **gfx1151** (RDNA 3.5), x86 AVX-512 (Zen 5) | **Princess-Luna** (Strix Halo), Ubuntu 26.04 under **WSL2** |
  | ROCm / **gfx1201** (RDNA4, RX 9070 XT), assertions-ON LLVM/MLIR, x86 backend build, x86 AVX-512 (Zen 5 9800X3D) | **Tajasarus**, Ubuntu 26.04 under **WSL2** (added 2026-09-13) |
  | CUDA / **sm_120** (RTX 5070) | **The-Super-Bear** (Threadripper 3970X, Zen 2: **no AVX-512**), Ubuntu 26.04 under **WSL2**. NR2 Pro (RTX 5070 Ti) is dormant since 2026-08-25; its open rows are owed follow-ups, not results |
  | Metal / Apple CPU + GPU (macOS 27, Xcode 27, Metal 4.1) | **Mac** M1 Max |

  Two ROCm boxes means two proof lanes: **gfx1151 and gfx1201 evidence never
  transfers**, the generic `rocm` target name inherits no proof, and the
  recorder still defaults `TESSERA_ROCM_CHIP=gfx1151` — pass
  `TESSERA_ROCM_CHIP=gfx1201` explicitly on Tajasarus or you will run a
  gfx1151 image and label it gfx1201. gfx1201 device tests skip unless
  `TESSERA_GFX1201_DEVICE_PROOF=1`. Neither WSL2 ROCm box exposes `/dev/kfd`.
  Under ROCm 10.0, `rocprofv3` returned no dispatch or counter records there.
  Since 2026-12-13, under 10.2 with the patched librocdxg, it records traces,
  counters and ATT, but only if it loads that librocdxg
  (`ROCM_10_2_WSL2_ROOT_CAUSE.md` §11.4). Absent counters still classify as
  `unverified`, never as a measurement.

  This is a claim-integrity rule, not a convenience one, because of *how* it
  fails. A device test on a host without that device does not usually error —
  it **skips**, or falls through to the `reference_cpu` lane, and the run comes
  back green. Reporting that as evidence asserts a hardware result that was
  never produced. If the hardware is not present, the honest output is "this
  host cannot evaluate these lanes," never a pass.
- **Prove native execution separately from the `reference_cpu` lane.** A
  hardware claim needs exact-device evidence from *that* device. Read Decision
  #19's standing lesson: a host that has the ISA cannot falsify a
  host-portability claim.
- **Record sibling-backend impact without claiming parity.** Noting that a
  change should also help ROCm is useful; asserting it works there without that
  hardware's proof is not. Evidence never transfers between architectures.
- **Never report green over a red lane.** If a gate fails, say so with the
  output, name whether it is pre-existing (prove it — stash and re-run), and fix
  the underlying lane where you can rather than routing around it.

### Defaults — depart with a recorded reason

- **Host-independent work** (docs, pure numpy, Python-only contracts, lit
  fixtures that need no device) may run on whichever box is convenient — but
  **say which host produced the result.** "The tests pass" means different
  things on different boxes, and a suite run where half the lanes cannot be
  evaluated is not the same evidence as a clean run.
- **Explore via the code graph first.** `graphify query` / `codegraph_search`
  before grepping, for anything wider than a single known symbol. Refresh with
  `graphify update .` after edits. Both indexes are local, machine-specific
  caches and must stay out of commits — `graphify-out/` via the root
  `.gitignore`, the CodeGraph database (117 MB) via `.codegraph/.gitignore`.
  `.codegraph/config.json` is tracked on purpose; nothing else under those two
  directories is.
- **Cross-registry changes.** Dtypes, ops, diagnostics, targets, and passes each
  span several registries and contracts. Adding one means updating every
  affected contract *and* its focused drift test — see Decision #24 for the
  primitive case and Decision #29 for why an unconsumed declaration is worse
  than a missing one.
- **Read the backend queues before backend work.** All four:
  `docs/audit/backend/{apple,nvidia,rocm,x86}/todo.md`. Scale how far you read
  to the blast radius of the change.

---

## Testing

```bash
# One-time clone setup: activate committed git hooks (pre-push generated-doc drift gate)
bash scripts/install-git-hooks.sh

# Run the Python flow directly off the Homebrew env (no venv needed — see toolchain below)
python3 -m pytest tests/unit/ -v               # all unit tests
python3 -m pytest tests/unit/test_X.py -v      # single file
python3 -m pytest tests/unit/ -m "not slow"    # default sweep (excludes SuperBench/benchmark)
mypy python/tessera/                            # type check (ratchet baseline: 0)

# MLIR lit tests (requires tessera-opt built). `python3 -m lit` does NOT work —
# lit is a package, not a runnable module. Use the console script, and put the
# matched LLVM bin on PATH or every fixture fails with `FileCheck: not found`.
export PATH=/opt/homebrew/opt/llvm/bin:$PATH
lit tests/tessera-ir/ -v
lit tests/tessera-ir/phase8/ -q                 # one phase

# `lit tests/tessera-ir/` IS NOT THE WHOLE LIT GATE. There is a second suite —
# `src/compiler/codegen/Tessera_ROCM_Backend/test/rocm/`, run through
# `tessera-rocm-opt`, not `tessera-opt`. `check-tessera` does NOT include it
# (that target is IR + Python unit only, and its unit half shells out to system
# python3, which has no pytest).
#
# **Run it locally — CI does not run it at all (lane removed 2026-08-19; too
# heavy for hosted runners; an opt-in host-free `rocm-serialize` lane and a
# ROCm-backend-ON lit build do run in `.github/workflows/validate.yml`, but
# neither executes this suite).** The suite now lives in `scripts/validate.sh`,
# which runs `check-tessera-rocm` when the build tree has the ROCm backend
# configured, and warns loudly when it does not. A ROCm backend fixture
# regression will NOT be caught by any PR check — this suite is that backend's
# only automated fixture coverage: run `ninja -C build check-tessera-rocm` on
# the primary box before pushing ROCm backend work.
ninja -C build check-tessera-ir                  # == lit tests/tessera-ir/
ninja -C build check-tessera-rocm                # the ROCm backend suite

# The remaining lit targets — check-{clifford,ebm,spectral,tessera-collective,
# tessera-performance} — report no tests unless their backends are configured
# ON (see the EBM/Clifford toggles in the build section).

bash scripts/validate.sh                         # CPU validation spine
```

**On the ROCm box, source the toolkit env before pytest — a bare sweep is not a
valid ROCm result.** TheRock installs under `/opt/rocm/core` but exports
`ROCM_PATH` / `PATH` / `LD_LIBRARY_PATH` only from an *interactive* `.bashrc`,
which an `ssh <host> <cmd>`, a CI step, or a bare `pytest` never sources:

```bash
source .venv/bin/activate && source scripts/_rocm_env.sh
PYTHONPATH=python python -m pytest tests/unit/ -q -m "not slow"
```

`scripts/_rocm_env.sh` detects the toolkit by capability (does this root have
`ld.lld`?), respects an already-exported `ROCM_PATH`, and is a **silent no-op on
a host with no ROCm** — it never fabricates a device, so Mac/NVIDIA boxes still
skip those lanes honestly (Decision #26). `scripts/validate.sh` sources it
automatically.

Skipping it produces two failures that look like compiler bugs but are neither
(root-caused 2026-08-23):

| Symptom | Real cause |
|---|---|
| Every compiled ROCm lane fails at hsaco serialization with `error: lld invocation failed` | MLIR's ROCDL `gpu-module-to-binary` finds `ld.lld` through `ROCM_PATH`. Unset ⇒ no linker. This alone accounted for ~1531 of a 1591-failure bare sweep. |
| A concentrated device sweep **segfaults** partway through | `libamdhip64`'s transitive deps (comgr/hsa) resolve via the loader; `ldconfig` on that box knows only a stale ROCm 5, so without `LD_LIBRARY_PATH` they bind against the wrong ROCm. |

**Why a shell script and not a pytest `conftest` hook:** glibc reads
`LD_LIBRARY_PATH` **only at process startup**. A conftest that sets
`os.environ` cannot repair its own already-running process — and re-exec'ing
from inside pytest silently loses the output stream (verified: the run reports
nothing and exits 0). The env must exist *before* the interpreter starts.
The Python side is still defended independently: `runtime.py` and
`compiler/rocm_native.py` pass a detected `ROCM_PATH` to every `tessera-opt`
serializer subprocess, so the *compiled lanes* work even from a bare shell; the
script is what the in-process HIP device tests additionally need.

**The CUDA box has the same trap and the same fix.** Without `/usr/lib/wsl/lib`
on the path a bare Super-Bear sweep reported **454 passed / 395 skipped / exit 0
having executed no GPU work**. Source `scripts/_nvidia_env.sh` before pytest
there; the NVIDIA release gate (`scripts/run_nvidia_release_gate.sh --layer
{cpu,compiler,device,performance}`) flocks so one exact-device proof runs at a
time, and no GitHub runner executes private GPU proofs. On Tajasarus also
`source ~/.config/tessera/env.sh` (recorded in the gfx1201 packets) and set
`TESSERA_ROCM_CHIP=gfx1201` + `TESSERA_GFX1201_DEVICE_PROOF=1`.

**On a ROCm host whose arch lacks a proof, a fail-closed refusal reads as a
skip, not a failure (since 2026-09-17).** The executable pipeline refuses, by
design, any family or ISA contract without exact-device proof on the launch
arch (`rocm_pipeline.promoted_families`). That refusal reaches a test by every
route there is — `res["reason"]`, a raised `ValueError` or
`_RocmCompiledUnavailable`, a `TesseraJitError` wrapper, an LLVM "Cannot
select" one layer below — so `tests/conftest.py`'s report hook converts the
outcome to a skip **only when the text names, or is conditioned on, the host's
own arch** (`tests/_support/rocm_build.refused_for_host_arch`). A refusal about
an arch a test pinned on purpose stays a failure. Before this, a full sweep on
Tajasarus reported ~1500 gfx1151-lane tests as failures; read a gfx1201 sweep's
skip reasons, not just its counts.

**A host that never built a backend skips its tests instead of failing them
(since 2026-10-11, sync `HOST-AWARE-SKIPS-2026-10-11`).** `tests/conftest.py`
converts a failure to a skip only when `tests/_support/backend_absence.py`
matches a known backend-absent message (NVIDIA dialect, ROCm pass, NVIDIA tool)
**and** a probe of the running host confirms that dialect/pass/tool is missing;
fixture setup is covered too. A host that *has* the backend never skips — the
same message there stays a failure. It covers no Apple lane. Read a Mac or
Super-Bear sweep's skip reasons, not just its counts: a skip here means "this
host cannot evaluate the lane" (Hard — claim integrity), never a pass.

Two fleet-wide lit facts: `tests/tessera-ir` fixture counts move weekly (read
the tree, not this file),
and `scripts/check_lit_fleet_union.py` is the gate — every active fixture must
pass in **at least one** fleet lane, since no single box configures every
backend. A per-box count is a lane result, not the suite result.

**Build all targets before pushing, not one.** `ninja -C build tessera-opt`
links `MLIROptLib`'s broad dependency set and will hide a missing link library
that the standalone `tessera-rocm-opt` — which the local ROCm gate builds —
needs. Use `ninja -C build`.

Heavy SuperBench / benchmark-contract tests are marked `slow` and excluded by default.

**lit parses its directive keywords anywhere in a line, not just at the comment
start** (`RUN:`, `XFAIL:`, `REQUIRES:`, `UNSUPPORTED:`, `ALLOW_RETRIES:`,
`END.`, `DEFINE:`, `REDEFINE:`; the regex is unanchored). A `CHECK:` line that
names a diagnostic such as `..._UNSUPPORTED:` is therefore parsed as an
UNSUPPORTED expression and the fixture comes back **UNRESOLVED** (hit
2026-09-15); a stray uppercase `END.` in prose silently ends script parsing and
later RUN lines never execute. Split the token inside FileCheck patterns
(`{{UNSUPPORTED}}:`). `tests/unit/test_lit_fixture_keywords.py` scans every
lit suite for the tokens outside a directive position and fails the fixture.

---

## Local Toolchain

**Core compiler work is driven on the Ubuntu/WSL2 boxes (decided 2026-08-02,
widened 2026-09-13)** — Strix Halo for gfx1151 + x86 AVX-512, **Tajasarus for
gfx1201 and for every MLIR contract claim (it is the assertions-ON LLVM host)**,
Super-Bear for sm_120. The 2026-08-02 wording "the only machine in the fleet
with an executing GPU lane" is history: three boxes execute GPU lanes. The Mac
is retained for Apple-backend work, which cannot be retargeted. Fleet routing
per work item:
[`INTEGRATED_COMPILER_PLAN.md`](docs/audit/compiler/INTEGRATED_COMPILER_PLAN.md) §6a.

### Primary — Ubuntu 26.04 on Strix Halo (x86 + AMD ROCm)

**Migrated to Ubuntu 26.04 LTS 2026-08-29** (was 24.04). `setup_ubuntu.sh` now
*fails* on any other release, so this record and that script must move together
— the earlier mismatch pointed this host at a bootstrap command that exits
immediately.

`AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`, hostname **`Princess-Luna`**, 32
threads, Ubuntu **26.04.1 LTS** under WSL2, reached as
`ssh gstoner@192.168.1.157` (**default port 22**). Repo lives at
**`~/programming/tessera`**. `bash scripts/setup_ubuntu.sh` provisions matched
LLVM/MLIR **23.1** from **apt.llvm.org**, the base build deps, and a
project-local `.venv` — then `source .venv/bin/activate` and
`export PYTHONPATH=python`. CMake LLVM lives at
`/usr/lib/llvm-23/lib/cmake/{llvm,mlir}` (measured 23.1.0, `--assertion-mode`
**OFF**); put `/usr/lib/llvm-23/bin` on `PATH` for `FileCheck` before running
lit. ROCm is now the **ROCm 10 series** (`hipcc --version` reports HIP
**7.17**, ROCm 10.2 since 2026-12-12). **Stock 10.2 does not run kernels under
WSL2 on either AMD box** — its librocdxg is broken
(`docs/audit/backend/rocm/ROCM_10_2_WSL2_ROOT_CAUSE.md`). The fleet runs
`ROCM_PATH=~/rocdxg-up/root102fix`, a symlink copy of `/opt/rocm/core-10.2` with
a source-built librocdxg, built by `scripts/rocdxg/build_librocdxg_wsl.sh` and
set in `~/.config/tessera/env.sh`; an unset `ROCM_PATH` resolves to the broken
stock root. `/opt/rocm` and `/opt/rocm/core` work as
`CMAKE_PREFIX_PATH` for building —
`-DTESSERA_ENABLE_HIP=ON -DTESSERA_BUILD_ROCM_BACKEND=ON
-DCMAKE_PREFIX_PATH=/opt/rocm`.

**`lit` is venv-only on this box**, so a non-interactive configure did not see
it and `check-tessera-rocm` printed "skipping" while exiting 0 — leaving the
ROCm backend's only automated fixture coverage silently unrun. Since
2026-09-27 every lit suite takes its runner from `cmake/TesseraLit.cmake`,
which searches the repo `.venv` from any build dir and selects a candidate only
if `<lit> --version` runs; with no working runner `tests/` fails configure and
the backend check targets fail instead of skipping (configure with
`-DTESSERA_BUILD_TESTS=OFF` when no lit suite is wanted).
`-DTESSERA_LIT=<path>` still picks one explicitly. **The `numpy<2.2` venv cap is no longer
required** (lifted 2026-08-28): numpy ≥2.2 ships PEP 695 `type` statements in
its stubs, which `python_version=3.10` cannot parse — that used to abort the
whole mypy run before any Tessera file was checked. The mypy overrides in
`pyproject.toml` now skip numpy/scipy stubs outright
(`follow_imports = "skip"` **plus** `follow_imports_for_stubs = true`; the
first alone is ignored for `.pyi` files). The 3.10 target is unchanged and the
ratchet is version-independent, so the fleet's three different numpy versions
all typecheck identically. Corollary: `np.ndarray` is an Any-valued *name*
under this config, so `X = np.ndarray` is a variable, not a type alias — annotate
with an explicit `TypeAlias` (see `stdlib/attn_res.py`).

Two WSL specifics that bite: the GPU node is **`/dev/dxg`, not `/dev/kfd`** — do
not test for `/dev/kfd` to decide whether ROCm can execute here; and `rocminfo`
reports `gfx1151` natively. gfx1151 kernel execution is **live on this box**, not
Phase-H gated. **`torch` is not installed** — anything importing it must
`pytest.importorskip`.

CPU note: Zen 5 has **AVX-512 but no AMX** (AMX is Intel-only). Native x86
execution proof on this box means AVX-512; the AMX device lane
(`tests/device/x86/`, `scripts/run_x86_amx_release_gate.sh`) has no hardware in
the current fleet and stays capability-gated.

### ROCm RDNA4 + assertions LLVM — Tajasarus (Ubuntu 26.04 WSL2)

**AMD Ryzen 7 9800X3D (Zen 5, 8 cores / 16 threads, AVX-512 incl. bf16/vnni —
a second x86 AVX-512 proof host beside Princess-Luna; recorded by the owner
2026-09-16), 32 GB DDR5-6000, 2 TB NVMe**, Radeon **RX 9070 XT 16 GB (gfx1201)**,
Ubuntu 26.04.1 LTS under WSL2, **ROCm 10.2 / HIP 7.17** at
`/opt/rocm/core-10.2`, run through the patched-librocdxg root
`~/rocdxg-up/root102fix` (see Princess-Luna above), **assertions-enabled LLVM/MLIR 23.1.1**; also builds
the x86 Target backend. `libffi-dev` is installed (2026-12-12), so `build/` builds `libtessera_jit`
(the MLIR CPU JIT lane); `build-assertions/` still cannot, because the
assertions LLVM prefix ships no `libMLIRExecutionEngine.a`. Commissioned 2026-09-13
(`docs/audit/backend/rocm/todo.md` §`GFX1201-FOUNDATION-2026-09-13`; packets
under `benchmarks/baselines/gfx1201_*`). Reached as
`ssh angstorms@192.168.1.166` (default port 22; mDNS name `tajasarus.local`).
`source ~/.config/tessera/env.sh`
and `scripts/_rocm_env.sh` before pytest; `TESSERA_ROCM_CHIP=gfx1201`. Under
ROCm 10.2 the gfx1036 iGPU is visible as HIP device 0, so `env.sh` also sets
`HIP_VISIBLE_DEVICES=1`, `HCC_AMDGPU_TARGET=gfx1201` (hipcc would otherwise
compile for the iGPU) and `TESSERA_MLIR_OPT` (`_rocm_env.sh` puts ROCm's
bundled AMD `mlir-opt` (24.0.0git) first on `PATH`, and it cannot parse 23.1.1 output).
`rocprofv3` needs both GPUs visible: unset `HIP_VISIBLE_DEVICES` and profile
device 1. Its
`build/` configures `TESSERA_BUILD_X86_BACKEND=ON` (since 2026-09-17; before
that only `build-assertions/` built the x86 backend, and `x86_native` looks in
`build/`, so its Zen 5 lanes reported a missing shared image). A third tree,
`build-assertions-nvidia/`, holds the assertions-ON `tessera-nvidia-opt`.
`docs/audit/backend/rocm/NATIVE_RDNA4_COMMISSIONING.md` still describes this
box as ordered / native-Linux planned — it landed as WSL2; treat that doc as
stale. RDNA4 ISA sections to cite before touching a schedule: §7.12.2 fragment
layout, §7.12.1 WMMA hazards, §11.6.2 load-transpose, §5.6 barriers
(`docs/reference/isa/rdna/`).

### CUDA — The-Super-Bear (Ubuntu 26.04 WSL2)

Threadripper 3970X (**Zen 2, 32 cores / 64 threads, no AVX-512** — x86 proof
stays on the Zen 5 hosts), **128 GB** RAM, **RTX 5070 12 GB GDDR7 (192-bit,
MSI Ventus 3X OC, 2557 MHz boost; sm_120)** — owner-recorded 2026-09-16 —
WSL2 CUDA (toolkit only, `/dev/dxg`, no driver package), reached as `ssh -p 5023 angstorms@192.168.1.39` (alias `ssh
super-bear`). Fleet is on **CUDA 13.5.1 / nvcc
13.5.79 / Windows driver 621.47** (since 2026-12-13), and `compiler/gpu_target.py`
pins **13.5 / PTX ISA 9.5** to match; 13.4 and 13.3 packets are historical. The
driver's JIT is pinned separately from the toolkit: 621.47 implements the CUDA
13.5 driver API and JIT-compiles PTX ≤ 9.5, so the two agree today. Under
610.88 (CUDA 13.3 API, PTX ≤ 9.3, measured 2026-09-17) the driver lagged the
toolkit by one release. PTX that will be driver-JIT'd is stamped
`driver_jit_ptx_isa()`, never the toolkit's ISA — see `gpu_target.py`.
Source `scripts/_nvidia_env.sh` before pytest (see Testing). WSL timings do not
promote: bare-metal calibration is owed on every NVIDIA perf row. **Superseded
2026-09-25 (owner):** WSL is not a blocker — device-clock timing cross-checked
against banded events and host wall, with paired interleaved runs, is an
accepted performance method; bare-metal and profiler counters are diagnostic
extras. The code implements this since 2026-09-26 (sync
`WSL-TIMING-ADMISSION-2026-09-26` in all four backend plans): a kernel-side
clock of the sample's target whose admissible witnesses (never host wall) are
valid and all agree within 5% in the same sample. sm_120 still lacks its
non-profiler kernel-side witness (`%globaltimer`), so CUDA events alone never
qualify; its Nsight activity-window calibration is admitted on WSL2 as a
recorded exception. **Updated 2026-09-26:** the compiler-built `%globaltimer`
marker was validated on this RTX 5070 and admitted for sm_120 (per-window
agreement, windows of at least 1 ms, bound to the validated part; see
`NVIDIA-GLOBALTIMER-MARKER-2026-09-26` in the NVIDIA plan); CUDA events alone
still never qualify, and another cc 12.0 part needs its own validation.

### Apple only — Mac M1 Max (Homebrew, off-venv)

**macOS 27.0 (26A428), Xcode 27.0 (27A266a), Metal compiler 32023.921, MSL 4.1
compiles by default** since 2026-09-14; the SDK27 sysroot is the only one
installed, so `ninja -C build TesseraAppleRuntimeShared` builds against it.
Use for the Apple backend and Apple lit fixtures. Everything needed for build /
lint / typecheck / lit / unit-test is on Homebrew under `/opt/homebrew/bin/`:
`python3` (3.14.6), `ninja`, `cmake`, `pytest`, `mypy`, `ruff`, `black`, `isort`,
`flake8`, `lit`. Run the Python flow directly with `python3 -m …` — no venv.
`numpy`, `scipy`, `transformers`, `ml_dtypes` are under
`/opt/homebrew/lib/python3.14/site-packages/`. `torch` is not installed there
either.

**LLVM/MLIR 23 is Homebrew's `llvm` keg (canonical since 2026-08-28).**
`brew`'s `llvm` formula is the production release and ships MLIR; it moved **23.1.0 → 23.1.1 on 2026-09-20** with a Homebrew upgrade (`lld` and `lit` tracked it). That bump kept the `libLLVM.23.1.dylib` soname, so the existing `build/` kept running and `tessera-opt` reported the new version without a reconfigure — unlike the 2026-08-28 keg *removal*, which stranded four trees. A patch bump inside one soname is the benign case; a prefix that disappears is not, and only the second needs the sweep in the stale-build-tree notes.
point CMake at `/opt/homebrew/opt/llvm/lib/cmake/{llvm,mlir}`, and put
`/opt/homebrew/opt/llvm/bin` on `PATH` for `FileCheck` before running lit. It
is keg-only, so nothing is on `PATH` by default. **It is an NDEBUG build**
(`llvm-config --assertion-mode` → OFF) — see the Decision #19 update: no fleet
box can currently falsify MLIR promise/contract claims. The old manual
assertions-ON install at `/opt/homebrew/llvm-23.1.0-rc1/` (pre-release
`23.1.0git`) was removed 2026-08-28; the recipe to rebuild an assertions
toolchain when needed is preserved in `docs/audit/backend/apple/todo.md`.

**After a Windows update reboot all three WSL2 boxes drop off ssh at once**
(seen 2026-09-15): the Windows hosts come back and still answer mDNS
(`dns-sd -G v4 tajasarus.local` returns within seconds), but WSL2 does not
auto-start, so the sshd inside it and the port forward are down until someone
launches WSL on the box. "Name resolves, ARP entry fresh, ssh times out on
every WSL box, LAN otherwise fine" is that signature, not a network fault and
not evidence about the box's uptime — nothing can be verified remotely until
WSL is up.

`docs/GETTING_STARTED.md` was refreshed 2026-09-15 with the four-box fleet
matrix and the measured pins; this section remains the maintained record and
the two must not drift. **Toolchain versions, one place to look:** CUDA **13.5**
(nvcc 13.5.79, PTX ISA 9.5, driver 621.47; since 2026-12-13) on Super-Bear; **ROCm 10.2 / HIP
7.17** on both AMD boxes (since 2026-12-12; 10.0 / 7.15 before); Homebrew LLVM/MLIR **23.1.1** (NDEBUG) on the Mac,
apt LLVM/MLIR 23.1 on Princess-Luna and Super-Bear, assertions-ON 23.1.1 on
Tajasarus. Any doc or packet that says CUDA 13.3, ROCm 7.14 or ROCm 7.2.4 is
recording the toolchain that produced *that* result at the time, which is
exactly what Decision #11 wants kept; it is not the current fleet.

---

## C++ Build

```bash
# Canonical configure — PRIMARY box (Ubuntu/Strix Halo), x86 + ROCm + solver dialects.
# TESSERA_BUILD_X86_BACKEND is OFF by default and MUST be on here: x86 and ROCm
# share this host, and this is the only fleet configuration that runs both
# fixture families in one `lit` invocation (the 08-12 load-crash hid behind its
# absence — see Decision #19).
cmake -S . -B build -G Ninja \
  -DLLVM_DIR=/usr/lib/llvm-23/lib/cmake/llvm \
  -DMLIR_DIR=/usr/lib/llvm-23/lib/cmake/mlir \
  -DTESSERA_ENABLE_HIP=ON -DTESSERA_BUILD_ROCM_BACKEND=ON \
  -DTESSERA_BUILD_X86_BACKEND=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core
ninja -C build tessera-opt        # 32 threads; ~1-2 min cold

# EBM / Clifford (GA) dialects are OFF by default — enable them or their passes
# and lit fixtures silently do not build. Required for the W0 compiler work.
# Since 2026-09-16 the Clifford backend is also what puts the geometric-algebra
# lane into libtessera_jit (tessera_jit_has_clifford()) and builds
# ts-clifford-opt, which the native GPU route (native_clifford_gpu.py) shells
# out to, and the EBM backend puts the energy lane in (tessera_jit_has_ebm();
# paired autodiff + tessera-ebm-lower-langevin). Every WSL box's `build/`
# (Princess-Luna, Super-Bear, Tajasarus, plus Tajasarus's build-assertions)
# and the Mac configure both ON, so domain fixtures and the GA/EBM lanes are
# fleet-covered, not Mac-only. bf16 JIT tests used to fail on Super-Bear (Zen 2 has
# no AVX512-BF16, so f32->bf16 lowered to an unresolved `__truncsfbf2`
# libcall); fixed 2026-12-15 (X86-ISA-TIER-1 V1): tessera-jit resolves
# __truncsfbf2 / __extendhfsf2 / __truncsfhf2 in-process.
cmake -S . -B build -G Ninja -DTESSERA_BUILD_EBM_BACKEND=ON -DTESSERA_BUILD_CLIFFORD_BACKEND=ON

# Re-verify a C++ pass change end-to-end: rebuild → lit fixture + FileCheck → drift test
export PATH=/usr/lib/llvm-23/bin:$PATH
ninja -C build tessera-opt
./build/tools/tessera-opt/tessera-opt tests/tessera-ir/phase8/ga_ebm_graph_ops.mlir \
  --allow-unregistered-dialect | FileCheck tests/tessera-ir/phase8/ga_ebm_graph_ops.mlir

# Mac — LLVM/MLIR 23 lives under Homebrew there. `TESSERA_BUILD_X86_BACKEND=ON`
# is safe here as of 2026-08-28 and is worth enabling: `src/CMakeLists.txt`
# builds the hardware-free `tessera_x86` Target IR dialect but skips the native
# AVX-512/AMX kernel subdirectory on a non-x86 host (they are `immintrin.h`
# intrinsics and cannot compile for arm64). Without the toggle the 11 phase2
# x86 fixtures fail as "tessera_x86 Target IR is unavailable"; with it the Mac
# lane passes every fixture it can configure (count lives in the tree;
# the suite result is the fleet union, `scripts/check_lit_fleet_union.py`). Per Decision #19's standing lesson this Mac — the only
# fleet host WITHOUT AVX-512 — is the only one whose green result on those
# fixtures is evidence of host portability.
cmake -S . -B build -G Ninja \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DTESSERA_CPU_ONLY=ON -DTESSERA_BUILD_APPLE_BACKEND=ON \
  -DTESSERA_BUILD_X86_BACKEND=ON

# Other backend toggles (additive)
cmake .. -DTESSERA_ENABLE_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda   # CUDA

# Benchmarks (stable JSON schema, Decision #12)
python3 benchmarks/run_all.py --backends x86 --output tessera_benchmarks.json
```

### Canonical lowering pipelines (in `tessera-opt`)

| Pipeline | Target |
|----------|--------|
| `tessera-lower-to-x86` | x86 AMX/AVX512 (Phase 2) |
| `tessera-lower-to-gpu` | NVIDIA SM_90+ WGMMA/TMA (Phase 3); `tessera-nvidia-pipeline-{sm90,sm100,sm120}` variants |
| `tessera-lower-to-nvidia-sm{90,100,120}` | Per-arch NVIDIA pipelines the sm_120 fixtures actually use (`compiler/pipeline_registry.py`) |
| `tessera-lower-to-rocm` | AMD ROCm MFMA |
| `tessera-lower-to-apple_cpu[-runtime]` | Apple CPU (Accelerate artifact / cblas_sgemm runtime) |
| `tessera-lower-to-apple_gpu[-runtime]` | Apple GPU (Metal artifact / MPS + MSL + MPSGraph runtime; longest-fusion-first ordering). Since 2026-09-15 the Tile pipeline lowers 8/4-bit-storage GEMMs to the Metal 4 `matmul2d` view call (`tessera-apple-canonical-gemm-matmul2d=admit=lowp`); f16/bf16 GEMMs keep the simdgroup incumbent — measured, see the E2E-REAL-6 log |

---

## Key Reference Files

| What you need | Where |
|---------------|-------|
| **START HERE — status + open-work queue** | `docs/audit/MASTER_AUDIT.md` (+ theme audits; `docs/audit/README.md` for the map) |
| **Foundation program (2026-09) + MLIR/LLVM foundation survey** — owner of E2E-REAL-6/6F and the F0–F5 cuts | `docs/audit/compiler/INTEGRATED_COMPILER_PLAN.md#foundation-program`, `docs/audit/compiler/MLIR_NATIVE_FOUNDATION_SURVEY.md` |
| **Sibling instruction file** (Codex-facing; drift gates, plan lifecycle, cross-backend protocol) | `AGENTS.md` |
| **Forward compiler direction (north star)** — three-tier/arbiter model + coordination (Decision #28) | `docs/audit/compiler/COMPILER_THEORY_OF_OPERATION.md` (read first) + `COMPILER_REFACTOR_PLAN.md` + reassessed `OPTIMIZING_COMPILER_PLAN.md` |
| **Compiler map + authority chain** — which doc wins when plans disagree (dashboards > COMPILER_AUDIT > INTEGRATED_COMPILER_PLAN > scoped plans > backend todos) | `docs/audit/compiler/README.md` (routes all scoped plans, incl. `GAME_THEORY_PLAN.md`, `compiler_enhancement.md` (CAKE), `FORGE_ASSESSMENT.md`, `W1_1_TYPING_DESIGN.md`, `AUTODIFF_EXECUTION_PLAN.md`, `native_public_jvp_integration_plan.md`; the Workstream C handoff is archived under `compiler/archive/`) |
| **Generated dashboards** (primary count/status evidence — never hand-edit) | `docs/audit/generated/` |
| Authoritative API naming | `docs/CANONICAL_API.md` |
| Canonical tensor attributes & dtypes | `docs/reference/tessera_tensor_attributes.md` |
| Backend architecture + kernel guides | `docs/backends/` (Apple, x86, ROCm, NVIDIA) |
| **RDNA ISA data archive** (does-this-op-exist-on-my-target truth before emitting) | `docs/reference/isa/rdna/` — structured, regenerable extraction of AMD's RDNA3 / RDNA3.5 / RDNA4 ISA guides + Micro Engine Scheduler. Per-version instruction DB (`<ver>/instructions.json`: opcodes, pseudocode), microcode encoding bit-fields (`encodings.json`), and a cross-version opcode matrix (`cross_version/instruction_matrix.{json,md}`). **gfx1151 = RDNA3.5: WMMA F16/BF16/IU8/IU4, NO FP8/BF8 WMMA (those + sparse SWMMAC are RDNA4-only).** JSON = machine truth, MD = mirror; regenerate via `tools/build_archive.py` (no network). MES scheduler write-up at `mes/SCHEDULER_OVERVIEW.md`. Sibling index: `docs/reference/isa/PRIMARY_SOURCES{,_INDEX}.md` — AMD primary-source assessment incl. CDNA 5 (assessed only, no extracted `cdna/` archive). |
| Graph IR ops / canonicalizations | `src/compiler/ir/TesseraOps.td`, `src/transforms/lib/CanonicalizeTesseraIR.cpp` |
| Schedule IR / FA-4 Tile IR ODS | `src/compiler/programming_model/ir/schedule/ScheduleMeshPipelineOps.td`, `src/compiler/tile_opt_fa4/include/tessera/Dialect/Attn/` |
| Runtime C ABI header | `src/runtime/include/tessera/tessera_runtime.h` |
| IR specs (23 files incl. AUTODIFF_SPEC) | `docs/spec/` |
| User guides + 11-chapter programming guide | `docs/guides/`, `docs/programming_guide/` (check before claiming a feature is missing — Decision #22) |
| Standalone primitive coverage registry / dashboard | `python/tessera/compiler/primitive_coverage.py` / `docs/audit/standalone_primitive_coverage.md` |
| Evaluator program plan | `docs/audit/compiler/EVALUATOR_PLAN.md` §9.5 |
| Target IR contract test | `tests/unit/test_target_ir_contract.py`, `tests/tessera-ir/phase8/target_ir_contracts.mlir` |
| Examples / style guide / structure | `examples/`, `tessera_style_guide.md`, `PROJECT_STRUCTURE.md`, `src/INDEX.md` |

---

## Archive — Do Not Build

`src/archive/` and `docs/archive/` are excluded from all build targets. Do not
add build targets for archived material. New work lands in canonical `src/`
folders only. The verbose pre-2026-06 narrative of this file (full sprint
changelog) is preserved at
`docs/audit/roadmap/archive/CLAUDE_MD_FULL_2026-06-13.md`.

---

## AGENTS.md — sibling instruction file

`AGENTS.md` (identical to `agents.md`) is the Codex-facing instruction file.
It is authoritative for four things this file only summarizes, and the two
files are read together:

- **Registry and lifecycle drift gates.** Every new dtype, op, diagnostic
  code, target, pass, or audit-plan state is a cross-registry change with a
  named focused test: diagnostics → `diagnostic_codes.py` +
  `test_diagnostic_code_registry.py` / `test_pass_metadata.py`; dtypes →
  `dtype.py` + `test_canonical_dtype.py` /
  `test_tensor_attributes_dtype_audit.py`; ops → op catalog + runtime registry
  + `test_operator_registry_foundation.py`; plans → `audit_role: plan` may
  only be `open` / `landing` / `closed`, a `closed` plan moves to the theme's
  `archive/`, `test_audit_docs.py` gates it. Run the focused gate before the
  broad lanes; `validate-required` is a fan-in — fix the failing lane, never
  the gate.
- **Cross-backend coordination.** Read all four backend todos before backend
  work, name the owning item ID, and record the sibling outcome per backend
  (follow-up required / parity validated / not applicable with a reason)
  under a shared synchronization key — this is what the `APPLE-METAL41-…`,
  `IR-NATIVE-FOUNDATION-1`, `GFX1201-FOUNDATION-…` keys in the todos are.
- **Host execution.** AGENTS.md says all tests and all git/GitHub operations
  run in **host WSL, never the Codex sandbox**. Read that as the WSL-box
  statement of this file's claim-integrity rule: the Mac is the Apple host
  (Metal cannot run on WSL), and the Claude Code analog is "run device work
  unsandboxed and say so". Neither file permits reporting a sandbox or
  device-less run as project validation.
- **RDNA ISA archive** and **graphify** rules are duplicated verbatim in both
  files; when editing one, edit the other.

## graphify

This project has a knowledge graph at `graphify-out/`.

- For codebase questions, run `graphify query "<question>"` when `graphify-out/graph.json` exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts.
- If `graphify-out/wiki/index.md` exists, use it for broad navigation.
- Read `graphify-out/GRAPH_REPORT.md` only for broad architecture review.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
