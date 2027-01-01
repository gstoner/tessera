---
status: Normative
classification: Normative
last_updated: 2027-01-01
---

# Tessera Compiler Reference
**Status:** Normative - grounded in `src/`, `python/tessera/`, and `tests/`  
**Audience:** compiler engineers, pass authors, and documentation maintainers

This is the first document to read when working on compiler structure. It
defines canonical IR layer names, maps active pass and backend locations, and
records status using the labels in `docs/README.md`.

**Verification (2027-01-01).** Every path, pass name, pipeline name, target
alias and op list in this document was re-read against the tree at that date.
What this document does **not** carry is per-device execution status: it names
which backends have a hardware-runtime lane, but *which ops, dtypes and shapes*
execute natively on *which device* is owned by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26). Where the two disagree, the matrix wins, and a device claim
here never transfers to a sibling architecture (gfx1151 and gfx1201 are
separate proof lanes; sm_120 proof is the RTX 5070 only).

---

## 1. IR Stack

Use the full names: Graph IR, Schedule IR, Tile IR, and Target IR.

```text
Python API + textual DSL frontend
(@tessera.jit, module/func/kernel syntax, Region[...], tessera.domain)
     |
     v  [python/tessera/compiler/trace.py (tracer capture), graph_ir.py, frontend/parser.py]
Graph IR    (tessera.* ops, effects, shape/dtype/layout metadata, diagnostics)
     |
     v  [python/tessera/compiler/schedule_ir.py; C++ `tessera-graph-to-schedule` (PMPasses.cpp)]
Schedule IR (schedule.mesh.*, pipeline regions, stages, tiling structure)
     |
     v  [python/tessera/compiler/tile_ir.py; C++ `tessera-schedule-to-tile` (PMPasses.cpp), TileIRLoweringPass]
Tile IR     (tile.*, tessera_attn.* FA-4 ops; async ordering is SSA token lineage)
     |
     v  [per-backend lowering pipelines in src/compiler/codegen/*; python/tessera/compiler/target_ir.py]
Target IR   (tessera_x86, tessera_nvidia, tessera_rocm, tessera_apple, tessera.cpu.reference)
```

`tessera.queue.*` no longer exists at any layer: the MLIR dialect was deleted
2026-08-10 (Decisions #29/#31), and the Python Tile IR verifier now rejects any
`tessera.queue.*` op with `TILE_IR_LEGACY_QUEUE`.

| Layer | Primary active files | Status |
|-------|----------------------|--------|
| Graph IR | `python/tessera/compiler/trace.py`, `python/tessera/compiler/graph_ir.py`, `python/tessera/compiler/frontend/parser.py`, `src/compiler/ir/TesseraOps.td`, `src/compiler/ir/TesseraTiling.cpp` | implemented; Matmul TilingInterface conservative path implemented; Conv2D interface scaffolded (iteration domain and result-tile position are real, `getTiledImplementation` returns `failure()`) |
| Schedule IR | `python/tessera/compiler/schedule_ir.py`, `src/compiler/programming_model/ir/ScheduleDialect.cpp`, `src/compiler/programming_model/lib/PMPasses.cpp` | implemented / lit-testable |
| Tile IR | `python/tessera/compiler/tile_ir.py`, `src/compiler/tile_opt_fa4/`, `src/transforms/lib/TileIRLoweringPass.cpp`, `src/compiler/programming_model/lib/PMPasses.cpp` | implemented / lit-testable |
| Target IR | `src/compiler/codegen/`, `python/tessera/compiler/target_ir.py`, `python/tessera/compiler/matmul_pipeline.py` | implemented / lit-testable for CPU/x86/NVIDIA/Apple/ROCm; hardware-runtime lanes exist for CPU (MLIR/LLVM JIT), x86 AVX-512, Apple CPU/GPU, ROCm gfx1151 and gfx1201, and NVIDIA sm_120 — per-op coverage in the execution matrix |

---

## 2. Named Pipelines And Target Paths

Pipelines are registered in C++ and listed for Python by
`python/tessera/compiler/pipeline_registry.py`. `tessera-opt --help` is the
authoritative list for a given build, since a backend that is configured OFF
registers none of its pipelines.

| Pipeline or target path | Registered in | Coverage | Status |
|-------------------------|---------------|----------|--------|
| `tessera-lower-to-x86` | `src/transforms/lib/Passes.cpp` (pass body `src/transforms/lib/TileToX86Pass.cpp`) | `tests/tessera-ir/phase2/`, `tests/unit/test_lowering_chain.py` | implemented / hardware-runtime on AVX-512 hosts (AMX is a retired target: the AMX ops stay as IR contract only) |
| `tessera-lower-to-gpu` (NVIDIA SM90 WGMMA/TMA) | `src/transforms/lib/Passes.cpp` (with `src/compiler/tile_opt_fa4/`) | `tests/tessera-ir/phase3/`, GPU target unit tests | implemented / lit-testable (no sm_90 hardware in the fleet) |
| `tessera-lower-to-nvidia`, `tessera-lower-to-hopper`, `tessera-lower-to-blackwell`, `tessera-lower-to-nvidia-sm{90,100,120}`, `tessera-nvidia-pipeline-sm{90,100,120}` | `src/compiler/codegen/tessera_gpu_backend_NVIDIA/lib/Conversion/NVIDIALowering.cpp` | `tests/tessera-ir/phase3/`, NVIDIA unit and device tests | implemented / lit-testable; sm_90 and datacenter sm_100 are hardware-gated |
| NVIDIA sm_120 (consumer Blackwell) native lane | `tessera-graph-to-schedule` → `tessera-schedule-to-tile` → `tessera-lower-to-nvidia-sm120`; PTX launch through `src/compiler/codegen/tessera_gpu_backend_NVIDIA/runtime/cuda/tessera_nvidia_ptx_launch.cpp`; hand-emitted `mma.sync` candidates via `python/tessera/compiler/ptx_emit.py` and `emit/nvidia_cuda.py` | `nvidia_sm120` rows of the execution matrix; NVIDIA device tests on the RTX 5070 | implemented / hardware-runtime on sm_120 (`mma.sync`; sm_120 has neither `wgmma` nor `tcgen05`) |
| `tessera-lower-to-rocm` | `src/compiler/codegen/Tessera_ROCM_Backend/lib/Conversion/Passes.cpp` | `ninja -C build check-tessera-rocm` (not in CI), target-contract tests, `tests/unit/test_rocm_*_compiled.py` | implemented / lit-testable / hardware-runtime via HIP on gfx1151 (RDNA3.5) and gfx1201 (RDNA4) — WMMA, never MFMA; each arch carries its own proof |
| `tessera-lower-to-apple_cpu` / `-full` / `-runtime` | `src/compiler/codegen/Tessera_Apple_Backend/lib/Target/Apple/Passes.cpp` | `tests/unit/test_target_ir.py`, `tests/tessera-ir/phase8/apple_cpu_lowering.mlir`, Apple CPU runtime tests | implemented / lit-testable / hardware-runtime via Accelerate + BNNS |
| `tessera-lower-to-apple_gpu` / `-full` / `-runtime` | `src/compiler/codegen/Tessera_Apple_Backend/lib/Target/Apple/Passes.cpp`; packaged-kernel surface in `python/tessera/apple_mlpkg.py`, `python/tessera/compiler/apple_packaged_manifest.py` | `tests/unit/test_target_ir.py`, `tests/tessera-ir/phase8/apple_gpu_lowering.mlir`, Apple GPU runtime and packaged-ML tests | implemented / lit-testable / hardware-runtime on capable Darwin hosts |
| Solver and resilience pipelines | `src/solvers/` | solver unit tests under `tests/unit/`, `tests/tessera-ir/phase5/` | implemented / lit-testable |
| Neighbor/halo/stencil passes | `src/compiler/tessera_neighbors/` | `tests/unit/test_neighbors_dialect.py`, `tests/tessera-ir/phase7/` | implemented / lit-testable |

Native execution support is separate from target artifact generation. The
Python lowering path uses object-backed Graph IR, Schedule IR, Tile IR, and
Target IR layers with verifier checks before emitting inspectable artifacts.
Non-CPU native execution should only be called hardware-runtime when the
execution matrix has an exact-device row for it.

Apple packaged kernels are a separate Apple GPU execution surface: the compiler
records `BackendKernelEntry(status="packaged")` plus an
`AppleKernelBindingSpec` made of `AppleTensorBindingSpec` rows, then the runtime
loads the `.mtlpackage`, extracts reflection, and validates the ABI before
dispatch. The fixture-backed manifest proves the lifecycle; production packaged
kernels are tracked separately in
`python/tessera/compiler/apple_packaged_manifest.py`.

### Production MLIR/LLVM JIT lane (`tessera_jit`) — the executed CPU path

The **production compiler track** is a real MLIR→LLVM **JIT execution** lane on
CPU (`tools/tessera-jit/tessera_jit.cpp`): `tessera.*` ops lower through
`linalg` → standard MLIR dialects → LLVM IR → an ORC JIT, and the compiled
function is invoked over the runtime's compiled-function C ABI
(`tessera_jit_invoke`, see [`RUNTIME_ABI_SPEC.md`](RUNTIME_ABI_SPEC.md) §12).
This is genuine codegen-and-run, oracle-tested against numpy — not a numpy
reference.

`@tessera.jit(target="cpu")` translates the executed `GraphIRModule` op-list
into a whole-graph `GraphFn` and runs it through `tessera_jit` *before* the
numpy reference interpreter (`JitFn._try_tessera_jit_call` in
`python/tessera/compiler/jit.py`). Anything outside the covered set / dtype /
rank falls back to numpy (a fallback handles "couldn't run", never "ran
wrong"; `TESSERA_DISABLE_CPU_JIT` is the kill-switch). Since 2026-10-23 a body
call the front end dropped does not execute a truncated graph: the original
function runs and `FallbackReason.FRONTEND_UNLOWERED_CALL` is recorded, raising
under `native_required=True`. Because the executed path runs compiled IR, the
C++ Graph-IR folders/canonicalizers (`canonicalize` + `cse` before
`TesseraToLinalg`) reach execution.

Covered op-list set (`_JIT_GRAPH_OPS` in `python/tessera/_jit_boundary.py`):
`matmul`/`gemm` (±transpose, f32 accumulate), `add/sub/mul/div`,
`relu/sigmoid/tanh/silu/gelu`, `softmax`, `rmsnorm`, `layer_norm`,
`transpose`, `select`, `masked_fill`, and `target_verify`. The `GraphFn`
builder itself additionally exposes `bmm` and structured control flow
(`for_loop`, `cond`, `while_loop`, `scan`), which are reached through their own
entry points, not through this op-list bridge; reductions are not in the
bridge's set. Whole multi-op functions compile as one unit so intermediates
never cross the boundary, with a compilation cache keyed on MLIR text. Dtypes:
**f32** (native), **f16** (native NEON on ARMv8.2-A), **bf16** (correct,
f32-emulated on hosts without native bf16), and **f64** (the exact-precision
lane for gradient-checking — accumulates in f64 throughout). An opt-in
`linalg→vector` tiling+vectorization lane (`TESSERA_JIT_VECTORIZE`, dims ≤
`TESSERA_JIT_VECTORIZE_MAXDIM`, default 2048) register-tiles the matmul.

Source of truth and roadmap:
[`../audit/compiler/COMPILER_AUDIT.md`](../audit/compiler/COMPILER_AUDIT.md)
and [`PRODUCTION_COMPILER_PLAN.md`](PRODUCTION_COMPILER_PLAN.md) (Ratified);
tests under `tests/unit/test_production_jit_*.py` and
`tests/unit/test_native_cpu_jit.py`.

---

## 3. Core Pass Registry

| Pass or component | Active file(s) | Purpose | Status |
|-------------------|----------------|---------|--------|
| `CanonicalizeTesseraIR` | `src/transforms/lib/CanonicalizeTesseraIR.cpp` | Graph IR simplification and fusion | implemented |
| `VerifyTesseraIR` | `src/transforms/lib/VerifyTesseraIR.cpp` | Graph IR verification | implemented |
| `EffectAnnotationPass` | `src/transforms/lib/EffectAnnotationPass.cpp` | Infer and validate `tessera.effect` attrs | implemented |
| `DistributionLoweringPass` | `src/transforms/lib/DistributionLoweringPass.cpp` | Lower shard attrs into schedule mesh structure | implemented |
| `tessera-graph-to-schedule` / `tessera-schedule-to-tile` | `src/compiler/programming_model/lib/PMPasses.cpp` | Native Graph→Schedule→Tile lowering for the scheduled-contract families (replay of the original Graph is mandatory and fails closed) | implemented / lit-testable; hardware-runtime through the backend pipelines above |
| `TilingPass` | `src/transforms/lib/TilingPass.cpp` | Lower static matmul into tiled loop structure | implemented |
| `TileToX86Pass` | `src/transforms/lib/TileToX86Pass.cpp` | Lower supported tiled ops to x86 C ABI calls, each marked by a `tessera_x86.abi_call` Target IR op | implemented (loads `tessera_x86` from inside `runOnOperation()` — open P0 in `docs/audit/backend/x86/todo.md`) |
| `TileIRLoweringPass` | `src/transforms/lib/TileIRLoweringPass.cpp` | Lower schedule bodies into Tile IR and FA-4 ops | implemented / lit-testable |
| `WarpSpecializationPass` | `src/compiler/tile_opt_fa4/lib/WarpSpecializationPass.cpp` | Producer/consumer warp roles synchronized via `!tile.pipeline_state` + `!tile.async_token` SSA | implemented / lit-testable |
| `AsyncCopyLoweringPass` | `src/compiler/tile_opt_fa4/lib/AsyncCopyLoweringPass.cpp` | Lower async copies to TMA or cp.async-style artifacts | implemented / lit-testable |
| NVIDIA WGMMA/TMA/FA emitter passes | `src/compiler/codegen/tessera_gpu_backend_NVIDIA/` | NVIDIA Target IR lowering contracts | implemented / lit-testable |
| `GPUCollectiveInsertionPass` | `src/transforms/lib/GPUCollectiveInsertionPass.cpp` | Insert collective communication structure (runs after `EffectAnnotationPass`) | implemented / scaffolded |
| `PipelineStageInsertionPass` | `src/transforms/lib/PipelineStageInsertionPass.cpp` | Insert pipeline stage structure | implemented / scaffolded |
| Runtime diagnostics | `src/compiler/diagnostics/ErrorReporter.cpp`, `src/compiler/diagnostics/ShapeInferencePass.cpp`, `python/tessera/diagnostics.py` | Error reporting and shape diagnostics | implemented |

TilingInterface support is intentionally classified separately from the
`TilingPass`: `TilingPass` is implemented/lit-testable for the supported static
matmul lowering path. `src/compiler/ir/TesseraTiling.cpp` provides a
conservative ranked-tensor Matmul TilingInterface path, while Conv2D interface
tiling remains scaffolded (`getTiledImplementation` returns `failure()` until
stride/pad-aware window reconstruction lands) and must not be treated as
complete interface coverage.

---

## 4. Phase And Status Map

| Phase | Current status | Active source and tests |
|-------|----------------|-------------------------|
| Phase 1 | implemented | Python frontend, Graph IR, constraints, effects, distributed shape APIs; `tests/unit/test_constraints.py`, `test_effects.py`, `test_graph_ir.py` |
| Phase 2 | implemented | x86/CPU lowering spine; `src/transforms/`, `tests/tessera-ir/phase2/` |
| Phase 3 | implemented / lit-testable; sm_120 hardware-runtime | NVIDIA SM90+ target artifacts (lit-testable), FA-4 Attn dialect; the sm_120 lane additionally executes on consumer Blackwell hardware; `tests/tessera-ir/phase3/` |
| Phase 4 | implemented / scaffolded / lit-testable | collectives, cyclic distribution, distributed planners; `tests/tessera-ir/phase4/`, distributed unit tests |
| Phase 5 | implemented / lit-testable | checkpointing, optimizer shard, Bayesian/autotune foundations, sparse/RNG/solver passes; `src/solvers/`, `tests/tessera-ir/phase5/` |
| Phase 6 | mock-runtime / hardware-runtime where C runtime is built | runtime C ABI, Python runtime wrapper, diagnostics, benchmark smoke; `src/runtime/`, `python/tessera/runtime.py`, `tests/tessera-ir/phase6/` |
| Phase 7 | implemented / lit-testable | neighbors dialect and halo/stencil passes; `src/compiler/tessera_neighbors/`, `tests/tessera-ir/phase7/` |
| Phase 8 | implemented / lit-testable; Apple + ROCm gfx1151/gfx1201 hardware-runtime | toolchain-free, contract-carrying Target IR and Apple/ROCm contracts; `python/tessera/compiler/target_ir.py`, `tests/unit/test_target_ir.py`, `tests/unit/test_rocm_*_compiled.py`, `tests/tessera-ir/phase8/`, `src/compiler/codegen/` |

Later lit suites (`tests/tessera-ir/phase_f2/`, `phase_f4/`, `phase_f5/`,
`control_flow/`, `pipelines/`, …) belong to the foundation program; count
fixtures from the tree, not from prose.

---

## 5. Target Selection

`@tessera.jit(target=...)` accepts `None`, `GPUTargetProfile`, and string target
aliases. Normalization is `normalize_target` in
`python/tessera/compiler/capabilities.py` (`matmul_pipeline.normalize_target_kind`
delegates to it); the alias list of each entry in `TARGET_CAPABILITIES` is
authoritative, and an unknown string raises `ValueError`. Common aliases:

| Input | Normalized target | Status |
|-------|-------------------|--------|
| `None`, `"cpu"`, `"x86_64"` | `cpu` | implemented / hardware-runtime via the `tessera_jit` MLIR→LLVM lane for the covered op set (numpy fallback otherwise) |
| `"x86"` | `x86` | native host lane, kept distinct from `cpu` so exact-target rows cannot inherit reference execution |
| `"cuda"`, `"nvidia"`, `"gpu"`, `"sm90"`, `"hopper"` | `nvidia_sm90` | implemented / lit-testable (hardware-gated) |
| `GPUTargetProfile(ISA.SM_80)`, `"sm80"` | `nvidia_sm80` | artifact target |
| `GPUTargetProfile(ISA.SM_90)` | `nvidia_sm90` | implemented / lit-testable |
| `GPUTargetProfile(ISA.SM_100)`, `"sm100"`, `"blackwell"` | `nvidia_sm100` | artifact target (hardware-gated) |
| `GPUTargetProfile(ISA.SM_120)`, `"sm120"`, `"rtx50"` | `nvidia_sm120` | implemented / hardware-runtime on sm_120 |
| `"rocm"`, `"amd"`, `"hip"` | `rocm` | implemented / lit-testable / hardware-runtime via HIP; the generic name inherits no per-arch proof |
| `"gfx1151"`, `"rdna35"` | `rocm_gfx1151` | per-arch target; native ops listed in its capability entry and the execution matrix |
| `"gfx1201"`, `"rx9070xt"` | `rocm_gfx1201` | per-arch target; native ops listed in its capability entry and the execution matrix |
| `"gfx1100"`, `"gfx1200"`, `"gfx90a"`, `"gfx942"`, `"gfx950"`, `"gfx1250"` | `rocm_<arch>` | artifact targets (no fleet hardware) |
| `"apple_cpu"`, `"macos_cpu"`, `"m_series_cpu"` | `apple_cpu` | implemented / lit-testable / hardware-runtime via Accelerate + BNNS where available |
| `"apple_gpu"`, `"apple"`, `"mac"` | `apple_gpu` | implemented / lit-testable / hardware-runtime on capable Darwin hosts; packaged `.mtlpackage` execution is capability-gated |

---

## 6. Architecture Decisions

These decisions are closed unless a new normative spec supersedes them; the
full, amended set lives in the root `CLAUDE.md`.

1. The Python frontend is permanent. MLIR/C++ handles performance-critical
   lowering.
2. **Corrected 2027-01-01.** This read "Tessera uses static compiler analysis,
   not a tracing JIT tier," which is no longer true of capture: for ordinary
   concrete tensor calls `@jit` captures by abstract-interpretation tracing
   (`python/tessera/compiler/trace.py`, `JitFn._establish_tracer_authority`),
   and the tracer is becoming the one compiler authority (E2E-REAL-6). What
   survives is that Tessera is not a runtime-tracing JIT *tier*: tracing runs
   the function once on abstract values to build Graph IR, which then goes
   through the static IR stack. The AST `_OpExtractor` remains as a legacy
   candidate until differential execution retires it, and effects come from a
   call-site scan (`compiler/effect_scan.py`), not from the trace.
3. `Region[...]` is a type annotation, not a runtime wrapper.
4. Domains and distributions are separate objects.
5. Effects are inferred. User code declares determinism policy, not arbitrary
   effect labels.
6. Mock collectives use in-process test scaffolding so distributed API tests do
   not require NCCL/MPI.
7. `DistributedArray` carries logical shape and `ShardSpec`; it is not an
   alias for `numpy.ndarray`.
8. Native runtime support and compiler artifact support are distinct claims.

---

## 7. Test And Build Map

| Need | Command |
|------|---------|
| Python unit tests | `pytest tests/unit -v` |
| GA + EBM native Apple GPU health check | `python benchmarks/apple_gpu/benchmark_ga_ebm.py --ci` |
| Optional performance tests | `TESSERA_RUN_PERFORMANCE_TESTS=1 scripts/test.sh` |
| Full CPU validation spine | `scripts/validate.sh` |
| MLIR lit tests | `lit tests/tessera-ir/ -v` (LLVM `bin` on `PATH` for `FileCheck`) |
| ROCm backend lit suite | `ninja -C build check-tessera-rocm` (separate from `tests/tessera-ir/`; not run by CI) |
| C++/MLIR build | `scripts/build.sh` |
| Documentation lint | `scripts/lint_docs.sh` |

`pyproject.toml` configures `tests/unit` as the default pytest suite.
`tests/tessera-ir/` contains lit fixtures grouped by phase/path. Device tests
need their toolkit env (`scripts/_rocm_env.sh`, `scripts/_nvidia_env.sh`)
sourced before pytest, or they skip rather than fail.

---

## 8. Key Source File Index

| What you need | Where to look |
|---------------|---------------|
| Python `@jit` implementation | `python/tessera/compiler/jit.py` |
| Tracer capture | `python/tessera/compiler/trace.py` |
| Python Graph IR builder | `python/tessera/compiler/graph_ir.py` |
| Textual DSL parser/lowerer | `python/tessera/compiler/frontend/parser.py` |
| Python Schedule IR object model | `python/tessera/compiler/schedule_ir.py` |
| Python Tile IR object model | `python/tessera/compiler/tile_ir.py` |
| Python Target IR object model | `python/tessera/compiler/target_ir.py` |
| Target alias normalization + capabilities | `python/tessera/compiler/capabilities.py` |
| CPU and target artifact planner | `python/tessera/compiler/matmul_pipeline.py` |
| Named pipeline registry (Python mirror) | `python/tessera/compiler/pipeline_registry.py` |
| Public op catalog | `python/tessera/compiler/op_catalog.py` |
| GPU target profile | `python/tessera/compiler/gpu_target.py` |
| Distributed domain/distribution API | `python/tessera/distributed/domain.py` |
| Mock collective testing | `python/tessera/testing/mock_collective.py` |
| Graph IR ODS | `src/compiler/ir/TesseraOps.td` |
| Native Graph→Schedule→Tile passes | `src/compiler/programming_model/lib/PMPasses.cpp` |
| Transform passes | `src/transforms/lib/` |
| FA-4 Attn dialect | `src/compiler/tile_opt_fa4/include/tessera/Dialect/Attn/Attn.td` |
| CPU MLIR/LLVM JIT | `tools/tessera-jit/tessera_jit.cpp`, `python/tessera/_jit_boundary.py` |
| x86 backend | `src/compiler/codegen/tessera_x86_backend/` |
| NVIDIA backend | `src/compiler/codegen/tessera_gpu_backend_NVIDIA/` |
| ROCm backend | `src/compiler/codegen/Tessera_ROCM_Backend/` |
| Apple backend | `src/compiler/codegen/Tessera_Apple_Backend/` |
| Collectives | `src/collectives/` |
| Runtime C ABI | `src/runtime/include/tessera/tessera_runtime.h` |
| Python runtime wrapper | `python/tessera/runtime.py` |
| Solvers and resilience | `src/solvers/` |
| Neighbor dialect | `src/compiler/tessera_neighbors/` |
| Per-device execution status (generated) | `docs/audit/generated/runtime_execution_matrix.md` |

## Constrained-lane Graph IR views (Phase B substrate)

The constrained math lanes (`@clifford_jit`, `@complex_jit`,
`@energy_jit`) keep their own narrower IR types — `CliffordIRProgram`,
`ComplexIRProgram`, `EnergyIRProgram`. Each is the source of truth
for execution dispatch.

For cross-cutting tooling (audit, explain, normalization passes),
each program type exposes a `to_graph_ir_view() -> GraphIRModule`
adapter. The view is a **projection**, not a normalization or
execution lowering.

### Contract (normative)

| Contract point | Required behavior | Rationale |
|---|---|---|
| **Op shape** | 1:1 projection: each op in the constrained IR's `ops` tuple maps to exactly one `IROp` in `view.functions[0].body`, in the same order. No reordering, merging, or splitting. | The view is for inspection, not optimization. Consumers (e.g., `support_table` audit) rely on the op count and order matching the constrained IR's `as_metadata()` output. |
| **Op naming** | Canonical names only. The view uses the op_name stored in the constrained `IROpCall` (e.g., `mobius`, `complex_mul`, `clifford_geometric_product`, `energy_quadratic`) — **never** backend-aliased names (`complex_mobius`, `complex_stereographic`). | The audit walker maintains `_M7_BACKEND_ALIASES` (`python/tessera/compiler/audit.py`) separately for backend-manifest lookup. Backend aliases are an artifact of C ABI symbol naming, not the public op vocabulary. |
| **Mutability** | Fresh deep copy of `IROp` / `GraphIRFunction` / `GraphIRModule` per `to_graph_ir_view()` call. Two successive calls must return distinct mutable objects. | Downstream passes (Phase C normalization) mutate ops in place. A shared reference would let one consumer corrupt another's view. |
| **Lane stamping** | `view.functions[0].lane` is **always** set to the source lane: `"clifford_jit"` / `"complex_jit"` / `"energy_jit"`. | Lane-aware passes (`tessera.compiler.lane_passes`) need to know which whitelist invariant holds for this function. |
| **Verification facts** | `view.functions[0].verification_facts` carries the lane's invariants — `{"ga_whitelisted"}` for Clifford, `{"holomorphic"}` for Complex (only when every op is in `HOLOMORPHIC_OPS`), `{"energy_whitelisted"}` for Energy. | Phase D optimization passes (deferred) will read these to choose lane-safe transforms. E.g., DBE consults `holomorphic` before eliminating `check_cauchy_riemann`. |
| **No execution** | The view is **never** the source of truth for runtime dispatch. Calling a constrained lane's compiled callable still consults the constrained IR + its lane-specific dispatcher; the view is read-only tooling. | Folding the view into execution would re-introduce the "constrained lanes lower into Graph IR" failure mode (see `docs/architecture/frontend_substrate_plan.md`). |

### Drift gate

`tests/unit/test_to_graph_ir_view_contract.py` exercises all three
adapters against the contract above:

  * 1:1 op-shape: `len(view.body) == len(program.ops)` + op names
    match in order.
  * Canonical names: no `complex_mobius` / `complex_stereographic`
    leakage in the view (rejected via a denylist).
  * Fresh deep copy: mutating one view's `body` doesn't affect a
    second view from the same program.
  * Lane stamping: each adapter's view carries the expected lane.
  * Verification facts: each adapter's view carries the expected
    invariant set.

Adding a new constrained lane requires both a `to_graph_ir_view()`
method and a corresponding row in the drift-gate's parametrize list.
