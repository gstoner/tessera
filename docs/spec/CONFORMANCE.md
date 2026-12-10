---
status: Normative
classification: Normative
authority: Conformance profiles; defers API and compiler disputes to docs/README.md
last_updated: 2026-12-09
---

# Tessera Conformance Specification (Normative)

**Version:** 0.4.1  
**Status:** Active — current status is mixed by phase, profile and target. Implementation state comes from the generated dashboards under `docs/audit/generated/` (`compiler_progress.md`, `runtime_execution_matrix.md`) and `docs/audit/op_target_conformance.md`; `docs/spec/COMPILER_REFERENCE.md` §4 summarizes it.  
**Authority:** This document defines conformance profiles. API, compiler, IR, and runtime disputes are resolved by the authority tree in `docs/README.md`.

> **Revision 0.4.1 (2026-12-09).** Region-privilege enforcement landed
> (`TesseraPrivilegeError`, diagnostic `REGION_PRIVILEGE_CONFLICT`), closing the
> §4.2.1 gap. The requirement is restated to say *when* a conflict is
> detectable: aliasing between two distinct parameters is a property of the
> values bound to them, so it is rejected at decoration time when already fixed
> (parameter defaults) and otherwise at call time before any lowering
> (`PYTHON_API_SPEC §3`).
>
> **Revision 0.4.0 (2026-12-09).** Rewritten against the code at `01cb64bfa`.
> Profile T1 is redefined **per target lane** around the parts that execute
> (sm_120, gfx1151, gfx1201, Apple GPU); the SM_90 / SM_100 requirements move
> to the hardware-gated **T1-DC** extension (§4.2.3). Error contracts now name
> only exceptions and status codes that exist, and every unmet requirement is
> recorded as a gap instead of being described as satisfied. See §8 for the
> versioning note.

---

## 1. Scope

This document defines what it means for a Tessera implementation to be
**conformant**. It specifies:

- The three conformance profiles (T0, T1, T2) and their mandatory feature sets
- Phase-to-profile mapping (what each development phase contributes)
- Testability criteria — how conformance is demonstrated
- Required error behavior for non-conformant inputs

Implementations that satisfy a profile's requirements **shall** be documented as
"Tessera T0 conformant", "Tessera T1 conformant on `<target>`" or "Tessera T2
conformant" respectively. Partial compliance is not conformance. A T1 claim
always names its target lane (§4.2).

---

## 2. Normative References

| Document | Role |
|----------|------|
| `docs/spec/PYTHON_API_SPEC.md` | Python surface API — all public symbols |
| `docs/spec/COMPILER_REFERENCE.md` | IR stack, named pass pipelines |
| `docs/spec/GRAPH_IR_SPEC.md` | Graph IR op semantics and verifier rules |
| `docs/spec/LOWERING_PIPELINE_SPEC.md` | Pass input/output contracts |
| `docs/spec/TARGET_IR_SPEC.md` | Target IR dialects |
| `docs/spec/VALUE_TARGET_IR_CONTRACT.md` | Value Target IR call contract (Apple implemented) |
| `docs/spec/MEMORY_MODEL_SPEC.md` | Memory ordering, visibility, synchronization, atomics, and mbarriers |
| `docs/spec/RUNTIME_ABI_SPEC.md` | C ABI functions and types |
| `docs/spec/LANGUAGE_AND_IR_SPEC.md` | Language grammar and IR layer semantics |
| `docs/spec/LANGUAGE_SPEC.md` | Supporting language notes |
| `docs/spec/TILE_IR.md` | Supporting Tile IR notes |
| `docs/spec/SHAPE_SYSTEM.md` | Supporting shape-system notes |

---

## 3. Definitions

**Conformant Implementation** — a Tessera compiler and runtime that, for a
given profile, correctly processes all valid programs in that profile's subset
and correctly rejects all invalid programs with the required errors.

**Valid Program** — a Python program using the Tessera API that satisfies all
type annotations, structural constraints, and effect contracts defined in the
relevant spec sections.

**Invalid Program** — a program that violates at least one of the above. A
conformant implementation **shall** reject it at decoration time (for `@jit`
constraints and effects), compile time (for IR verifier violations), or before
kernel launch (for launch-parameter violations).

**Decoration Time** — when a `@tessera.jit` or `@tessera.kernel` decorator
executes. This is the earliest error-detection point and is where constraint
and effect checking run.

**Compile Time** — when a compiler pipeline or the Python object-model lowering
path processes Graph IR. Shape inference, verifier checks, and artifact
construction run here.

**Target lane** — one concrete target a T1 claim is made for: a
`normalize_target_kind` name (`nvidia_sm120`, `rocm_gfx1151`, `rocm_gfx1201`,
`apple_gpu`, …) together with the physical part that proves it. The generic
`rocm` name inherits no proof from either chip.

**Native execution** — the call ran the compiled lowering on the target device.
A call served by the `reference_cpu` lane, or by the original Python function
after every native route declined, is **not** native execution, whatever the
host could have run (CLAUDE.md, Hard — claim integrity).

**Exact-device evidence** — a result produced on the named part itself, recorded
as a row in `docs/audit/generated/runtime_execution_matrix.md` or a packet the
row cites. A skipped device test is not evidence, and evidence never transfers
between parts (gfx1151 proof is not gfx1201 proof).

---

## 4. Conformance Profiles

There are three conformance profiles. They are cumulative: T1 requires all of
T0, and T2 requires all of T1.

### 4.1 Profile T0 — Kernel-Only

**Purpose:** Minimal viable Tessera. A developer can write and compile kernels
with type-checked annotations, shape constraints, inferred effects, and Graph
IR emission, and run them on the CPU. No multi-rank support.

**Required capabilities:**

| Capability | Spec reference |
|-----------|----------------|
| `@tessera.jit` decorator (bare and with kwargs) | `PYTHON_API_SPEC §2.1` |
| `@tessera.kernel` decorator | `PYTHON_API_SPEC §2.2` |
| `tessera.Region["read"/"write"/"reduce_sum"/"reduce_max"/"reduce_min"]` | `PYTHON_API_SPEC §3` |
| `tessera.Tensor["dim", ...]` subscript annotation | `PYTHON_API_SPEC §14` |
| `tessera.f16[..., ...]`, `tessera.mut_f32[..., ...]` dtype annotations | `PYTHON_API_SPEC §15` |
| `tessera.require()` + `ConstraintSolver` predicates (`Divisible`, `Range`, `Equal`) | `PYTHON_API_SPEC §9`, `SHAPE_SYSTEM.md §3` |
| `EffectLattice` inference (pure → random → memory → io → top), fail-closed on unresolved calls | `PYTHON_API_SPEC §10`, `LANGUAGE_SPEC.md §5` |
| `@tessera.jit(deterministic=True, seed=N)` contract | `PYTHON_API_SPEC §10.3` |
| The Graph IR op catalog (`tessera.matmul`, `tessera.conv2d_nhwc`, `tessera.flash_attn`, `tessera.fused_epilogue`, `tessera.cast`, `tessera.transpose`, and the further ODS-backed ops) | `GRAPH_IR_SPEC §4`; the full set is `src/compiler/ir/TesseraOps.td` |
| The Graph IR canonicalization patterns registered by `CanonicalizeTesseraIR.cpp` | `GRAPH_IR_SPEC §5` (documents four of them) |
| Graph IR verifier: module version attribute `tessera.ir.version`, effect attrs, shape consistency | `GRAPH_IR_SPEC §7.1`, `src/transforms/lib/VerifyTesseraIR.cpp` |
| `fn.graph_ir.to_mlir()` — MLIR text emission (annotated functions; an unannotated function compiles for a concrete call) | `PYTHON_API_SPEC §2.1` |
| `tessera.ops.*` current runtime/catalog surface including matmul, conv2d, collectives, RNG helpers, spectral ops, RMSNorm, and KV cache helpers | `PYTHON_API_SPEC §13` |
| The error types of `PYTHON_API_SPEC §16` that exist (see §7.1) | `PYTHON_API_SPEC §16` |
| x86 AVX-512 GEMM execution through the `tessera-lower-to-x86` pipeline (AMX is a retired target; ACE supersedes it) | `COMPILER_REFERENCE §2`, `LOWERING_PIPELINE_SPEC §2.1` |

**Required error behavior under T0:**

- `TesseraConstraintError` (`tessera.compiler.constraints`) raised at decoration
  time when a concrete binding violates `Divisible`, `Range`, or `Equal`.
- `TesseraEffectError` (`tessera.compiler.effects`) raised at decoration time
  when `deterministic=True` and the body contains a registered RNG op without a
  seed, host I/O, or a call the effect scan cannot resolve.
- The Graph IR verifier emits `[TESSERA_VFY_MODULE_VERSION] missing
  tessera.ir.version` as an MLIR error diagnostic when the module carries no
  `tessera.ir.version` attribute (`VerifyTesseraIR.cpp`, option
  `require-ir-version`, default on).

**Test suite:** `tests/unit/` + `tests/unit/test_lowering_chain.py` + the Phase 2
lit fixtures.

---

### 4.2 Profile T1 — Single-Node, per target lane

**Purpose:** Native execution on one device. Adds device memory management,
streams, kernel launch, a backend Target IR, and compiled lowerings that run on
the device.

**A T1 claim names its target lane.** "Tessera T1 conformant on
`rocm_gfx1201`" says nothing about `rocm_gfx1151`, `nvidia_sm120` or
`apple_gpu`. GPU features are gated on the target profile's **feature flags**,
never on an ISA ordering (CLAUDE.md Decision #1 correction: sm_120 is newer than
sm_90 and has neither `wgmma` nor `tcgen05`).

**Current status:** A T1 **compiler subset** exists for every lane in §4.2.2
(`implemented`/`lit-testable`). Native execution exists on the four lanes in
§4.2.2 for the op families their `runtime_execution_matrix.md` rows name; no
lane is T1 conformant yet: each lane still owes the per-lane evidence in §4.2.2
and Appendix A on its claimed part. Full T1 native hardware
conformance requires hardware-backed CUDA/HIP/device runtime tests on the
claimed part.

**Requires:** All of T0, plus:

#### 4.2.1 Lane-independent requirements

| Capability | Spec reference |
|-----------|----------------|
| `tessera.domain.Rect` | `PYTHON_API_SPEC §4.1` |
| `tessera.dist.Block`, `.Cyclic`, `.Replicated` | `PYTHON_API_SPEC §5` |
| `tessera.array.from_domain` | `PYTHON_API_SPEC §6.1` |
| `DistributedArray.parts(axis)` | `PYTHON_API_SPEC §6.2` |
| `ShardSpec` with integer `partition` tuples | `PYTHON_API_SPEC §7`, `SHAPE_SYSTEM.md §2.2` |
| `tessera.index_launch` | `PYTHON_API_SPEC §8` |
| `GPUTargetProfile`, `ISA` enum | `PYTHON_API_SPEC §11` |
| `FlashAttnLoweringConfig` | `PYTHON_API_SPEC §12` |
| `@tessera.jit(target=...)` routing for `GPUTargetProfile` and the string aliases `"rocm"`, `"apple_cpu"`, `"apple_gpu"` (and chip-qualified names) | `COMPILER_REFERENCE §5` |
| A toolchain-free, contract-carrying Target IR dialect for the lane, verified by MLIR (Decision #19) | `TARGET_IR_SPEC §1`, `tests/unit/test_target_ir_contract.py` |
| Runtime C ABI lifecycle: `tsrInit` through `tsrShutdown` | `RUNTIME_ABI_SPEC §5.1` |
| `tsrMalloc`, `tsrFree`, `tsrMemcpy`, `tsrMemset` | `RUNTIME_ABI_SPEC §5.5` |
| `tsrCreateStream`, `tsrStreamSynchronize` | `RUNTIME_ABI_SPEC §5.3` |
| `tsrLaunchHostTileKernel` / `tsrLaunchHostTileKernelSync` | `RUNTIME_ABI_SPEC §5.6` |
| Honest execution reporting: `JitFn.execution_kind` reports `native_gpu` only for a call that ran on the device | §3 "Native execution"; `tests/unit/test_execution_kind_call_claim.py` |
| `MockRankGroup` for multi-rank testing without NCCL | `PYTHON_API_SPEC §17.1` |

**Required error behavior under T1 (in addition to T0):**

- Conflicting region privileges on overlapping storage (`write` with any other
  region, or two reductions with different ops) **shall** raise
  `TesseraPrivilegeError` (diagnostic `REGION_PRIVILEGE_CONFLICT`): at
  decoration time when the aliasing is already fixed (overlapping parameter
  defaults), otherwise at call time before any lowering or launch
  (`PYTHON_API_SPEC §3`; `tests/unit/test_region_privilege_conflict.py`).
  The check is lane-independent: it runs in `@jit` before target dispatch.
- A runtime C ABI call with a null stream returns `TSR_STATUS_INVALID_ARGUMENT`
  (not a crash).
- `tsrMalloc` returns `TSR_STATUS_OUT_OF_MEMORY` when the backend allocation
  fails.
- A launch with a zero grid dimension returns `TSR_STATUS_INVALID_ARGUMENT`.
- `@jit(..., native_required=True)` raises `TesseraNativeRequiredError`
  (`tessera.compiler.fallback`) instead of falling back when no native route
  serves the call.

#### 4.2.2 Target lanes

Each lane adds its own pipeline, machine primitives and evidence. Read the
dashboard rows for what is proven; do not copy counts into this table.

| Target lane | Part with exact-device proof | Lowering pipeline | Machine primitives (feature flags) |
|-------------|------------------------------|-------------------|------------------------------------|
| `nvidia_sm120` | RTX 5070 (The-Super-Bear) | `tessera-lower-to-nvidia-sm120` | `mma.sync`, `tile.async_copy`/`tile.wait_async`; no `wgmma`, no `tcgen05` |
| `rocm_gfx1151` | Radeon 8060S, RDNA 3.5 (Princess-Luna) | `tessera-lower-to-rocm` | WMMA F16/BF16/IU8/IU4; no FP8/BF8 WMMA, no SWMMAC |
| `rocm_gfx1201` | RX 9070 XT, RDNA4 (Tajasarus) | `tessera-lower-to-rocm` | WMMA incl. FP8/BF8, 2:4 sparse `tessera_rocm.swmmac` |
| `apple_gpu` | M1 Max, apple7 | `tessera-lower-to-apple_gpu`, `-runtime`, `-full` | `simdgroup_matrix` ops; Metal 4 `matmul2d` (FP8/FP4 operands emulated, macOS 27) |

A lane claim **shall** cite, for every op family it claims, a
`runtime_execution_matrix.md` row with `execution_kind = native_gpu` on that
lane, plus the lane's lit fixtures. A row produced on a different part does not
count.

#### 4.2.3 T1-DC extension — datacenter NVIDIA (hardware-gated)

These requirements apply only to a claim for `nvidia_sm90` / datacenter
`nvidia_sm100`. They are future features, not compiler gates (owner,
2026-09-25): no fleet part runs them, and a claim needs that hardware's proof.

| Capability | Spec reference |
|-----------|----------------|
| `tessera-lower-to-nvidia-sm90` / `-sm100` (and the `tessera-lower-to-gpu` pipeline) | `COMPILER_REFERENCE §2`, `LOWERING_PIPELINE_SPEC §2.2` |
| FA-4 Attn dialect: `scaled_dot_product`, `online_softmax`, `lse_accumulate`, `dropout_mask`, `causal_mask` | `TARGET_IR_SPEC §3`, `TILE_IR.md §4` |
| Hopper+ `tile.mbarrier.*` transaction barriers | `LANGUAGE_AND_IR_SPEC §9`, `MEMORY_MODEL_SPEC §4` |
| TMA descriptors + `wgmma` (sm_90) / `tcgen05.mma` (sm_100) | `TARGET_IR_SPEC §6`, `TILE_IR.md §6` |
| `WarpSpecializationPass` producer/consumer role assignment | `LOWERING_PIPELINE_SPEC §3.7` |

The FA-4 Attn dialect and `WarpSpecializationPass` are lit-testable on any host
today (compiler subset); only their native execution is hardware-gated.

**Test suite:** T0 suite + `tests/unit/` + the lane's lit fixtures
(`tests/tessera-ir/phase3/` for NVIDIA, `tests/tessera-ir/phase8/` for ROCm and
Apple, and `ninja -C build check-tessera-rocm` for the ROCm backend suite) + the
lane's device tests run on the claimed part with its environment sourced
(`scripts/_nvidia_env.sh`, `scripts/_rocm_env.sh`).

---

### 4.3 Profile T2 — Cluster

**Purpose:** Multi-node distributed training. Adds NCCL/RCCL collectives,
pipeline parallelism, and Cyclic MoE distribution.

**Current status:** T2 is mixed. Cyclic distribution, mock collectives,
collective insertion scaffolding, and pipeline planning are
implemented / scaffolded / lit-testable. The only collective runtime row is a
one-device local NVIDIA collective that refuses `world_size > 1`. Native NCCL/RCCL/MPI cluster execution is
planned, not conformant.

**Requires:** All of T1, plus:

| Capability | Spec reference |
|-----------|----------------|
| `tessera.dist.Cyclic` full implementation (no `NotImplementedError`) | `PYTHON_API_SPEC §5.2` |
| `NCCLAdapter` / `RCCLAdapter` with `all_reduce`, `reduce_scatter`, `all_gather` | `src/collectives/` (adapters; not yet specified in `RUNTIME_ABI_SPEC`) |
| `GPUCollectiveInsertionPass` at DP mesh boundaries, after `EffectAnnotationPass` | `LOWERING_PIPELINE_SPEC §4` (Phase 4) |
| `PipelineStageInsertionPass` — 1F1B schedule | `LOWERING_PIPELINE_SPEC` (Phase 4) |
| `collective.reduce_scatter` / `collective.all_gather` IR ops | `src/collectives/include/tessera/Dialect/Collective/IR/CollectiveOps.td` |

> **Graduation criteria:** T2 becomes conformant only after native collective
> runtime tests cover all-reduce, reduce-scatter, all-gather, failure behavior,
> deterministic ordering, and multi-rank launch/teardown on the supported
> backend.

---

## 5. Phase-to-Profile Mapping

Statuses summarize `COMPILER_REFERENCE.md` §4 and the generated dashboards;
when they disagree, the dashboards win.

| Phase | Profile contribution | Current status |
|-------|---------------------|----------------|
| Phase 1 | T0 Python frontend (decorators, Region, domain, dist, constraints, effects, Graph IR) | implemented |
| Phase 2 | T0 x86 lowering chain and `tessera-lower-to-x86` | implemented / lit-testable; AVX-512 hardware-runtime |
| Phase 3 | T1 NVIDIA compiler subset (GPUTargetProfile, FA-4 Tile IR, Target IR) | implemented / lit-testable; sm_120 hardware-runtime (RTX 5070); sm_90/sm_100 hardware-gated |
| Phase 4 | T2 distributed planner/collective artifacts | implemented / scaffolded / lit-testable |
| Phase 5 | Checkpointing, optimizer sharding, autotuning, resilience foundations | implemented / lit-testable |
| Phase 6 | Runtime C ABI, Python wrapper, diagnostics, benchmark smoke; ROCm backend | implemented; ROCm gfx1151 and gfx1201 hardware-runtime (separate proofs) |
| Phase 7 | Neighbors/halo/stencil passes | implemented / lit-testable |
| Phase 8 | Apple CPU/GPU and further Target IR backends | implemented; Apple CPU (Accelerate) and Apple GPU hardware-runtime |

A **T0-conformant** implementation exists today for the Python frontend,
Graph IR, and CPU/x86 lowering subset.  
A **T1 compiler-subset implementation** exists today for the NVIDIA, ROCm and
Apple Target IR, FA-4 Tile IR, and runtime ABI foundations, with native
execution on the §4.2.2 lanes. Full T1 native hardware runtime conformance
requires hardware-backed CUDA/HIP/device runtime tests on the claimed part and
the §4.2.1 error behavior, which is not yet complete.  
A **T2 compiler-subset implementation** exists today for distributed planners
and mock collectives. Full T2 conformance requires native
NCCL/RCCL/MPI collective execution and multi-rank launch/teardown tests.

---

## 6. Compliance Testing

### 6.1 Test Suite Structure

Conformance is demonstrated by running the official test suites and achieving
100% pass rate with no skipped tests, except tests that require hardware the
host lacks. A skip is "this host cannot evaluate the lane", never a pass.

| Profile | Required test suites | How to run |
|---------|---------------------|------------|
| T0 | `tests/unit/` plus Phase 2 lit fixtures | `pytest tests/unit -m "not slow" && lit tests/tessera-ir/phase2/` |
| T1 compiler subset | T0 plus the lane's lit fixtures | `pytest tests/unit -m "not slow" && lit tests/tessera-ir/` (the fleet union of `scripts/check_lit_fleet_union.py` must cover every active fixture) |
| T1 on a lane | T1 compiler subset plus device tests on the claimed part | on the lane's box, with `scripts/_nvidia_env.sh` / `scripts/_rocm_env.sh` sourced; `ninja -C build check-tessera-rocm` for ROCm |
| T2 compiler subset | T1 subset plus Phase 4 distributed fixtures | `pytest tests/unit -m "not slow" && lit tests/tessera-ir/phase4/` |
| Full T2 native runtime | Hardware-backed collective suites | Backend-specific NCCL/RCCL/MPI commands; not required for hardware-free CI. |

Device tests skip on a host without the device. Those skips do not disqualify
the T1 **compiler subset**, but a T1 **lane** claim requires the device tests to
run, not skip, on the claimed part.

### 6.2 Required Test Outcomes

A conformant implementation **shall**:

1. Pass all tests without modification to the test files
2. Produce the correct Graph IR text for each canonicalization pattern
   (checked via `assert "tessera.matmul" in ir` style assertions in
   `tests/unit/test_graph_ir.py` and the canonicalization lit fixtures)
3. Correctly raise each error type with the expected message format
4. Correctly reject invalid programs (negative tests marked with `pytest.raises`)

### 6.2.1 Fixture-driven numerical proof (normative, 2026-06-07)

A conformance cell in the generated op×target matrix
([`docs/audit/op_target_conformance.md`](../audit/op_target_conformance.md))
**shall not** reach `numerical_check = complete` on a filename/keyword
heuristic alone. A `complete` numerical claim requires a
**manifest-declared `execute_compare_fixture`** that exists on disk and
genuinely `assert_allclose`-compares the op against an independent
reference. The generator enforces this
(`conformance_matrix._numerical_proof_source` returns `"fixture"` /
`"heuristic"` / `None`); heuristic-only cells are capped at `partial`.
The gate is locked by
[`tests/unit/test_conformance_complete_cells_proven.py`](../../tests/unit/test_conformance_complete_cells_proven.py)
and verifiable with `conformance_matrix --verify-fixtures`. This is why a
cell whose lane has no execution path stays `partial` rather than claiming a
numerical proof it cannot back.

### 6.3 Static Conformance Checks

In addition to runtime tests, implementations run static type checking:

```bash
mypy python/tessera/
```

The repository gate is the configuration in `pyproject.toml` `[tool.mypy]`
(permissive, with a ratchet baseline of zero errors); `--strict` is an
aspirational quality check, not a blocker for compiler-artifact conformance.

### 6.4 Lit Test Conformance (T1+)

The MLIR lit tests verify IR structural properties that cannot be tested at
the Python layer:

```bash
lit tests/tessera-ir/ -v
```

Each lit test uses `// CHECK:` directives. A conformant implementation shall
produce output matching every `CHECK` line in every lit test file for the
relevant profile's test directory. No single host configures every backend, so
the suite result is the fleet union (`scripts/check_lit_fleet_union.py`), not
one box's count.

---

## 7. Non-Conformant Behavior Requirements

An implementation that does not conform to a profile **shall not** claim
conformance with that profile. It **may** claim partial feature support by
listing the specific spec sections it satisfies.

### 7.1 Error Reporting

A conformant implementation **shall** report violations with:

- The correct exception type. The defined types are `TesseraConstraintError`
  (`tessera.compiler.constraints`), `TesseraEffectError`
  (`tessera.compiler.effects`), `TesseraJitError` (`tessera._jit_boundary`,
  re-exported from `tessera.compiler.jit`), `TesseraTargetError`
  (`tessera.compiler.gpu_target`), `TesseraAttnConfigError`
  (`tessera.compiler.attn_lower`), `TesseraNativeRequiredError`
  (`tessera.compiler.fallback`), `MockCollectiveError`
  (`tessera.testing.mock_collective`), and the `TesseraError` family of
  `tessera.diagnostics` (`TesseraShapeError`, `TesseraTypeError`,
  `TesseraTargetError`, `TesseraNotImplementedError`), and
  `TesseraPrivilegeError` (`tessera.distributed.region`, a subclass of
  `TesseraConstraintError`).
- A human-readable message identifying the offending dimension path, op, or
  constraint
- Source file and line number when the MLIR `loc` attribute is available
  (`"<unknown location>"` otherwise; Decision #13)

A conformant implementation **shall not**:

- Silently produce wrong results for invalid inputs
- Report native execution for a call that did not run natively (§3)
- Crash (segfault, OOM kill, unhandled exception in C++) on any input that
  should be rejected at decoration or compile time
- Produce IR that fails its own verifier

### 7.2 Undefined Behavior

The following situations are **undefined behavior** and are explicitly outside
the conformance contract:

- Calling a `tsr*` C ABI function with a null pointer argument the function's
  spec does not mention. (A null stream and a zero grid dimension are **not**
  undefined: §4.2.1 requires `TSR_STATUS_INVALID_ARGUMENT`.)
- Modifying a tensor that is annotated `Region["read"]` from within the same
  `@jit` scope
- Using `@tessera.kernel` with a function that performs host I/O (print,
  file write, etc.)

---

## 8. Versioning and Forward Compatibility

Tessera conformance profiles are versioned together with the project.

**Current conformance version:** 0.4.1

Profile requirements **shall not** be removed in a minor version bump
(0.x.0). They **may** be added in a minor version. They **may** be added,
removed, or changed in a major version.

> **Amended 2026-12-09.** Version 0.4.0 moves the SM_90 / SM_100 requirements
> out of the T1 base into the T1-DC extension (§4.2.3) and replaces T1's single
> GPU definition with per-lane claims. Under the rule above that is a removal.
> Tessera is pre-alpha and no implementation has claimed T1, so no claim is
> invalidated; the rule is restated for the 0.x series as: requirements may
> change in any minor version, recorded in a dated revision note at the top of
> this document. The rule above applies unchanged from 1.0.

The Graph IR module attribute is `tessera.ir.version`. The verifier requires its
presence (`VerifyTesseraIR.cpp`); it does **not** check its value against the
compiler version. Emission writes `"1.0"` (`graph_ir.py`), which is the Graph
IR format version, not the package version (`0.1.0`, `pyproject.toml`) and not
this document's conformance version.

---

## Appendix A — Conformance Checklist (Informative)

For implementers, a quick checklist to verify T0 conformance:

- [ ] `pytest tests/unit/ -m "not slow"` — all green, excluding explicitly documented hardware skips
- [ ] `mypy python/tessera/` — zero errors under the repository configuration
- [ ] `@tessera.jit` with no args decorates successfully
- [ ] `@tessera.jit(deterministic=True)` rejects an unseeded dropout function with `TesseraEffectError`
- [ ] `tessera.require(Divisible("K", 100))` with `bindings={"K": 100}` passes
- [ ] `tessera.require(Divisible("K", 100))` with `bindings={"K": 99}` raises `TesseraConstraintError`
- [ ] `fn.graph_ir.to_mlir()` on an annotated function returns a string containing `tessera.matmul`
- [ ] The `tessera-lower-to-x86` pipeline runs without error on a 2-op GEMM module
- [ ] The canonicalization patterns fire in the Graph IR test suite

For T1 on a lane, additionally:

- [ ] `GPUTargetProfile` for the lane's ISA is accepted without error
- [ ] The lane's lit fixtures pass, and the fleet union covers every active fixture
- [ ] The lane's device tests run (not skip) and pass on the claimed part, with the toolkit env sourced
- [ ] Every claimed op family has a `native_gpu` row for the lane in `runtime_execution_matrix.md`
- [ ] A call every native route declines does not report `execution_kind == "native_gpu"`
- [ ] Conflicting `Region` privileges on overlapping storage raise `TesseraPrivilegeError` (§4.2.1; implemented lane-independently, checked off by the T1 claim's own run of `tests/unit/test_region_privilege_conflict.py`)

For T1-DC (hardware-gated), additionally:

- [ ] `tessera.flash_attn` in Graph IR lowers to `tessera_attn.scaled_dot_product`
- [ ] `WarpSpecializationPass` assigns producer/consumer roles
- [ ] The `wgmma` / `tcgen05.mma` path is selected by the target's feature flags, not by an ISA ordering
