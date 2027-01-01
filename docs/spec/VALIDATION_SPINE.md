---
status: Normative
classification: Spec
authority: Distinguishes unit / lit / build / artifact-only / hardware-runtime checks across the Tessera validation spine
last_updated: 2027-01-01
---

# Tessera validation spine — M5 deliverable

The proof-layer and environment-state rules are defined in
[`compiler_test_architecture.md`](../architecture/compiler_test_architecture.md).

Tessera ships multiple validation layers; this document is the
canonical map of what each layer proves and how to run it.  Until
M5 the layers were documented piecemeal in benchmark and audit
READMEs; M5 consolidates the picture so that **claim**
(`implemented` / `lit-testable` / `mock-runtime` / `hardware-runtime`)
maps unambiguously to **command**.

**Verification (2027-01-01).** Every command, script, marker, fixture and CI
lane named here was re-read against the tree at that date: `scripts/validate.sh`
(step order, marker expression, the `check-tessera-rocm` and
`TESSERA_VALIDATE_LIT` / `TESSERA_VALIDATE_SANITIZERS` blocks),
`scripts/validation_tree.py`, `scripts/check_generated_docs.sh`,
`scripts/check_lit_fleet_union.py`, `scripts/run_unit_tests.py`, the lanes and
`validate-required` fan-in of `.github/workflows/validate.yml`, the marker
registry in `pyproject.toml`, and the modules listed under Cross-references.
This document maps claims to commands; it does not carry per-device execution
status. What executes natively on which device is owned by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26); read it rather than any device list here, and never transfer a
result between architectures (gfx1151 ≠ gfx1201; sm_120 = the RTX 5070 only).

## Layer overview

| Layer | What it proves | Canonical command | Hardware required | CI default |
|-------|----------------|-------------------|-------------------|------------|
| **Python unit tests** | Hermetic Python frontend, IR, registry, and error semantics | `python scripts/run_unit_tests.py` (memory-aware xdist sharding); `scripts/validate.sh` and the CI `unit` lane run `pytest tests/unit -m "<canonical PR marker expression>"` directly | CPU only | yes |
| **Compiler-tool tests** | External `tessera-opt` / MLIR lowering and artifact contracts | `pytest -m compiler_tool` (backend-owned proofs also carry `compiler_{cpu,apple,x86,avx512,cuda,nvidia,rocm}`) | built compiler toolchain | environment-gated |
| **Compiler-route proof** | Graph→Schedule route structure through the full production `tessera-opt`, without a device claim | `pytest tests/unit -m compiler_route` | built production `tessera-opt` (CPU host) | yes — the required `compiler-route` CI lane builds the compiler and runs it; excluded from the `unit` lane |
| **Process integration tests** | Package/import/runtime behavior across a child-process boundary | `pytest -m integration` | CPU; inherited source-package environment | yes |
| **Measured performance tests** | Repeated timing against a versioned absolute or comparative ratchet | `pytest -m performance` | workload-specific; run serially | no |
| **MLIR lit tests** | C++ pass + dialect contracts on canonical input MLIR | `lit tests/tessera-ir -v` (the console script; the `python -m lit` form does not work — lit's package has no `__main__`), or `ninja -C build check-tessera-ir` | CPU only (after building `tessera-opt`) | opt-in: `TESSERA_VALIDATE_LIT=1 scripts/validate.sh` runs lit when both `lit` and `tessera-opt` are on PATH (or in `build/tools/tessera-opt/`); otherwise the layer is skipped with a clear diagnostic. The CI `lit` lane runs it on pushes to `main`, manual dispatch, or PRs labeled `lit-smoke`, and is not in `validate-required`. |
| **Lit fleet union** | every active `tests/tessera-ir` fixture passes in at least one fleet lane (no single box configures every backend) | `python scripts/check_lit_fleet_union.py <lit-results.json>...` | one lit JSON report per lane | run by the CI `lit` lane over its own report; a per-box count is a lane result, not the suite result |
| **ROCm backend lit suite** | `tessera-rocm-opt` fixture contracts under `src/compiler/codegen/Tessera_ROCM_Backend/test/rocm/` | `ninja -C build check-tessera-rocm` | ROCm backend configured in `build/` | **no — CI does not run this suite** (lane removed 2026-08-19). `scripts/validate.sh` runs it when `build/` has the target and warns loudly when it does not; `check-tessera` does not include it. |
| **C++ build checks** | the C++ tree compiles against matched MLIR 23 / LLVM 23 | `cmake -B build && cmake --build build` | toolchain only | partial — gated on environment |
| **Artifact-only target lowering** | an exact target/op has no executable runtime row; textual Target IR is still inspectable | `tessera-opt ... | FileCheck` | none | yes |
| **Hardware-runtime smoke tests** | a supported symbol actually dispatches on its named device | backend-specific execute-and-compare fixtures selected by target marker (`hardware_apple_gpu`, `hardware_nvidia`, `hardware_rocm`, `hardware_avx512`, `hardware_amx`) and run on the box that has the device — targets as named in the execution matrix (`apple_cpu`/`apple_gpu`, `nvidia_sm120`, `rocm_gfx1151`, `rocm_gfx1201`, `x86`) | the named accelerator | no (excluded without hardware; no GitHub runner executes private device proofs) |
| **Generated audit drift** | every generated dashboard under `docs/audit/generated/` (including the support table) byte-matches its generator | `bash scripts/check_generated_docs.sh` (one dashboard: `python -m tessera.compiler.audit support_table --check`) | CPU only | yes — CI `audit` lane |
| **Canonical-program reports** | each shipped canonical program runs CPU-only and produces a deterministic `CompileReport` | `pytest tests/unit/test_compile_report.py tests/unit/test_canonical_program_registry.py` | CPU only | yes |
| **Benchmark schema validation** | every emitted benchmark row matches the M5 canonical schema | `pytest tests/unit/test_benchmark_row.py` | CPU only | yes |

## Mode → claim mapping

The status taxonomy in [`docs/README.md`](../README.md) maps onto
the spine layers as follows:

| Status label | Minimum layer that must pass | Notes |
|---|---|---|
| `implemented` | Python unit tests | The code exists and has coverage. |
| `lit-testable` | MLIR lit | Pass contract is locked but native execution isn't implied. |
| `mock-runtime` | Python unit tests + a deterministic CPU/mock fallback | Most non-CPU backends today. |
| `hardware-runtime` | Python unit tests + benchmark row with `proof_routes` for the named target | The `M5` no-silent-native rule: a hardware-runtime claim requires either a `JitBridgeRoute` row, a `compiled_artifact`, a `plan_hash`, or a `symbols` list. |
| `artifact_only` | MLIR lit (artifact path) — explicitly NOT hardware | Tracked in `backend_manifest.BackendKernelEntry.status="artifact_only"`. |
| `planned` | none — design direction only | Tracked in registry as `planned`. |

## Cross-references

- Status sources of truth: `python/tessera/compiler/op_catalog.py`,
  `primitive_coverage.py`, `backend_manifest.py`, `capabilities.py`.
- Generated support table (drift-gated):
  [`docs/audit/generated/support_table.md`](../audit/generated/support_table.md).
- Canonical end-to-end programs (M1 / M1.5):
  `python/tessera/compiler/canonical/`.
- CompileReport schema (M1):
  `python/tessera/compiler/compile_report.py`.
- Stable fallback taxonomy (M3):
  `python/tessera/compiler/fallback.py`.
- Canonical benchmark-row schema (M5):
  `python/tessera/compiler/benchmark_row.py`.

## How to add a new claim

1. **Decide the claim layer.**  Look the desired status label up in
   the table above; you need to clear at least that layer.
2. **Wire it through the audit sources** so the support table picks
   it up automatically.
3. **Regenerate the support table**:
   `python -m tessera.compiler.audit support_table`.
4. **Add tests** at the right layer (unit for `implemented`, lit
   for `lit-testable`, hardware-gated for `hardware-runtime`).  If
   you're emitting a benchmark row that claims native execution,
   include either a `JitBridgeRoute` proof, a `compiled_artifact`,
   a `plan_hash`, or a non-empty `symbols` list — the
   `validate_benchmark_row` gate rejects unproven native claims.
5. **Update the doc that names the feature** to link the
   regenerated support table rather than restating per-op status.

## Hardware gating in CI

Hardware-runtime checks are tagged with markers
(`@pytest.mark.hardware_apple_gpu`, etc.) and are excluded from the default
sweep. A matching exact-device command selects the marker. Intel AMX uses
`scripts/run_x86_amx_release_gate.sh`; the gate rejects a non-AMX host instead
of turning the native proof into a skip or reference success.

**Corrected 2027-01-01:** AMX is a retired target (superseded by ACE; CLAUDE.md
Decision #1/#19) and no fleet host has it, so the AMX gate is kept only as the
refusal path for the AMX IR contract — it is not an owed proof. Native x86
proof is `hardware_avx512` on the Zen 5 hosts. ROCm device sweeps must source
`scripts/_rocm_env.sh` (and set `TESSERA_ROCM_CHIP` for the intended
architecture) and NVIDIA sweeps `scripts/_nvidia_env.sh`; a bare sweep on those
hosts skips lanes and reports green having executed no device work.

The required CPU PR lane excludes ``performance`` and every hardware marker
(and, in CI, ``compiler_route``, which has its own required lane). The required
fan-in is `validate-required` over the `lint`, `unit`, `audit` and
`compiler-route` lanes.
External compiler-tool tests use the shared ``compiler_toolchain`` fixture so
missing tools produce one canonical skip state instead of ad-hoc path probes.
Child-process tests use ``python_subprocess_env`` so source checkouts and
editable installs exercise the same import state.

## What's intentionally out of scope this milestone

- A unified C++ build / lit / hardware-runtime CI job (deferred to
  whichever post-M5 sprint owns CI infrastructure).
  **Corrected 2027-01-01:** partly landed as separate lanes, not one job. CI now
  builds the production compiler in the required `compiler-route` lane, and
  runs opt-in `lit`, `sanitizer` and host-free `rocm-serialize` lanes. Still
  out of CI: the ROCm backend lit suite, the runtime/collectives build (both
  owned by `scripts/validate.sh`), and every hardware-runtime proof.
- A full cross-target benchmark sweep that runs once on every accelerator;
  current proof is scoped to the exact-device rows recorded in the generated
  execution matrix.
  **Corrected 2027-01-01:** this previously listed "Apple, `nvidia_sm120`, and
  gfx1151" rows; the matrix now also carries `rocm_gfx1201` and `x86` rows.
  Read the matrix for the current set rather than this sentence.
- Tooling that auto-promotes a primitive's claim layer when the
  required tests appear — for now the audit drift gate is enough.

## Checkout identity and generated coverage

`scripts/validate.sh` now runs under `scripts/validation_tree.py`. The guard
records the commit and hashes tracked and nonignored source files before the
command, then rejects a passing result if the tree changed during execution.
CI additionally binds `GITHUB_SHA`. For remote or branch-switch validation,
capture the expected tree **before** switching and keep the manifest outside
the repository:

```sh
python scripts/validation_tree.py --capture /tmp/expected-tree.json
python scripts/validation_tree.py --expect /tmp/expected-tree.json \
  --receipt /tmp/validation-receipt.json -- python -m pytest tests/unit/test_graph_ir.py
```

Run these commands in host WSL per `AGENTS.md`. Copy the expectation with the
source when using another host. A receipt without an external expectation
proves which tree ran; it cannot infer which tree the caller intended. Supply
`TESSERA_EXPECTED_TREE` to bind the full validation spine, or
`TESSERA_EXPECTED_HEAD` for a commit-only expectation. A manifest may carry a
`files` subset with no `head` to bind selected files across detached worktrees.

Tests that mention an operation change generated coverage even when the
operation's implementation is unchanged. After merging authored source and
tests, run `scripts/check_generated_docs.sh --refresh-coverage` in WSL. It
regenerates coverage and freshness through the owning registry, checks them,
and refuses unresolved authored conflicts. It does not stage files. Resolve
`test_coverage.md` and its CSV by regeneration from the merged tree, never by
hand-merging rows. The full generated-doc gate remains required.

**Corrected 2027-01-01:** since 2026-09-04 `test_coverage.{csv,md}` are no
longer committed — the required `audit` lane generates them
(`scripts/coverage_evidence.py`) and publishes a revision-bound
`coverage-evidence-<sha>-<attempt>` artifact. A merge conflict can therefore
arise only in the committed `docs_freshness.md`; `--refresh-coverage` still
regenerates both, and a missing or expired coverage artifact is unavailable
evidence, never a green status.
