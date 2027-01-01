---
status: Normative
classification: Architecture
authority: Defines Tessera compiler test proof layers, environment states, and migration rules
last_updated: 2027-01-01
---

# Compiler test architecture

Tessera tests are classified on two independent axes: the proof they provide
and the environment required to provide it. A directory name is not proof of
either. In particular, placement under `tests/unit/` must never make a native
GPU benchmark part of the hermetic CPU lane.

**Verification (2027-01-01).** Every marker, fixture, script, workflow lane and
directory named here was re-read against the tree at that date: the marker
registry in `pyproject.toml` (`[tool.pytest.ini_options].markers`), the
`compiler_toolchain` / `python_subprocess_env` fixtures in `tests/conftest.py`,
the canonical PR marker expression shared by `scripts/validate.sh` and the
`unit` lane of `.github/workflows/validate.yml` (checked by
`tests/unit/test_test_suite_architecture.py`), the `compiler-route` lane, and
the `tests/device/`, `tests/integration/` and `tests/performance/` directories.
This document defines test *classes*; it carries no per-device execution
status. Which ops, dtypes and shapes execute natively on which device is owned
by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26), and a device result never transfers to a sibling architecture
(gfx1151 and gfx1201 are separate proof lanes; sm_120 proof is the RTX 5070
only).

## Proof layers

| Layer | Required assertion | Forbidden shortcut |
|---|---|---|
| Semantic unit | Pure frontend, IR, selector, registry, diagnostic, or numerical-oracle behavior | Probing optional tools or hardware |
| Compiler artifact | Exact pass pipeline succeeds or fails with a named diagnostic; emitted IR/object properties are checked | Treating parser acceptance or source scanning as execution proof |
| Process integration | Packaging, import, crash isolation, runtime ABI, or multi-component behavior across a process boundary | Depending on the caller's incidental `PYTHONPATH` |
| Device correctness | Exact target dispatch plus execute/compare against the same oracle used by peer backends | Accepting reference fallback as native success |
| Measured performance | Repeated timing, committed baseline, resource counters, and an explicit regression rule | Wall-clock assertions in the required parallel CPU lane |
| Audit | Registry totality, lifecycle state, generated-document drift, and cross-surface consistency | Duplicating source-of-truth data in the test |

## Environment states

- Hermetic CPU tests are the required PR lane. They exclude `slow`,
  `performance`, and all `hardware_*` markers. In CI the `unit` lane also
  excludes `compiler_route`; those tests run in the separate required
  `compiler-route` lane, which builds the production `tessera-opt` on a CPU
  runner and proves route structure without claiming device execution.
- Compiler-artifact tests carry `compiler_tool` and obtain tools through the
  session-scoped `compiler_toolchain` fixture. Missing tools have one canonical
  skip state. Backend-owned artifact proofs additionally carry one of the
  `compiler_{cpu,apple,x86,avx512,cuda,nvidia,rocm}` markers, and
  Graph-to-Schedule route proofs carry `compiler_route`.
- Child-process tests carry `integration` and use `python_subprocess_env`.
- Native tests carry exactly one target marker: `hardware_apple_gpu`,
  `hardware_nvidia`, `hardware_rocm`, `hardware_avx512`, or `hardware_amx`.
  (`metal4` and `native_host` are auxiliary capability markers, not target
  markers.) A target marker names a vendor family, not an architecture: a
  `hardware_rocm` pass on gfx1151 is not gfx1201 evidence, and the reverse.
- Every excluded hardware marker has an owning exact-device command. Intel AMX
  is selected by `scripts/run_x86_amx_release_gate.sh`; it records machine
  identity and repeats serial correctness, while remaining access-gated until
  a named AMX host supplies the retained bundle.

  **Corrected 2027-01-01:** AMX is not a Tessera target (CLAUDE.md Decision
  #1/#19, confirmed 2026-08-30; ACE supersedes it). No fleet host has AMX and
  none will, so "until a named AMX host supplies the retained bundle" describes
  a state closed by direction, not a pending purchase. The marker and gate
  script remain so the AMX IR contract stays testable; native x86 proof means
  `hardware_avx512` (`tests/device/x86/`). Never use `hardware_amx` to mean
  "x86 hardware" — it skips on every fleet box.
- Any assertion based on elapsed time carries `performance` and runs serially
  in a benchmark/device lane, never under PR-lane xdist load.

## Test construction rules

1. Register every new dtype, operation, diagnostic, target, pass, and plan state
   before adding coverage; the registry test is part of the feature, not cleanup.
2. Prefer semantic assertions and named diagnostics over snapshots of large IR
   bodies. Use FileCheck for canonical C++ pass contracts.
3. Separate host-free selector/lowering tests from exact-device execute/compare
   tests even when they exercise the same feature.
4. A benchmark has a correctness oracle and kernel-only plus end-to-end timing.
   Resource evidence (VGPR/LDS/occupancy/spills where applicable) is stored with
   the baseline.
5. Tests must be order-independent. Shared runtime state is reset by fixtures;
   child processes inherit an explicit import environment.

## Migration sequence

The current flattened suite is migrated without a flag day:

1. Centralize tool discovery, child-process environment, and marker policy.
2. Remove measured and native tests from the hermetic PR selection.
3. Migrate compiler-path families from private path probes to shared fixtures.
4. Move stable families into `tests/compiler/`, `tests/integration/`,
   `tests/device/<target>/`, and `tests/performance/`; leave compatibility
   collection paths until their CI owners are active.
   *State 2027-01-01:* `tests/device/{apple,nvidia,rocm,x86}/`,
   `tests/integration/` and `tests/performance/` exist and are populated;
   `tests/compiler/` has not been created — compiler-artifact tests still live
   under `tests/unit/`, selected by the `compiler_*` markers.
5. Replace filename allowlists in `tests/unit/conftest.py` with explicit markers.
   *State 2027-01-01:* still open — `_APPLE_GPU_EXECUTION_TESTS` in
   `tests/unit/conftest.py` remains a filename allowlist.
6. Ratchet raw compiler subprocesses onto the process-group-safe runner and
   delete obsolete or duplicate fixtures only after equivalent proof is mapped.

The machine-enforced rules live in
`tests/unit/test_test_suite_architecture.py`; the command map lives in
`docs/spec/VALIDATION_SPINE.md`.
