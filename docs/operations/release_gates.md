---
status: Normative
classification: Normative
authority: Release-gate policy; executable enforcement in scripts/release_gate.py
scope: Target release claims and required release validation
last_updated: 2027-01-01
---

# Release Gates

**Verification (2027-01-01).** The gate table, the verdict line, the
`--target` choices and the gate commands were re-read against
`scripts/release_gate.py` (`_GATE_MATRIX`, `_STRUCTURE_GATES`,
`_APPLE_GPU_GATES`); the files each gate runs
(`tessera.compiler.generated_docs`, `tessera.cli.surface_audit`,
`tessera.compiler.canonical.matmul_softmax_matmul`,
`benchmarks/apple_cpu/benchmark_execution_kind.py`,
`benchmarks/spectral/spectral_correctness.py`) and the per-backend local proof
gates under `scripts/run_*_release_gate.sh` were checked to exist. The runtime
claims ("under 30 seconds") were **not** re-measured on this date. This
document carries no per-device execution status: which ops and dtypes execute
natively on which device is owned by the generated
[`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26), and passing a gate here is not a device claim for any
architecture the gate did not run on.

## Apple release gate — policy

> **Locked in 2026-05-20 (Apple follow-up #4).** This document is
> the canonical policy that every release claiming Apple support
> must satisfy.  The runnable enforcement lives in
> `scripts/release_gate.py`.

## Policy

> **Any release of Tessera that publicly claims Apple GPU (or
> Apple CPU) support MUST pass
> `python scripts/release_gate.py --target=apple_gpu` cleanly,
> with verdict "all <N> gates passed", on at least one Darwin host
> within 24 hours of the release tag.**

No exceptions for:

* documentation-only releases (Apple claims in docs are still
  claims; the gate verifies the underlying artifacts are still in
  place).
* hotfix releases (the gate runs in <30 seconds; there is no
  meaningful cost saving from skipping it).
* prerelease tags / RCs / nightlies (especially these — the gate
  is exactly the kind of check that should run on every nightly
  before promotion).

## What the gate verifies

| # | Gate | What fails if a release ships broken |
|---|---|---|
| 1 | `generated_docs_drift` | Any generated audit dashboard is stale vs the registry-managed renderer (`python -m tessera.compiler.generated_docs --check`), including `support_table`, `e2e_op_coverage`, `surface_status`, and target maps. |
| 2 | `tests_manifest_smoke` | A runnable or compile-only row in `tests_manifest.py` no longer smoke-passes (`python -m tessera.cli.surface_audit --surface=tests --check`). |
| 3 | `canonicals_native_dispatch` | `matmul_softmax_matmul` canonical doesn't actually dispatch its fused MSL kernel on Darwin (regression in driver, runtime shim, or canonical wiring). |
| 4 | `apple_cpu_execution_kind_bench` | matmul-vs-numpy ratio gate breaks (Tessera left the Accelerate fast lane). |
| 5 | `spectral_correctness_proof` | Stockham FFT correctness sentinel disagrees with naive DFT beyond 1e-3 tolerance. |
| 6 | `apple_gpu_hardware_marked_tests` | Any `@pytest.mark.hardware_apple_gpu` test under `tests/unit/` fails on the Darwin host. pytest exit code 5 (no tests collected) is treated as a pass for this gate only. |

`scripts/validate.sh` runs `release_gate.py --target=apple_gpu` as part of the
CPU validation spine whenever it executes on Darwin.

The gate runs in **under 30 seconds** on Apple Silicon when the
build artifacts are warm.  Cold runs (including the C++ spectral
correctness binary build) add ~10 seconds.

## What the gate does NOT verify

The gate is an *external-release* blocker, not an internal
correctness oracle.  These are intentionally out of scope:

* **End-to-end model training / inference correctness** — covered
  by the Phase D + reasoning-model tests in `tests/unit/`, not by
  the gate.  Promote those tests to the
  `@pytest.mark.hardware_apple_gpu` lane when they earn it.
* **Performance regression** — the gate uses ratio-based smoke
  bounds (3× tolerance, 1e-3 correctness), not perf-gate bounds.
  Perf gates live in `tests/performance/` and run on a separate
  cadence.
* **Documentation prose accuracy** — `claim_lint` catches overclaim
  language; the release gate trusts that the docs match the
  manifests because the manifest drift gates fail otherwise.

## How releases run the gate

```bash
# From the repo root on a Darwin machine.
python scripts/release_gate.py --target=apple_gpu

# Expected exit code: 0
# Expected last line: "[release_gate:apple_gpu] all <N> gates passed"
```

If the gate exits non-zero:

1. **Do not tag the release.** Roll the version back to the last
   passing commit.
2. Read the gate's stderr — each failure includes the failing
   gate's name + captured output tail.
3. Fix the root cause (almost always a manifest / dashboard /
   canonical drift) and re-run the gate before tagging.

## NVIDIA, ROCm, and x86 release gates

`release_gate.py` also accepts `--target=nvidia_sm90` and `--target=rocm`.
Both run the two hardware-neutral structure gates only
(`_NVIDIA_STRUCTURE_GATES` and `_ROCM_STRUCTURE_GATES` are empty) — enough to
flag a stale `nvidia_sm90_target_map.md` / `rocm_target_map.md`, but not
hardware proof. Hardware lanes are append-only additions to
`scripts/release_gate.py::_GATE_MATRIX`.

> **Corrected 2027-01-01:** this section used to make NVIDIA and ROCm release
> gating wait on Phase G (H100) and Phase H (MI300X) bring-up. That is no longer
> the trigger. Datacenter parts (sm_90 / datacenter sm_100, CDNA/MI300) are
> future features, not release gates (owner, 2026-09-25). The fleet's
> executing parts are sm_120 (RTX 5070), gfx1151 and gfx1201 — RDNA parts that
> use WMMA, not MFMA — and their exact-device proof runs through local,
> per-backend gate scripts rather than `release_gate.py`:
>
> | Script | Scope |
> |---|---|
> | `scripts/run_nvidia_release_gate.sh [--layer cpu\|compiler\|device\|performance\|all]` | Local exact-device sm_120 proof (NVIDIA-TEST-7). Layers stay separate; a `flock` allows one proof per host; reports go under `artifacts/nvidia-release/`. |
> | `scripts/run_apple_metal4_release_gate.sh [--publish-dir PATH]` | Local exact-device Apple M1 Max / Apple7 Metal 4 proof (APPLE-CI-1). Requires a Darwin arm64 host and a clean tested commit; reports go under `artifacts/apple-release/`. |
> | `scripts/run_x86_amx_release_gate.sh` | Intel AMX-INT8 device gate (X86-3). AMX is a retired target (superseded by ACE) and no fleet host has AMX, so this gate has no host to run on; do not read it as an x86 release path. |
>
> There is no ROCm exact-device release-gate script; gfx1151 and gfx1201
> evidence is recorded per device and never transfers between the two.
> None of these scripts runs on a GitHub runner, and none is a
> `release_gate.py` target. Which ops execute on which device is read from
> [`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md),
> never from this table.

## Audit trail

| Change | Date | Effect |
|---|---|---|
| Policy created | 2026-05-20 | Apple follow-up #4 — `--target=apple_gpu` becomes the canonical Apple release blocker.  Gate matrix: structure + Apple-specific gates. |
| `matmul_softmax_matmul` promoted to native dispatch | 2026-05-20 | Apple follow-up #5 / phase E.  Removes a `REFERENCE_FORCED` from the happy path; canonical now exercises the real fused MSL kernel. |
| `matmul_gelu` canonical added | 2026-05-20 | Apple follow-up #1.  Second generic-tensor canonical to dispatch through the unified proof envelope. |
| `visual_complex_fused` canonical added | 2026-05-20 | Apple follow-up #2.  Visual Complex (M7) surface — 4 fused kernels in one report.  Required the `complex.stereographic` dtype-preservation fix. |
| Re-verified against code | 2027-01-01 | Gate table and commands checked against `scripts/release_gate.py`; the NVIDIA/ROCm section corrected (datacenter bring-up is no longer the trigger) and the local per-backend gate scripts listed. No gate changed. |
