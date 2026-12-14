# gfx1151 autotune rows re-recorded under ROCm 10.2 — 2026-12-13

Sync `ROCM-10.2-WSL-ROCDXG-2026-12-13` (ROCm todo). Logs are `.txt` because the
repo ignores `*.log`.

**Why.** The toolchain pins moved from ROCm 10.0 / HIP 7.15 to ROCm 10.2 / HIP
7.17. That changes the Decision #11 toolchain digest (`sha256:4f528f65…` to
`sha256:8a276945…`), so all 16 `rocm:gfx1151` rows became stale. That is the
design: a measurement is valid only for the toolchain that produced it.
`test_rocm_route_warm_starts_from_committed_gfx1151_corpus` caught it on both
AMD boxes. The rows were re-measured, not re-stamped.

**Host and commit.**

- Host: Princess-Luna (gfx1151, Ubuntu 26.04 WSL2).
- Toolkit: `ROCM_PATH=~/rocdxg-up/root102fix`, which is ROCm 10.2 with the
  source-built librocdxg (`docs/audit/backend/rocm/ROCM_10_2_WSL2_ROOT_CAUSE.md`
  §11).
- Commit: fresh worktree detached at `3135d7c31` (`claude/rocm-10.2-pin`),
  clean before and after the build.
- Build tree: its own `build/`, configured with the box's main-tree
  `TESSERA_*` switches, toolkit paths on the 10.2 root, and the pins at
  `TESSERA_REQUIRED_ROCM_VERSION=10.2` / `TESSERA_REQUIRED_HIP_VERSION=7.17`.
  `ninja -C build` returned rc 0.
- Every recorder ran under `flock /tmp/tessera-timing.lock`.

**Files.**

- `gfx1151_paged_kv.{json,txt}`: output of
  `benchmarks/rocm/record_paged_kv_corpus.py` (defaults), the 8
  `paged_kv_decode` rows.
- `gfx1151_fused.txt`: output of `benchmarks/rocm/record_autotune_separation.py`
  (defaults; timer `device_event`), the 8 `fused_region` rows.

**What changed in the rows.**

- Toolchain identity and digest.
- Fresh timings and separations.
- In each delegate identity, the disassembler (AMD LLVM 23.0.0git to
  24.0.0git, ROCm 10.2's bundled one) and the kernel-descriptor digest. The
  normalized instruction-stream digests are unchanged.

**Winners.**

- All 8 `fused_region` winners are unchanged: `rocm_generic_hip` at 64³ end to
  end, `rocm_wmma_gemm` everywhere else. All 8 are separated.
- 7 of the 8 paged-KV winners are unchanged.
- At T=8192 end to end the winner flipped from `direct` to `gather_fa`. That
  row is **not separated**, so the warm start does not serve it; the flip is
  within noise.

**Integrity checks.**

- The recorders re-wrote the corpus in a different record order. It was put
  back in the committed order, keyed on
  (device, op, bucket, timing, dtype, layout, numeric_policy).
- The 108 non-ROCm rows are byte-identical. Only the 16 gfx1151 records
  differ.

**Serving check.** In the same worktree after the re-record,
`tests/unit -k "autotune or corpus"` gave 352 passed, 8 skipped. That run
includes the warm-start test above.
