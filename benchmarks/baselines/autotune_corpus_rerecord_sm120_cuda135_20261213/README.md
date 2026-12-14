# sm_120 rows re-recorded under the CUDA 13.5 pins — 2026-12-13

Sync `CUDA-13.5-PIN-2026-12-13` ([NVIDIA queue](../../../docs/audit/backend/nvidia/todo.md)).
Same procedure, recorder, finalizer and shape lists as
[`autotune_corpus_rerecord_sm120_launch_integrity_20260927/`](../autotune_corpus_rerecord_sm120_launch_integrity_20260927/README.md);
its `check_emitted_identity.py` and `summarize_rerecord.py` were run in place.
Logs are `.txt` because the repo ignores `*.log`.

**Why every sm_120 row was re-measured (none re-stamped).** The pins moved
CUDA 13.4 / PTX ISA 9.4 / driver 610.88 → CUDA 13.5 / PTX ISA 9.5 / driver
621.47. The toolchain identity is part of every autotune key (Decision #11), so
all 108 `nvidia:sm_120` rows became stale. A measurement is only valid for the
code that produced it, so each row was timed again rather than given the new
digest.

**Host, commit, trees.** The-Super-Bear (RTX 5070 sm_120, WSL2), Windows driver
621.47 (`cuDriverGetVersion` 13050; its JIT accepts PTX ≤ 9.5 and refuses 9.6
with rc 222), CUDA 13.5.1 / nvcc V13.5.79. Own worktree
`~/programming/tessera-wt-cuda135` at `035ec70aa` (the pin commit), clean except
this directory (`sm120_host.txt`, `dirty=1`). `build/` and `build-nvidia-cuda/`
were configured from scratch against 13.5 with the main tree's toggles and
`TESSERA_CUDA_ARCH` (sm_120 / sm_120a), and fully built; `ninja -n` reported no
work in both. Shipped GEMM `sha256:198b85b3…` (unchanged), PTX bridge
`sha256:f72cf1b4…`. New toolchain digest
`sha256:e707a9f42b0c68077ca3bf5ccedd530be84c963e1c2d7ddb66481300044e4988`.
0 compute apps before recording; all device work ran under
`flock /tmp/tessera-timing.lock` with nothing else on the GPU.

## Steps

1. `record_autotune_corpus.py` twice (`sm120_record_run{1,2}.txt`), each into
   an empty `TESSERA_AUTOTUNE_CORPUS`, with the shape lists of the 09-27
   README.
2. `finalize_test5_corpus.py` with `nvidia_sm120_test5_route_resources.json`
   (`finalize.txt`). The route-resource manifest is not toolchain-keyed and was
   not re-captured; its Nsight Compute facts are from the 13.4-era captures.
3. `benchmark_serving.py --update-corpus` (`sm120_serving.txt`,
   `sm120_serving_rows.json`).
4. `summarize_rerecord.py --devices nvidia:sm_120` into the committed corpus
   (`sm120_finalize_summary.txt`), which restores record order.
5. `record_autotune_reproducibility.py` (`sm120_reproducibility.txt`) →
   `../nvidia_sm120_autotune_reproducibility.json`.
6. `check_emitted_identity.py` (`sm120_serve_and_miss_check.txt`).

## Results

- 108 sm_120 rows changed, 0 lost, 0 new. The 16 `rocm:gfx1151` rows are
  byte-identical (this branch keeps the ROCm 10.0 pins, so they are not stale
  here).
- 13 winner changes, all between candidates already in each row's timed set
  (listed in `sm120_finalize_summary.txt`). Most are small-shape matmul rows
  where the tile and `mma.sync` lanes swap order, plus the tf32 native vs
  composed lanes for attention, fused and gated. They are recorded as measured
  and are not claimed as CUDA 13.5 effects: two runs on one toolchain do not
  separate toolchain from run-to-run variance.
- Registry: 96 sm_120 rows, 93 `selector_eligible` (was 92). No timed
  candidate is missing its identity, and no row has an unmeasured candidate.
- Reproducibility: the kernel cache key is identical across two runs, and all
  93 strict records are admitted. The compiler fingerprint is now
  `sha256:b8f23474…` (hash of `nvcc --version`). `KernelCache` is in-memory
  only, so its source-keyed entries cannot carry across toolchains.
- Identity check: rc 0. 96/96 registry identities match and 12/12 route rows
  match. With every emitter perturbed, 108/108 rows miss their identity, and
  every row misses under at least one single perturbation.
- Stale check after the merge: `{}` (no stale records under the live pins).

## Device suite A/B (context, not part of the corpus)

`tests/device/nvidia` was run in full twice on the same box and driver:

| Run | Result |
|---|---|
| This branch, CUDA 13.5 | 520 failed, 6031 passed, 59 skipped |
| `main` at `6b487c95b`, CUDA 13.4 trees | 520 failed, 6031 passed, 59 skipped |

The two failure sets are identical: 0 fail only on 13.5, 0 fail only on 13.4.
So the 520 failures predate this pin move, and none is attributed to it. Most
depend on test order: `test_scheduled_semantic_kernels.py` fails 209 in the
sweep but 4 alone. Those 4 are last-ulp fp16 softmax parity cases, and main
fails the same 4. Both runs used driver 621.47, so this A/B cannot clear the
driver. The failures are not investigated here.
