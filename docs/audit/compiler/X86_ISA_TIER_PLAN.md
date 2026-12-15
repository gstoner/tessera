---
audit_role: plan
plan_state: open
owner: x86 backend / compiler foundation
last_updated: 2026-12-14
---

# x86 ISA tiers: what to do now, and what waits

Discovery: [compiler map](README.md). Global sequencing defers to
[INTEGRATED_COMPILER_PLAN.md](INTEGRATED_COMPILER_PLAN.md); this plan owns only
the x86 ISA-tier question, its three near-term slices and the triggers for the
deferred work.

Synchronization key: X86-ISA-TIER-2026-12-13.
Owning item: `X86-ISA-TIER-1` in [the x86 queue](../backend/x86/todo.md).
Related: E2E-REAL-6 (one compiler authority), Decisions #11, #19, #28, #29,
#31.

**Rescoped 2026-12-14.** The 2026-12-13 draft planned a full tier model
(`#tessera_x86.target<level, features>`, a semantic numerics key, a migration
of every `zen5-avx512` site, a multi-tier AOT image, and retirement of the C
kernel lane, slices T0–T6). Re-read against main, most of it has no reader in
the fleet today; §2 says why and §4 keeps the design notes for when one
appears.

## 1. Facts this plan rests on

Measured on origin/main (2026-12-14) unless stated:

* **The default CPU path already adapts to the host.** A plain `@jit` CPU call
  runs through `tools/tessera-jit` (linalg → vector → LLVM → ORC), which takes
  its target from `JITTargetMachineBuilder::detectHost()`
  (`tessera_jit.cpp`). It builds AVX2 code on Zen 2, AVX-512 code on Zen 5 and
  arm64 code on the Mac.
* **Its register tile is fixed at `[8, 16, 16]`** (`tessera_jit.cpp`, GEMM
  `tile_using_for`). With 8-lane ymm that needs all 16 registers as
  accumulators on an AVX2 host, before the B loads and the broadcast, so it
  should spill there. Not measured yet.
* **The `x86` target lane is AVX-512 only.** All 87 `x86` rows of
  `generated/runtime_execution_matrix.md` are `native_cpu` / `cpu_avx512`:
  hand-written AVX-512 C kernels reached through `tessera-x86-executable` →
  `func.call` + `tessera_x86.abi_call`. `x86_64_base` is a scalar image for
  softmax and reduction only.
* **The only fleet host without AVX-512 is The-Super-Bear** (Zen 2; avx2, fma,
  f16c), the NVIDIA box. x86 proof stays on the Zen 5 hosts (Princess-Luna,
  Tajasarus).
* **Super-Bear's `build/` has had `TESSERA_BUILD_X86_BACKEND=ON` since
  2026-12-10** and registers `tessera_x86` (corrected 2026-12-14; the
  original draft said OFF). Its ~670 x86 failures came from the environment,
  not the build: the sm_120 lane's `TESSERA_OPT` names the NVIDIA-only
  `build-nvidia-cuda` driver, which lacks the dialect, and the compile tests
  then fail with `tessera_x86 Target IR is unavailable` (`TileToX86Pass.cpp`).
  With the box's own `build/` they pass or skip.
* **Three `tessera_x86` directives have no producer:**
  `avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`. Each carries a
  Decision #29 waiver in `tests/unit/test_ods_op_has_consumer.py`
  (`_R_X86_DIRECTIVE`) and is named only by `x86_target_ir.mlir`.
* **CPU features are not in the toolchain identity** (`toolchain_identity.py`
  collapses every `x86*` arch to family `cpu`, keyed on the LLVM pin only).
  But `benchmarks/baselines/autotune_corpus.json` holds no x86 or cpu rows, so
  nothing reads that gap today.

## 2. Why the full tier model waits

1. The adaptation the tier model was for already happens, implicitly, in the
   default CPU path. A named tier adds value only when code is compiled on one
   machine and run on another (an AOT image, a shared cache). Tessera does
   neither for x86 today.
2. A v3 tier in the `x86` target lane would run on one fleet host, the NVIDIA
   box, whose CPU is not an x86 proof host. Nothing routes work there.
3. The cost sits in identity and churn: `zen5-avx512` appears at 159 sites,
   including what identifies a built artifact and committed baselines.
4. Retiring the C-kernel lane as a lowering authority is E2E-REAL-6 work and
   takes that program's order, not this plan's.

## 3. Slices now

| Slice | Content | Gate | Host |
|---|---|---|---|
| S1 — **landed 2026-12-14** | `backend_absence.py` converts `tessera_x86 Target IR is unavailable` to a skip only when the selected driver lacks the dialect (naming the driver); `x86_native.unavailable_reason_for_architecture()` and `runtime._x86_elementwise_unavailable_reason()` name the real cause, and every misleading x86 skip quotes them (on Super-Bear 1,017 skips said "not built/loadable", "compiler/shared library unavailable" or "needs a C compiler" on a host whose library is built and loads but whose CPU lacks AVX-512) | **Super-Bear:** 1332 passed / 0 failed with `build/`; 644 passed / 0 failed with the NVIDIA-only `TESSERA_OPT` (669 former failures now skips naming that driver). **Princess-Luna (Zen 5 control):** 3059 passed / 0 failed. Mac: 0 failed | Super-Bear, Princess-Luna, Mac |
| S2 | Delete the three producer-less directives (`avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`) from `TesseraX86Ops.td`, their fixture lines and their waivers; lower `_WAIVER_CEILING` by 3 | `test_ods_op_has_consumer.py`, `test_target_ir_contract.py`, phase2 x86 lit fixtures pass; fleet lit union holds | Mac (the non-AVX-512 lit host) + a Zen 5 box |
| S3 | `tessera-jit` picks the GEMM register tile from the host target's vector width and register count instead of the fixed `[8, 16, 16]` (e.g. 6×16 f32 on AVX2: 12 accumulators + 2 B + 1 broadcast) | paired, interleaved GEMM timing old vs new on Super-Bear; no regression on a Zen 5 host or the Mac (each its own lane); results tolerance-equal to numpy | Super-Bear, Tajasarus, Mac |

S3 is a performance change, so each host's result is its own claim and none
transfers. The arm64 Mac runs the same fixed tile; whether it spills there is
measured in S3, not assumed.

## 4. Deferred, with the trigger that reopens each

| Deferred work | Reopen when |
|---|---|
| Explicit tier attribute (`x86-64-v2/v3/v4` + features) on generated functions, replacing `detectHost()` | x86 code is compiled on one host and run on another (AOT export, a shared compile cache), or a non-AVX-512 x86 target becomes a goal |
| Host CPU level/features in the `cpu` toolchain identity (Decision #11) | x86 or CPU-JIT rows enter the autotune corpus |
| Multi-tier AOT image with a load-time resolver | an AOT x86 artifact must run on more than one CPU generation; keep C kernels (whole-target `-mavx512*`) out of any shared image (the SIGILL class in Decision #19) |
| `x86_64_v3` in the `x86` target lane | a v3-only x86 host becomes a proof host |
| Retiring `tessera-x86-executable` as a lowering authority | E2E-REAL-6 reaches the x86 families, family by family with a differential (Decision #31); C kernels stay as arbiter candidates (Decision #28) |
| `tessera_x86` ops for bf16 dot (`vdpbf16ps`) and u8×s8 dot (`vpdpbusd`) | a generated v4 path needs them; MLIR 23's `x86` dialect has `avx512.dot` (bf16) but its int8 dots are signed×signed `vpdpbssd`, which no fleet host has, so u8×s8 has no upstream op |

Design notes kept for that work, from the 2026-12-13 review: levels are
performance keys (Decision #21a); what must not change silently is a numerics
key (reduction order, contraction, transcendental implementation, denormal
mode), and tiers are tolerance-equal under one key, never bit-equal; selection
between tiers is measured, not "highest wins"; Strix Halo's AVX-512 datapath
width is unverified. The full draft is in git history at 5e2e7ecaf.
