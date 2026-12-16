---
audit_role: plan
plan_state: open
owner: x86 backend / compiler foundation
last_updated: 2026-12-15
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
* **Its opt-in vectorize lane (`TESSERA_JIT_VECTORIZE`) tiled every matmul
  `[8, 16, 16]`** (`tessera_jit.cpp`, GEMM `tile_using_for`; corrected
  2026-12-14: the lane is opt-in, so a default `@jit` matmul takes the scalar
  loop lowering and LLVM's loop vectorizer, not this tile). With 8-lane ymm
  that tile needs all 16 registers as accumulators on an AVX2 host, and on
  NEON 32 of 4 lanes, before the B loads and the broadcast. S3 derives it
  from the host.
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
* **Three `tessera_x86` directives had no producer:**
  `avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`, each with a
  Decision #29 waiver and named only by `x86_target_ir.mlir`. Deleted by S2
  (2026-12-14).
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
   **Superseded 2026-12-15 by owner decision:** v3 is now a target and
   Super-Bear is its proof host (§5).
3. The cost sits in identity and churn: `zen5-avx512` appears at 159 sites,
   including what identifies a built artifact and committed baselines.
4. Retiring the C-kernel lane as a lowering authority is E2E-REAL-6 work and
   takes that program's order, not this plan's.

## 3. Slices now

| Slice | Content | Gate | Host |
|---|---|---|---|
| S1 — **landed 2026-12-14** | `backend_absence.py` converts `tessera_x86 Target IR is unavailable` to a skip only when the selected driver lacks the dialect (naming the driver); `x86_native.unavailable_reason_for_architecture()` and `runtime._x86_elementwise_unavailable_reason()` name the real cause, and every misleading x86 skip quotes them (on Super-Bear 1,017 skips said "not built/loadable", "compiler/shared library unavailable" or "needs a C compiler" on a host whose library is built and loads but whose CPU lacks AVX-512) | **Super-Bear:** 1332 passed / 0 failed with `build/`; 644 passed / 0 failed with the NVIDIA-only `TESSERA_OPT` (669 former failures now skips naming that driver). **Princess-Luna (Zen 5 control):** 3059 passed / 0 failed. Mac: 0 failed | Super-Bear, Princess-Luna, Mac |
| S2 — **landed 2026-12-14** | Deleted the three producer-less directives (`avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`) from `TesseraX86Ops.td`, their fixture lines and their waivers; `_WAIVER_CEILING` 73 → 70, `_DECLARED_OP_RECORDS` 709 → 706; `target_ir_membership` and `alpha_scoreboard` regenerated | **Mac:** phase2 lit 181 passed / 32 unsupported / 0 failed; `test_ods_op_has_consumer.py` + `test_target_ir_contract.py` + `test_native_cpu_jit.py` 0 failed. **Tajasarus (Zen 5, LLVM 23.1.1, assertions OFF):** phase2 lit 210 passed / 3 unsupported / 0 failed incl. both x86 fixtures; the same three unit files 836 passed / 0 failed | Mac, Tajasarus |
| S3 — **landed 2026-12-14** | `tessera-jit` derives the matmul register tile's M from the host (`llvm::sys` triple + CPU features): the largest power of two whose accumulators plus N/lanes B vectors plus one broadcast fit the register file. AVX-512 keeps `[8, 16, 16]`; AVX2 and NEON get `[4, 16, 16]`. M stays a power of two because a non-dividing tile makes dynamic slices and drops the lane to scalar loops (so not the BLIS 6×16). `TESSERA_JIT_REG_TILES="M,N,K"` pins a tile; `tessera_jit_register_tile` / `_jit_boundary.register_tile()` report it | Paired, interleaved f32 GEMM, 15 rounds × best-of-5, results checked against numpy. **Mac (M1 Max, NEON):** host `[4,16,16]` takes 0.770 / 0.759 / 0.663 × the old tile's time at n = 256 / 512 / 1024 (66→87, 68→90, 58→87 GFLOP/s); `[8,8,16]` measured the same within 2%. **Tajasarus (Zen 5):** host tile unchanged, 0.998–1.002×; a forced `[4,16,16]` would cost 1.07–1.25×. **Super-Bear (Threadripper 3970X, Zen 2, AVX2):** host `[4,16,16]` takes 0.748 / 0.815 / 0.772 × the old tile's time at n = 256 / 512 / 1024 (71→96, 67→83, 62→80 GFLOP/s); `[8,8,16]` is slower than the host tile at every size (0.806 / 0.872 / 0.913 ×). Its `test_native_cpu_jit.py` run fails only `test_low_precision_attention_runs_through_jit[bf16]`, which main (6b487c95b) fails identically there (Zen 2 has no AVX512-BF16) | Mac, Tajasarus, Super-Bear |

S3 is a performance change, so each host's result is its own claim and none
transfers: the Mac's gain says nothing about AVX2, so Super-Bear was measured
on its own (2026-12-14, after WSL came back up).

**Follow-up landed 2026-12-15: the CPU JIT compile cache keys on its codegen
settings.** `_jit_boundary.compile_module` keyed on MLIR text alone, so
changing `TESSERA_JIT_VECTORIZE`, `TESSERA_JIT_VECTORIZE_MAXDIM`,
`TESSERA_JIT_CACHE_TILES` or `TESSERA_JIT_REG_TILES` inside one process reused
the engine built under the old value (results stayed correct; the setting was
silently ignored, and S3's A/B harness had to turn the cache off). The key now
carries each variable's value, with unset distinct from `""` (the C++ side
tests `TESSERA_JIT_VECTORIZE` for presence). `test_jit_cache_env_key.py`
(no built library needed) fails if `tessera_jit.cpp` reads a `TESSERA_JIT_*`
variable classified neither as codegen nor as print-only (`TRACE`, `DUMP`).

**Landed ahead of its trigger 2026-12-15: the `cpu` toolchain identity carries
the host CPU.** §4's trigger (x86 or CPU-JIT rows in the autotune corpus) had
not fired — the committed corpus holds only NVIDIA and ROCm rows — but S3 made
the JIT's code depend on the host, so it was done first rather than after the
first wrong reuse. `toolchain_identity("cpu" | "x86" | …)` now adds
`cpu_machine`, `cpu_model`, `cpu_level` (the x86-64 psABI level, `x86-64` to
`x86-64-v4`; the architecture name elsewhere) and `cpu_isa_features` (the
present members of a fixed codegen-relevant list, `CPU_ISA_FEATURES`), read
from `/proc/cpuinfo` or the absolute `/usr/sbin/sysctl`, so every cache keyed
on that identity (`autotune_v2`, the arbiter corpus, `flywheel`,
`tuned_dispatch`) misses on a different CPU. The model name is required, not
decoration: Princess-Luna and Tajasarus report identical `/proc/cpuinfo` flags,
so the feature set alone would merge them. The list is fixed so a kernel update
that reports a new, unrelated flag does not discard CPU measurements; a host
that cannot be read records `unavailable`, never a guess.

## 4. Deferred, with the trigger that reopens each

| Deferred work | Reopen when |
|---|---|
| A level carried in the IR (`#tessera_x86.target<level, features>` on generated functions) rather than a JIT setting | x86 code is compiled on one host and run on another (AOT export, a shared compile cache); V1 below already lets the JIT compile for a named level |
| Multi-tier AOT image with a load-time resolver | an AOT x86 artifact must run on more than one CPU generation; keep C kernels (whole-target `-mavx512*`) out of any shared image (the SIGILL class in Decision #19) |
| A v3 image in the `x86` target lane's C-kernel route (`tessera-x86-executable`) | not planned: the owner's direction (§5) is v3 through generated code; the C kernels stay AVX-512 arbiter candidates (Decision #28) |
| Retiring `tessera-x86-executable` as a lowering authority | E2E-REAL-6 reaches the x86 families, family by family with a differential (Decision #31); C kernels stay as arbiter candidates (Decision #28) |
| `tessera_x86` ops for bf16 dot (`vdpbf16ps`) and u8×s8 dot (`vpdpbusd`) | a generated v4 path needs them; MLIR 23's `x86` dialect has `avx512.dot` (bf16) but its int8 dots are signed×signed `vpdpbssd`, which no fleet host has, so u8×s8 has no upstream op |

Design notes kept for that work, from the 2026-12-13 review: levels are
performance keys (Decision #21a); what must not change silently is a numerics
key (reduction order, contraction, transcendental implementation, denormal
mode), and tiers are tolerance-equal under one key, never bit-equal; selection
between tiers is measured, not "highest wins"; Strix Halo's AVX-512 datapath
width is unverified. The full draft is in git history at 5e2e7ecaf.

## 5. x86-64-v3 as a target (owner decision 2026-12-15)

The owner made **x86-64-v3 (AVX2, FMA, F16C, BMI; no AVX-512) a supported x86
target**, reopening two §4 rows. The direction is a backend that scales from a
base without AVX-512 up to AVX-512 on the MLIR/LLVM flow — overlapping
instruction sets, one code path — not a second set of hand-written kernels.
**Proof hosts:** Super-Bear (Zen 2) is the only fleet x86 without AVX-512, so
it alone can show v3 code runs where v4 is absent; Tajasarus and Princess-Luna
(Zen 5, v4) must also run v3 code, since a level is a subset of the one above.
A v4 host cannot show a v3 build is free of AVX-512 by running it (Decision
#19's standing lesson), so that claim is checked on the generated object.

| Slice | What | State |
|---|---|---|
| V1 | `TESSERA_JIT_TARGET=x86-64[-v2\|-v3\|-v4]` makes `tessera-jit` compile for that level: one `TargetMachine` with that CPU drives both the LLVM optimizer and the code generator (it is passed to `ExecutionEngine::create`, not only to the optimizer), the vectorize lane's register tile follows the level, and a host that lacks a level's features refuses the compile naming them. Unset or `host` keeps `detectHost()`. `_jit_boundary.jit_target()` reports it; the compile cache keys on it; `TESSERA_JIT_OBJECT_DUMP` writes the generated object | **landed 2026-12-15** (evidence below) |
| V2 | Route the `x86` target's families through generated code at a declared level, family by family with a differential against the C kernels (E2E-REAL-6, Decision #31). Design (owner, 2026-12-15): the x86 route's own Tile kernels are lowered to LLVM, not handed to `tessera-jit` -- one lowering authority | **elementwise unary/binary landed 2026-12-15**; the canonical x86 selector takes a declared level (`x86_level`) 2026-12-16; predicate, compare, logical, bitwise and where 2026-12-16; transcendental (not lgamma/digamma), pow and silu_mul 2026-12-16 (evidence below); non-elementwise families open |
| V3 | Paired v3-vs-v4 timing on Zen 5 per family, so the arbiter can pick between levels on measurement (Decision #28) | open |

**V1 evidence (2026-12-15).** A vectorized f32 `matmul + add` run through
`@jit(target="cpu")` at each level, with `TESSERA_JIT_OBJECT_DUMP` and
`llvm-objdump -d`; every run is counted by the JIT's invocation counter and
checked against numpy. Registers in the generated object, N = 256:

| Host | `x86-64`, `-v2` | `-v3` | `-v4` | `host` |
|---|---|---|---|---|
| Tajasarus (Zen 5) | ran; no ymm/zmm | ran; 1197 ymm, 0 zmm | ran; 704 zmm | ran; 756 zmm |
| Princess-Luna (Zen 5) | ran; no ymm/zmm | ran; 1197 ymm, 0 zmm | ran; 704 zmm | ran; 756 zmm |
| Super-Bear (Zen 2) | ran; no ymm/zmm | ran; 1197 ymm, 0 zmm | **refused**: lacks avx512f, avx512bw, avx512cd, avx512dq, avx512vl | ran; same register counts as `-v3` |
| Mac (M1 Max) | refused: needs an x86_64 host | same | same | ran (NEON) |

`test_native_cpu_jit.py` + `test_jit_cache_env_key.py` with a library built
from the PR head (10ced7a4d): Tajasarus 49 passed, Princess-Luna 49 passed
(both include `test_v3_build_carries_no_avx512`, which also requires the v4
build to show zmm so the check is not blind), Super-Bear 47 passed / 2 skipped
(v4), Mac 40 passed / 9 skipped (x86-only checks). Timings from these runs are
single-process best-of-7 and are not a performance claim; V3 owns paired
measurement.

**Software float conversions (Codex review, PR #1110).** No named level
includes AVX512-BF16, and `x86-64` / `x86-64-v2` lack F16C, so the JIT's code
calls `__truncsfbf2`, `__extendhfsf2` and `__truncsfhf2`, which the process
does not reliably export. `tessera-jit` now resolves all three in-process
(bit manipulation only). This also fixed Super-Bear's long-standing host-mode
bf16 failure, which had the same cause. Checked on Tajasarus against the
hardware for all 65536 halves and all 2^32 floats: both f16 conversions are
bit-exact (NaNs compared as NaN). `__truncsfbf2` is bit-exact against
`vcvtneps2bf16` except on f32 denormal inputs, which the instruction flushes
to signed zero and the helper rounds (compiler-rt semantics). **So bf16
results on denormal inputs differ between `host` mode on an AVX512-BF16 part
and an explicit level** — the denormal-mode numerics key in the design notes
above, measured; levels are tolerance-equal, not bit-equal.

**V2 first family (2026-12-15): elementwise unary and binary f32.** The x86
Target IR calls the hand-written `tessera_x86_avx512_{unary,binary}_f32`. With
`tessera-x86-executable{... level=<level>}` (Python:
`x86_native.package_elementwise(..., level=...)`), the new
`tessera-x86-generate-elementwise` pass gives that call a compiler-generated
definition with the same C ABI, specialized to its kind: a vector loop at the
level's f32 width (4 / 4 / 8 / 16 lanes for `x86-64` / `-v2` / `-v3` / `-v4`)
plus a scalar tail, in `scf` + `arith` + `math` ops. `tessera-x86-generated-
to-llvm` lowers it, and `mlir-translate`, `llc -mcpu=<level>` and `ld.lld
-shared` build the image. The runtime launch path is unchanged. The
`tessera_x86.abi_call` marker records `abi = "tessera_x86_generated"` and the
level, so the arbiter can tell generated work from delegated shim work
(Decision #28). Families other than elementwise unary/binary refuse a level.

| Host | IEEE reference, every level it can run (9 unary + 8 binary kinds, n = 1, 7, 33, 1000) | AVX-512 C kernel, bit for bit | image registers |
|---|---|---|---|
| Tajasarus (Zen 5) | all four levels pass | pass, all levels | pass |
| Princess-Luna (Zen 5) | all four levels pass | pass, all levels | pass |
| Super-Bear (Zen 2) | `x86-64`, `-v2`, `-v3` pass; v4 refused naming the missing AVX-512 features | n/a (no AVX-512) | pass |

`test_x86_generated_elementwise.py`: Tajasarus 346 passed, Princess-Luna 346
passed, Super-Bear 210 passed / 136 skipped (v4 and C-kernel cases). The image
check disassembles the generated object: `-v3` carries ymm and no zmm, `-v4`
zmm, `x86-64` neither. Lit fixture `phase2/x86_generated_elementwise.mlir`
passes on Tajasarus (assertions-ON LLVM), where phase2 is 214/214 and the x86
unit suites are 3566 passed / 173 skipped. **One semantic difference is kept
on purpose:** the C kernel computes `mod` fused in its 16-lane body but
unfused in its scalar tail; the generated kernel fuses everywhere, so it
equals the C kernel's body and is compared to it only on tail-free lengths.

**V2 selector (2026-12-16): `canonical_compile(module, target="x86",
options={"x86_level": level})`.** The canonical x86 selector is
`driver.canonical_compile_options`; it turns native packaging on only when a
module meets the measured promotion rules *and* the host has AVX-512, so
Super-Bear never packaged anything. (The earlier note here said
`@jit(target="x86")` makes that choice; it does not -- the forward `@jit` call
compiles a CPU plan and does not take the x86 native descriptor route, so the
selector is where a level belongs.) With `x86_level`:

* elementwise unary/binary f32 is admitted and packaged as generated code for
  that level (`x86_native.generated_level_refusal` is the admission);
* any other family, an unknown level, a level the host cannot run, missing
  LLVM tools, `package_native=False`, or `x86_level` on another target refuse
  with the reason. A level is a contract about the code, so it never falls
  back to the AVX-512 kernels silently (Decision #21a);
* the measured promotion thresholds are **not** applied: they compare the
  AVX-512 C kernels with the retained route, and say nothing about generated
  code. A 33-element binary op, which the AVX-512 selector retains, is
  packaged at a declared level;
* the level is recorded on the `x86-native-package` trace event and in the
  package provenance.

Without `x86_level` nothing changes. Choosing a level automatically (for
example v3 on a host without AVX-512) is a measured decision and belongs to V3.

**V2 exact elementwise families (2026-12-16): predicate, compare, logical,
bitwise, where.** `tessera-x86-generate-elementwise` is now table-driven over
every exact elementwise C kernel: each family's C ABI, element types and kind
numbering. The lane count is the level's register width over the kernel's
widest element (16 / 16 / 32 / 64 bytes for `x86-64` / `-v2` / `-v3` / `-v4`),
so logical i8 runs 16 / 32 / 64 lanes and compare f32 -> bool runs 4 / 8 / 16.
The unary kinds of a binary-ABI family (logical `not`, bitwise `not` and
`popcount`) are passed a null second pointer by the Target IR and never load
it. Semantics follow the C kernels: compare is ordered except `ne`; `isfinite`
is ordered `|x| < inf`; any nonzero byte is a true bool. With these the
selector admits every exact elementwise family.

| Host | numpy reference, every level it can run (19 kinds, n = 1, 7, 33, 100, 1000) | AVX-512 C kernel, bit for bit | image registers |
|---|---|---|---|
| Tajasarus (Zen 5) | all four levels pass | pass, all levels | pass |
| Princess-Luna (Zen 5) | all four levels pass | pass, all levels | pass |
| Super-Bear (Zen 2) | `x86-64`, `-v2`, `-v3` pass; v4 refused naming the missing AVX-512 features | n/a (no AVX-512) | pass |

`test_x86_generated_elementwise.py` at 148c362f2: Tajasarus 812 passed /
1 skipped, Princess-Luna 812 passed / 1 skipped (the host-refusal test; both
run every level), Super-Bear 506 passed / 307 skipped (v4 and C-kernel cases).
The typed-logic, where, logical and bitwise suites plus pass metadata and the
pipeline registry: 390 passed on both Zen 5 boxes, 345 passed / 45 skipped on
Super-Bear. The lit fixture adds a logical i8 case (32-byte vectors at v3) and
a where case; phase2 has no failures on Tajasarus (assertions-ON LLVM), where
the x86 and canonical-compile unit suites are 4237 passed / 176 skipped.

**V2 approximated elementwise families (2026-12-16): transcendental, pow,
silu_mul.** The C kernels for these are Cephes/Abramowitz-Stegun polynomials
whose contract is libm within atol/rtol 2e-5 (their scalar tails *are* libm),
so the generated kernel answers to that budget, not to the C kernel's bits.
Each kind is emitted as `math` ops; the new pass
`tessera-x86-approximate-generated-math` (first step of
`tessera-x86-generated-to-llvm`) replaces them with MLIR's polynomial
approximations so they vectorize at the level, and **refuses any `math` op
left without one** rather than calling libm per element. Three things the
first measurement found and the slice fixed:

* **Large-argument trig.** MLIR's own sin/cos range reduction lost ~4e-4 by
  |x| ~ 8e3. The generated kernel now does a Cody-Waite reduction by pi/2
  with Cephes's three-part constant (no FMA needed) and runs the polynomial
  on |r| <= pi/4; lanes above |x| = 8192 are recomputed by `sinf`/`cosf`/
  `tanf` behind a branch taken only when some lane is out of range -- the C
  kernel's own rule. Checked against numpy to atol 1e-4 on |x| up to 1e6.
* **libm calls on the low levels.** The approximations emit `math.fma`,
  `floor` and `roundeven`; on `x86-64` / `-v2` (no FMA) and `x86-64` (no
  SSE4.1) LLVM made each a per-element `fmaf` / `floorf` / `roundevenf` call,
  so those images were not vector code. In approximated kernels only, fma
  becomes a multiply and an add and floor/roundeven the exact 2^23
  magic-number form (sign of zero kept). A test reads every image's
  undefined symbols at every level: none, except a trig kind's guarded libm.
* `math.copysign` (from the approximations) lowers to bit operations and is
  allowed.

lgamma and digamma have no `math` op and no approximation; the selector and
the pass refuse them by name.

Worst error over 65,536 inputs on the C kernels' test domains, as a fraction
of the budget (max |err| / (2e-5 + 2e-5 |ref|)), Tajasarus: every kind at
every level is at most 0.08 (atan; gelu 0.06 at `x86-64`/`-v2`, where its
inner term is unfused); the C kernel's worst is 0.03. Per kind the two are
comparable, each ahead on some kinds: the generated erf (0.01 vs 0.03) and
softplus are closer to libm than the C kernel's; the C kernel's sin, cos and
atan (0.00 vs 0.01-0.08) and log1p are closer than the generated.

| Host | budget vs numpy, every level it runs (19 transcendental kinds + pow + silu_mul; n = 1, 7, 33, 4096) + large trig | within 2x budget of the AVX-512 C kernel | no libm import, every level |
|---|---|---|---|
| Tajasarus (Zen 5) | all four levels pass | pass | pass |
| Princess-Luna (Zen 5) | all four levels pass | pass | pass |
| Super-Bear (Zen 2) | `x86-64`, `-v2`, `-v3` pass; v4 refused | n/a (no AVX-512) | pass |

`test_x86_generated_elementwise.py` at d18e27d31: Tajasarus and Princess-Luna
1076 passed / 1 skipped (the host-refusal test), Super-Bear 663 passed / 414
skipped (v4 and C-kernel cases). New lit fixtures
`phase2/x86_generated_approximated.mlir` (vector `math.exp` at v3; no fma,
floor or libm in the `x86-64` LLVM; the guarded `sinf` branch) and
`phase2/x86_generated_refused.mlir` (lgamma); phase2 216 with no failures on
Tajasarus (assertions-ON LLVM), where the x86 and canonical-compile unit
suites are 4502 passed / 179 skipped.

**Pre-existing, found here, not changed:** the *exact* families keep their
own fma/floor/roundeven, so at `x86-64` / `-v2` the fused `mod` still calls
`fmaf`, and at `x86-64` `floor`/`round`/`mod` call `floorf`/`roundevenf`.
They are bit-exact (that is their contract) but those images are scalar libm
loops on the low levels. The exact rounding form above is a drop-in for
floor/round there; a software-fused `mod` without `fmaf` is not, so both wait
for V3's measurement to say the low levels matter.

Open in V2: the non-elementwise families (softmax, reductions, norms, matmul,
attention).
