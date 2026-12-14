---
audit_role: plan
plan_state: open
owner: x86 backend / compiler foundation
last_updated: 2026-12-13
---

# x86 ISA tiers through the MLIR/LLVM flow

Discovery: [compiler map](README.md). Global sequencing defers to
[INTEGRATED_COMPILER_PLAN.md](INTEGRATED_COMPILER_PLAN.md); this plan owns only
the x86 ISA-tier model, its slices and their acceptance gates.

Synchronization key: X86-ISA-TIER-2026-12-13.
Owning item: `X86-ISA-TIER-1` in [the x86 queue](../backend/x86/todo.md).
Related: E2E-REAL-6 / foundation program F2 (one compiler authority),
Decisions #5, #11, #12, #19, #21a, #28, #29, #31, #32.

This plan was adversarially reviewed before landing (numerics, architecture /
governance, performance / feasibility). §10 records what each review changed.

## 1. Problem: the executable x86 lane is two images, not a tiered compiler

Measured on origin/main 6b487c95b (2026-12-13) unless stated:

* **Two arch values, nothing between them.** `tessera-x86-executable`
  (`src/transforms/lib/Passes.cpp`), `TileToX86Pass` option `architecture` and
  `python/tessera/compiler/x86_pipeline.py` accept `x86_64_avx512` and
  `x86_64_base` only; `tests/unit/test_x86_pipeline.py` asserts `x86_64_v3`
  is refused. `base` is a scalar image (`src/kernels/base_e2e_f32.cpp`)
  admitting softmax and reduction only.
* **That lane generates no x86 code below Tile IR.** Every family lowers to a
  `func.call` of a hand-written C-ABI symbol whose *name* carries the ISA
  (`tessera_x86_avx512_gemm_f32`, ...) plus a `tessera_x86.abi_call` marker.
  The kernels are AVX-512-only (`-mavx512*` per target), with no AVX2 body and
  no `target_clones` / cpuid dispatch; Python picks a whole image before
  `dlopen` (`x86_native.host_supports_architecture`).
* **A second, generated CPU lane already exists.** `tools/tessera-jit` lowers
  linalg → transform-interpreter tiling → `vector.contract` → outer-product FMA
  → LLVM → ORC `ExecutionEngine`. It measured 139–161 GFLOP/s at n=512–2048 on
  Zen 5 (`docs/audit/backend/x86/todo.md`, JIT rows), against ~114 GFLOP/s for
  the C kernel at 256³ on Tajasarus (different shape and method — not a paired
  comparison). It is host-implicit: `JITTargetMachineBuilder::detectHost()`
  and a fixed `[8, 16, 16]` register tile, which needs all 16 ymm as
  accumulators on an AVX2 host and spills.
* **Two arch vocabularies.** Pipeline arch (`x86_64_avx512`) and Schedule/Tile
  arch (`zen5-avx512`), mapped by `x86_native.py`. `zen5-avx512` has **159
  occurrences** across `src/`, `python/`, `tests/` and `benchmarks/`, and it is
  part of artifact identity: C++ *writes* it into `schedule.artifact`
  (`NativeX86Kernel.h`, `NativeAbsolute.h`), replay compares it
  (`scheduled_kernel.py`, `x86_native.py`), schedule digests and
  `x86_compile_cache` keys hash text that contains it, and committed baselines
  under `benchmarks/baselines/` record it.
* **Caches are tier-blind.** `toolchain_identity.py` collapses every `x86*`
  arch to `cpu` (Decision #11 gap).
* **`tessera-opt` cannot run the upstream lowering.** It registers the
  `tessera_x86` dialect but neither MLIR's `x86` dialect nor
  `convert-vector-to-llvm`; only `tessera-jit` (and the ROCm backend) do.
* **`avx512_gemm_microkernel` has no producer** anywhere in `src/` or
  `python/` — already a Decision #29 unconsumed declaration.
* **Zen 2 failures are mostly build configuration.** The-Super-Bear's `build/`
  has `TESSERA_BUILD_X86_BACKEND=OFF`, so ~670 x86 unit tests fail with
  "tessera_x86 Target IR is unavailable" (2026-12-13 sweep); unit tests gate on
  `find_tessera_opt()` only, not on the dialect being registered.

**Upstream MLIR 23 facts (from the installed headers).** The `x86` dialect
(`mlir/Dialect/X86/X86.td`, formerly `x86vector`) has `avx512.dot` (bf16 →
`vdpbf16ps`), `avx512.cvt.packed.f32_to_bf16`, `avx.dot.i8` and
`avx10.dot.i8` — **both `vpdpbssd`, signed × signed (AVX-VNNI-INT8 / AVX10.2),
which no fleet host has**. There is **no op for `vpdpbusd`** (u8 × s8, the
contract `avx512_vnni_gemm_int8.cpp` and `x86_dtype_contract.py` use).
`llvm.func` carries `target_cpu` / `tune_cpu` / `target_features`;
`llvm.mlir.ifunc` exists.

**Fleet features (measured `/proc/cpuinfo`, 2026-12-13).**

| host | CPU | relevant flags | top level |
|---|---|---|---|
| Super-Bear | Zen 2 (3970X) | fma f16c avx2 | v3 |
| Princess-Luna | Zen 5 (Strix Halo) | + avx512f/vl/bf16/vnni/vpopcntdq, avx_vnni | v4 |
| Tajasarus | Zen 5 (9800X3D) | same as Luna | v4 |

No host has `avx512_fp16` or `avx_vnni_int8`. Both Zen 5 hosts have VEX
`avx_vnni` (256-bit `vpdpbusd`). Whether Strix Halo's AVX-512 datapath is full
512-bit is reported, not verified (press only; see §10).

## 2. Goal and non-goals

**Goal.** One generated lowering path from Tile IR to LLVM IR whose target
attribute selects the ISA tier, so an op lowers at whichever tier a host
admits, with tiers nested by *admissibility*: anything legal at v3 is legal at
v4 (base ⊂ v2 ⊂ v3 ⊂ v4, extensions added per op).

**Nesting is about legality, not about results.** Different tiers do not
compute the same bits (§4a). They are tolerance-equal under one numerics key,
and the plan never claims bit equality across tiers.

**Non-goals.** AMX (retired; ACE supersedes it). ACE (deferred until shipping
hardware, though the feature model must admit it as a feature, not a new op
family). `avx512_fp16` and AVX-VNNI-INT8 (no fleet consumer, Decision #29).
Deleting the hand-written C kernels (arbiter candidates, Decision #28). Graph
IR changes.

## 3. The tier model

A tier is `(level, features)`. Levels are the psABI x86-64 micro-architecture
levels and lower to `target_cpu = "x86-64-vN"` (not hand-built feature lists),
so the full psABI set (SSSE3/SSE4.1/CMPXCHG16B at v2; AVX/BMI1/BMI2/LZCNT/MOVBE
at v3; ...) comes from LLVM.

| level | adds | f32 lanes | vector regs |
|---|---|---|---|
| `base` | x86-64 (SSE2) | 4 | 16 xmm |
| `v2` | SSE3–4.2, POPCNT, ... | 4 | 16 xmm |
| `v3` | AVX, AVX2, FMA, F16C, BMI1/2, ... | 8 | 16 ymm |
| `v4` | AVX-512 F/BW/CD/DQ/VL | 16 | 32 zmm |

`features` adds extensions an op may `require`: `avx_vnni`, `avx512_vnni`,
`avx512_bf16`, `avx512_vpopcntdq` (all present on the Zen 5 hosts). A feature
enters the vocabulary only when a slice lands a consumer for it.

**Level and features are performance keys (Decision #21a).** They choose
*how*, not *what*: absent or unadmissible ⇒ fall back to a lower tier **with a
diagnostic**. What must never silently change is the numerics key (§4a), which
is the semantic key.

## 4. Design by IR level

**Graph IR — no ISA.** Op plus `numeric_policy` (storage, accumulator,
`math_mode`, `rounding`, `deterministic`). Unchanged.

**Schedule IR — the tier enters as a typed attribute.**
`#tessera_x86.target<level = v3, features = [...]>` replaces the
`zen5-avx512` string in both vocabularies (pipeline and schedule arch).
Schedule passes derive register blocking from it: v3 → e.g. 6×16 f32 GEMM
microtile (12 ymm accumulators + 2 B + 1 broadcast = 15 of 16; ≥10
accumulators covers Zen 2's 5-cycle × 2-pipe FMA latency); v4 → a tile that
leaves headroom (e.g. 12×32 or 8×48 with embedded broadcast, not 14×32 which
uses 31 of 32 zmm). These are performance keys and measured, not fixed.

**Tile IR — width-agnostic.** No ISA name in Tile verification; tile shapes
are multiples of the lane count the attribute implies.

**Generator — `tools/tessera-jit`'s pipeline, parameterized by tier (one
authority, Decision #31).** The surviving Tile→LLVM path is the existing
linalg → vector → LLVM pipeline, made tier-driven: register tiles and
`target_cpu` / `target_features` come from the attribute instead of
`detectHost()`. It moves into a reusable pass pipeline registered in
`tessera-opt` (adding `convert-vector-to-llvm{enable-x86}` and MLIR's `x86`
dialect to its registry) so lit can test it. The C-symbol lane
(`tessera-x86-executable` → `abi_call`) remains as the arbiter's Tier-3
delegate and is retired as a *lowering authority* family by family, each only
after a differential proves the generated route carries what it carried
(Decision #31 ordering caveat).

**Target IR (`tessera_x86`) — only for contracts upstream lacks.** Generic
compute stays in upstream `vector`. A `tessera_x86` op is added only where
upstream has no field or no op, one op per slice with its producer and
consumer (Decision #29):

* `tessera_x86.dot_bf16` (T4): bf16 × bf16 → fp32 accumulate, lowering to
  `x86.avx512.dot`; its description names the accumulator contract and the
  instruction's rounding / denormal behaviour.
* `tessera_x86.dot_u8s8` (T4): u8 × s8 → s32, the signedness contract MLIR has
  no op for; lowers via `llvm.call_intrinsic` to `vpdpbusd` (EVEX
  `avx512_vnni`, or VEX `avx_vnni` at 256 bits).
* `abi_call` keeps its consumer and gains `requires` (feature set the verifier
  checks ⊆ the module target) and provenance.
* `avx512_gemm_microkernel` is **deleted** (no producer).

**Lowering tail.** `vector` (+ `x86` dialect ops) → LLVM dialect with
`target_cpu`/`target_features` → LLVM IR → object (`mlir-translate` + LLVM
codegen) for AOT, or ORC for JIT. Instruction-selection fixtures use
`llc -mattr` and are gated on a lit feature.

### 4a. The numerics key (semantic)

Cross-tier results differ for real, measured reasons: summation order depends
on lane count (`avx512_reduce_f32.cpp` sums 16 lanes then a horizontal reduce;
`base_e2e_f32.cpp` sums sequentially — a 4099-element probe gives four
different f32 results for 1/4/8/16 lanes); `tessera-jit` stamps
`reassoc|contract` fast-math flags, so FMA contraction depends on the target;
base has no FMA; `vdpbf16ps`, a v3 FMA on upconverted bf16, and the scalar
mul-then-add reference are all "fp32 accumulate" with different bits; the
C transcendentals use Cephes polynomials with libm tails, so a result already
depends on an element's position modulo 16.

So the semantic key is a **numerics key**, carried on the Schedule/Tile ops
that need it and checked at Target IR:

* reduction order (`sequential` | `lanes(N)+tree`), and whether
  `deterministic` pins it;
* contraction allowed (from `numeric_policy.math_mode`);
* transcendental implementation id per math op (one implementation for the
  vector body **and** the tail);
* denormal mode (FTZ/DAZ), and the instruction-level behaviour where it is
  fixed by hardware (e.g. `vdpbf16ps`, to be verified from the SDM);
* `NumericPolicy` fields compared: `storage`, `accum`, `math_mode`,
  `rounding`, `deterministic`.

Rules:

1. A tier, or a drop to a lower tier for one op, is admitted only if it
   produces the **same numerics key**. Otherwise it fails closed (#21a).
2. Two tiers under the same key are **tolerance-equal**, gated per op by a
   stated rtol/atol or ulp band (the existing x86 differential uses
   `rtol=2e-5, atol=2e-6`); never asserted bit-equal.
3. `@jit(deterministic=True)` is an effects claim (Decision #5), not bitwise
   reproducibility across hosts. Bitwise reproducibility across tiers requires
   a pinned `sequential` (or fixed-width tree) reduction order, at the cost of
   speed; a multi-tier AOT image (T5) gives different bits on Zen 2 and Zen 5
   unless that is pinned.
4. Masked tails pad with the op's identity (0 sum, 1 prod, −inf max, +inf
   min); max/min use `maximumf`/`minimumf` (NaN-propagating, matching the C
   kernels), and the signed-zero result of `max(−0, +0)` is stated in the
   `reduce` contract.

## 5. Selection, overlap and dispatch

* **Admissibility is ordinal; selection is measured.** The level says what
  *may* run; the arbiter (Decision #28) picks per (op, shape bucket, host) by
  paired, interleaved measurement. "Highest tier wins" is not assumed — a
  512-bit level on a narrower datapath may lose — and a datapath probe (512-bit
  FMA throughput) is recorded per host.
* **JIT**: compile only the host's admitted tier(s); record the tier chosen on
  the result.
* **AOT**: clone each generated kernel per requested tier, each clone with its
  own `target_cpu`/`target_features`, plus an **explicit resolver function**
  selecting at load (`llvm.mlir.ifunc` only after it is proven under ORC and in
  a `dlopen`'d `.so`).
* **C kernels never share a generated multi-tier image.** They are compiled
  whole-target `-mavx512*`, so any static initializer or inlined helper could
  execute AVX-512 on Zen 2 (the SIGILL class Decision #19 records). They stay
  in their own per-tier `dlopen` image.

## 6. Relation to the C kernels (Decisions #28 / #31)

The hand-written AVX-512 kernels stay behind `tessera_x86.abi_call` with
`requires`, as Tier-3 candidates. The arbiter picks one only when it beats the
generated route at the same tier **under the same numerics key** and within
accuracy budget. That is implementation selection (#28). The one lowering
authority (#31) is the generated pipeline; the C-symbol *lowering* retires per
family after differential proof, while the C *implementations* stay
selectable.

## 7. Slices

| Slice | Content | Gate | Host |
|---|---|---|---|
| T0 | `TESSERA_BUILD_X86_BACKEND=ON` on Super-Bear; x86 unit tests gate on the `tessera_x86` dialect being registered | Super-Bear x86 failures reduce to a named set (AVX-512-image lanes that must skip there), every remaining failure explained | Super-Bear |
| T1a | `#tessera_x86.target` attribute + verifier + numerics-key attribute; no consumers yet except the verifier (#29: lands with lit producer/consumer) | positive and negative lit fixtures; Mac lit | any |
| T1b | Migrate both arch vocabularies: `zen5-avx512` becomes a **parse-only alias** of `v4 + {avx512_bf16, avx512_vnni, avx512_vpopcntdq}`; new artifacts write the attribute; `x86_pipeline.py` admits `x86_64_v3` (flip the refusal test); host detection returns `(level, features)`; tier + features join autotune and compile-cache keys (#11) | all 159 sites read through one accessor; old packets/baselines stay historical evidence, not re-sealed; replay of an old artifact through the alias passes; cache keys differ by tier | Mac + Luna; coordinate with E2E-REAL-6 F2 (same replay contracts) |
| T2 | `tessera-opt` registers `convert-vector-to-llvm` + MLIR `x86`; tessera-jit pipeline becomes a tier-parameterized pass pipeline; generated softmax / reduction / elementwise at v3; exp/log lowering policy named (polynomial vs libm) with a ULP budget | tolerance-equal to `base` and numpy under one numerics key; per-tier IR FileCheck; tiles derived from tier (v3 fixture checks 6×16 not 8×16) | Super-Bear (v3 native) |
| T2b | Codegen + loading: object/`.so` emission from the generated LLVM IR, symbol ABI, `x86_native` loader admits it | generated `.so` loads and runs on Zen 2 with no AVX-512 instruction (objdump scan) | Super-Bear |
| T3 | Generated FMA GEMM at v3 | paired interleaved race vs the best existing candidate on the same host; record % of measured single-core peak; route + tier on every row (#12) | Super-Bear |
| T4 | Same generator at v4; `dot_bf16` and `dot_u8s8` ops land with producer + consumer; arbiter races generated vs C kernels | per-op winner recorded with route, tier and numerics key; no C kernel deleted | Luna, Tajasarus (separately) |
| T5 | AOT multi-tier image with explicit resolver; Python stops choosing whole images for generated kernels | one generated image runs on Zen 2 and Zen 5, selecting different clones; Zen 2 load test with the C library present but not loaded | Super-Bear + a Zen 5 box |
| T6 | Retire `tessera-x86-executable` as a lowering authority family by family; delete `avx512_gemm_microkernel` (can land with T1a) | differential per family before each retirement (#31) | per family |

Zen 2 note: `vgather` is slow there, so v3 forms prefer contiguous or masked
access; gather-heavy ops may stay on another candidate by measurement.

## 8. Evidence and build rules

* v3 claims need Zen 2 (Super-Bear): only a host without AVX-512 can falsify
  "v3 code needs no AVX-512" (Decision #19 standing lesson). A v3 run on Zen 5
  is a same-box differential, not v3 proof.
* v4 claims need Zen 5, and Luna and Tajasarus are separate lanes (different
  parts; datapath width unverified on Luna).
* lit: tier IR fixtures run on the arm64 Mac once `tessera-opt` registers the
  conversion and dialect (T2), gated on a lit feature; ISel fixtures need
  `llc -mattr` with the X86 target.
* Build: tiers come from LLVM `target_features` on generated functions, never
  from `-march` on a shared translation unit. Per-tier C kernels stay
  per-target; `lib/IR` keeps its configure-time ISA-flag guard.
* Every performance row carries `route` and an additive `tier` field
  (Decision #12); no tier inherits another tier's proof.

## 9. Open questions

1. Strix Halo AVX-512 datapath width (press reports full 512-bit; not
   confirmed by AMD) — settle with the T4 datapath probe.
2. `vdpbf16ps` denormal / rounding behaviour — verify from the SDM before
   `dot_bf16`'s description states it.
3. `math.exp` on vector types without a vector libm — confirm whether it
   scalarizes, before T2 chooses polynomial vs libm.
4. `llvm.mlir.ifunc` under ORC JITLink — test before T5 relies on it.
5. Whether `deterministic=True` should pin reduction order by default (a
   speed/reproducibility trade the owner decides).

## 10. Adversarial review record (2026-12-13)

Three independent reviews of the first draft. Each finding below changed the
plan; the draft text is superseded.

**Numerics.** (blocker) Draft treated tiers as interchangeable and gated on
"differential vs base" without a tolerance; added §4a and rule 2. (blocker)
Draft made `level` a semantic key while letting the JIT pick it and ops drop
silently — contradictory under #21a; level/features are now performance keys
and the numerics key is the semantic one. (major) "Accumulator contract
preserved" was undecidable from `accum` alone; the drop rule now compares the
full numerics key and named `NumericPolicy` fields. (major) VNNI claim wrong:
`x86.avx.dot.i8` is signed×signed `vpdpbssd`; corrected, `dot_u8s8` added.
(major) Transcendental implementation unspecified, and C kernels already mix
polynomial body with libm tail; now part of the key. (minor) Tail padding,
NaN and signed-zero rules; psABI level contents; `deterministic` semantics.

**Architecture / governance.** (blocker) `zen5-avx512` blast radius was 159
sites including artifact identity, not ~55; T1 split, alias + historical
evidence rule added. (blocker) Draft created a third lowering authority next
to `tessera-x86-executable` and `tessera-jit`; the generator is now
tessera-jit's pipeline and the C-symbol lane retires per family (T6). (major)
Op family added without producers (#29); now one op per slice, and the
producer-less `avx512_gemm_microkernel` is deleted. (major) Mac lit claim was
false — `tessera-opt` registers neither the conversion nor the `x86` dialect;
registration moved into T2. (major) Python validators, the refusal test and
host detection were missing from T1. (major) #11/#12 absent; cache keys and
row fields added. (minor) per-tier build-flag rule; governance routing;
E2E-REAL-6 coordination.

**Performance / feasibility.** (blocker) A second generator duplicated
`tessera-jit`, which already reaches 139–161 GFLOP/s on Zen 5; adopted as the
generator. (major) T3 gate had no target; now a paired race plus % of
measured peak. (major) The existing `[8,16,16]` tile spills on v3; tiles are
derived from tier with a fixture. (major) exp policy and ULP budget added to
T2. (major) A shared multi-tier image with `-mavx512*` C code is a SIGILL
risk; C kernels stay in their own image, T5 gated on a Zen 2 load. (minor)
"highest tier wins" replaced by measured selection with a datapath probe;
ifunc under ORC unverified, explicit resolver preferred; JIT compiles only the
host tier; Zen 2 gather cost.

Facts the reviews could not verify are listed in §9 rather than asserted.
