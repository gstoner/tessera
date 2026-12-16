---
last_updated: 2026-12-14
audit_role: plan
plan_state: open
owner: x86 backend
target: x86_avx512
scope: x86 AVX-512 implementation/proof; AMX retired (superseded by ACE)
---
## X86-ISA-TIER-1 — x86 ISA tiers: three near-term slices, the full tier model deferred

Owner: x86 backend / compiler foundation; sync `X86-ISA-TIER-2026-12-13`.
Plan: [`docs/audit/compiler/X86_ISA_TIER_PLAN.md`](../../compiler/X86_ISA_TIER_PLAN.md)
(state `open`; rescoped 2026-12-14).

The default CPU `@jit` path (`tools/tessera-jit`) already builds for the host
it runs on (`detectHost()`), so a named ISA tier waits until x86 code is
compiled on one host and run on another; the `x86` target lane stays
AVX-512-only because its only non-AVX-512 fleet host is the NVIDIA box.
**S1 landed 2026-12-14:** x86 skips name their real cause (CPU lacks AVX-512,
library not built, or the selected `tessera-opt` lacks `tessera_x86` — the
last via `tests/_support/backend_absence.py`); Super-Bear and Princess-Luna
x86 unit sweeps both 0 failed. **S2 landed 2026-12-14:** the
producer-less `avx512_gemm_microkernel`, `pack_b_panel` and `elementwise`
directives and their #29 waivers are deleted (Mac + Tajasarus phase2 lit 0
failed). **S3 landed 2026-12-14:** the opt-in
vectorize lane (`TESSERA_JIT_VECTORIZE`) derives its matmul register tile's M
from the host — AVX-512 keeps `[8, 16, 16]` (Tajasarus: unchanged,
0.998–1.002×), AVX2 and NEON get `[4, 16, 16]` (Super-Bear AVX2: 0.75–0.82× the old time;
Mac NEON: 0.66–0.77×). **Follow-up 2026-12-15:** the CPU JIT compile
cache keys on the four codegen env settings as well as the MLIR text, so a
changed setting recompiles instead of silently reusing the old engine; a
source scan keeps the list in step with `tessera_jit.cpp`. **Also
2026-12-15:** the `cpu` toolchain identity (Decision #11) now carries the host
CPU's machine, model, x86-64 level and codegen-relevant ISA features, so a CPU
measurement misses on any other CPU. **Owner decision 2026-12-15:**
x86-64-v3 (AVX2) is a supported target, proved on Super-Bear (plan §5).
**V1 landed 2026-12-15:** `TESSERA_JIT_TARGET=x86-64[-v2|-v3|-v4]` compiles
the CPU JIT for that level; a v3 build on Zen 5 carries ymm and no zmm, runs
on Super-Bear, and v4 is refused there naming the missing AVX-512 features.
**V2 first family landed 2026-12-15:** with a declared level, the `x86`
target's elementwise unary/binary f32 kernels are generated from the same Tile
op (`tessera-x86-executable{level=...}` → `tessera-x86-generated-to-llvm` →
`llc -mcpu=<level>`) instead of calling the AVX-512 shim; bit-exact against the
C kernels on both Zen 5 boxes and against an IEEE reference on all three x86
boxes, including Super-Bear at v3 (plan §5). Since 2026-12-16 the canonical
x86 selector takes it: `canonical_compile(..., target="x86",
options={"x86_level": level})` packages those families as generated code and
refuses every other family with the reason. Also since 2026-12-16 the
predicate, compare, logical, bitwise and where families are generated too
(bit-exact against the C kernels on both Zen 5 boxes, against numpy on all
three); transcendental (not lgamma/digamma), pow and silu_mul followed the
same day through MLIR's polynomial approximations, within the C kernels'
atol/rtol 2e-5 budget at every level (worst 0.08 of it) and with no libm
import except trig's guarded |x| > 8192 path. The non-elementwise families
stay open (plan §5).
Deferred work and the trigger for each are in the plan's §4; the v3 slices are
in §5.

Sibling outcomes: ROCm, NVIDIA — **not applicable**; S1–S2 are x86
build/Target IR changes and S3 changes only the host CPU JIT lane. Apple CPU —
**measured on its own lane (Mac M1 Max)**: S3 touches the shared CPU JIT, and
the NEON tile `[4, 16, 16]` runs the opt-in vectorize lane at 0.66–0.77× the
old time; no Apple GPU path changed.

## E2E-REAL-6F-rank-dtype-less-2026-12-13 — a tensor annotation without a rank or dtype declares nothing

Owner: **E2E-REAL-6F**; sync `E2E-REAL-6F-rank-dtype-less-2026-12-13`; log: [2026-12-13 entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-12-13--e2e-real-6f-a-tensor-annotation-without-a-rank-or-dtype-declares-nothing).

Shared contract changed: a `@jit` parameter whose tensor annotation has no rank (`ts.f32`, bare `Tensor`) or no dtype (`Tensor["B", "D"]`) is undeclared, like an unannotated one, so a read of the compiled form before a call refuses with `JIT_UNSPECIALIZED_SIGNATURE` instead of returning an AST module over `?` types. Rank-0 annotations (`ts.f32[()]`, `"tensor<f32>"`) stay declared. Reading after a call, `fn.specialize(*examples)` or `fn.for_signature(*examples)` gives the compiled form.

Outcome: **parity validated by the Zen 5 unit lanes (Princess-Luna, Tajasarus)**; no x86 lowering changed. Super-Bear (Zen 2) x86 unit tests fail only when `TESSERA_OPT` names a tessera-opt built without `tessera_x86` -- main fails the same 671 that way; with the box's normal environment they pass or skip.
## CONFORMANCE-HOST-PIN-2026-12-10 — the conformance dashboard's generic columns no longer follow the host's chip pin

Owner: audit generator (`compiler/conformance_matrix.py`,
`compiler/conformance_evaluator.py`); sync `CONFORMANCE-HOST-PIN-2026-12-10`
(gstoner/tessera#1095).

Shared contract changed: dashboard-generation test infrastructure only. The
generator now compiles each `(op, target)` IR rung inside
`conformance_evaluator.host_independent_targets()`, which unsets
`TESSERA_ROCM_CHIP` / `TESSERA_ROCM_ARCH` for that compile and restores them.
`legality._capability_target` is unchanged, so a real compile still resolves the
generic `rocm` name to the host's pinned chip. No lowering, runtime, ABI, dtype,
diagnostic or numerical-policy contract moved, and no committed dashboard cell
changed: the committed dashboard already held the unpinned answer.

Why: under Tajasarus's `~/.config/tessera/env.sh` (`TESSERA_ROCM_CHIP=gfx1201`)
fp32 `flash_attn` is refused for `rocm_gfx1201`, so the generic `rocm` cell
regenerated as `missing` and `test_dashboard_in_sync_with_generator` /
`test_complete_cells_match_dashboard_csv` failed on that host only.

Validation: `test_generic_rocm_column_ignores_the_host_chip_pin` (fails without
the fix on the gfx1201 refusal). Mac: the three conformance test files pass with
no chip and with `TESSERA_ROCM_CHIP=gfx1201`. Tajasarus at `7aa88168c` with
`env.sh` sourced: 85 passed, 1 skipped (Apple-GPU, needs Darwin), generated docs
in sync. This is a host-independent dashboard claim, **not** exact-device
evidence for any target.

x86 outcome: **not applicable** — the `x86` column has no host pin that changes
its resolution; the scoped variables are ROCm-only.

## REGION-PRIVILEGE-1 — `Region` privilege conflicts refused before dispatch

Owner: frontend / `@jit` contract (PYTHON_API_SPEC §3); sync `REGION-PRIVILEGE-1`
(gstoner/tessera#1094).

Shared contracts changed: new Python diagnostic `REGION_PRIVILEGE_CONFLICT` and
exception `TesseraPrivilegeError` (`tessera.distributed.region`, a
`TesseraConstraintError`). `JitFn` builds a privilege contract at decoration
(aliasing defaults refused there) and checks each call's arguments in
`_enforce_call_time_constraints`, before tracing, lowering or launch. Entry points:
`__call__`, `submit_native_storage`, `native_jvp`, `native_backward`, `native_hvp`.
Overlap is identity, `np.shares_memory`, or `__cuda_array_interface__` address
ranges; undecidable overlap fails closed. No backend lowering, Target IR, runtime
ABI or kernel changed. A function with no `write`/`reduce_*` annotation pair
builds an inactive contract and does no per-call work.

x86 outcome: **follow-up required (no-regression evidence only).** Not
evaluated on a Zen 5 AVX-512 host. The CPU reference and `native_hvp` CPU lanes
run the check; `test_native_hvp_execution.py` skipped on the Mac (no native JIT
build). Owed: one `tests/unit` sweep on Princess-Luna or Tajasarus, attributed
against the base commit.

## NATIVE-INDEPENDENT-SHAPE-20261021 — native execution proof

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-INDEPENDENT-SHAPE-20261021.

Native semantic dimension relations project independent M/N/K capacities
through compact rank-two producer DAGs. Graph projection clones its source;
verified Schedule/Tile views retain actual compact strides, capacity guards,
initialized storage and retirement after every reader. Member semantic axis
identities are checked even when capacities coincide. Selected leaf ABIs emit
typed MLIR shape arithmetic; cold LLVM lowering supplies a native CPU companion.
The retained C++ frame-v3 owner evaluates it transactionally before committing
launch state. Pure native descriptor queries precede output allocation. Python
transports the checked contract and native bytes without evaluating shapes.

The final frozen e8d55135 compiler passes 648 focused cases and all 3,076
production compiler-route cases with zero selected skips. Existing v1/v2
programs retain byte-identical 28 Target programs and 12 PTX images versus
merged cc3e73c8. The final identity check changes no measured GPU member image
or CPU shape image relative to the preceding candidate. Frame-v3 adds two
native exports; all 103 previous provider exports remain available. The code
image is retained through frame close and quarantined if close fails.

Owning RTX5070/sm120 proof covers four named families: RMSNorm LHS to matmul,
RHS add with LHS ReLU to matmul, add/ReLU to matmul, and matmul/ReLU/matmul
with FP32 middle storage. Roots use FP16 or BF16; independent dimensions vary
within M65/N47/K64 (the first two-matmul contraction remains fixed K32).
58 device cases and one CPU oracle case pass, including trace-at-one/equal
extents, changed dimensions, failed transactions, retained outputs, one arena,
artifact restoration and delayed explicit/legacy/PTDS producer streams.
144 existing native device controls pass with the new provider.

The final 24-row packet records six samples of 32 completed public calls.
Public medians are 0.437324-0.696365 ms; captured native-program medians are
0.002322-0.014476 ms. Only 144/288 whole event windows satisfy the duration
gate for every region; short regions remain diagnostic. Domains are separate
and nonadditive. These are characterization results, without a speedup claim
or default-route promotion. The packet preserves the initial norm-rounding
failure, the independently measured FP32 midpoint witness and the corrected
storage-rounding interval oracle; numerical kernels and policy are unchanged.
Evidence: benchmarks/baselines/native_independent_shapes_20261021/README.md.

All five original aggregate programs remain open. General layouts, control
flow, accumulator reconstruction, wider producers and AD composition remain
follow-up required. Tensor frame schema 3 is independent of attention schema
numbering; attention schema 5 remains saved-LSE plus bounded specifically.

Not applicable to x86 physical admission: the host LLVM shape companion proves integer shape computation, not AVX-512 numerical execution. No x86 matrix image or runtime ABI changes; an x86 retained shape-frame consumer needs separate integration and proof.

## NATIVE-SEMANTIC-DAG-20261021 — semantic ownership candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-SEMANTIC-DAG-20261021.

Native Graph ownership now admits compact one-root semantic DAGs in f16, bf16 and f32 without requiring a terminal matmul. Static and bounded leading rows use the existing checked frame ABI and strict original-source replay. Existing matmul epilogue ownership remains separate. No dtype, operation, registered pass or runtime ABI is added.

Not applicable to x86 physical admission: this semantic owner selects SM120 and changes no AVX kernels or runtime ABI. Shared compiler-route parity passes 2,930 cases; native x86 composition requires its own admission and owning-host evidence.



## NATIVE-BOUNDED-SSA-DAG-20261020 — native row-relation candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SSA-DAG-20261020.

Complete registered Graph-to-NVVM lowering preserves explicit compact layouts
and shares owned-member canonicalization with strict native source replay.
Native Graph projection now derives runtime M from SSA relationships across
same-shape semantic edges and matmul LHS/result rows. RHS contraction rows
remain fixed; trace-at-one and M=K imply no additional relation. Conflicting
roles reject before mutation. Projection uses a detached source clone and
strict original-source replay. FP32 intermediates retain native scalar FMA.
Schedule unary members retain a checked row_bound capacity. Every frame-v2
stage has row expressions and original active types, including static RHS
stages with zero multipliers/unit divisors. Existing alias/lifetime verifiers
remain unchanged. No operation, dtype, diagnostic, registered pass or runtime
ABI is added. Sibling physical schedules remain separate.

The frozen 06e3712d compiler passes 107 focused tests and all 2,862 full
compiler-route cases with zero skips. Separately, the da1c9468 static candidate
passes 2,827 compiler cases. New DAG regression history: 34 failures/one
refusal pass; then 29 passes/six static-RHS active-type failures; then all
35 cases pass. Exact RTX5070 proof passes 28 new changed-M DAG cases plus
eight existing bounded regressions. Public JIT initially found fixture
imports and genuine ReLU/literal-policy certificate gaps. The Python-only
correction passes 35 certificate controls; all 42 corrected ordinary public
JIT cases pass, including trace-at-one, M=K, changed-M image/arena reuse and
serialized artifact replay. All 42 bounded timing rows complete; 253/504
event windows meet the duration threshold, and all fourteen case/storage
groups preserve images across M=1,17,65. The twelve-row
static packet retains its earlier da1c9468 compiler/source identity at
benchmarks/baselines/native_tensor_full_pipeline_20261020/README.md.

Final explicit-ODS compiler 8903c769 passes all 2,886 compiler cases without
skips. The final RTX5070 suite passes 102 cases; eight fixture-gated unit
cases pass separately after stale legacy-schema assertions are replaced with
native-schema/three-stage lineage checks. All forty bounded member images,
fourteen frames and Target modules match the measured compiler exactly.
The selected compiler also owns member image generation, immutable validation
and restoration; an environment backend cannot silently replace it. Three
red cases become 120 passing focused checks. The final 102-case device suite
passes again. Controlled A/B verifies actual backend fingerprints for all
22 programs / 58 images. Historical common-backend comparisons are annotated;
the recorded timing/source identities remain unchanged.
The CPU selector records 30,922 passes / 3,721 declared skips and one recorder
inventory failure; the central recorder-table correction and related gates
pass 23. No whole-CPU rerun is claimed; exact-head public CI remains required.
Ruff and zero-error mypy pass. The packet retains all initial/corrected results.

General dynamic axes/layouts, noncanonical accumulator reconstruction,
control flow, AD integration and all five original aggregate programs remain
open. Final local generated-doc, all five surface, claim-lint, Ruff and zero-error
mypy gates pass. Exact-head public CI/review and delivery remain pending.

Not applicable to the SM120 owner. Unary capacity fields verify SM120 only; static AVX-512 normalization/schedules/ABI remain unchanged. x86 bounded producer ownership requires follow-up.


## NATIVE-BOUNDED-BINARY-PRODUCERS-20261020 — active frame candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Synchronization key: NATIVE-BOUNDED-BINARY-PRODUCERS-20261020.

The original compact FP16/BF16 stored-add -> plain FP32-output matmul now
has a compiler-owned bounded-M projection. Dynamic textual Graph types stay
dynamic; a traced source's explicit M-bound policy is projected by native C++
and retained in source replay. Capacity memrefs and active member types are
separate. Frame v2 carries root-row equality bindings and checked scalar/grid
expressions; the native owner plans active views before committing a call.
Static frame v1 layouts and execution remain supported. The additive public
ABI is `tessera_nvidia_native_frame_prepare_v2` with a separate row-plan struct.
See `docs/spec/NATIVE_TENSOR_PROGRAM_BOUNDED.md`.

Initial capacity-model proof (f1ce99e7) is retained as provenance; the current
active-memory compiler is 73739736. Eight exact RTX5070 bounded cases and
120 initial static controls pass; current static image equivalence covers
18 images in eight programs. Wider layouts/DAGs/AD and all five original
aggregate programs remain open. No performance improvement is claimed.

Not applicable to the CUDA physical owner: AVX-512 keeps its native runtime ABI and schedule. The shared Schedule attribute does not admit x86 execution. CPU producer integration remains follow-up required; no NVIDIA evidence transfers.


Active-memory refinement: borrowed roots and the returned result now have
actual dynamic memref types. One original-root memref.dim supplies explicit
owned-capacity subviews; initialization, unique writers and retirement follow
aliases to their base allocations. Static frames reject bounded metadata.
The 73739736 compiler passes 176 focused controller tests and 487 final
registry/public/transport tests. RTX5070 passes 32 combined cases (24 compiler,
eight owning-device). Native frames, member IR and PTX are byte-identical to
the first capacity-model candidate; provider 06fcdb02 is unchanged. Initial
broad gates pass 30,905 CPU cases and 2,770 executed compiler cases.
Current full compiler: 2,779 passed, zero skipped. First active-SSA CPU lane: 30,902
passed / 3,721 declared skips; three audit-routing failures share one missing
log field, corrected with all 19 routing/lifecycle cases passing. Twelve fresh
timing rows reuse one allocation per storage; 24/72 captured windows meet the
10ms duration gate. Short producer regions remain diagnostic. All five
surfaces and the gfx1201 numerical/five-image controls pass. Publication CI/review gates remain; final local delivery is below.
No sibling architecture proof or five-program closure follows.

Final local delivery: the CI-equivalent CPU lane passes **30,894** with
**3,721 declared skips**, zero failures/errors. The 11 cases omitted versus
the first CPU run all have explicit performance markers, matching CI's selector;
no other test IDs differ. The initial log-field failure and correction are
retained. All **2,779** compiler cases execute with zero skips. The 323 final
documentation/registry cases, 790 ODS cases, all five surfaces, 33 generated
documents, Ruff, zero-error mypy and Graphify pass. Exact-head public CI/review
and delivery remain pending; all five aggregate programs remain open.

Provider ABI review: bounded admission now requires prepare_v2 before
tracing or compilation; static calls continue to require prepare_v1. An older
v1-only provider leaves the existing route eligible and creates no cache entry.
One red prerequisite case becomes eight passing missing/empty/v1/v2-provider
cases; the affected JIT/compiler/transport cohort passes 97. Fresh RTX5070
validation passes eight device cases plus 32 host transport cases (40 total).
Ruff and zero-error mypy pass. Native compiler/runtime bytes are unchanged.
The original timing packet retains its recorded pre-review Python identity;
no new performance claim follows. See the packet's provider-review/ receipts.

## ROCM-MXFP4-FRAGMENT-DECODE-20261020 — exact packed decoder

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync: ROCM-MXFP4-FRAGMENT-DECODE-20261020.
Evidence: benchmarks/baselines/rocm_mxfp4_fragment_decode_20261020/README.md.

The exact packed E2M1-to-E4M3 decoder is simplified in native ROCm Tile
materialization with signed-zero and bounds semantics preserved. No shared
operation, dtype, diagnostic, pass, numeric policy or ABI is introduced.
The existing recorder separates captured first-matmul, native program span
and completed public @jit domains using shared duration admission.

Not applicable to AVX-512 physical execution: CPU vector lowering and
runtime ABI are unchanged. Host-free recorder validation remains shared test
infrastructure, not CPU kernel performance proof.



## ROCM-BOUNDED-CONTIGUOUS-PACK-20261020 — guarded load candidate

Owner: ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync: ROCM-BOUNDED-CONTIGUOUS-PACK-20261020.
Evidence: benchmarks/baselines/rocm_bounded_fragment_loads_20261020/README.md.

Native ROCm bounded contiguous K packs retain a guarded vector load; partial
K, strided K and packed MXFP4 B retain scalar paths. Generic zero-fill is
preserved without depending on masked stores. No shared IR, dtype, pass,
numerical policy or runtime ABI changes. The additive exact-MXFP4 recorder
uses existing checked native program ownership and shared duration admission;
Python supplies inputs/oracles and measurement only.

Not applicable to AVX-512 physical execution: this load choice belongs
to the ROCm materializer. CPU vector lowering and runtime ABI are unchanged.
The benchmark's host-free CLI/unit tests are shared test infrastructure; no
x86 kernel performance or owning-device parity claim is added.

## NATIVE-TENSOR-FP32-ROOTS-20261020 — original producer storage candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-FP32-ROOTS-20261020.

Evidence: benchmarks/baselines/native_tensor_fp32_roots_20261020/README.md.

Shared frontend follow-through: explicit matmul BF16 final stores now retain
FP32 accumulation through the complete eager epilogue, abstract tracing and
textual Graph typing. BF16 is an existing registered dtype; target-specific
Schedule admission remains authoritative. The SM120 scalar descriptor also
allocates BF16 results through its existing typed ABI. This does not certify
new AD envelopes, half tensor-core output modes or sibling physical support.
Same-FP32 scalar descriptor admission is aligned only for SM120; the existing
ROCm descriptor admission boundary remains unchanged.

Follow-up required for owning-device BF16 final-store parity; no new AVX-512 execution evidence is claimed.

Not applicable to AVX-512 physical execution: this profile uses the SM120
program outliner and CUDA root signatures. Independent CPU producer-program
storage and lifetime parity remain follow-up required.


## NATIVE-TENSOR-MLP-20261020 — native multi-matmul integration candidate

Delivery update: PR994 merged as 4f53a65c884aada5eaf8da8cef3c2a1a9bae0d23
with all required checks green and both review findings resolved. Candidate
statements below retain their original evidence checkpoint.

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-MLP-20261020.

Not applicable to this backend's physical execution: the new program uses
the SM120 CUDA frame; no AVX-512 runtime or physical schedule changes. Shared Schedule/Tile verification now
admits exact F32 SM120 ReLU storage; existing half policies remain unchanged.
Shared registry/dtype/diagnostic/pass gates pass 470 cases. Independent native
multi-matmul integration and exact-device parity remain follow-up required.

Evidence: benchmarks/baselines/native_tensor_mlp_20261020/README.md.



Review follow-up (PR994): not applicable to AVX-512 native program/descriptor consumers:
standalone activation admission and the new typed F32 ReLU ABI are SM120-only.
Shared scheduled-kernel parsing retains explicit sibling refusal and existing
dtype/effect contracts. Independent sibling activation/program integration and
exact-device proof remain follow-up work; no CUDA evidence transfers.

The shared route census now includes body-proven generic Schedule/Tile
consumers on their actual targets. This corrects structural metadata only;
it does not add sibling kernel, dtype, AD or exact-device evidence. The
no-growth Python Graph-packager gate remains unchanged.
Census evaluation now shares AST/inventory snapshots only within one call;
new calls reread live source. The route output is unchanged across all
targets. This reduces repeated audit work and adds no physical support.
Standalone SM120 activation dispatch now validates the specialized traced
Graph before selecting its descriptor route. Unsupported ranks, FP64 and
empty extents leave that path before native compilation. Sibling dispatch
contracts and physical support are unchanged.

## NATIVE-TENSOR-JIT-20261020 — ordinary frontend integration candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-JIT-20261020.

Contract: docs/spec/NATIVE_TENSOR_JIT.md.

Evidence: benchmarks/baselines/native_tensor_jit_20261020/README.md.

Native frame capacity checks run before outlining, during typed verification and before export, matching 64 stages/128 buffers and aligned 64-bit storage. This is an SM120 contract; shared host/registry compatibility is assessed, with no sibling physical execution or schedule promotion.

Not applicable to this backend's physical execution: the private native tensor executor is exact SM120/CUDA. Shared JIT/cache/inspection and execution-matrix changes require host regression gates; no sibling schedule, dtype or runtime promotion. Independent native-program integration remains follow-up required.


Review follow-up: SM120 compiler products remain shared, while retained owners, completion receipts and native inspection artifacts are thread-local and bounded. Cleanup releases only the calling thread's frames; worker code closes before thread exit. Not applicable to this backend physical execution: the owner state contains only the SM120/CUDA frame. Shared JIT construction/cleanup remains covered by host gates; independent backend ownership contracts are unchanged.


## NATIVE-TENSOR-SOURCE-PACKAGE-20261019 — original-source replay candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-PROGRAM-PIPELINE-20261019.

Not applicable to CPU physical execution: the immutable package carries SM120 images and CUDA ownership. Shared frontend target projection copies caller-owned module attributes and changes no x86 Graph operations or policies. Independent CPU native-program/AD evidence remains follow-up required.

Delivery review: the shared typed-program verifier now checks module schema and isolated owned member references before frame export; malformed references, missing later arities, unused invalid root types and external/empty hosts produce diagnostics before unsafe traversal/export. This remains an SM120-only program contract; no sibling physical execution or schedule promotion follows.


Review follow-up: native admission and emission now share the actual SM120 kernel
selection and geometry calculation. CUDA grid X/Y/Z, per-axis block limits and
the 1024-thread block product are checked before frame export; matching call
and kernel metadata alone is insufficient. Exact grid-Y boundary and
out-of-range source/metadata regressions cover the native CUDA frame limits.
This changes admission/verification only; no sibling physical execution claim.

Contract: docs/spec/NATIVE_TENSOR_PROGRAM_PACKAGE.md.
Evidence: benchmarks/baselines/native_tensor_source_package_20261019/README.md.
Review evidence: benchmarks/baselines/native_tensor_review_closure_20261020/README.md.


## NATIVE-TENSOR-TARGET-CONTROLLER-20261019 — verified controller candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-PROGRAM-PIPELINE-20261019.

Not applicable to CPU physical execution: this Target controller has CUDA kernel bindings and exact SM120 admission. Shared Tile verifier refactoring introduces no CPU operation/dtype/runtime admission. Independent CPU native-program and AD consumers remain follow-up required.

Contract: docs/spec/NATIVE_TENSOR_PROGRAM_PIPELINE.md.
Evidence: benchmarks/baselines/native_tensor_target_controller_20261019/README.md.


## NATIVE-TENSOR-FRAME-OWNER-20261019 — native consumer candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-PROGRAM-PIPELINE-20261019.

Not applicable to x86 physical execution: this frame consumer requires exact SM120 context identity and CUDA images/streams. Shared runtime-ABI inventory changes add no x86 compiler or execution admission. CPU native program and AD consumers retain their independent validation obligations.

Contract: docs/spec/NATIVE_TENSOR_FRAME_OWNER.md.
Evidence: benchmarks/baselines/native_tensor_frame_owner_20261019/README.md.


## NATIVE-TENSOR-PROGRAM-PIPELINE-20261019 — integration candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync: NATIVE-TENSOR-PROGRAM-PIPELINE-20261019.

Host-free sibling assessment retains the ReLU source and Graph wrapper on the Zen5 f32 route. The new SM120 program carrier adds no x86 execution admission. Shared Tile verification requires regression checks; no x86 numerical or performance claim is made.

Contract: docs/spec/NATIVE_TENSOR_PROGRAM_PIPELINE.md.
Evidence: benchmarks/baselines/native_tensor_program_pipeline_20261019/README.md.


## NATIVE-BOUNDED-SOURCE-PUBLIC-20261019 — public capacity replay

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SOURCE-ATTENTION-20261019.

Not applicable to x86 physical execution: this public bounded source contract requires SM120 and its CUDA provider. Static CPU programs and ABI remain unchanged. Shared frontend/portable and broader CPU gates apply; no NVIDIA physical proof transfers.

Contract: docs/spec/NATIVE_BOUNDED_SOURCE_PUBLIC.md.
Evidence: benchmarks/baselines/native_bounded_source_public_20261019/README.md.


## NATIVE-BOUNDED-SOURCE-OWNER-20261019 — native capacity execution

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SOURCE-ATTENTION-20261019.

Not applicable to x86 source-program execution: the new entrypoints belong to the exact-SM120 CUDA provider. Generic CPU artifact lifecycle tests now run against the matching built runtime archive and pass 3 cases; native bounded attention ownership is not an x86 admission.

Contract: docs/spec/NATIVE_BOUNDED_SOURCE_OWNER.md.


## NATIVE-BOUNDED-SOURCE-PROJECTION-20261019 — integration candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SOURCE-ATTENTION-20261019.

Not applicable to x86 native execution: this source-program capacity contract is exact SM120 and does not alter the static FP32 norm ABI. Shared metadata and explicit x86 target rejection are required; no x86 bounded source execution claim is made.

Contract: docs/spec/NATIVE_BOUNDED_SOURCE_ATTENTION_REVERSE.md.


## NATIVE-BOUNDED-QUERY-NORM-20261019 — integration candidate

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SOURCE-ATTENTION-20261019.

Parity validated for the compiler ABI boundary: half-storage or bounded SM120 norm cannot bind the static FP32 x86 norm ABI. Negative retarget tests pass in the mixed cohort; existing FP32 admission is retained. No new x86 execution or bounded-query native admission is claimed.

Contract: docs/spec/NATIVE_BOUNDED_QUERY_NORM.md.


## NATIVE-BOUNDED-SOURCE-ATTENTION-20261019 — native row prerequisite

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-BOUNDED-SOURCE-ATTENTION-20261019.

Not applicable to x86 physical execution: the shared scalar-view
materializer is called by NVIDIA/ROCm consumers, not this pipeline.
No sibling schedule, dtype or runtime ABI admission is transferred.
Shared registry/audit gates pass; owning physical evidence is outside
this prerequisite. See the [owning NVIDIA record](../nvidia/todo.md#native-bounded-source-attention-20261019--native-row-prerequisite).

## ROCM-FOLDED-COMMON-GATE-20261019 — sibling assessment

Owner: ROCM-MXFP4-W4A8-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-FOLDED-COMMON-GATE-20261019.

Not applicable to x86 execution: the CPU pipeline does not invoke the ROCm conversion. CPU ABI and vector/numerical contracts are unchanged; GPU proof is not transferred.

The [owning ROCm record](../rocm/todo.md#rocm-folded-common-gate-20261019--native-scale-recovery) and its linked packet hold the
numerical, timing and rejected-experiment evidence. All five aggregate slices
remain open; this assessment adds no sibling execution admission.

## NATIVE-SOURCE-ATTENTION-AUTO-20261018 — public native strategy

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-SOURCE-ATTENTION-ROWS-20261018.

Ordinary source VJP now requests automatic policy from native MLIR. The native
projector uses actual Q/K/V roles and selects five-member row correction when
logical normalization rows>=32, D>=32, Sk>=4 and Dv>=4; otherwise it retains
the four-member inline program. Python does not select physical strategy.
Explicit rows remains authoritative; no-auto v1 meanings remain unchanged.
Portable replay validates scoped module UnitAttr intent and the sealed selected
ABI without invoking a compiler or duplicating native scheduling policy.

The six-backend LLVM/MLIR23.1.1 compiler passes 120 native/portable cases and
the 81-case offline suite; overlapping reruns are not summed. Twenty saved
programs / ninety members retain byte-identical Graph, Schedule, Tile, Target
and native stages. The full production compiler-route lane passes 2,176 tests
with none skipped. Owning RTX5070 proof covers 91 unique source/public/primal/
stream/recovery cases, including four small/wide fresh-process replays with
compiler and subprocess access disabled.

Two public A/B orders compare against merged PR988's direct retained-owner
frontend with identical inputs and unchanged normalization/forward images.
Each order has ten format/profile rows, twenty-one samples, eight calls/arm.
Completed public control/candidate ratios across FP16/BF16 and both orders:
small 0.952-1.008x, tall 1.562-1.715x, D257 3.528-3.818x, medium 3.998-4.070x,
long 11.079-11.577x. Small images are identical; mixed host variation stays in
the raw packet. These are completed public calls, not isolated kernel speedups.
Stage/device windows may include enqueue gaps. Boundary/corner measurements
retain their earlier explicit compiler identity.

Evidence: benchmarks/baselines/native_source_attention_auto_20261018/README.md.
The explicit prepared packet remains a historical e63eb93f/B29 checkpoint.
Final local gates pass: 30,752 CPU tests with 3,721 declared skips and no
failures; 33 generated documents, all five surface audits, zero-error mypy,
scoped Ruff and all forty archived-program offline restores pass.
PR989 merged as a66ebd679 after all required exact-head CI and clean review.
Remaining: Wider dynamic,
bias/dropout/layout/AD/encoded envelopes and all five aggregate programs remain
open. No quantized attention or sibling physical admission is implied.

Not applicable to x86 physical execution: no CPU lowering or ABI changes. A source-attention consumer requires its own implementation and host proof.

## NATIVE-SOURCE-ATTENTION-ROWS-20261018 — explicit checkpoint history

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-SOURCE-ATTENTION-ROWS-20261018.
Base: PR988 merged as 65b8fb663 after all required CI and clean exact-head review.

An explicit UnitAttr source rows request projects the actual generated
checkpoint adjoint through a shared native semantic projector. Native plan v2
contains five typed calls and thirteen buffers: normalization, saved forward,
FP32 row correction, compact backward and the source normalization pullback.
The row buffer remains private until its consumer completes; rounded saved O
is not a row-correction input. The four-member v1/default meanings are retained.

All members pass Graph/Schedule/Tile/Target/NVVM/PTX. The retained C++ owner
uses normalized Q in both row correction and attention, orders producer streams,
and reports five stage windows plus the full device window through additive
versioned exports. Offline v2 replay checks exact calls, lifetimes, policies,
parameter widths and launch geometry before provider acquisition.

The matching LLVM/MLIR23.1.1 six-backend compiler passes 84 native/portable
cases, included in a 388-case diagnostic/pass/contract gate. Type checking has
zero errors. Owning RTX5070 passes 89 distinct cases across v1/v2 source
gradients/stream and recovery (40), v2 fresh-process plus existing public
reverse and source-forward controls (49). Compiler-disabled child replay
forbids all external subprocess calls. These counts do not add overlapping
reruns. Both composed timing orders preserve identical program/image identities.
Prepared end-to-end ratios are 1.93–2.02x tall, 4.78–4.86x D257,
5.30–5.64x medium and 12.60–14.36x long. Small profiles are flat to fifteen
percent slower, so no universal selector promotion follows.

Remaining: native selection policy and ordinary public integration for that
policy, public matched A/B, complete documentation/testing gates and
one focused PR. Dynamic/bias/dropout/layout and wider AD/quantized envelopes
and all five aggregate programs remain open.

Not applicable to x86 physical execution: this is an SM120 attention policy/ABI. No CPU code generation or native ABI changes; an x86 source-attention consumer still requires its own physical proof.

## NATIVE-ATTENTION-SOURCE-REVERSE-20261018 — public source VJP

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync: NATIVE-ATTENTION-SOURCE-REVERSE-20261018.
Base: merged PR987 (9e63d8c71); private prepared checkpoint a9d5295ab.

Ordinary native_backward now consumes original homogeneous-half
RMSNorm(Q) -> saved-LSE attention through native paired AD, four typed
members, Schedule/Tile/Target/NVVM/PTX and one retained C++ owner. Both O/LSE
cotangents, original root/result permutations and requested gradient order
are preserved. Host and ordered resident roots return independent outputs.
The sealed portable contract validates typed call edges, physical buffer
lifetimes, source policies, member stages, launch parameters and image hashes
without compiler/provider access. Fresh-process native replay forbids tools.
Hashes detect corruption; they do not authenticate arbitrary supplied code.

The combined owning RTX5070 suite passes 67 cases: 12 public/portable/cache,
20 prepared reverse and 35 existing source-primal cases. Focused shared
registry, diagnostic, pass, offline and mock-provider gates pass 410 cases.
Four same-input/image A/B profiles use 21 alternating samples of eight calls.
Avoiding repeated manifest serialization improves warm public host time by
3.46–4.10x on small profiles and 1.36–1.37x at D257. D257 device windows
remain stable; tiny-case event windows include dispatch noise. This is host
dispatch improvement, not kernel speedup.
Public artifact export is lazy and independent of warm execution. Invalid
calls clear prior receipt/export state; static shape revisits reuse images.

Final WSL CPU validation passes 30,752 tests with 3,721 declared skips.
The production compiler-route lane passes 2,079 tests with every selected
proof executed. All 33 generated documents, claim lint, five surface audits,
type checking and plan ownership gates pass. These receipts bind code
checkpoint e8aafdc65ccbb90778b50aea9f10c9c7fdc34548; subsequent changes only record evidence.

Remaining: exact-head review/CI and one consolidated PR. Dynamic shapes, bias/dropout, broader derivatives,
batching, wider envelopes and all five aggregate programs remain open.
The logical-prefix and prepared-member packets retain their original scopes.

Follow-up required for an independent CPU source-attention reverse consumer. Common dispatch defers an unused generic C-runtime probe; mock owner success/refusal passes for x86. No native CPU numerical or CUDA schedule transfer is claimed.

Packet: benchmarks/baselines/native_public_source_attention_reverse_20261018/README.md.
Contract: docs/spec/NATIVE_SOURCE_ATTENTION_PROGRAM.md.

Review follow-through: offline restoration rejects rehashed normalization accumulation and malformed numeric attributes; returned component ABI receipts are independent of the cached sealed manifest. The recorder and frozen control are registered in benchmarks/README.md.

Source effect admission reuses the primitive zero-dropout policy before concrete frontend certification; host regressions reject nonzero/NaN dropout without evaluating source.

## NATIVE-COMPOSED-ATTENTION-PREFIX-20261018 — source SSA outlining

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Base: PR986 merged as c4d66bb84 after green required CI and completed
exact-head review. The previous source-bound candidate evidence retains its
original scope; its publication wait is resolved.

The next named source is static FP16/BF16 RMSNorm(Q) feeding saved-LSE
attention. Native paired AD accepts the original source, while direct Schedule
requires attention operands to be function arguments. Existing rank-four
normalization already lowers through Schedule/Tile/NVIDIA/NVVM. The new native
transform clones the original SSA into typed func.call members and exports
root/result/lifetime records. It creates no numerical expressions or kernels.

Native source outlining, retained-member transport and focused registry gates
pass 376 tests. Replay rejects changed lifetimes, root roles, output order and
numerical policy. The new prepared C++ owner retains a private half normalized-Q
allocation and launches both compiled members on one ordered stream. Fourteen
owning RTX5070 cases prove both half formats, serial/cooperative schedules,
root/result permutations, retained independent outputs and pending resident
producer writes (separate, legacy and per-thread streams). Ordinary public
JIT now uses these original SSA members for the named two-result saved-LSE
profile. Portable replay validates source/member/image/ABI seals without a
compiler; both half formats pass fresh-process replay with unavailable compiler
paths. The expanded owning suite passes 35 cases, plus 70 adjacent attention
regressions. Focused shared gates pass 1,571 tests; the typing ratchet has zero
errors. A four-row correctness-gated benchmark separates member/composed
dispatch windows, prepared host calls and complete public calls; no speedup or
pure-kernel claim is made. Original-source reverse integration, broader
envelopes remain follow-up. PR987 delivery is resolved by merged 9e63d8c71.
The earlier ordinary standalone prefix probe had no native descriptor witness.
All five aggregate programs remain open.
Recorder: benchmarks/nvidia/benchmark_source_attention_prefix.py.
Packet: benchmarks/baselines/native_attention_prefix_20261018/README.md.
Contract: docs/spec/NATIVE_SOURCE_ATTENTION_PROGRAM.md.
Calling-convention review fix: six red/green capture cases, 57 native/portable
checks, 105 owning forward cases and six ordinary cold calls pass. Shared
frontend binding now preserves keyword-only and positional-only parameters;
this adds no sibling physical execution promotion.

Shared Graph/FUNC/pass registry and non-owning-target refusal parity validated. Follow-up required for an x86 physical source-attention consumer; no AVX-512 ABI, schedule or execution promotion is claimed.

## ROCM-SOURCE-PULLBACK-20261018 — native public source VJP

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Synchronization key: ROCM-SOURCE-PULLBACK-20261018. Base: merged PR985.

Owning implementation and proof boundary: [native ROCm source pullback](../../../spec/ROCM_SOURCE_PULLBACK.md).

Not applicable to x86 physical execution: the new row profile and HIP ABI are AMD-only. Shared AD/IR and registry gates apply; AVX512 execution retains separate evidence.

All five original aggregate slices remain open.

## ROCM-MIXED-SCALAR-CONTRACTION-20261018 — native mixed adjoint consumer

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Synchronization key: ROCM-MIXED-SCALAR-CONTRACTION-20261018.

Native Graph/Schedule admission preserves FP32/FP16/BF16 operand types and
physical transpose flags through the scalar Tile contraction, a distinct
ROCm Target directive and native ROCDL/LLVM/HSACO materialization. Increasing-K
FP32 FMA shares its arithmetic emitter with NVIDIA; only the output store
narrows. Public JIT and serialized descriptor replay use the existing checked
C++ image/storage owner. The new completed host ABI seals physical types,
orientations, shape guards, exact architecture and all retained IR stages.

The native physical-image pass projects shape-bound ancestry out of kernel
identity. New shapes/frontend names reuse one image; dtype, orientation,
architecture, compiler and physical recipe remain identity keys. The named
17x19x35 and 7x11x13 packages are measured; dynamic, resident-edge and general
composed AD contracts remain follow-up required.

Owning gfx1201 and gfx1151 suites each pass 67 cases, including public argument
permutations, compiler-free changed-root replay, output snapshots/canaries,
FP32 cancellation, subnormal/nonfinite classification and image reuse.
The compiler-route gate passes 1,960 with no skips. Twenty-four offline ABI
guards reject malformed and coordinated descriptor edits. The adjacent
gfx1201 quantized/owner lane passes 110. The full CPU gate passes 30,702
with 3,724 skips; all 33 generated documents, Ruff and the mypy ratchet pass.
Current-head public CI/review gates remain.
Each architecture has 48 source-bound numerical/event/host timing rows.
Ordinary scalar descriptor receipts report no kernel time.
Evidence: benchmarks/baselines/rocm_mixed_scalar_20261018/README.md.
Contract: docs/spec/ROCM_MIXED_SCALAR_CONTRACTION.md.
The original five aggregate slices remain open.

### Sibling assessment

Not applicable to x86 physical execution: the new Schedule contract is architecture-gated to gfx1151/gfx1201, alongside the retained SM120 contract. No x86 emitter or native ABI changes; shared registry/IR drift gates apply.

## ROCM-PUBLIC-OWNER-OVERHEAD-20261018 — native host admission and ownership

Owner: ROCM-NVFP4-INGEST-1 / E2E-REAL-6.
Synchronization key: ROCM-PUBLIC-OWNER-OVERHEAD-20261018.

The candidate adds checked encoded-scale admission and extends the existing
native owner pool with reusable pageable staging and a bounded gfx1201 quota.
Every acquire/update validates and uploads all current roots. Native numerical
images and schedules are unchanged. Host policy/admission tests pass 2,090
cases; gfx1201 prepared execution passes 28 cases, including same-pointer root
mutations, private readiness, large-frame retention and immutable outputs.
Final ABBA timing validates the named gfx1201 host-cost improvement; kernel images remain identical.
Evidence: benchmarks/baselines/rocm_public_owner_20261018/README.md.

### Sibling assessment

Not applicable to x86 native images or execution ownership: these changes are in HIP providers and named ROCm prepared programs. Host C++ admission tests do not establish x86 backend execution support.



## W11-MIXED-ADJOINT-CONTRACTION-20261018 — native mixed contractions and source VJP

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Synchronization key: W11-MIXED-ADJOINT-CONTRACTION-20261018.

The current source-active RMSNorm/ReLU/matmul reverse Graph contains FP32
cotangent x FP16/BF16 adjoint products and physical transpose indexing.
The baseline Python and native Schedule admission rejected this combination.
The registered scalar Tile contraction and checked native package now preserve
those input values, use ordered FP32 FMA and narrow only the final output store.
The scalar contraction alone does not establish composed-program execution.

The additive SM120 row schema 6 now carries two readonly half-storage inputs
and one half-storage result through native Graph/Schedule/Tile/Target lowering.
Schema 1 retains its original two-result JVP ABI; mismatched schema/arity is
rejected. Eight compiler tests and two RTX5070 numerical/store-canary tests pass,
including the actual row SSA extracted from paired reverse differentiation.
The existing active-source JVP runtime plus reverse member regression lane passes
95 tests. The named requested-source reverse exporter now derives a mixed
cotangent matmul and a schema-6 row pullback from native paired AD, with
readonly roots, one private edge and one returned gradient. A dedicated C++
completed-call owner executes both images, validates capacities/contexts,
orders all resident producer streams and retains intermediate storage.
Twenty RTX5070 tests pass for FP16/BF16, argument permutations, changed-input
replay, FP32-cotangent cancellation witnesses, pending streams and refusal
without output commit. Public native_backward now selects this declared composite
family after frontend certification. Seventeen RTX5070 public/portable cases
and twenty-two offline metadata cases pass, including immutable FP32 primal/JVP
cotangents after producer-owner closure without source downloads. Warm calls
reuse the native owner without tracing or compilation; standalone serialized
replay restores the same two-member contract without compiler access.
The composite has its own execution-matrix family and does not broaden
single-op RMSNorm admission. Wider requested gradients, batching/dynamic
shapes and broader publication gates remain open.
The measured public metadata loop removes repeated Graph copying and caches
owned validation snapshots behind a full-payload hash. Thirty-nine public/offline
cases pass. Twelve same-owner/image A/B profiles show 1.75-2.01 control/candidate
completed public latency ratios, with native event windows kept separate.
No sibling hardware or kernel-speedup claim is transferred.
Evidence: benchmarks/baselines/sm120_source_reverse_20261018/README.md.

Current matching-build validation passes 1,754 compiler-route tests with zero
skips and the CI executed-proof certificate. The owning RTX5070 suite passes
274 tests with zero skips. These receipts cover this NVIDIA candidate; they
are not sibling exact-device evidence. All 33 documentation generators and
Ruff pass. The full WSL CPU lane passes 26,588 tests with 5,719 skips and
zero failures. A quiet twelve-profile timing repeat passes with stable source,
compiler and provider hashes; publication remains active.


This changes no sibling target's physical admission or exact-device status.


Shared semantic changes: Graph matmul inference and legality now preserve
boolean operand orientations and promote mixed FP32/half results consistently.
The transpose-type diagnostic is registered. Physical sibling selectors and
execution envelopes are unchanged; shared shape proof is not device parity.

Follow-up required for an x86 lowering of the new typed scalar Tile
contract and owning CPU numerical/performance proof. No AVX-512 code
generation, runtime ABI or physical selector is changed by the NVIDIA path.

## SM120-NATIVE-JVP-RESIDENT-RESULTS-20261017 — generation-owned outputs

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-NATIVE-JVP-RESIDENT-RESULTS-20261017.
Evidence: benchmarks/baselines/sm120_native_tensor_results_20261017/README.md.
Contract: docs/spec/ir/sm120_native_tensor_result_contract.md.

Review follow-up on PR982: accepted Mapping/sequence subclasses and
NativeBufferValue wrappers now participate in native-result pinning. The
SM120 descriptor launcher also honors CUDA read-only storage for output/inout
bindings. Twelve regressions reproduce missed pinning/overwrites before the
fix and pass after it; the expanded owning/shared lane passes 722 (7 skipped).
The review CPU repeat passes 26,351 (5,905 skipped) with unchanged code
hashes, and mypy remains at zero. A quiet post-review public repeat passes
all twelve numerical/window gates with CUDA/host ratios 0.95-1.06 and unchanged
native provider/member images. PR982 merged as 767168819 after current-head CI and the complete review audit passed. The physical
changes are NVIDIA-only; sibling result ownership still requires its own proof.


Not applicable to x86 physical execution: the shared launch wrapper delegates
x86 targets to their existing executor and CUDA result placement is SM120-only.
Follow-up required for any future independently owned native CPU result API.
No x86 ABI, SIMD lowering or result-storage selector changes. Matching norm
policy admission is NVIDIA-target-gated. CUDA generations/events and RTX5070
timings establish no AVX-512 numerical or performance claim.

## GFX1201-KN-QUAD-TRANSPOSE-20261017 — native packed LDS candidate

Owner: ROCM-FP8-BLOCKSCALE-1 / LAYOUT-ALG-1 / E2E-REAL-6.
Sync: GFX1201-KN-QUAD-TRANSPOSE-20261017.

Not applicable to x86 physical execution: this candidate changes the native
gfx1201 KN W8A8 byte-copy implementation only. No shared Graph operation,
dtype, numerical policy, runtime ABI, allocation or barrier contract changes.
The generator explicitly gates the physical exchange to gfx1201; owning
RX9070XT numerical evidence transfers no sibling scheduling or device proof.


## SM120-BOUNDED-HOST-JVP-20261017 — bounded prepared host attention JVP

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-BOUNDED-HOST-JVP-20261017.

Shared assessment: explicit public sequence bounds, structural frontend
certification, additive native preparation/invocation ABI, capacity/span
ownership and paired benchmark fields.

Not applicable to x86 physical execution: LLVM/AVX images and CPU ownership use no CUDA parameter layout.
The public bounds admission is gated to exact nvidia_sm120; sibling-target
refusals are host-validated. No dtype, operation or shader arithmetic is added.
Follow-up required for an architecture-specific bounded attention JVP owner
and exact-device numerical/performance proof; RTX5070 results do not transfer.

PR980 review changes only SM120 owner-cache selection by native fixed
input signature. Not applicable to x86 physical execution; its images,
runtime ABI and dtype admission are unchanged. The shared target guards retain
their own host proof; no RTX5070 result transfers.

CI follow-up: the host-free compiler-route lane now binds its selected
LLVM directory, builds the NVIDIA target tool and installs a SHA256-pinned
CUDA assembler/libdevice components. This enables the 14 bounded preflight
cases to execute their real package construction; it adds no device proof
or sibling target admission.

Contract: docs/spec/SM120_TYPED_ATTENTION_JVP_CONTRACT.md.
Evidence: benchmarks/baselines/sm120_bounded_host_jvp_20261017/README.md.

## GFX1201-KN-LDS-20261017 — native KN W8A8 staging

Owner: ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync: GFX1201-KN-LDS-20261017.

Not applicable to x86 physical execution: only ROCm W8A8 Schedule verification/selection, LDS materialization and image projection change. LLVM/AVX storage, schedules and runtime ownership are unchanged. No shared operation, dtype or runtime ABI is added. Optional paired completed-host fields extend only the ROCm recorder; no sibling schema consumer changes. Follow-up required before adapting the layout or recorder to this backend; gfx1201 numerical/performance proof does not transfer.

Evidence: benchmarks/baselines/gfx1201_kn_lds_20261017/README.md.

Publication-gate follow-up: ROCm isolated sparse workers now confirm process
completion after checked HIP cleanup. Parent zero-exit, invalid-input and
uncertain-ownership guards remain; no IR/image or ABI arithmetic changes. Not applicable to x86 execution: its runtime uses no ROCm sparse worker;
no physical schedule, buffer lifetime implementation or device claim transfers.

## SM120-TYPED-JVP-20261017 — typed forward-mode integration

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-TYPED-JVP-20261017.

Not applicable to x86 execution: the half attention TangentInterface admission remains gated to exact nvidia_sm120/sm_120. Existing f32 artifact controls are retained; CUDA buffer ownership and the typed prepared JVP ABI have no x86 consumer. No AVX numerical/performance proof or new attention admission is claimed.

Contract: docs/spec/SM120_TYPED_ATTENTION_JVP_CONTRACT.md.
Evidence: benchmarks/baselines/sm120_typed_attention_jvp_20261017/README.md.


## SM120-AD-WITNESS-DIGEST-20261017 — bounded metadata digest reuse

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-AD-WITNESS-DIGEST-20261017.

Not applicable to x86 physical execution: only the NVIDIA row-program metadata witness helper changes. No x86 caller, native ABI, dtype admission, lowering, kernel or selector changes. No RTX5070 numerical or timing evidence transfers.

Evidence: benchmarks/baselines/sm120_ad_witness_digest_20261017/README.md.


## SM120-BOUNDED-ROW-OWNER-20261017 — bounded native row residuals

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-BOUNDED-ROW-OWNER-20261017.

Follow-up required before x86-owned adoption of the shared bounded shape helper or resident tape hooks. The new VJP v4 row owner, CUDA parameter-count checks and PTX arithmetic are NVIDIA-specific; no x86 package, native ABI, physical schedule or selector is promoted. Shared signatures keep their existing default behavior. No SM120 numerical or performance evidence transfers.

Evidence: benchmarks/baselines/sm120_bounded_row_owner_20261017/README.md.


## SM120-TYPED-RESIDENT-CAPTURE-20261017 — typed bounded resident generations

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync: SM120-TYPED-RESIDENT-CAPTURE-20261017.

Not applicable to x86 physical execution: resident capture and typed checkpoint validation are NVIDIA CUDA contracts. Shared native GPU buffer storage gains FP16/BF16 representation under host byte-width/dtype tests; no x86 caller, package, native ABI, kernel, selector or dtype admission changes. Follow-up required before physical adoption; no SM120 evidence transfers.

Evidence: benchmarks/baselines/sm120_typed_resident_capture_20261017/README.md.


## ROCM-CHECKPOINT-MLP-QUALITY-20261017 — full pinned layer characterization

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-CHECKPOINT-MLP-QUALITY-20261017.

Not applicable to x86 physical execution: this recorder exercises the existing gfx1201 seven-member quantized MLP only. No shared IR, dtype admission, numerical policy, runtime ABI or target selector changes. The pinned checkpoint loader now includes down projection for reference measurements. Follow-up required before adopting the layer-quality recorder on x86; no gfx1201 evidence transfers.


## ROCM-QUANTIZED-BINDING-CACHE-20261017 — verified host binding reuse

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-QUANTIZED-BINDING-CACHE-20261017.

Not applicable to x86 physical execution: memoization is attached only to gfx1201 quantized package validators and host ABI binders. No x86 caller uses the new helper, and no shared IR, datatype, target selector, kernel or runtime ABI changes. Complete-content snapshot behavior is host-tested; follow-up required before adopting it in a x86 package path. No gfx1201 physical or performance proof transfers.


## ROCM-QUANTIZED-MLP-20261017 — native gate/up-to-down partition

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-QUANTIZED-MLP-20261017.

Not applicable to x86 physical execution: the seven-member public profile admits only gfx1201. Shared assessment: native/package/frontend v4, the common pure FP32-to-BF16 store verifier and checked portable binding preserve earlier schemas. No x86 runtime ABI, physical schedule or datatype admission is changed. Follow-up required before physical adoption; no gfx1201 proof transfers.

Evidence: benchmarks/baselines/rocm_quantized_mlp_20261017/README.md.

## ROCM-QUANTIZED-GATEUP-20261017 — native quantizer through gate/up

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-QUANTIZED-GATEUP-20261017.

Not applicable to x86 physical execution: this four-member profile admits only gfx1201. Shared contract assessment: distinct native/package/frontend v3 schemas and a dedicated execution row preserve v1/v2. No x86 schedule, datatype admission or runtime ABI changes. Follow-up required before physical adoption; gfx1201 evidence establishes no sibling parity.

Remaining: full resident down projection, checkpoint/model quality, wider layouts, dynamic shapes and encoded AD. gfx1151 requires a different consumer because it lacks FP8 WMMA. The original five-slice goal remains open.


## ROCM-QUANTIZE-NVFP4-PRODUCT-20261017 — three native producers/consumer members

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-QUANTIZE-NVFP4-PRODUCT-20261017.

Not applicable to x86 physical execution: the new four-root program is
admitted only for gfx1201. No x86 kernel, schedule, dtype or runtime ABI
is changed. Shared runtime assessment: distinct native/portable/frontend v2
schemas and an explicit three-member execution row preserve the two-member v1
contract. Follow-up required before adopting the new physical composition on
this backend; owning gfx1201 receipts do not establish x86 parity.

Evidence: benchmarks/baselines/rocm_quantize_nvfp4_product_20261017/README.md.


## ROCM-RESIDENT-QUANT-PRODUCT-20261017 — native SSA edge

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Sync: ROCM-RESIDENT-QUANT-PRODUCT-20261017.

PR969 review: the gfx1201 JIT clears prior per-call program/receipts/artifact
before validation, and portable consumer Target witnesses must equal the
image-bound Target. Both red regressions are fixed; 26 owning package/device
tests pass. No sibling physical admission or arithmetic changes.
The execution-kind property now requires complete current quantized-program
receipts explicitly; the affected package/device gate passes 27 tests.

Shared runtime assessment: a distinct gfx1201 program executor/portable schema
binds existing member ABIs; no sibling execution row, physical schedule or ABI
is changed. Follow-up required before adopting this program contract on a
sibling architecture. No gfx1151, NVIDIA, Apple or x86 device parity is inferred.

Evidence: benchmarks/baselines/rocm_resident_quantized_product_20261017/README.md.

Not applicable to this physical partition: its admission requires gfx1201.
The quantizer semantic validator is shared between standalone and composed
Graph paths, with no change to sibling schedules, ABI or dtype admission.
Follow-up required before any sibling consumes the new composed profile.

## ROCM-K16-QUANT-PUBLIC-20261017 — authored two-result package

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1 / FRONTEND-IR-MEDIUM-1.
Sync: ROCM-K16-QUANT-PUBLIC-20261017.

Registry reconciliation: zero-operand immutable upstream literals have explicit
no-batch-axis, no-linear-transpose and replicated-literal contracts. Component
view evidence preserves no-kernel-required audit status. The architecture
census includes block_quant only for gfx1201; sibling physical scope is unchanged.

Review follow-up: metadata-only binary tracing uses catalog inference only for
matching operand shapes, preserving existing broadcast-aware tracing otherwise.
Quantizer route admission now replays the cached native Graph-to-Schedule
validator against full source semantics before selection. This changes shared
frontend/admission behavior, not sibling physical schedules or execution claims.

Shared frontend assessment: immutable read-only FP32 splats now emit upstream
arith.constant SSA in both AST and trace, with value-based cache identity.
Canonical reduction inference respects axis/keepdims; upstream constants remain
in whole-program coverage gates. Follow-up required for any sibling physical
literal consumer; no new x86 native schedule or ABI is admitted. Twelve
exact RTX5070 producer controls pass; that proof is NVIDIA-specific and does
not transfer to other architectures.

Evidence: benchmarks/baselines/rocm_native_k16_quant_public_20261017/README.md.

## ROCM-K16-QUANT-SCHEDULE-20261017 — explicit Graph admission

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1 / FRONTEND-IR-MEDIUM-1.
Sync: ROCM-K16-QUANT-SCHEDULE-20261017.

Shared memory lowering now bitcasts E4M3FN values to physical byte stores,
and checked native readback can return logical FP8 with no numerical
conversion. Follow-up required before a sibling uses this memory path; the
new Target wrapper and device packet are gfx1201-specific. Existing sibling
profiles do not select schema 4, and no physical parity is inferred.

Shared typed buffer views now admit real E4M3FN storage for the quantizer
output. This does not admit sibling execution: native schema 4 requires
gfx1201. Follow-up required for any sibling E4M3 view consumer and its
architecture-specific ABI and numerical proof.

Not applicable to x86 execution: the profile only seals an explicit
gfx1201 Graph into Schedule metadata and a typed Tile scalar body. No CPU lowering, cast behavior or ABI
changes; shared registry and metadata gates remain required.

## ROCM-NATIVE-E4M3-CAST-20261017 — typed quantizer storage primitive

Owner: ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1 / FRONTEND-IR-MEDIUM-1.
Sync: ROCM-NATIVE-E4M3-CAST-20261017.

Not applicable to x86 physical lowering: the new RDNA4 conversion is
restricted to gfx1201 GPU modules and never inserted into host functions.
No CPU cast, quantization semantics, ABI or execution row is promoted.
Shared registry/drift gates remain required.

## ROCM-NVFP4-BF16-STORE-20261017 — authored source composition

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / LAYOUT-ALG-1 / E2E-REAL-6.
Sync: ROCM-NVFP4-BF16-STORE-20261017.

Not applicable to x86 physical execution: native store fusion is gated
to the exact gfx1201 E4M3 scaled-product contract. Shared frontend and portable
descriptor gates are required; no CPU execution or datatype claim is added.

## ROCM-BF16-PARENT-VIEW-20261017 — resident activation candidate

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / LAYOUT-ALG-1 / E2E-REAL-6.
Sync: ROCM-BF16-PARENT-VIEW-20261017.

Not applicable to x86 physical execution: the candidate row schema 3,
NVFP4 program v5, target-capability change and checked ABI are gated to
gfx1201. Shared Python native-runtime/descriptor changes require host drift
regression checks; no x86 datatype or executable route is promoted.

## ROCM-NATIVE-GATE-UP-CONSUMER-20261016 — parent-view native integration

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / LAYOUT-ALG-1 / E2E-REAL-6.
Sync: ROCM-NATIVE-GATE-UP-CONSUMER-20261016.

PR964 registry review assessment: the exact gfx1201 pipeline resolution now exposes partial Level-C coverage. Not applicable to this backend's physical execution; its target resolution and numerical schedules are unchanged. No ROCm proof is transferred.

Captured-coordinate follow-up (2026-10-17): safe closure/global literals now
compose inside list/tuple/dictionary attributes. Runtime SSA names retain
precedence; calls, subscripts and tensor expressions are not evaluated as
attributes. 53 frontend tests pass (one existing skip), and thirteen owning
gfx1201 public cases pass for literal and closure factories, including replay.
This changes shared frontend capture only; sibling physical execution remains
separately owned and no schedule or dtype admission transfers.

Evidence: benchmarks/baselines/native_parent_view_public_20261017/README.md. Focused shared gates: 409 passed.

Public integration checkpoint (2026-10-17): seven RX9070XT/gfx1201 tests prove literal-static f32 parent-view JIT, changed inputs, preserved roots/results and fresh-process replay with compiler/eager calls forbidden. The new ABI and canonical route remain scoped to this profile. Resident producer composition, low storage and full NVFP4 MLP/model-quality remain follow-up required. Sibling physical support is not implied.

Shared-contract assessment: canonical gfx1201 parent-view family and ABI packaging do not admit this backend. Follow-up required for an owning physical consumer and exact-device proof; existing architecture/schema meanings are retained.

Follow-up required for an owning parent-view consumer. The shared row-region verifier now pairs architecture and schema: SM120 schema 1 retains its original meaning, while gfx1201 schema 2 is separate. No x86 physical schedule, ABI or execution proof transfers from ROCm.


## NVFP4-SOURCE-BOUNDED-20261016 — native source capacity contract

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Synchronization key: NVFP4-SOURCE-BOUNDED-20261016.

Shared native program export adds an explicitly versioned gfx1201 bounded
source schema and retains prior schema meanings. Not applicable to x86
physical execution: x86 has no owning native consumer for this gfx1201 expansion/product program. No sibling target, dtype,
public operation, schedule or ABI is admitted by the host export proof.
Follow-up required for any sibling source-preserving consumer: supply its own
lowering, frame ownership and exact-device evidence. The additive HIP row ABI has scoped gfx1201 candidate execution proof;
this backend has no new physical consumer or transferred execution evidence.
Its independent backend runtime/ABI remains unchanged.

Contract: docs/spec/NATIVE_NVFP4_BOUNDED_SOURCE_CONTRACT.md.


## GFX1201-W8A8-SHORT-RAGGED-20261016 — measured small-grid Schedule follow-through

Owner: ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Synchronization key: GFX1201-W8A8-SHORT-RAGGED-20261016.

Not applicable to x86 physical execution: The x86 LLVM/vector route has no RDNA WMMA or workgroup LDS consumer.
The shared PM pass changes only the named gfx1201 NK W8A8 selector. No new
Graph/Tile operation, dtype, diagnostic, pass, numerical semantics or runtime ABI
is introduced. Python remains the differential panel oracle. Existing sibling
selectors are unchanged; ROCm device results establish no x86 performance or
execution claim. The original five-slice goal remains active.

Evidence: benchmarks/baselines/gfx1201_w8a8_small_grid_20261016/README.md.


## SM120-NATIVE-ROW-CORRECTION-20261016 — native residual producer and consumer

Owner: E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Synchronization key: SM120-NATIVE-ROW-CORRECTION-20261016.

PR958 review correction: the shared Tile verifier now requires exactly 32
threads for the row producer and 64/128 for its backward consumer. Direct
Tile fixtures cover both storage types and all three thread sizes, without a
sealed parent hash masking the operation check. This preserves the native
owner ABI and the existing generated schedule. Not applicable to x86 physical execution: no sibling consumer or schedule is added, and NVIDIA proof does not transfer.

Implementation in progress. Private Graph/AD products compute an ordered FP32
probability-weighted row correction and consume it in backward without rounded
saved O or a duplicate dLSE subtraction. Source-pair lineage, frontend/activity
mapping and readonly source properties survive sealed Schedule/Tile replay.
The new consumer has a distinct pointer ABI, compact requested gradients and
combined-gradient launch capacity checks. Physical admission is currently static
compact half QKV with matching half or FP32 dO; bias and row storage are FP32.
This is an internal operation contract, not a new public Graph API or dtype.

Follow-up required for x86: shared internal Graph/Tile registration and
host-free contract checks do not supply an architecture-owned physical consumer,
runtime owner or numerical proof. Native lowering and the 120 device cases are
SM120-only; no NVIDIA schedule or physical result transfers to this backend.
The public dtype/ABI and this backend's physical selectors are unchanged.

Evidence: benchmarks/baselines/sm120_native_row_correction_20261016/consumer/README.md;
prior producer proof: benchmarks/baselines/sm120_native_row_correction_20261016/schedule_target/README.md.

Not applicable to this backend: the new three-image owner and sized timing
exports are CUDA/SM120-specific. Shared Graph contracts are unchanged in this
phase; no NVIDIA owner or timing result transfers to sibling execution.

Native owner specification: docs/spec/SM120_ATTENTION_ROW_OWNER_CONTRACT.md.
Evidence: benchmarks/baselines/sm120_native_row_correction_20261016/prepared_owner/README.md.

Follow-up required for x86: public v3 serialization and policy/cache identity are shared contract changes; the new physical owner remains SM120-specific. Its 71 device cases and public timings establish no x86 execution or performance result. Existing sibling selectors and physical ABIs are unchanged.

Evidence: benchmarks/baselines/sm120_native_row_correction_20261016/public_program/README.md.

## SM120-REVERSE-ARTIFACT-REUSE-20261016 — private compiled identity

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Synchronization key: SM120-REVERSE-ARTIFACT-REUSE-20261016.

A private compiler-keyed prototype retains RuntimeArtifact's existing memoized hash;
each invocation receives detached metadata and still traverses checked native dispatch.
No numerical execution, roots or results are cached. Shape/storage/stream/lifetime
guards and compiler/source/wrt/LRU/fork boundaries remain active.

Not applicable to x86 physical execution: the private cache belongs only to
the SM120 attention family adapter; shared runtime and ABI definitions are unchanged.
No NVIDIA numerical or timing result transfers to this backend.

Evidence: benchmarks/baselines/sm120_reverse_artifact_reuse_20261016/README.md.
Delivered in PR #957, merged as 24f8f61b199 after required CI/review passed on
558fc6c328. Its frozen evidence retains the original source and skip scope.



## SM120-SAVED-LSE-HALF-BACKWARD-20261016 — typed public reverse owner

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Synchronization key: SM120-SAVED-LSE-HALF-BACKWARD-20261016.

Frozen 68c7e59300 passes 26,022 non-slow unit cases (5,902 skipped), 1,061 required
production compiler-route cases and 339 owning RTX5070 cases. Both compiler-route and
device proof lanes have zero skips/failures; source/tool/provider witnesses remain
unchanged. All twelve audit lanes pass. Thirty-two matched stored-value characterization
rows and thirty-two fresh compiler-absent portable replays pass numerical checks.

Original half Graph -> native reverse AD -> checkpoint Schedule/Tile -> NVIDIA/LLVM-PTX
now executes through the checked static public owner. Per-role dtype/width, producer
streams, snapshots, output generations and requested subsets are checked. Half VJP v2 is
additive; FP32 v1 and JVP schemas 5/6 meanings are unchanged. FP32 probability-based
correction preserves the numerical contract independently of rounded half O. Optional
ml_dtypes is required only for BF16 roles; precise bias-gradient storage refusal is
restored.

Evidence:
benchmarks/baselines/sm120_saved_lse_half_backward_20261016/public-stage/README.md.
Earlier 9b2159e655 native-stage receipts keep their original scope. Delivered in
PR #956, merged as 27ccc3b547; required CI and review passed on 14bd3c7e2d.

Follow-up required for x86 physical integration: half reverse admission remains
SM120-specific, and the typed CUDA owner does not implement this backend. Its existing
storage/runtime consumers and physical schedules are unchanged. No NVIDIA execution or
timing evidence transfers to x86.


## SM120-SAVED-LSE-STORAGE-20261016 — independent O and LSE storage

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Synchronization key: SM120-SAVED-LSE-STORAGE-20261016.

Identity review follow-through makes storage explicit at every production
checkpoint identity call and preserves typed forward-only wrappers. Scheduled
AD pairs and the legacy resident AD tape retain their FP32 contract. The
13-case red regression is repaired; 168 focused cases pass. Frozen 9c0617201
passes 26,017 CPU unit cases (5,902 skipped), 975 production-route cases and
94 owning RTX5070 cases; both required proof lanes have zero skips. Native
compiler arithmetic and sibling physical envelopes are unchanged. GitHub
publication/review remains the synchronization gate.

PR954 merged as 7a95133351f6b58dbd24ac62160fd6651082bc6a after its final
4cd5e2735 head passed CI and review. Its W1.1 source-active resident proof
retains its own scope; all five broader completion rows remain open.

Shared contracts: production tracing preserves the independent FP32 row-LSE
result; native checkpoint verification and Schedule/Tile retain homogeneous
Q/K/V storage and independently declared O storage. Three additive typed
forward ABIs preserve the existing FP32 ABI and saved-LSE AD schemas 5
(bounded) and 6 (static). No new dtype, operation, pass or diagnostic code is
introduced. See docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md.

Follow-up required for an independent native CPU saved-LSE storage consumer.
The common trace now retains the FP32 auxiliary; the new CUDA package and
stream ownership are not applicable to AVX-512 execution. No CPU numerical
or timing proof is inferred, and existing x86 work remains independently owned.

## W11-RESIDENT-SOURCE-20261016 — resident roots for source-active JVP

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-RESIDENT-SOURCE-20261016.

PR953 merged as d6ea97e5dfb2a61db81ea6e5b43be18f1e9943fe after all required
checks and automated review passed. Its prior source-bound local evidence retains
its own scope; the five-slice aggregate remains open.

Not applicable to x86 physical execution: CPU memrefs and AVX-512 execution have no CUDA producer-stream contract.
The frontend dispatch change applies only to native SM120 CUDA roots and retains
the existing attention storage gate. Native event/capacity helper reuse is confined
to NVIDIA; the additional shared AD arithmetic assessment follows below. No sibling schedule, ABI execution or device parity is claimed;
existing sibling producer/AD package obligations remain open.


The shared native RMS derivative now preserves an explicit epsilon term
using weighted residuals in the requested wider accumulator; storage-typed
behavior is retained. The verified producer outline and Schedule/Tile scalarizer
consume finite scalar constants and add from the actual Graph body.

Frozen d1ba6e98d validation is complete: 26,836 non-slow unit passes
(7,678 skips), 880 required compiler-route passes with no skips and 348 owning
RTX5070 device passes with no skips. All phase source/tool/helper witnesses
match. Twelve device cases compare actual CUDA driver entries/grids/blocks
with sealed geometry; eight timed packages replay with compiler subprocesses
disabled and independent FP64 numerical comparisons. The shared native LLVM
precision gate passes all 121 cases.

Seven-window measurements retain separate device stages/program and public
completed-call wall times. Resident roots reduce public latency 18–32% for
the larger synthetic M256 cases, while smaller cases regress 45–61%.
No default promotion, quantized-route change, sibling physical parity or
aggregate closure follows. Generic/dynamic/pitched/mixed producers, resident
results and reverse composition remain open.
Evidence: benchmarks/baselines/sm120_resident_source_jvp_20261016/README.md.
Publication CI remains pending; earlier red and pre-geometry records retain
their original source scope.

PR954 review follow-through at e164fd4d8 treats omitted CUDA strides as
compact, matching the optional-field contract already admitted by frontend
tracing. Twelve host regressions first reproduce KeyError; all 97 focused host
controls then pass. The expanded owning RTX5070 lane passes 396 cases without
skips, including 48 omitted-strides public/replay/profile combinations across
both storage types, argument orders and minimal/ragged shapes. Its clean
source-before/after witness and raw logs/JUnit are archived separately.
The d1ba6e98d full-unit/benchmark certificate retains its original scope; no
new timing or sibling physical parity is inferred from this metadata repair.

### RMS numerical review follow-through — 2026-10-16

The shared RMS JVP/VJP repair multiplies x by each inverse factor before
the reductions, and scales epsilon by each inverse factor before applying the
direction. It avoids materializing an overflowing inverse square when inverse
is finite. Thirty-two native tiny-epsilon regressions reproduce NaNs before the
repair; all 153 native LLVM precision cases now pass, including zero seeds in
FP16/BF16->FP32 and FP32->FP64, affine/permuted/static/dynamic cases and nonzero
BF16 radial inputs. Twenty RTX5070 cases cover nonzero tiny-epsilon BF16
through public host/resident, portable and event/captured profile routes.

Frozen 46a5dd8da721055a51b672adde1eb6e534789c3b passes 26,889 non-slow unit passes (7,678 skips),
912 required compiler-route passes and 416 owning RTX5070 passes, with no skips
in either required proof lane. All phase source/tool/helper witnesses match.
Eight timed packages also pass independent FP64 checks and standalone replay
with compiler subprocesses disabled. The latest same-owner resident comparison
shows about 19–28% lower public latency at the larger synthetic M256 cases,
and 40–57% higher latency at smaller cases. No default, quantized-route or
sibling physical promotion follows. The earlier d1ba6e98d and e164fd4d8
records retain their original source scope; they do not validate this changed
arithmetic. The five-slice aggregate and wider integration gates remain open.
Evidence: benchmarks/baselines/sm120_resident_source_jvp_20261016/rms-review/README.md.

Contract: docs/spec/ir/source_active_row_jvp.md.

## GFX1201-FOLDED-INPUT-VIEWS-20261016 — preserve physical input row pitches

Owner ROCM-MXFP4-W4A8-1 / LAYOUT-ALG-1.
Synchronization key: GFX1201-FOLDED-INPUT-VIEWS-20261016.

Shared Schedule preflight now diagnoses scaled physical-profile tags on ordinary matmul before accessing absent scale operands. Host-free ROCm/NVIDIA negative regressions cover the corrected boundary; this establishes no new x86 physical schedule or sibling exact-device result.

Follow-up required for x86: the shared semantic view is standard MLIR, but this named physical ABI and kernel are gfx1201-specific. No sibling schedule, execution or AD parity is claimed; existing routes are unchanged. x86 uses CPU memrefs and its own native package ABI; RDNA4 FP8 WMMA/LDS scheduling does not apply to AVX-512 code generation.


## GFX1201-FOLDED-FRAGMENT-GROUPS-20261015 — native fragment read groups

Owner ROCM-MXFP4-W4A8-1 / ROCM-FP8-BLOCKSCALE-1.
Synchronization key: GFX1201-FOLDED-FRAGMENT-GROUPS-20261015.

PR952 review: native reference matching now includes the complete fragment
policy; CU/WGP opt-in cannot hide a fragment change. Thirteen affected guard/
ownership cases pass. The strict 68fb44443 recorder reruns the 22-case calibration
and six reference cases with fragment differences disallowed. Compiler/runtime
source remains unchanged from the original full-unit certificate.

Final scoped regression: frozen 8e53d3355 passes 28,930 non-slow unit tests
(5,482 skipped, 876 deselected) with matching LLVM/MLIR23.1.1 on Tajasaurus.
All 22 calibrated CU rows improve in both compiler/shape orders; 44 owning
gfx1201 numerical tests pass. Twelve FP8/MXFP8 image controls and nine
excluded native classes are byte-identical. The independent Radiance packet
retains short-K near-parity rows and open N16384/long-K gaps.
Evidence: benchmarks/baselines/gfx1201_folded_cu_policy_20261016/README.md.
This is host/compiler evidence for x86 shared surfaces; gfx1201 timings
are not sibling exact-device parity.

Benchmark follow-through: optional shared native resident frames now use
explicit leases, independent host correctness snapshots and exception-safe
cleanup. CU/WGP comparison may differ only in workgroup mode; other schedule
fields remain equal. Historical packets retain their original hashes.
Not applicable to x86 physical execution: this gfx1201 benchmark control
adds no sibling ABI, schedule or exact-device parity.

Shared test discovery now honors explicit MLIR_OPT, then TESSERA_LLVM_BIN,
then LLVM_BIN before legacy host fallbacks. A broken configured tool
cannot silently switch dialect versions. This changes test tool selection,
not x86 lowering or physical execution; sibling device proof is unchanged.

Regression follow-up: the frozen all-unit sweep records 26,635 passes and
23 failures. Matching host MLIR/lit and runtime provider configuration plus
the spec-date/historical-packet repairs pass all affected modules and
registry/lifecycle gates (456 passed, 13 skipped). The failed original
receipt is retained; a fresh all-unit green result is not claimed.
No new x86 physical schedule or device parity is inferred from this repair.

The shared benchmark change is scoped to gfx1201: its optional independent
Radiance arm uses explicit-stream capture and separate host/device timing.
Not applicable to x86 physical execution or runtime ABI; no comparator
result is transferred to this architecture.

Not applicable to x86 physical scheduling: the new optional field and
instruction grouping belong to the gfx1201 ROCm Target folded-prefill contract.
Shared Graph/Schedule/Tile arithmetic, storage policy and runtime ABI are
unchanged. No native schedule is transferred and no new x86 device evidence
or capability is claimed. Its existing owning queue remains in force.

Contract: docs/spec/ir/gfx1201_folded_fragment_schedule.md.
Evidence: benchmarks/baselines/gfx1201_folded_fragment_groups_20261015/README.md.

## W11-ACTIVE-SOURCE-20261015 — source-active row JVP packages

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-ACTIVE-SOURCE-20261015.

PR951 review: shared eager normalization rejects explicitly narrower
accumulators, matching native admission. This is shared semantic validation;
the NVIDIA profiling correction does not change this backend's physical ABI
or establish new exact-device parity.

Follow-up required for public composed package execution. Shared canonical
matmul output_dtype inference and explicit eager RMSNorm precision apply;
new generic scalar Tile view bounds are structurally checked, but LLVM helper
execution and RTX5070 packages are not an x86 public JVP package certificate.
The prior normalization arithmetic full-unit evidence retains its original
source scope.

Contract: docs/spec/ir/source_active_row_jvp.md.
Evidence: benchmarks/baselines/sm120_active_source_jvp_runtime_20261015/README.md.

## NORM-AD-ACCUM-20261015 — native normalization derivative precision

Owner AD-FWD-CORE-1 / AD-HIGHER-1 / NUMPOL-CARRIER-1.
Synchronization key: NORM-AD-ACCUM-20261015.

Native RMSNorm/LayerNorm JVP/VJP preserve explicitly wider accumulator
working types and round returned storage values after derivative arithmetic.
Dynamic leading seed extents are guarded before reads; distinct permuted
affine root arguments retain their original derivative roles.
Unspecified accumulator behavior is preserved. Conservative reverse-mode
numeric-policy provenance debt remains open.

Native LLVM object numerical proof covers the generated functions. Public JIT package integration remains follow-up required; do not infer full x86 package parity.

Contract: docs/spec/ir/normalization_ad_accumulator_policy.md.
Evidence: benchmarks/baselines/native_normalization_ad_accum_20261015/README.md.

Frozen 861f4ad6b passes the full non-slow unit gate on Super-Bear WSL:
26,392 passed, 7,676 skipped and 876 deselected. Matching LLVM/MLIR 23.1.1
core/ROCm tools and the repaired missing-optimizer lit gate are recorded in
the packet. This is host/compiler proof for the committed arithmetic fix;
later isolated candidates retain separate certificates.



## W11-TENSOR-RHS-JVP-20261015 — frozen full regression

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-TENSOR-RHS-JVP-20261015.

The clean fc712bfd6 public paired artifact/replay source passes the full
non-slow tests/unit gate on Super-Bear WSL: 26,269 passed, 7,700 skipped and
876 deselected. LLVM/MLIR23.1.1 and the owning RTX5070 provider/device are
recorded; this is not a sibling hardware certificate. Earlier red partitioned
results remain historical. The separate precision-policy prototype is not
part of this frozen source or certificate.
Evidence: benchmarks/baselines/sm120_tensor_rhs_jvp_runtime_20261015/README.md.


## W11-TENSOR-RHS-JVP-20261015 — public artifact dispatch

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-TENSOR-RHS-JVP-20261015.

Not applicable to x86 physical execution: the shared executor table
only resolves the already-declared exact SM120 paired row. This adds no
sibling admission, native ABI or schedule. Parent target validation
prevents evidence relabeling. The bounded pure certificate cache retains no device allocation; it does
not change sibling execution. Sibling composed AD remains follow-up required
with its own native lowering and exact-device proof.
Evidence: benchmarks/baselines/sm120_tensor_rhs_jvp_runtime_20261015/README.md.


## W11-TENSOR-RHS-JVP-20261015 — portable paired replay

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-TENSOR-RHS-JVP-20261015.

Not applicable to x86 execution: this schema serializes only the static
SM120 two-output native owner. No sibling provider, physical schedule or
target admission changes. Future parity requires its own native ABI and
exact-device proof; NVIDIA timings do not establish sibling support.
Evidence: benchmarks/baselines/sm120_tensor_rhs_jvp_portable_20261015/README.md.

## W11-TENSOR-RHS-JVP-20261015 — native paired execution

Integration follow-through: ReLU now has an authored derivative proof contract and a native JVP/adjoint directional-duality witness. The paired specification has its required date. All 53 proof/spec/freshness guards pass without weakening admission. Not applicable to AVX-512 physical execution: the shared mathematical registry and specification date repair add no x86 ABI or target admission. Native x86 composed AD remains follow-up required.
Evidence: benchmarks/baselines/sm120_shared_rocm_parity_20261015/README.md. Broad NVIDIA reconciliation: the frozen sweep has 26,021 passes and 74 failures; all 74 pass on f2162522c with the proof/date repair and complete LLVM tools. A further 100 owning RTX5070 program/proof/audit checks pass. This is partitioned regression evidence, not a single green full-sweep certificate; no sibling physical result is inferred.

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-TENSOR-RHS-JVP-20261015.
Native v7 tensor export outlines the actual RHS-linear paired Graph SSA,
retains original/paired Graph witnesses and shared-edge last-use through both
matmul reads, and exports two returned f32 output IDs. Independently compiled
Schedule/Tile/LLVM/PTX members bind to a distinct sealed C++ program owner.
The public named RMSNorm -> ReLU -> matmul RHS JVP now executes for f16/BF16;
Python authors no derivative program and submits no member kernels.
Evidence: benchmarks/baselines/sm120_tensor_rhs_jvp_20261015/README.md;
docs/spec/ir/sm120_paired_tensor_program_contract.md.

Follow-up required for native AVX-512 composed paired consumers. The new CUDA owner is not an x86 runtime. Shared IR/ABI registries are assessed; no x86 arithmetic, capability, ABI or timing claim changes.

## W11-RELU-AD-20261015 — native Graph tangent integration

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / AD-FWD-CORE-1.
Synchronization key: W11-RELU-AD-20261015.
Native MLIR ReLU now implements TangentInterface by reusing its strict-positive
adjoint predicate; real f16/bf16/f32/f64 storage and a direct symbolic ReLU
contract are covered. The named RMSNorm -> ReLU -> matmul now emits active
A/B/A+B paired Graph IR in f16 and bf16. Shared gates pass 469 tests, including
three independent FP32 composed directional oracles and four target provenance
guards. Graph IR proof does not imply an executable native AD package.
Evidence: benchmarks/baselines/native_relu_ad_20261015/README.md.

Follow-up required for composed AVX-512 AD consumers; no x86 physical execution, ABI, schedule or performance claim changes. Shared Graph transformation and provenance guards are assessed without transferring CUDA proof.

## W11-RELU-FLAT-20261015 — optional native activation schedule

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Synchronization key: W11-RELU-FLAT-20261015.
Captured-profile assessment: not applicable to x86 physical execution.
The new API is CUDA-only measurement of a sealed NVIDIA host frame; it adds no
x86 runtime entry, arithmetic or timing claim. Shared runtime-ABI and
generated-view gates assess the added native symbol without transferring
physical results.
Native Graph/Schedule/Tile carries explicit serial or flat_128 ReLU;
NVIDIA LLVM/NVVM maps adjacent stored elements to adjacent warp lanes.
The FP16/BF16 NaN-payload and signed-zero policy is unchanged. Hashed
symbols and descriptor geometry distinguish mappings. Native launchers
use checked element capacity; prepared providers negotiate flat support
before owner allocation. Serial remains the default and A/B control.
Not applicable to x86 physical execution: no AVX-512 arithmetic or ABI changes. Shared IR drift gates remain required; CUDA measurements supply no x86 proof.
Evidence: benchmarks/baselines/sm120_relu_flat_20261015/README.md;
docs/spec/ir/sm120_activation_schedule_tile_contract.md.
No default performance promotion or five-slice closure claim.

## NVFP4-NATIVE-MULTI-OUTPUT-20261015 — native producer/product ownership

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1.
Synchronization key: NVFP4-NATIVE-MULTI-OUTPUT-20261015.

The shared JIT/replay update recognizes the exact gfx1201 source-preserving
program and records two ordered native members. Not applicable to x86
physical execution: no target admission, emitter, runtime provider or schedule
is changed for this backend. Metadata cannot relabel ROCm evidence as sibling
proof; original-checkpoint execution is gfx1201-only.

The follow-on prepared binding adds HIP partial-root updates and dependency-
checked stage ranges. Not applicable to x86 execution: its native provider,
public dispatch and schedule are unchanged. No sibling hardware result is
inferred from gfx1201 owner/FP32/BF16 proof.
Not applicable to x86 physical execution: the additive owner ABI is
HIP-only and the named native MLIR program requires explicit gfx1201.
Prior schemas remain intact; no sibling numerical, runtime ABI or selector
change. Sibling hardware parity is not claimed. A future source-preserving
route requires its own lowering, ownership contract and exact-device proof.


## ROCM-FP8-TARGET-IDENTITY-20261014 — active engineering

CI documentation synchronization: the marker-aware standalone dashboard now participates in the standard generated-doc registry. Its two generated summaries refresh automatically while authored prose is preserved. No x86 capability, numerical policy, ABI or physical execution claim changes.

Review synchronization: physical targets namespace the ROCm/SM120 descriptor cache; x86 does not enter that dispatcher. Exact ROCm numerical fixture declarations leave broad capability/artifact guards and x86 policies unchanged. Outcome: not applicable to x86 arithmetic; shared operation/dtype/manifest gates pass 167 tests (five environment skips).

Owner E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1; profile integration ODS-WIRE-2.
Synchronization key: ROCM-FP8-TARGET-IDENTITY-20261014.
The owning ROCm queue and source-bound evidence are authoritative for the
independent RHS format, mixed LDS, image-key and public-JIT changes:
[ROCm queue](../rocm/todo.md) and
benchmarks/baselines/rocm_fp8_shape_cache_20261014/README.md.

Parity validated for the existing AVX-512 matmul/JVP cases in the Tajasaurus
full unit gate (28,493 passed / 5,320 skipped) before the subsequent profile
alias repair. The later 432-pass focused gate covers the rebuilt compiler,
including preservation of both existing Zen 5 profile spellings and exact
profile refusal. No x86 arithmetic, ABI or FP8 implementation changes. The
full and supplemental gates have separate source/toolchain records; no GPU
physical schedule or timing result is transferred to x86.


## W11-RELU-PRODUCER-20261014 — active engineering

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
The next named producer is RMSNorm -> ReLU -> matmul, retaining separate
f16/bf16 normalization and activation stores before typed matmul fragments.
Native MLIR now authors the explicit activation Schedule/Tile launch contract,
SSA member outlining and private-buffer lifetime metadata. Package bindings
use a distinct ReLU ABI, serial 128-thread row geometry and propagated NaNs;
ReLU does not inherit a normalization epsilon. Its zero rule is explicit:
f16 canonicalizes zero, while bf16 preserves its sign, matching eager execution.
Twenty-eight new route/public-JIT/bitwise/numerical/descriptor cases pass on RTX 5070. The
six-case packet records separate event-stage, event-program and completed host
timing domains; event regions may include enqueue gaps. No speedup or complete
W1.1 closure claim. See docs/spec/ir/sm120_activation_schedule_tile_contract.md
and benchmarks/baselines/sm120_norm_relu_matmul_20261014/README.md.
A shared descriptor guard rejects forged numerical/schedule/storage policy
before composed or prepared allocation; final guarded.json preserves every
native program, image, PTX and Tile identity.

Review correction: the SM120 manifest and canonical_nvidia_lhs_program
execution row now name the materialized f16/bf16 ReLU producer and its exact
test fixture. Conformance distinguishes this producer from the fused
post-matmul epilogue, whose original fixture remains registered. Generated
execution/conformance/coverage views are refreshed; sibling physical claims
and all operation/dtype/ABI definitions are unchanged.

Not applicable to x86 physical execution: this initial activation Schedule and row-launch ABI require sm_120; no sibling schedule or device proof is transferred. Shared typed IR verifier and registry drift gates remain required.

## MXFP4-RESERVED-SCALE-20261014 — PR946 review correction

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Exact MXFP4 rejects reserved RHS E8M0 byte 255 in the independent oracle and
checked host ingress, before native preparation/update. Immutable input-role
bindings are derived from the verified compiler program; mutating inspection
metadata cannot disable the guard. Rejected updates retain the prior output
generation. Packed E2M1 byte 255 remains valid, and generic MXFP8 E8M0 semantics
are unchanged. No kernel, native ABI, schedule or numerical policy changes.
Validation: 382 focused host gates, 63 exact gfx1201 device cases, Ruff and
focused mypy pass. post_review.json pins current sources and preserves every
primal/JVP/reverse compiler program and member image. Original balanced
packets remain revision-bound at b816e2680 before this ingress correction.

Not applicable to x86 physical execution: this named gfx1201 encoded-scale contract is not transferred. Shared host validation infrastructure remains assessed.

## ROCM-PROGRAM-TRAFFIC-20261014 — active engineering

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
The native program provider selects gfx1201 pinned staging from upload plus
readback traffic at the existing 256 KiB threshold. Both 8 MiB slab limits,
explicit overrides, generation/lifetime checks and transport-specific cache
identity remain intact. No kernel, Graph/Schedule/Tile semantics or ABI changes.
Eighteen compiled native policy gates cover thresholds, overflow, sibling
architecture defaults and overrides; 87 focused host gates pass. A new
output-dominated MXFP8 cache test distinguishes this rule from input-only
selection. Final balanced packets preserve all compiler images/programs:
M256/K128/N80 public JVP is 3.677–4.152 ms versus 1.279–1.298 ms;
N160 public primal is 3.430–3.467 ms versus 1.984–2.093 ms.
Unselected control wall-time variation and warm Graph admission cost remain
follow-up required; no broad speedup or five-slice closure claim.
Evidence: benchmarks/baselines/mxfp4_host_transport_20261014/README.md.
The broad lane's two cast-spec spelling failures were repaired in code;
209 focused gates and 13 post-fix device cases pass.

Not applicable to CPU execution: no pinned HIP staging is used by x86 packages.

## MXFP4-RESIDUAL-GATE-20261014 — active engineering

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
The exact `rocm_mxfp4_w4a8_exact_v1` Graph contract now executes as a
compiler-owned scaled product, BF16 store, exact BF16-to-F32 widening member
and F32 tensor gate. MLIR owns Schedule/Tile, packed E2M1 decode, FP8 WMMA,
mixed row-F32/RHS-E8 scaling, native image and checked buffer lifetime.
The Python layer admits and binds the named profile; its independent eager
oracle is used for frontend certification, not native arithmetic or codegen.
Conflicting scale/numeric policies are rejected. Product rounding remains
observable; only gate derivatives are admitted. Native forward/reverse
requests for the row scale through this BF16 boundary are rejected.

Host WSL: 370 focused package, rounding, inactive-role, registry and pass
metadata gates pass. Exact gfx1201: six direct primal/reverse package cases
and three public primal/JVP/reverse cases pass at M,K,N = (7,32,5),
(17,64,19), (256,128,80), including changed encoded values, warm compiler
exclusion and retained outputs. Four existing FP8/MXFP8 public controls also
pass. No generic FP4/uint8 storage or differentiation promotion.

Correctness-gated FP8/MXFP8/MXFP4 member, program-event and completed public
timings are recorded separately in
`benchmarks/baselines/mxfp4_residual_gate_20261014/gfx1201.json`.
M=256 N=80/160 rows characterize the new exact residual route; they do not
close the original Radiance per-column attribution gap or promote a schedule.
General layouts, dynamic identity, broader AD and model-quality remain open.

Not applicable to x86 physical execution: this gfx1201 WMMA profile has no CPU package. Shared cast typing/verifiers are assessed; x86 packed residual and AD parity remains follow-up required.


## CONTINUOUS-SCALE-WAVE-20261014

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Native Schedule classifies each program member: explicit wave requests apply
to lhs/rhs scale adjoints; continuous products, matrix gradients and movement
carriers retain serial geometry. Four-FP32 wave members carry matching scale
roles on the Tile wrapper and its sealed GPU body. Shared Tile/Target
verification and package validation preserve those roles and checked geometry.
Automatic selection and the serial default are unchanged.
Evidence: benchmarks/baselines/continuous_scale_wave_20261014/README.md.

Not applicable to x86 physical scheduling: the named consumer requires
rocm/gfx1201 and a HIP wave ABI. Existing CPU/AVX512 reductions retain their
own schedules and ownership. Follow-up required for native x86 scaled
residual integration; no AMD numerical or timing proof transfers.


## ENCODED-SCALED-RESIDUAL-20261014

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Native MLIR retains encoded primal products as residual coefficients when
they do not depend on requested continuous inputs. Requested dependency
analysis is memoized; inactive unsigned slots use existing zeros-like Graph
calls and are removed by requested-gradient program projection. Encoded
members keep their original numeric/storage policy through Schedule/Tile.
Differentiated typed JIT owners now execute the compiled primal too.
Standalone multiplication retains its existing public route; new native
multiplication packaging stays inside the verified scaled program.
Capability/manifest entries link the exact named conformance envelope.
Fresh final-source host WSL unit gates: 26,072 passed, 7,568 skipped; no failures.
Evidence: benchmarks/baselines/native_encoded_scaled_gate_20261014/README.md.
Recorded by benchmarks/rocm/record_native_encoded_scaled_gate.py.

Not applicable to a native x86 encoded tensor-gate consumer: the activity/
unsigned-zero path is gated to rocm/gfx1201 scaled export. Shared paired CPU
oracle and registry gates pass within the host lane. x86 ABI/dispatch are
unchanged. Follow-up required for an owning x86 envelope; no HIP performance
or capability promotion transfers.


## NATIVE-SCALED-TENSOR-GATE-20261014

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Shared contracts: a same-shaped static unencoded FP32 multiplication member
in the native scaled-product SSA program; cotangent linearity, captured
dependencies, checked member bindings and last-read lifetime validation.
Shared SSA root collection visits each value once; depth-32 export has a
red/green regression with smaller exported witnesses byte-identical.
Native MLIR and the ROCm backend own Schedule/Tile/LLVM image generation.
The current main use-after-free and bounded attention fixes are retained.
Existing generic capability and manifest execution claims are unchanged.
Evidence: benchmarks/baselines/native_scaled_tensor_gate_20261014/README.md.

Follow-up required for an owning x86 scaled-product multiplication program. The shared native emitter explicitly admits only rocm/gfx1201 and the checked HIP program ABI is not applicable to x86 execution. No x86 numerical or timing proof transfers.


## NATIVE-PACKAGE-COMPILER-ADMISSION-20261014

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contract: canonical admission accepts a validated materialized GPU
image and its matching checked launch ABI as compiler evidence. Target,
architecture, binary format, hashes, entry and ABI linkage are revalidated.
All other operation, legality, numerical and runtime gates retain their
existing authority; a non-executable bundle cannot become executable.
Dashboard generation remains host invariant.
Not applicable to x86 compiler admission: AVX-512 keeps its existing
host compiler policy. Focused shared tests verify that the GPU package
context does not override it. No CPU execution or timing claim transfers.


## SM120-BOUNDED-SAVED-LSE-20261011

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Shared contracts: native Graph sequence projection, paired saved-LSE ABI and
context-aware CUDA benchmark binding. No Python math/Tile lowering is added.
Not applicable to AVX-512 physical execution: bounded projection
explicitly requires nvidia_sm120/sm_120 and the native launch repair belongs
to CUDA. Existing CPU packages and their ABI remain unchanged. No CPU execution
or timing is inferred. Follow-up required for a separately verified native x86
bounded saved-LSE consumer; general AD integration remains open.


## GFX1201-RETAINED-PUBLIC-JVP-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
A caller-owned sealed native scaled JVP plan retains checked C++ program
storage. Cold admission verifies exact parent/child lineage and operand
binding; warm calls perform checked movement/native dispatch/readback without
artifact reserialization or repeated native preparation. Private frames are
transactional, caches bounded, and PID/close/finalization guards preserved.
70 owning gfx1201 cases and 50 shared-lifecycle SM120 regressions pass.
Matched A/B/B/A packets retain identical native program/image identities in
all 36 profiles. Candidate/control public medians span 0.370–0.681 and
0.380–0.659; geometric means are 0.508 and 0.514. The named public-call
improvement is 31.9–63.0%; no native kernel speedup is claimed.
Maximum absolute error remains 8.189881861575543e-8.
Evidence: benchmarks/baselines/retained_public_scaled_jvp_20261009/README.md.
Shared synchronization key: PUBLIC-NATIVE-JVP-20261009.
Follow-up required: exact AVX-512 proof for the shared JIT lifecycle changes and a native scaled-product owner. CPU/reference host checks are not x86 native execution evidence.

## PUBLIC-NATIVE-JVP-GFX1201-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
The public JVP projection executes named continuous FP32 scaled products on
GFX1201 through typed Graph AD/native Schedule/Tile/ROCm/LLVM/HSACO and checked
HIP ownership. Caller Graph/request identity is preserved. 36 exact-device
tests cover both operand transpose flags, direct/nested leading maps,
non-leading output placement, inactive tangents and warm compiler refusal.
A fresh matching compiler and fresh providers execute both 36-profile packets.
All 23 source pins match. Maximum absolute error is 8.189881861575543e-8.
Completed public medians span 1.065–2.643 ms; native interleaved event medians
span 4.072–25.124 us. Captured member windows exceed 3.170 ms and retain
their separate diagnostic schedule. No speedup or generic closure is claimed.
Evidence: benchmarks/baselines/public_native_scaled_jvp_20261009/README.md.
Shared synchronization key: PUBLIC-NATIVE-JVP-20261009.
Follow-up required for native AVX-512 scaled-product public AD. Shared request binding is assessed; no x86 numerical or timing evidence is claimed.

## PUBLIC-NATIVE-JVP-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Public JVP projects native JIT intent into an independent Graph AD owner;
caller graph/constraints and active input roles are preserved. Typed paired
O/LSE derivatives now traverse Graph/Schedule/Tile/LLVM-PTX with checked
C++ ownership of O, LSE, dO and dLSE; value-only dLSE is exact zero.
26 named RTX5070 public cases pass; the combined adjacent resident lane
passes 84 cases. Six production-compiler contract cases, 106 adjacent JVP
unit cases and 312 diagnostic/pass/public-transform gates pass.
Two fresh six-profile packets show maximum absolute error 6.167596078299198e-7;
resident/host completed-call ratios are 1.187–1.300, so no speedup is claimed.
The parent full unit suite finished with two existing scaled_matmul batching
and transpose closure failures; no full CI pass is claimed.
Evidence: benchmarks/baselines/public_saved_lse_jvp_20261009/README.md.
Follow-up required: public native JVP execution with AVX-512 packages. Reference certificates and request mocks do not establish native x86 execution.

Plan: docs/audit/compiler/native_public_jvp_integration_plan.md.

## SM120-RESIDENT-ATTENTION-FORWARD-20261009

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Ordinary compact resident FP32 and FP16/BF16 forward now executes through
typed Graph/Schedule/Tile/Target/LLVM-PTX packages and a retained C++ owner.
Half results have distinct descriptor/entry identities and two-byte stores;
FP32 recurrence and normalization precede final native truncation.
Dense FP32 bias is supported for ordinary forward; saved-LSE output/broadcast
bias uses the existing FP32 tuple contract. Private input snapshots order
producer streams; warm public calls neither retrace nor evaluate roots.
56 forward/component/adjacent JVP/VJP device cases and four serialized
half-result byte-boundary cases pass on RTX5070. 519 focused shared drift
gates pass (six skips); 61 additional semantic/packaging cases pass
(six skips). Ruff and focused mypy pass; full CI is not established.
Two fresh twelve-profile source/tool/provider-pinned packets check independent
FP64 output/LSE, rounded to declared result storage, before timing.
Resident/host completed-call ratios span 1.050–1.253; no speedup is claimed.
Matching LLVM/MLIR 23.1.1 tools build. The shared FA-4 semantic pass admits
half results only for NVIDIA SM120; sibling FP32 result gates are preserved.
Dynamic/composed/nested tuple and half saved-LSE/AD integration remain open.
110 final claim/generated-registry/audit/runtime ABI cases and all 32 generated-document drift checks pass.
Evidence: benchmarks/baselines/sm120_resident_attention_forward_20261009/README.md.

Not applicable to AVX-512 physical execution: CUDA resident ownership is SM120-only. Shared host metadata/registry gates are assessed; no new x86 device proof is claimed.

## SM120-RESIDENT-ATTENTION-VJP-20261009

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Public native_backward integrates compact rank-four FP32 resident roots,
cotangent and broadcast bias with existing native MLIR AD/Schedule/Tile/
Target/LLVM-PTX packages. Native events order private primal/cotangent
snapshots; saved output/LSE and gradient lifetime remain checked.
The structural certificate seals the exact target-annotated Graph, records
zero concrete frontend executions and requires native numerical authority.
379 focused host gates, 44 adjacent RTX5070 cases and 19 final resident reverse
cases pass. Two source-pinned six-program packets record error 1.692e-08,
separate forward/backward events and completed public calls.
Resident/host wall ratios span 1.274–1.423; no speedup is claimed.
Evidence: benchmarks/baselines/sm120_resident_attention_vjp_20261009/README.md.

Shared host reverse certificate regressions are assessed in WSL. Not applicable to AVX-512 physical lowering: resident CUDA snapshots are SM120-only; no x86 exact-device parity is claimed.

## SM120-RESIDENT-ATTENTION-JVP-20261009

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Public native_jvp captures compact rank-four FP32 resident attention roots
into typed Graph IR and existing native MLIR AD/Schedule/Tile/Target/LLVM-PTX
packages. Structural certification records zero concrete frontend executions
and requires native numerical authority; it does not claim frontend numerical
differential execution. Native producer events order private Q/K/V/tangent
snapshots, with context/capacity/alignment/alias/stream guards and held outputs.
43 exact RTX5070 device cases pass; 101 adjacent host cases and four additional
negative certificate cases pass. Two isolated packets record maximum error
below 2.6e-8, separate forward/JVP kernel events and completed public calls.
Resident/host wall ratios span 1.213–1.293; no speedup is claimed.
Evidence: benchmarks/baselines/sm120_resident_attention_jvp_20261009/README.md.

Shared frontend host regressions are assessed in WSL. Not applicable to AVX-512 physical lowering: resident CUDA ownership is NVIDIA-only, and no x86 exact-device parity is claimed.

## SM120-SINGLE-SIDED-RESIDENT-PRODUCERS-20261009

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Public static/bounded JIT now integrates single-sided normalization/softmax
producer chains with raw resident row-major RHS through existing native
Graph/Schedule/Tile/Target/LLVM-PTX packages and ordered C++ ownership.
542 host gates and 44 new RTX5070 device cases pass. Native mode/capacity,
pending raw-RHS writes, fused epilogues and host-first layout migration are
proved; column and row packages remain separate physical specializations.
Two isolated 30-frame packets separate native program/member events from
completed public calls. Wall ratios span 0.966–1.230; no general speedup
or quantized physical-schedule promotion is claimed.
Evidence: benchmarks/baselines/sm120_single_sided_resident_tensor_20261009/README.md.

Shared frontend/ABI regressions are assessed in WSL. Not applicable to AVX-512 physical lowering: the added ordered ownership ABI is CUDA-only, with no x86 exact-device execution claim.


## SM120-BOUNDED-RESIDENT-FRONTEND-20261009

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Bounded public JIT now specializes compact resident FP16/BF16 two-sided
producer DAGs from CUDA metadata and reuses native dynamic packages across
active M/N/K. Runtime shape guards, stream ordering and allocation lifetimes
are exercised; original Graph and native dynamic projection remain distinct.
534 host gates and 39 new RTX5070 device tests pass.
Two isolated 20-frame packets separate native program/member events from
completed public calls. Resident/host wall ratios span 0.982–1.167;
no general speedup or quantized schedule promotion follows.
Evidence: benchmarks/baselines/sm120_bounded_resident_tensor_frontend_20261009/README.md.

Existing host-array bounded and frontend authority contracts are regression-assessed in WSL. Not applicable to AVX-512 physical lowering: this dispatcher and prepared ABI select SM120; no x86 exact-device parity is claimed.


## SM120-PUBLIC-RESIDENT-TENSOR-FRONTEND-20261009

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Ordinary public JIT accepts validated compact resident FP16/BF16 roots and
abstractly traces the complete producer DAG into existing native MLIR packages.
A prepared C++ output owner orders producer streams, checks buffer contracts
and downloads independent results under its invocation mutex.
456 focused host gates and 106 owning SM120 device tests pass.
Two isolated packets separate native member/program events from public
completed-call wall time; resident input is not a general speedup claim.
Evidence: benchmarks/baselines/sm120_public_resident_tensor_frontend_20261009/README.md.

Shared host frontend authority regressions are validated in WSL. Not applicable to AVX-512 physical lowering: the new resident ABI is CUDA-only, and no x86 exact-device parity is claimed.


## MAPPED-SCALED-RESHAPE-INTEGRATION-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6 / LAYOUT-ALG-1.
Mapped FP32 product/reshape/product SSA retains actual per-value map prefixes,
with authored-shape/storage/count validation and native primal/JVP/VJP export.
434 WSL compiler/projection tests, 326 registry gates and 60 exact gfx1201
device cases pass. Two fresh-process packets separate native program, grouped
member and public-call timing. Generic batching/transpose closure remains open.
Evidence: benchmarks/baselines/gfx1201_mapped_scaled_reshape_20261009/README.md.

Follow-up required for AVX-512 continuous mapped reshape/AD consumers. Existing x86 lowering and ABI are unchanged; no x86 execution parity is claimed.



## CONTINUOUS-SCALED-REVERSE-RESIDUALS-20261009

Owner AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1 / LAYOUT-ALG-1.
Native reverse export retains the requested residual/cotangent dependency
closure, with explicit seed bindings and checked lifetimes. 105 native and
567 frontend/projection tests pass; 70 exact gfx1201 device cases pass.
The nine-member ragged chain records native and public times separately.
85 adjacent gfx1201 FP8 scale-gradient/composed/permutation cases also pass;
full host unit has 20,448 passes and two generic closure failures.
Mapped chains, aliases, dynamic/save-policy and generic closure remain open.
Evidence: benchmarks/baselines/gfx1201_continuous_reverse_residuals_20261009/README.md.

Follow-up required for AVX-512 continuous residual consumers. Shared Graph AD seed metadata is preserved; x86 physical compound reverse execution is not proved here.


## CONTINUOUS-SCALED-SSA-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Computed FP32 product operands reach existing native SSA export, retaining
intermediate lifetime checks and Schedule/Tile/LLVM lowering. Six native
checks, 566 frontend/AD regressions and two exact gfx1201 public primal/JVP
cases pass. Tiny ragged frame oracle agreement and separate producer,
consumer, native and public timings are recorded.
Reverse residual capture, mapped chains and generic closure remain open.
Evidence: benchmarks/baselines/gfx1201_continuous_ssa_chain_20261009/README.md.

Not applicable to AVX-512 physical lowering: this dispatches only to gfx1201. Native x86 compound product/AD execution requires separate validation.



## NVFP4-CHECKPOINT-K16-20261015 — source-preserving consumer control

Owner ROCM-NVFP4-INGEST-1 / ROCM-FP8-BLOCKSCALE-1.
Synchronization key: NVFP4-CHECKPOINT-K16-20261015.
Captured-input source/checkpoint identities match the earlier FP8/MXFP8/MXFP4 packet. Host expansion retains K16 source weights with only FP32 scale rounding; it is diagnostic, not a new production NVFP4 decoder. Not applicable to AVX-512 physical execution: no x86 route, ABI, arithmetic, dtype or selector change. CPU reference preparation is not Tessera x86 code-generation proof.
Full-model quality acceptance, native packed transport and strategy promotion remain open; the cross-packet quality characterization is not a controlled timing A/B.
Evidence: benchmarks/baselines/nvfp4_checkpoint_k16_20261015/README.md.

## ROCM-K16-SCALE-GROUPS-20261015 — legal native group defaults

Owner ROCM-FP8-BLOCKSCALE-1 / ROCM-NVFP4-INGEST-1.
Synchronization key: ROCM-K16-SCALE-GROUPS-20261015.
Implicit native register defaults now use one panel for odd K16 instruction groups; explicit divisibility checks remain. Existing K32/K128 Tile/Target/HSACO images are byte-identical to the reference. Not applicable to AVX-512 physical execution: no x86 lowering, storage, ABI, capability or selector changes. No ROCm proof or timing is transferred.
Native NVFP4 expansion, packed transport and model-quality acceptance remain follow-up required. The host expansion control is diagnostic only.
Evidence: benchmarks/baselines/gfx1201_fp8_k16_default_20261015/README.md.

## NVFP4-MODEL-ACTIVATIONS-20261015 — captured-input quality evidence

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6.
Synchronization key: NVFP4-MODEL-ACTIVATIONS-20261015.
The optional CPU reference captures pinned BF16 Qwen3 layer-0 MLP inputs;
all executed parameters are loaded and repeat capture is bitwise identical.
The benchmark validates capture bytes/provenance before GPU/network work and
now verifies exact HTTP Content-Range identity. 45 source/input guards pass.
Identical captured inputs drive 18 native gfx1201 FP8/MXFP8/MXFP4 arms.
Decoded-weight projection RMS at M256 is 6.08% shipped NVFP4, 7.42% direct
MXFP4 and 9.74% after ingest, against the selected BF16 checkpoint. These
are projection proxies, not full-model accuracy or NVIDIA execution proof.
The two source tensor identities match the older checkpoint controls.
Evidence: benchmarks/baselines/nvfp4_model_activations_20261015/README.md.

Not applicable to Tessera AVX-512 physical execution: Torch CPU generates reference inputs, not an x86 compiler package. No x86 dtype, operation, ABI, schedule or timing claim changes. Shared benchmark metadata/provenance checks are assessed independently of native CPU proof.

## ROCM-NVFP4-SOURCE-MIDPOINTS-20261009

Owner ROCM-NVFP4-INGEST-1. Native MLIR compares absolute source values against
exact scaled midpoints, preserving candidate SSE/reduction order and tie rules.
The ordinary Graph/Schedule/Tile/Target/LLVM/HSACO program passes 60 gfx1201
converter/public/bounded/resident and 153 adjacent FP8/MXFP8/MXFP4 device checks.
Both packets prove bitwise codes/exponents/f64 stats/storage/output parity;
native program gains repeat around 6–9%, while public wall results are mixed.
Static FP64 multiply counts fall 1065 -> 831 and private-segment metadata
180 -> 128 bytes; these are not hardware counters or unique attribution.
An explicit fp64 reference decode fixes energy/SQNR overflow while preserving
the fp32 default; no target dtype, runtime ABI or selector contract is added.
Evidence: benchmarks/baselines/gfx1201_nvfp4_source_midpoints_20261009/README.md,
nvfp4-threshold-comparison.json and nvfp4-threshold-isa-public.json.
Recorder: benchmarks/rocm/record_nvfp4_winner_codes.py.
General route/performance and frontend/AD closure remain open.

Not applicable to AVX-512 physical lowering: no x86 package uses this gfx1201 leaf. Shared reference precision is host-validated, with the existing fp32 reference default retained.

## ROCM-NVFP4-WINNER-CODES-20261009

Owner ROCM-NVFP4-INGEST-1. Two native converter winner-code candidates were
measured through ordinary Graph/Schedule/Tile packages on RX 9070 XT/gfx1201.
Both pass 20 native compiler and 55 owning-device checks; paired packets prove
codes/exponents/f64 statistics, stored buffers and outputs bitwise equal.
Reduced private-segment metadata did not ensure program benefit. Candidate
patches are retained and production lowering is restored.
Evidence: benchmarks/baselines/gfx1201_nvfp4_winner_codes_20261009/README.md,
recompute-codes.json and packed-winner.json.
Recorder: benchmarks/rocm/record_nvfp4_winner_codes.py.
Broader route/performance and generic frontend/AD closure remain open.

Not applicable to AVX-512 lowering: this HIP converter is not an x86 package. No x86 numerical or performance proof is transferred.

## FLOATING-SCALED-MAPS-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Public continuous reverse maps preserve a native JIT owner, project static
matrix/scale batch types and output permutations into semantic Graph, and
execute verified native AD/Schedule/Tile/ROCm/LLVM/HSACO with checked private
cotangent/output lifetimes. Mixed nested/nonleading input axes restore
gradients to the original layouts. Existing FP8 primal and scale-JVP
admission is retained; f32 primal packages and encoded storage derivatives
are not added. No Python arithmetic backend, Tile constructor or C ABI changes.
Evidence: benchmarks/baselines/public_floating_maps_20261009/README.md.
Packet: benchmarks/baselines/public_floating_maps_20261009/gfx1201.json.
Host integration 625 and registry drift 478 checks pass; owning gfx1201
598 numerical/ownership cases pass, including 496 new mapped cases.
Generic closure and broader dynamic/storage/higher-AD envelopes remain open.

Shared frontend reverse admission is assessed. Native x86 f32 scaled-product/mapped adjoint consumers and owning CPU proof remain follow-up required; no AVX-512 ABI or physical schedule change.


## PUBLIC-FLOATING-REVERSE-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
The public Python/textual reverse owner now traces f32 scaled-product matrices
and scales into the native Graph/AD/Schedule/Tile/Target/LLVM/HSACO program.
Python named-batch shape inference matches the native logical transpose rules.
Frontend differential certification reuses the existing semantic reference;
returned gradients are computed by native MLIR, with no Python AD backend.
The capability model separates graph_only_dtypes from declared physical
storage: Graph-only dtype queries are artifact_only and do not advertise a
ready primal kernel. The dtype-flow view now includes the existing gfx1201
target while preserving physical manifest negatives.
Evidence: benchmarks/baselines/public_floating_reverse_20261009/README.md.
Owning packet: benchmarks/baselines/public_floating_reverse_20261009/gfx1201.json.
Generic transforms, f32 vmap wrappers, dynamic/storage/layout widening,
ordinary f32 primal packaging and sibling consumers remain follow-ups.

Shared Graph shape semantics and default-empty Graph-only dtype metadata are assessed. No x86 f32 scaled-product native consumer is added; AVX-512 scheduling/ABI and exact CPU proof remain follow-up required.

## FLOATING-SCALED-ADJOINT-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native linear-transpose recipes now build static f32 matrix and scale adjoints
from the actual scaled-product Graph, including logical A/B transposes,
ragged block bounds, shared-operand batches and independently broadcast scale
prefixes. Missing/singleton matrix and scale prefixes reduce over output batches. Export retains requested role order, excludes each
differentiated operand from its capture, and preserves private inverse output
seeds. Schedule/Tile storage admission now includes serial four-f32 members.
No Python arithmetic backend, new public operation/dtype, pass, or C ABI is
introduced. Encoded storage remains without an implicit straight-through rule.
Generic batching/transpose statuses remain partial/planned; dynamic, broader
dtype/layout and general transformation closure are still open.
Evidence: benchmarks/baselines/floating_scaled_adjoint_20261009/README.md.
Owning packet: benchmarks/baselines/floating_scaled_adjoint_20261009/gfx1201.json.
Sibling SM120 test-fixture repair is not applicable to x86 kernels or ABI. Shared validation build/fixture assumptions are assessed; no architecture-specific execution claim changes.

Shared native Graph recipe is assessed; CPU four-f32 adjoint packaging requires an x86-owned consumer and numerical follow-up.


## MAPPED-INVERSE-COTANGENT-20261008

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Shared contract: native reverse export now retains output-seed transpose chains
as private SSA buffers before scale reductions. The checked program manifest
records output-cotangent lineage and first-write/last-read lifetimes; native
Schedule dispatch routes the actual isolated Graph transpose to the existing
Tile/GPU movement consumer. No Python numerical backend or Tile constructor
is introduced. Public reverse maps admit nonleading and nested result axes.
Storage derivatives, dynamic shapes and general AD/layout closure remain open.
Evidence: benchmarks/baselines/public_mapped_reverse_20261008/README.md.
Owning device packet: benchmarks/baselines/public_mapped_reverse_20261008/gfx1201.json.

Follow-up required: inverse-cotangent packages currently target gfx1201. CPU private-buffer movement/reduction integration requires its own native consumer and numerical proof.




## ROCM-LINKED-TOOL-IDENTITY-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: bounded ROCm compiler metadata reuse and image-cache identity
now include loaded ELF dependencies and loader search-path changes. Static
ELF and non-ELF executable content semantics are preserved. Runtime ABI,
Graph/Schedule/Tile semantics and physical schedules are unchanged.
Focused host validation passes 372 checks with four hardware skips.
gfx1201 owning-device validation and existing RMSNorm package A/B receipts
are recorded in benchmarks/baselines/rocm_linked_tool_identity_pr_20261007/.
This is a cache-contract slice; wider five-slice compiler closure remains open.

Not applicable: CPU image identity and AVX-512 schedules are unchanged.

## NATIVE-JVP-SOURCE-CONSTRAINTS-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Shared public runtime contract: native_jvp checks source shape constraints
before tracing, compiling or preparing a backend. The existing solver and
constraint error semantics are reused. Positional/keyword x86, ROCm and
SM120 selectors have host-free early-rejection coverage.
x86 assessment: shared source-bound parity is validated; numerical/device
execution is not applicable to this admission-only change.
No image, kernel, dtype, operation or ABI changes are introduced.

## Current actions — five-slice integration

Current as of 2026-10-14. Required route: frontend -> typed Graph MLIR -> verified AD/optimization -> Schedule -> Tile -> Target -> native image and checked ABI.

FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1: independent-scale primal/JVP/VJP, partial groups and scalar orientation need CPU-owned execution parity. Wider frontend/composed AD and affected native package contracts need CPU validation.

Named gfx1201 leading/scalar primal, scale JVP/VJP, transposed A and partial K32 groups are proved. Actual-image packaging and bounded version-query reuse are proved in recorded envelopes; they are not pending builds.

General dynamic/nonleading/composed maps, other scale widths/layouts, storage
derivatives and generic closure remain open. The historical two generic
batching/transpose suite failures are superseded by the source-bound
26,072-pass, 7,568-skip full WSL result in
benchmarks/baselines/native_encoded_scaled_gate_20261014/host-full-unit.txt.
That receipt does not validate later changes or establish generic capability
closure. The current FP8 Target/image/public-route candidate still requires
its own terminal broad result, final documentation/Graphify gates and
reviewable PR delivery.

Evidence ledger: ../../compiler/FIVE_SLICE_STATUS_20261007.md. Superseded active notes: archive/compiler_slice_integration_checkpoints_20261007.md.



## Composed scaled-product public JVP — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync GFX1201-COMPOSED-SCALED-JVP-2026-10-08.

Two frontend scaled products plus add now execute through public native_jvp
and the existing verified native AD/Schedule/Tile/HIP program. The full Graph
participates in cache identity. Five focused host tests, 357 contract/registry
gates and 29 gfx1201 owning tests pass, including selected/reordered scale
seeds, changed-input warm reuse and retained outputs. Two correctness-gated
profiles record separate ten-member native event medians 0.057127/0.087523 ms
and public host medians 2.748519/2.978129 ms; no speedup claim.
Composed reverse AD, generic batching/transpose, dynamic/nonleading/storage
derivatives and focused delivery remain open.
Evidence: benchmarks/baselines/gfx1201_composed_scaled_jvp_20261008/README.md.

Follow-up required for x86-owned composed scale-JVP execution. gfx1201 HIP images and timing do not establish sibling physical parity; target admission is unchanged.


## Composed native scale reverse integration — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync GFX1201-COMPOSED-SCALED-VJP-2026-10-08.

Role-aware native export and checked ABI bind the complete frontend product/sum
Graph to scale adjoints. Shared LHS scales preserve both contributions through
native reduction and sum members, including private/returned lifetimes.
Matching compiler build, 419 host gates, 86 gfx1201 owning checks, eight wave
owning checks and seven recorder guard tests pass. Four serial and four wave
profiles pass independent float64 numerics; native-program and public host
timings are recorded separately. Long native medians are 7.67–7.70 ms serial
and 0.264–0.271 ms wave. This is characterization, not counterbalanced A/B or
default promotion; serial remains the default.
General batching/transpose, dynamic/nonleading/storage AD, wider format/shape
performance, model quality and focused publication remain open.
Evidence: benchmarks/baselines/gfx1201_composed_scaled_vjp_20261008/README.md.

Follow-up required for x86-owned composed scale-adjoint execution. Shared AD export, program validation and frontend routing are assessed; gfx1201 reductions/sums and HIP timing provide no sibling physical proof.

## Linked compiler-library identity — validated

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync ROCM-LINKED-TOOL-IDENTITY-2026-10-07.
ELF dependency content now participates in compiler image-cache identity;
version metadata invalidates on dependency/search-path changes. 95 WSL host
checks, 307 shared drift gates and 40 gfx1201 scalar numerical cases pass.
All 16 package A/B profiles retain matching fingerprints and 7-to-5
subprocess reuse. Actual warm compiler identity binds eight loaded libraries
without subprocesses. These are package metadata results, not kernel gains.
Evidence: benchmarks/baselines/rocm_linked_tool_identity_20261007/README.md.

Shared ROCm adapter assessed; x86 compiler identity parity remains follow-up required.


## Focused cache delivery — PR #894 ready

ROCM-LINKED-TOOL-IDENTITY-2026-10-07 is published separately at
https://github.com/gstoner/tessera/pull/894, branch
codex/rocm-linked-tool-identity, head a73212f5820850a3e9842374f6b2fecfc06394ca.
Live status checked 2026-10-08: open, ready, mergeable; all required CI
checks are green. The matching-source x86-enabled isolated full WSL unit
lane passes 20,419 tests, with 7,387 skips and 874 deselections.
This focused PR publishes compiler cache identity work, not the accumulated
native five-slice branch. Its green result does not establish aggregate
batching/transpose closure or later generator/device proof.
Remaining native five-slice delivery is open.

## NVFP4 native whole-Graph public integration — owning proof

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync NVFP4-NATIVE-PROGRAM-2026-10-08.
Public packaging now consumes compiler-authored actual member Graphs and
portable v2 replay checks eleven buffer capacities/read-write lifetimes.
No Python Graph constructors or legacy author helpers are used in the proved
public route. Final gfx1201 lane: 68 mixed checks; six JIT/portable benchmark
profiles pass independent numerics with separate stage device-event, graph
dispatch and end-to-end timing. Shared native lane: 97 passes/three skips;
RTX 5070 producer/saved-LSE sibling lane: 72 passes.
Model-quality acceptance, broader dynamic/layout/storage-AD envelopes,
performance optimization and focused native PR delivery remain open.
Evidence: benchmarks/baselines/rocm_nvfp4_whole_graph_partition_20261007/README.md.

Not applicable to this gfx1201 physical contract; CPU execution parity for shared frontend/AD remains open.

## Dated synchronization receipts

Sections below record their source snapshots. Earlier pending statements may be superseded by later proof and the current actions above.

## INDEPENDENT-SCALED-PRIMAL-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1.
Synchronization key INDEPENDENT-SCALE-BATCH-2026-10-07.
Native Schedule identity, Tile/Target metadata, independent GPU plane views
and checked member ABI now retain all four operand prefixes. Static plane
types remain in image identity. 465 native/registry regressions and 82 shared
gates pass. 69 gfx1201 primal/scale-JVP programs pass independent numerics,
changed-input replay, stale generation refusal and separate event/host timing.
The final policy guard passes 74 native tests and all 69 corrected owning
replays. Native event timings use the ABI-provided per-invocation average.
Public independent primal/JVP, transposed A, partial K scale groups, dynamic/
nonleading/composed/storage AD, larger regimes and generic/delivery closure
remain open. No speedup or sibling scale-execution claim is made.
AVX-512 independent-scale execution is follow-up required; this change does not add a CPU native consumer.
Evidence: benchmarks/baselines/rocm_independent_scaled_primal_20261007/README.md.


## PUBLIC-INDEPENDENT-SCALE-REVERSE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Synchronization key INDEPENDENT-SCALE-BATCH-2026-10-07.
Public leading maps now project independent matrix/scale prefixes into native
Graph paired AD, Schedule/Tile structured reductions and checked gfx1201 HIP
programs. 584 integrated host gates and 261 owning gfx1201 cases pass.
All 180 public/native baseline rows pass changed-input compiler-free replay
and independent gradient comparison (maximum error 9.1122e-8). Public wall time,
prepared host time and native launch windows remain separate; no speedup claim.
Independent-map primal/JVP, dynamic/nonleading/composed and storage AD, wider
regimes, generic batching/transpose/full-unit closure and delivery remain open.
AVX-512 scale execution is follow-up required; GPU evidence does not establish CPU execution.
Evidence: benchmarks/baselines/rocm_public_independent_scale_reverse_20261007/README.md.


## INDEPENDENT-SCALE-BATCH-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Independent numerical broadcast conformance passes 417 host checks.
Native Graph verification and scale transpose now retain each operand's
right-aligned prefix, including shared/singleton scale reduction axes.
131 candidate native export/Schedule/Tile/image tests and 382 shared registry/
SM120 owning regressions pass. All 68 gfx1201 serialized reverse packages
pass independent numerics, changed-input replay and separate native/host
timings. Matching aggregate CMake rebuild, 589 focused gates and a fresh
68-case gfx1201 canonical rerun pass; all final source/image identities bind.
CPU scale execution remains follow-up required; no physical evidence
is inherited from gfx1201 or SM120.
Public static leading-map reverse integration is now proved in the newer
public packet above. Independent-map primal/JVP, dynamic/nonleading/composed
integration, wider performance, generic closure and publication remain open.
Evidence: benchmarks/baselines/scaled_independent_batch_native_reverse_20261007/README.md.


## NATIVE-PADDED-RHS-2026-10-07

Owner W1.1 / E2E-REAL-6.
Native resident submission now projects RHS pitch into the existing dynamic
strided consumer ABI and validates the full physical allocation span.
The matching aggregate CMake runtime passes 581 focused tests, including
padded/compact resident ownership, changed-value/shape replay, and registry
gates. All 48 canonical same-image A/B rows pass pre/post independent
numerics; median control/native wall ratio is 2.440, with a worst 3.62%
regression. No kernel-only or selector
claim. Not applicable to the x86 physical ABI; no sibling execution evidence is inherited.
Padded source/output/residual, general AD/composition, asynchronous lifetime,
generic closure and delivery remain open. Generated documents are in sync
and the post-integration Graphify refresh completed successfully.
Evidence: benchmarks/baselines/nvidia_padded_resident_owner_20261007/README.md.



## NATIVE-RESIDENT-NVIDIA-2026-10-07

Owner W1.1 / E2E-REAL-6.
Compiler-owned producer/matmul images now share native C++ submission for
host-staged and resident execution. The resident ABI checks device allocation
capacity, active shape/pitch/type, stream/context and output/edge aliasing;
synchronous completion retires live uses before caller buffers may be released.
Immutable receipt hashes move to preparation; each invocation retains the
semantic package snapshot check and returns independent receipt copies.
57 new owning RTX 5070 cases and 137 existing native-owner regressions pass.
48 alternating same-image timing rows pass pre/post independent numerics.
Median control/native resident wall ratio is 2.518; one row is 2.4% slower.
The measurements include ABI/submission/completion and concurrent full-unit
activity, not isolated-kernel gains. Initial regressions and profile are retained.
Not applicable to AVX-512 CPU execution; no new x86 physical evidence is claimed.
Generic scaled-matmul batching/transpose closure and delivery remain open.
Evidence: benchmarks/baselines/nvidia_native_resident_owner_20261007/README.md.



## DEEP-LEADING-MAPS-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Static typed gfx1201 map prefixes retain arbitrary positive matching depth;
minimum-rank capability and native adjoint construction are aligned. Reverse
source bounds precede capture on all targets. 15 host ordering controls,
474 shared registry/policy checks and 89 native transpose regressions pass.
x86: source-bound ordering is host validated; native CPU scale-map execution remains follow-up required.
18 paired public/native timing rows pass independent numerics; serial remains
default. Generic/dynamic/mixed/nonleading/storage-AD and delivery remain open.
Evidence: benchmarks/baselines/rocm_deep_leading_map_20261007/README.md.


## NVFP4-SHORT-M-2026-10-07

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6.
Compiler-owned packed folded admission now supports positive M through the
Graph/Schedule/Tile/Target/native image and checked native owner contract.
24 host package and 26 owning gfx1201 short/ragged cases pass; 12 timing
shapes pass pre/post numerical checks. Existing device gates pass 35 cases
and the fresh-process replay passes after an explicit environment repair.
Not applicable to the AVX-512 physical schedule; CPU quantized resident ingest parity remains follow-up required.
General layout/AD/model-quality/performance and full-unit/publication closure
remain open. Evidence: benchmarks/baselines/rocm_nvfp4_short_m_20261007/README.md.


## COMPILER-INTEGRATION-DRIFT-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native adjoint and two structured-reduction inventory rows now match source;
family-specific evidence prevents architecture alias inheritance. 780 focused
tests pass. Two generic batching/transpose full-unit failures remain open.
Native x86 scale-transpose execution remains follow-up required.
Evidence: benchmarks/baselines/compiler_drift_repair_20261007/README.md.


## SCALED-REVERSE-RAGGED-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Logical FP32 scale-adjoint admission now preserves ragged final K groups
without broadening primal WMMA scheduling. 73 frontend/contract tests and
361 shared/native gates pass; missing tail scales reject before capture.
96 gfx1201 ragged/long public A/B rows pass numerics and warm replay with
median paired wall-time ratios 4.043/10.321. Serial remains default.
Not applicable to current x86 packages: the new admission is restricted to the gfx1201 typed map profile. x86 scale reverse remains follow-up required.
General AD, dynamic/mixed maps, generic closure and publication remain open.
Evidence: benchmarks/baselines/rocm_public_scaled_vjp_regimes_20261007/README.md.


## SCALED-TRANSPOSE-COMPENSATED-2026-10-07

Public experimental schedule selection now binds cache identity and receipts.
Both schedules pass 72 gfx1201 public tests; 48 alternating public timing rows
pass numerics and compiler-free warm reuse (median paired ratio 3.934).
362 focused shared/native gates pass. These are named gfx1201 results, not
sibling physical proof or generic AD closure. Serial remains default.

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native compensated FP32 outer reductions repair six long-shape failures per
serial/wave arm without relaxing bounds. 72 tiny/ragged/long gfx1201 paired
cases pass; serial remains default. Native lowering gates pass 23 tests and
shared metadata/diagnostic/audit gates pass 307. Wider public regimes,
selector policy and generic/full-unit/publication closure remain open.
Follow-up required for native x86 scale-adjoint images/ABI and owning-device numerics.
Evidence: benchmarks/baselines/rocm_scaled_vjp_compensated_20261007/README.md.


## SCALED-TRANSPOSE-WAVE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native Schedule/Tile carries an opt-in 32-lane additive outer reduction,
retaining K-group arithmetic and binding algorithm/width to image ABI.
372 shared/native gates and 24 paired gfx1201 numerical/timing rows pass.
Serial remains default; wider/public/selector closure remains open.
Follow-up required for x86 native scale-adjoint schedule/ABI and owning-device proof; its physical schedule is unchanged.
Evidence: benchmarks/baselines/rocm_scaled_vjp_wave_20261007/README.md.

## SCALED-PUBLIC-TRANSPOSE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Public scale-only reverse @jit now uses compiler-owned native packages.
72 gfx1201 scalar/one-map/two-map cases pass numerics and compiler-free reuse.
397 shared drift gates pass; 48 public timing rows retain separate wall-time
labels. Dynamic/composed/storage AD and serial-reduction optimization remain open.
Follow-up required: no CPU scale-transpose image/ABI or x86 numerical proof.
Evidence: benchmarks/baselines/rocm_public_scaled_vjp_20261007/README.md.

## SCALED-TRANSPOSE-PROGRAM-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native paired AD outlines actual scale-adjoint regions with faithful captures,
requested output order, frontend permutations and SSA buffer lifetimes.
55 native export/package tests and 75 native AD fixtures pass.
Shared native AD/export assessed. Follow-up required for CPU reduction images/ABI and x86 physical transpose proof.
Evidence: benchmarks/baselines/scaled_transpose_program_export_20261007/README.md.


Ongoing native reduction integration: sealed Tile/ROCm region carriers now
provide MLIR symbol-table ownership, and GPU ABI verification uses typed
function properties after serialization. Matching image/package validation
and gfx1201 physical reverse proof are pending; this supplies no sibling
execution evidence. See the five-slice ledger's Schedule/Tile integration entry.

The subsequent native carrier repair passes 15 lowering/image checks and
55 export regressions. 24 gfx1201 reverse packages pass numerical and lifetime
checks with separate native/host timing. Public JIT reverse remains open.
Follow-up required for x86 native transpose images/ABI and owning-device proof.
Evidence: benchmarks/baselines/rocm_native_scaled_vjp_20261007/README.md.

## SCALED-PRODUCT-TRANSPOSE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native structured scale-adjoint construction preserves original K/N groups
and reduces shared batch axes. Twelve independent finite-difference cases
and 12 owning gfx1201 native-JVP duality cases establish the numerical contract.
Follow-up required for typed scale transpose execution; no CPU image/ABI or x86 numerical evidence is supplied.
Evidence: benchmarks/baselines/scaled_product_transpose_foundation_20261007/README.md.


## ROCM-NESTED-TYPED-VMAP-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Two matching public leading maps now descend through one compiler-owned typed
batch primal. Source bounds, distinct batch symbols, independent owners and
gated storage metadata survive projection; native FP32 scale-JVP also executes.
415 shared tests pass with 16 gated skips. Evidence:
benchmarks/baselines/rocm_nested_typed_vmap_20261007/README.md.
Shared JIT projection/constraint path assessed. Nested native typed maps remain unsupported on x86; no CPU image/ABI change or new physical evidence.


## ROCM-MULTIDIMENSIONAL-SCALED-BATCH-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Native static typed two-axis batch prefixes survive Graph/Schedule/Tile/Target/
LLVM and checked lifetime/ABI projection. Equal products do not authorize
different prefix tuples. 381 focused and 48 target/ABI tests pass; native
fixtures pass 649 with 66 unsupported. Evidence:
benchmarks/baselines/rocm_multidimensional_scaled_batch_20261007/README.md.
Shared Graph shape semantics assessed; x86 rank-four scaled products remain gated. No CPU schedule/image/ABI promotion or physical evidence.


## ROCM-NATIVE-CHECKPOINT-2026-10-07

Owner ROCM-NVFP4-INGEST-1.
The real-checkpoint recorder now executes native Graph/Schedule/Tile/Target/
LLVM ingest before the native consumer. gfx1201 q_proj and merged gate/up
codes/exponents match the reference bitwise, independent f64 block statistics
pass before/after timing, and consumer decoded-weight outputs are exact.
359 focused host WSL tests pass with seven gated skips.
Evidence: benchmarks/baselines/rocm_native_checkpoint_20261007/README.md.
Not applicable to x86 physical execution: no CPU image or x86 ABI changes. Shared checkpoint numeric-policy metadata is preserved.


## COMPILER-UNIT-CONTRACT-REPAIR-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Native scaled tangent forward/proof registration and named recorder consumers
are reconciled. ROCm optional metadata no longer precedes its intended family
refusal. 110 focused checks pass with 90 gated skips.
Shared derivative/proof and recorder metadata assessment complete. x86 physical scaled AD remains a separate owning-device follow-up.
Generic batching/transpose closure and final full-suite/PR delivery remain open.
Evidence: benchmarks/baselines/compiler_unit_contract_repairs_20261007/README.md.


## ROCM-PUBLIC-MAPPED-JVP-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Mapped owners retain admitted FP32 scale-JVP intent. Signature-cached eager
map/reference certificates remain diagnostic; native AD and packages own
execution. 72 gfx1201 primal/JVP tests, 503 shared gates and 12 timing rows pass.
Explicit planned-gated uint8 candidate storage is preserved without inferring
byte opt-in from arrays.
Public native JVP now checks source shape constraints before capture/compile.
44 focused and 72 shared native-JVP/attention checks pass (16 gated skips);
59 owning gfx1201 JVP cases pass. Sibling device constraint parity requires
its own follow-up evidence.
Shared frontend/explicit gated-byte candidate assessment complete. CPU typed scaled AD requires independent implementation and owning-device proof.
General dynamic/nested/composed AD, transpose closure and PR delivery remain open.
Evidence: benchmarks/baselines/rocm_public_mapped_jvp_20261007/README.md.


## ROCM-PUBLIC-TYPED-VMAP-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared frontend map intent projects direct typed scalar products into native
leading batches; scalar owners remain independent. 25 host frontend tests and
36 gfx1201 numerical/warm-call tests and 36 timing rows pass, including ragged M=200 and wider LDS execution.
Shared frontend assessment complete. CPU typed scaled physical execution requires a separate owning-device follow-up.
Dynamic/nested/composed AD, generic closure and aggregate PR delivery remain open.
Evidence: benchmarks/baselines/rocm_public_typed_vmap_20261007/README.md.

## ROCM-NATIVE-PLAN-BINDING-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Complete immutable manifests/packages key bounded checked decoding and readonly
native ABI bindings. Native capacities/lifetimes/context checks and execution
ownership remain in C++; mutable metadata and active owners stay independent.
68 gfx1201 default tests and 386 shared checks pass. Six image-identical paired
rows show 7-13% lower primal and 15-20% lower scale-JVP public host cost.
Not applicable to the CPU runtime: it uses a separate owner/binding class. Shared contract assessment complete; no x86 timing claim.
Dynamic/nested/composed AD, broader performance and aggregate closure remain open.
Evidence: benchmarks/baselines/rocm_native_plan_binding_20261007/README.md.

## ROCM-INDEPENDENT-SCALED-BATCH-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared contract: typed independent-RHS/shared-LHS Graph ranks, per-batch
Schedule rows, Tile/Target z-plane policy and native program capacities.
67 gfx1201 primal/JVP cases pass, including wider LDS numerics and changed
single-batch scales; 24 primal rows retain separate host/native event windows.
Shared semantic/package assessment complete. Follow-up required for CPU typed FP8 batch consumers and native ownership; gfx1201 proof does not transfer.
Dynamic/nested batching, transpose/composed AD, generic closure and PR delivery remain open.
Evidence: benchmarks/baselines/rocm_independent_scaled_batch_20261007/README.md.

## ROCM-BATCH-OFFSET-FOUNDATION-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Native gfx1201 compiler fixture proves dynamic memref offsets survive
unbounded vector and ragged guarded scalar E4M3 fragment loads and stores
through Target-to-ROCDL. No shared semantic/ABI or selector changes.
Not applicable to this ROCm-only fixture; CPU offset/lifetime proof remains independent.
Independent-RHS/shared-LHS integration and owning numerical/timing proof remain open.
Evidence: benchmarks/baselines/rocm_batch_offset_foundation_20261007/README.md.

## ROCM-SHARED-SCALED-BATCH-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared contract: static typed E4M3 shared-RHS Graph ranks, native B*M Schedule
projection, pointer-backed Tile binding and native program policy/lifetime ABI.
541 shared and 222 target registry checks pass; one target case skips.
Shared Graph/program batch metadata and registry gates validated. AVX-512 typed FP8 batch/native-program consumers need independent implementation/owning proof; no CPU execution claim.
Generic batching/linear transpose, broader programs and full-suite/PR closure remain open.
Evidence: benchmarks/baselines/rocm_shared_scaled_batch_20261007/README.md.


## E8M0-EAGER-PARITY-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared explicit E8M0 byte decoding now matches the declared [1,32] semantic
contract in the typed eager reference. Code 0 and NaN code 255 are preserved;
no production lowering, native ABI or selector changes. 474 shared gates pass.
Shared eager semantic parity validated by host-free numerical tests. Follow-up required for x86 physical typed scaled consumers; gfx1201 proof does not establish sibling execution.
Generic batching/linear transpose and aggregate/full-suite closure remain open.
Evidence: benchmarks/baselines/rocm_e8m0_eager_parity_20261007/README.md.


## ROCM-PRIMAL-TRANSFER-EVICTION-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Native bounded idle LRU eviction waits for completion, preserves quarantine
and keeps active owners untouched. Automatic gfx1201 moderate-size pinned
staging is bound to cache identity; explicit overrides remain.
Not applicable to x86 physical cache implementation: this change is native HIP idle ownership and gfx1201 staging policy. Shared lifetime/budget contracts assessed; sibling execution requires independent proof.
Public wall-clock improvement does not establish isolated kernel speedup.
Generic closure and aggregate publication remain open.
Evidence: benchmarks/baselines/rocm_primal_transfer_attribution_20261007/README.md.



## PRIMAL-PROFILE-POLICY-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Not applicable to x86 physical policy: Target selection is gfx1201-specific. Shared program-kind/ABI metadata assessed; sibling exact-device evidence remains independent.
Evidence: benchmarks/baselines/rocm_primal_profile_policy_20261007/README.md.


## PRIMAL-IMAGE-PROJECTION-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Not applicable to x86 physical image identity: projection and recovered launch ABI are ROCm-specific. Shared SSA/lifetime contracts assessed; sibling execution proof remains independent.
Evidence: benchmarks/baselines/rocm_primal_image_projection_20261007/README.md.


## NATIVE-PRIMAL-OWNER-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared SSA primal/paired ownership contracts assessed; physical execution follow-up required on x86. HIP proof does not establish sibling parity.
Evidence: benchmarks/baselines/rocm_native_primal_owner_20261007/README.md.


## MXFP8-PUBLIC-PRIMAL-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared explicit gated Tensor/Graph metadata assessed; physical parity follow-up required on x86. HIP evidence does not establish sibling execution.
Evidence: benchmarks/baselines/rocm_mxfp8_public_primal_20261007/README.md.


## ROCM-TYPED-SCALED-PRIMAL-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Not applicable to x86 physical admission: primal hook selects gfx1201 FP8 images only. Shared original-Graph and SSA binding contracts assessed; sibling execution needs independent proof.
Evidence: benchmarks/baselines/rocm_typed_scaled_primal_20261007/README.md.

## THREE-FORMAT-NATIVE-STAGING-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Not applicable to x86 physical proof: native HIP staging uses existing gfx1201 images; shared memory/ABI lifetime assessed, sibling execution remains independent.
Evidence: benchmarks/baselines/scaled_program_three_format_staging_20261007/README.md.

## SCALED-MATMUL-NATIVE-PINNED-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared runtime contract: completion-before-staging-reuse/free, bounded memory accounting and transfer-mode cache identity. Not applicable to x86 physical execution: implementation is native HIP staging. Shared lifetime and memory-budget contracts assessed; owning sibling staging proof remains independent.
Evidence: benchmarks/baselines/scaled_matmul_native_pinned_20261007/README.md.

## SCALED-MATMUL-PUBLIC-ORIENTATION-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared Graph transpose and scale-JVP contracts assessed. Follow-up required: HIP RHS-orientation/JVP proof does not establish x86 scaled-program parity.
Evidence: benchmarks/baselines/scaled_matmul_public_orientation_20261007/README.md.

## SCALED-MATMUL-NATIVE-REUSE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared runtime contract: bounded idle ownership keyed by exact images and ABI, fresh handles, preserved generations and process/context/device identity; poison quarantine and explicit cache cleanup.
Not applicable to x86 physical execution: reuse implementation is HIP-specific. Shared image/ABI ownership assessed; native sibling owner reuse requires independent follow-up.
Evidence: benchmarks/baselines/scaled_matmul_native_reuse_20261007/README.md.

## SCALED-MATMUL-PUBLIC-JVP-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared frontend contract: explicit differential reference evaluation, typed FP8 capture and native paired program packaging.
Follow-up required: gfx1201 HIP proof does not establish x86 physical scaled-program execution.
Evidence: benchmarks/baselines/scaled_matmul_public_jvp_20261007/README.md.

## SCALED-MATMUL-NATIVE-PACKAGE-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Native compiler exports machine-readable program/member ABI bound to actual
Graph/SSA witnesses, typed buffers/lifetimes and backend launch geometry.
Package/registry corruption gates pass 305 tests.
Native common SSA manifest preserves Graph witnesses and ownership. HIP member/package replay does not establish AVX-512 physical parity; native host projection/runtime follow-up required.
Evidence: benchmarks/baselines/scaled_matmul_native_package_20261007/README.md.


## SCALED-MATMUL-NATIVE-OWNER-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Native HIP C ABI checks SSA prefix bindings, exact lifetimes, buffer sizes,
private scratch and returned generation ownership. Images and allocations
remain owned through stream completion; repeated sequence launch runs in C++.
Shared SSA lifetimes/ownership assessed. HIP execution is not AVX-512 program parity; native host member/package projection and allocation lifetime proof remain required.
Evidence: benchmarks/baselines/scaled_matmul_native_owner_20261007/README.md.


## SCALED-MATMUL-NATIVE-MEMBERS-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: native selected-member projection retains the full SSA
program witness, typed buffer roles and semantic/argument attributes.
Combined native lanes pass 644, with 66 unsupported; focused AD/registry
tests pass 347, with 16 skips. The three products and sum compile as
gfx1201 native HSACO members, without Python IR reconstruction.
x86 follow-up: shared core fixtures pass; AVX-512 member ABI/program integration and physical execution remain unproved.
Generic batching/transpose and full-unit closure remain open.
Evidence: benchmarks/baselines/scaled_matmul_native_members_20261007/README.md.

## SCALED-MATMUL-NATIVE-PROGRAM-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: native paired SSA export outlines actual products/sum and
records typed buffer IDs, logical sizes, argument metadata and read/write
lifetimes. Native forward AD preserves primal argument attributes and tangent
layout/shard/dimension metadata. Combined native fixtures pass 643 cases,
with 66 unsupported; focused AD/registry tests pass 347, with 16 skips.
Follow-up required: native member image/program projection, sum execution,
physical allocations, stream/completion ownership and owning numerical/timing
proof. This shared artifact evidence does not establish physical parity for
this backend. x86 follow-up: common native artifact checks pass; AVX-512 member/program ABI integration and physical execution remain unproved. Generic batching/transpose and full unit closure remain open.
Evidence: benchmarks/baselines/scaled_matmul_native_program_20261007/README.md.

## SCALED-MATMUL-ARTIFACT-BINDING-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: per-instance Graph/Schedule/artifact binding keeps content
hash reuse distinct from SSA product ownership. Forged binding checks pass.
The native core lane passes 489 fixtures; 66 feature cases are unsupported.
Follow-up required: existing x86 native artifact fixtures pass; fresh physical x86 execution and composed AD ownership are not proved.
No AD device timing, general batching/transpose or full-unit closure claim.
Evidence: benchmarks/baselines/scaled_matmul_artifact_binding_20261007/README.md.

## SCALED-MATMUL-NATIVE-JVP-2026-10-07

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared contract: native Graph TangentInterface for exact_per_block f32
scaled products preserves block policy and transpose flags; active encoded
storage remains refused. Four focused native fixtures pass on Super-Bear WSL.
Graph/Schedule artifact evidence only; no new owning-device execution proof.
Follow-up required: repeated Schedule artifact identity/lifetime, transposed
FP8 Schedule admission, native sum/program integration and numerical/timing
proof. Generic batching/transpose closure and the full unit gate stay open.
Sibling physical parity is not established for this backend.
Evidence: benchmarks/baselines/scaled_matmul_native_jvp_20261007/README.md.

## COMPILER-NATIVE-LANES-2026-10-07

Owner W1.1 / E2E-REAL-6 / ROCM-FP8-BLOCKSCALE-1.
Shared contracts: native fixture admission, SDK environment propagation and
high-level kernel metadata ownership. No dtype, ABI, scale policy or physical
schedule changes. Not applicable to x86 physical execution: the emitter is NVIDIA-specific; shared test infrastructure/scale contracts are assessed. No new owning-device package or AD residual consumer is proved.

Core native fixtures pass 485 cases with 66 unsupported feature cases.
All 153 NVIDIA/ROCm backend fixtures and 374 registry/inventory checks pass.
Generic scaled_matmul batching/transpose and broader five-slice scopes
remain open; no full-unit, fleet-union or universal compiler closure claim.
Additional 84 SM120 dynamic producer cases are sibling evidence only;
they do not establish owning physical parity here.
Evidence: benchmarks/baselines/compiler_native_lane_repair_20261007/README.md.



## ROCM-PAGED-KV-FLAT-INDEX-2026-10-07

Owner ROCM-E2E-2 / E2E-REAL-6.
Shared contract: compact f32/i32 storage, checked seven-scalar ABI and
256-thread geometry remain unchanged. Flat-token indexing eliminates redundant
head/feature division. Not applicable to x86 physical proof: only the ROCm generator changes; no sibling ABI, package or physical schedule changes.

Focused owning gates pass 339 cases on gfx1151 and 336 on gfx1201.
Same-allocation HIP-event launch-window A/B and identical-image controls
remain distinct from isolated kernel/public timing. General layouts,
dynamic/composed consumers and wider performance obligations remain open.
No selector promotion or sibling proof transfer.
Recorder: benchmarks/rocm/record_paged_kv_index_ab.py.
Evidence: benchmarks/baselines/rocm_paged_kv_flat_index_20261007/README.md.


## COMPILER-FULL-UNIT-2026-10-07

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contract assessment: fresh unchanged non-slow unit gate on Super-Bear
WSL with matching native tools. Result: 21,694 passed, 7,503 skipped, 874
deselected, three failed. The two implementation gates are generic
scaled_matmul batching and linear-transpose closure. Their assertions and
partial/planned coverage states remain unchanged. The third failure was this
unit packet's missing tracked-document citation, now recorded here.
Host/unit coverage and foreign skipped lanes do not prove physical execution
for this backend; architecture-specific receipts remain separate.
Evidence: benchmarks/baselines/compiler_full_unit_20261007/README.md.


## GFX1151-CURRENT-SOURCE-2026-10-07

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / ROCM-E2E-2.
Shared contract: current source synchronization and matching LLVM/MLIR 23.1.1
core/ROCm build; existing typed Graph/Schedule/Tile/Target, checked native
image ABI and C++ prepared/resident ownership contracts are unchanged.
Receipt scope is compact static math/movement, not all compiler families.

Not applicable to x86 physical proof: this receipt executes gfx1151
math/movement and HIP prepared/resident ownership. Shared typed compiler
source is assessed; no AVX-512 package, owning CPU execution or x86 AD-residual
consumer is proved by this receipt.

Recorders: benchmarks/rocm/benchmark_native_math_package.py,
benchmarks/rocm/benchmark_rocm_e2e_movement.py,
benchmarks/rocm/benchmark_resident_movement.py.
Evidence: benchmarks/baselines/gfx1151_current_source_revalidation_20261007/README.md.



## NVIDIA-NVFP4-SHARED-LHS-2026-10-07

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: named static NVFP4 shared-LHS batch policy, Graph scale and
orientation verification, sealed Schedule intent, Tile batch policy, checked
ten-argument rows/batches ABI. Public vmap maps RHS/scales with
in_axes=(None,0,None,0), reusing A/scales without Python replication or launch
loops. Existing scalar/shared-RHS/independent modes retain their contracts.

Not applicable to x86 physical admission: this named NVFP4 contract,
vmap selector and launch ABI are SM120-only. Shared Graph scale and batch
verification is assessed; no AVX-512 package or owning x86 numerical proof is
provided for this profile. x86 frontend/AD residual consumers remain open.
Recorder: benchmarks/nvidia/record_nvfp4_transpose.py.
Evidence: benchmarks/baselines/nvidia_shared_lhs_batch_20261007/README.md.
Parent synchronization key: NVIDIA-NVFP4-NATIVE-ORIENTATION-2026-10-06.


## GFX1201-PROJECTION-ATTRIBUTION-2026-10-07

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6. Native K128 projected
register lowering preserves checked positive dimensions and whole scale-group
K facts through LLVM assumptions. K32 FP8/MXFP8 retain byte-identical original
images. No dtype, numerical policy, scale semantics or runtime ABI change.
The MXFP8 descriptor error message is clarified; the identity fixture now
covers admitted K64 slabs with distinct keys and partial-slab refusal.

Not applicable to x86 physical lowering: the transform targets
ROCm projected register kernels, and the descriptor wording/identity fixture
are ROCm-specific. No x86 ABI or admission change and no new CPU execution
proof. Shared frontend/AD obligations remain open.
Recorder: benchmarks/rocm/record_gfx1201_interleaved_compiler_formats.py.
Evidence: benchmarks/baselines/gfx1201_m200_k1536_attribution_20261007/README.md.


## GFX1201-CURRENT-SOURCE-2026-10-07

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6. Current shared compiler/Python
source is synchronized; matching core and ROCm compiler builds are pinned.
Existing semantic, numeric-policy and physical ABI contracts are unchanged.

Not applicable to x86 physical proof: this coordinating source-sync receipt executes gfx1201 native packages only. Shared Graph/AD/Tile source is assessed; no sibling schedule, ABI execution or timing evidence transfers.
Evidence: benchmarks/baselines/gfx1201_current_source_revalidation_20261007/README.md.



## NVIDIA-JIT-MULTIRESULT-OWNER-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: saved O/LSE result tuple, two seeds, read-only private residual
views, complete/compact seeded physical roles, synchronous seed lifetime.

Follow-up required for x86-owned exact-device multi-result residual consumers. The shared semantic AD and owner contracts are assessed; CUDA context/allocation checks and SM120 images/timings do not prove sibling physical execution.
Dynamic/composed AD and asynchronous ownership remain open.
Recorder: benchmarks/nvidia/record_jit_multiresult_owner.py.
Evidence: benchmarks/baselines/nvidia_jit_multiresult_owner_20261007/README.md.



## NVIDIA-MULTIRESULT-ATTENTION-AD-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1 /
E2E-REAL-6. Native reverse AD maps semantic O/LSE results and both seeds
through saved paired checkpoints into checked native packages. Physical
metadata checks exclude embedded sibling lineage.

Follow-up required: shared semantic adjoint and paired pass now carry O/LSE seeds, but x86 has no owning seeded checkpoint/native execution proof. Reverse Graph derivation is not sibling physical admission or parity.
Recorder: benchmarks/nvidia/record_multiresult_attention_ad.py.
Evidence: benchmarks/baselines/nvidia_multiresult_attention_ad_20261007/README.md.


## NVIDIA-LSE-COTANGENT-GRADIENT-ROLES-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6. Native seeded
checkpoint packages carry compact physical outputs or complete bias
gradients with sealed role/launch symbols and numerical identity checks.

Not applicable to x86 physical execution: native Schedule checkpoint target is explicitly SM120, and the ABI bridge is CUDA-specific. Shared Graph/Schedule carrier assessment supplies no sibling admission or exact-device proof.
Recorder: benchmarks/nvidia/record_lse_cotangent_gradient_roles.py.
Evidence: benchmarks/baselines/nvidia_lse_cotangent_gradient_roles_20261007/README.md.


## NVIDIA-LSE-COTANGENT-PACKAGE-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6. Native seeded
Graph/Schedule/Tile packages project checked row-seed buffer roles and
serialized replay. The shared runtime ABI is registered with validated
shapes, strides, scalars, aliasing and producer-stream ordering.

Not applicable to x86 physical execution: the shared runtime registration targets SM120 only. No sibling ABI or native admission changes; exact-device parity is not inferred.
Recorder: benchmarks/nvidia/record_lse_cotangent_package.py.
Evidence: benchmarks/baselines/nvidia_lse_cotangent_package_20261007/README.md.


## NVIDIA-LSE-COTANGENT-BRIDGE-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6. Native bridge
indexes the explicit saved-LSE seed before outputs.

Not applicable to x86 physical execution: NVIDIA C++ bridge only; no new backend admission or exact-device parity.
Evidence: benchmarks/baselines/nvidia_lse_cotangent_bridge_20261007/README.md.

## NVIDIA-LSE-COTANGENT-SCHEDULE-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6. Explicit typed
Graph dLSE operands are verified, sealed in native Schedule, replay checked
and lowered to the SM120 Tile consumer. Caller Graphs are preserved. The
legacy bridge rejects new symbols until a checked seeded ABI is integrated.

Not applicable to current x86 physical lowering: shared Graph semantic checks are assessed, but this SM120 Schedule/Tile consumer supplies no x86 executable route or exact-device proof.
Recorder: benchmarks/nvidia/record_lse_cotangent_leaf.py --scheduled.
Evidence: benchmarks/baselines/nvidia_lse_cotangent_schedule_20261007/README.md.


## NVIDIA-LSE-COTANGENT-LEAF-2026-10-07

Owner NVIDIA-LSE-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6. Shared Tile
attention backward declares an optional LSE cotangent pointer and verifies
its saved f32 deterministic-direct contract. Native SM120 materialization
includes P*dLSE in Q/K/bias derivatives; V derivatives remain unchanged.

Not applicable to existing x86 physical lowering: no admitted consumer of this Tile launch operation. Shared semantic derivative integration remains separate from SM120 physical evidence.
Recorder: benchmarks/nvidia/record_lse_cotangent_leaf.py.
Evidence: benchmarks/baselines/nvidia_lse_cotangent_leaf_20261007/README.md.


## NVIDIA-MATCHED-PAIR-2026-10-07

Owner NVIDIA-LSE-1 / E2E-REAL-6 / AD-RESIDUAL-EVAL-1. Matched
saved/recompute two-package calls alternate lane order and validate poisoned
outputs after each forward/backward window. Native paired AD already retains
O/LSE; the standalone recorder now describes this accurately. No production
policy, ABI or numerical algorithm changes.

Not applicable to x86 physical lowering: NVIDIA comparator recorder and policy metadata only; no sibling native schedule or device proof changes.
Evidence: benchmarks/baselines/nvidia_matched_checkpoint_pair_20261007/README.md.


## NVIDIA-PAIRED-COST-2026-10-07

Owner NVIDIA-LSE-1 / E2E-REAL-6 / AD-RESIDUAL-EVAL-1. The existing
JIT paired attention recorder measures capture plus backward and validates
borrowed results before frame release. Native gradient activity is respected.
No production numerical policy, ABI or physical schedule changes.

Not applicable to x86 physical lowering: NVIDIA benchmark-only cost and ownership evidence; no sibling device proof or production contract change.
Evidence: benchmarks/baselines/nvidia_paired_attention_cost_20261007/README.md.


## NVIDIA-CHECKPOINT-GRAPH-LINEAGE-2026-10-07

Owner NVIDIA-LSE-1 / E2E-REAL-6. Saved-checkpoint packaging verifies
retained Graph-to-Schedule ancestry before Schedule-to-Tile replay. Four-stage
digests include the matching native Target; no Python Graph reconstruction,
numerical algorithms, buffer roles, native ABI or schedules change.

Not applicable to x86 physical lowering: this validates the NVIDIA checkpoint artifact, ancestry metadata and calibrated benchmark schema only. Existing sibling attention compiler/runtime contracts remain separate; no new owning-device evidence.
Evidence: benchmarks/baselines/nvidia_checkpoint_graph_lineage_20261007/README.md.


## GFX1201-PACKED-VECTOR-SCALES-2026-10-06

Owner ROCM-MXFP4-W4A8-1 / ROCM-NVFP4-INGEST-1. Native packed
materialization selects guarded vector activation-scale loads for static
M256/N>=1024/K>=1024; runtime/short/ragged seeds retain their images.
Numerical policy, packed decode, full-K scaling and checked ABI are unchanged.

Not applicable to x86 physical lowering: this changes the gfx1201 packed materializer only. No shared ABI/op/dtype/pass or numerical policy changes; no sibling performance/device proof.
Evidence: benchmarks/baselines/gfx1201_packed_vector_scales_20261006/README.md.


## NVIDIA-FORWARD-LINEAGE-2026-10-06

Owner NVIDIA-LSE-1 / E2E-REAL-6. Forward descriptors export Graph,
Schedule and Target digests after native Graph/Schedule/Tile replay.
Not applicable to x86 physical lowering: the digest export and native
replay gate are NVIDIA-package-specific. Existing shared attention consumer
checks remain separate; no sibling execution proof is inferred.
General composed/dynamic routes, explicit LSE cotangents and publication remain open.
Evidence: benchmarks/baselines/nvidia_checkpoint_event_readback_20261006/README.md.


## NVIDIA-EVENT-READBACK-2026-10-06

Owner NVIDIA-LSE-1 / E2E-REAL-6. Native profiler readback follows the
stop event; the recorder poisons outputs and validates every timed window.
Not applicable to x86 physical lowering: this changes the NVIDIA
CUDA profiler and its checkpoint packet schema. Existing owning timing
contracts remain separate; no physical schedule or device proof is transferred.
Explicit LSE cotangents, wider AD and publication remain open.
Evidence: benchmarks/baselines/nvidia_checkpoint_event_readback_20261006/README.md.


## NVIDIA-SAVED-TUPLE-SSA-2026-10-06

Owner NVIDIA-LSE-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Tuple assignment/copy/destructuring preserves all SSA results; rebinding
clears only the local binding. Native Graph/Schedule/Tile arithmetic and
checked runtime ABI are unchanged.
Shared frontend contract assessed for x86; physical saved-LSE tuple
consumers require follow-up on the owning architecture. No new device proof.
Nested/dynamic tuples, composed attention and native LSE gradients remain open.
Evidence: benchmarks/baselines/nvidia_ordinary_attention_20261006/README.md.


## NVIDIA-PUBLIC-SAVED-LSE-2026-10-06

Owner NVIDIA-LSE-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Public saved-LSE tuples retain f32 auxiliary types; production attention
tracing uses catalog shapes. Native checkpoint import preserves caller Graph
SSA roles and broadcast-bias extents.
Physical follow-up required on x86: shared frontend shape/tuple and
reference AD contracts are assessed, but this SM120 packet supplies no owning
physical saved-LSE execution evidence for this backend.
General dynamic/composed attention, closure gates and publication remain open.
Evidence: benchmarks/baselines/nvidia_ordinary_attention_20261006/README.md.



## NVIDIA-NVFP4-NATIVE-ORIENTATION-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Logical transpose intent
flows through native Graph verification, sealed Schedule identity, Tile code
and K16 scale accessors, PTX and checked packed-buffer shape guards. No
Python transpose/expansion in the production path; existing eight/ten-argument
launch contracts remain unchanged. Standalone native Schedule/Tile verifiers check boolean orientation types and require the named NVFP4 contract for enabled flags before target lowering.
Not applicable to this backend physical lowering: the new accessors and orientation profile are SM120 NVFP4-specific. Shared Schedule digests retain prior identities when orientation flags are absent; no new owning-device or transpose support claim.
Static transposed shared-batch A is integrated on RTX 5070 under
NVIDIA-NVFP4-SHARED-TRANSPOSE-2026-10-06 (see entry below); sibling physical
support is not inferred. General/dynamic batching, linear-transpose AD and
publication remain open. Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.


## NVIDIA-NVFP4-VMAP-SYMBOLIC-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Symbolic dtype-unresolved
Graph annotations defer byte-layout inference until concrete tracing. Vmap
lifts scalar constraint dimension names onto mapped logical axes with a fresh
batch symbol, preserving scalar-owner metadata and no-map API semantics.
Shared symbolic frontend follow-up assessed; no native vmap physical consumer or new exact-device proof on this backend. Existing owning profiles remain separate.
General/dynamic batching, transpose/AD and publication remain open. Evidence:
benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.


## NVIDIA-NVFP4-NATIVE-VMAP-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Shared contract: leading
batch axes project logical Graph operand/result types and existing named
shared/independent RHS batching intent. Native Schedule/Tile owns geometry
and arithmetic; no Python member slicing, stacking or production launch loop.
Physical follow-up required: native vmap packaging is SM120-only. Shared frontend intent introduces no owning physical consumer or device evidence on this backend.
General vmap/compositions/dynamic batches, transpose/AD and publication remain
open. Primitive closure gates remain enforced. Evidence:
benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.


## NVIDIA-NVFP4-LOGICAL-JIT-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Shared contract: explicit
logical NVFP4 dimensions over checked caller-owned compact byte storage.
Existing Graph/Schedule/Tile and runtime ABIs remain unchanged. Follow-up required for an owning physical logical-storage binding before admission on this backend. The new synchronous JIT dispatch is SM120-only; shared tracing reads explicit logical metadata without numerical conversion. No sibling execution or timing evidence transfers.
General batching/transpose/AD and publication remain open; no physical selector
promotion. Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.



## COMPILER-HOST-SEPARATION-2026-10-06

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. The full non-slow unit replay
reported 25 failures and three errors. The relocated AMD compiler lacks host
compiler-rt builtins; complete host LLVM now handles unqualified oracle C/C++
builds, while AMD device generation remains explicitly pinned. Two new NVFP4
recorders are named in the benchmark inventory. All repaired lanes replayed:
340 passed. General scaled batching and linear-transpose closure remain open;
no gate or coverage status changed. No new owning physical evidence is claimed
for this backend by host-oracle repairs. Evidence:
benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.

## COMPILER-INTEGRATION-DIAGNOSIS-2026-10-06

Owner E2E-REAL-6 / W1.1 / ROCM-FP8-BLOCKSCALE-1. Full host integration
completed with 21524 passes, 5862 skips and five failures. Three diagnosed
fixture/tool setup failures now pass within a 72-test focused replay (seven
skips). Generic scaled batching/transpose closure remains open; no closure
gate was weakened. Not applicable to sibling physical lowering: ROCm fixture and validation-tool setup changes only; no new device claim.
Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.



## NVFP4-NAMED-POLICY-PARITY-2026-10-06

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. Shared contract: native
Graph/Schedule validates the exact NVFP4 numeric and scale-layout fields
already required by Python packaging. Three direct-MLIR positive-control
reproductions exposed extra fields being dropped by native import.
Not applicable to x86 physical policy: the stricter dictionaries apply
only to the named SM120 NVFP4 profile. The shared all-target compiler rebuild
passed; no new sibling device or numerical claim is inferred.
Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.
Generic batching/transpose/AD and publication remain open.
Sync NVFP4-NAMED-POLICY-PARITY-2026-10-06.

## ROCM-FP16-SOFTMAX-PARITY-2026-10-06

Owner E2E-REAL-6 / ROCM-E2E-1. Restore existing FP16 softmax Graph admission
with native Schedule/Tile and f32 accumulation. No BF16/layout/AD promotion.
Not applicable to x86 physical lowering: this changes only the
gfx1151 last-axis FP16 capability. No new sibling device evidence.
Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.
Sync ROCM-FP16-SOFTMAX-PARITY-2026-10-06.

## COMPILER-SHARED-REPLAY-2026-10-06: owning parity and source types

Owner E2E-REAL-6 / W1.1 / FRONTEND-IR-MEDIUM-1.
Shared contract: source comparison projection keeps structured result types
consistent with native i1 emission and the public f32 mask conversion.
Native source/checkpoint regression replay: 75 passed, two skipped.
Physical follow-up required: no new AVX-512 benchmark evidence. Enable the
x86 compiler component before replaying target differential tests.
Broad integration, generic scaled batching/transpose and publication remain
open. Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.
Sync COMPILER-SHARED-REPLAY-2026-10-06.

## NVIDIA-NVFP4-INDEPENDENT-RHS-2026-10-06: checked native batch package

Owner W1.1; related E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contracts: scaled Graph batching policy, native batch-sensitive Schedule
digest, rank-three RHS/scales/output, batch-owned Tile row geometry, and a
ten-argument NVIDIA package ABI. Exact compiled batch scalars are checked in
launch and event timing. No Python production batch loop or default promotion.

Sibling physical follow-up required: only SM120 admits this named batch
profile. Shared host gates pass; no new physical batch ABI for this backend.

General vmap/dynamic batches, wider storage, transpose/AD, final integration
and publication remain open. Benchmark event/wall domains stay separate.
Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.
Sync NVIDIA-NVFP4-INDEPENDENT-RHS-2026-10-06.


## NVIDIA-NVFP4-SHARED-RHS-BATCH-2026-10-06: native row batching

Owner W1.1; related E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contract: optional scaled Graph batching policy, logical rank-three
A/scales/output, native static row flattening, rank-preserving ABI guards,
and reuse of the driver-produced Schedule. No Python production batch loop,
new diagnostic, operation, pass, kernel ABI, or default selector.

Sibling physical follow-up required: only SM120 logical NVFP4 admits this named rank-three policy. No new physical execution, batch ABI or performance claim for this backend. Existing owning ROCm/Apple/x86 envelopes remain independently gated.

Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.
Sync NVIDIA-NVFP4-SHARED-RHS-BATCH-2026-10-06.

Independent-RHS native layer: explicit batch scalars, batch-owned M16 tiles
and per-batch offsets compile and pass RTX 5070 numerical replay (12 tests).
Tile/LLVM/PTX proof only; Graph/Schedule/package integration and benchmark
remain pending. Sibling physical follow-up required, with no ABI/selector
activation for this backend beyond the owning NVIDIA native test path.

Typed Python-source follow-through: unsigned MLIR annotations round-trip via
canonical dtype names. Public scaled source reaches native Schedule/Tile/PTX;
174 source/device/dtype checks pass, with three oracle-exact RTX 5070 benchmark
rows and separate event/wall timing. Sibling physical proof remains follow-up
required; unsigned spelling repair changes no target dtype admission.

Public keyword follow-through: scaled_matmul accepts the declared transpose
and batching keywords; the packed-folded eager reference checks its supported
profile explicitly. Frontend/dashboard gates pass. General native transforms
and sibling physical execution remain open; no coverage promotion.

Native verification follow-through: Graph and Schedule NVFP4 scale ceiling
division avoids signed overflow at INT64_MAX K. Direct MLIR boundary tests
cover maximum K, overflowing batch-row products and zero dimensions. Matching
WSL core/NVIDIA rebuilds pass; 16 native/host checks and 297 NVIDIA device/registry
checks pass. No physical schedule, ABI or sibling execution claim changes.

## COMPILER-CONTRACT-REVALIDATION-2026-10-06: owning replay and drift repair

Owner E2E-REAL-6 / W1.1 / FRONTEND-IR-MEDIUM-1.
Shared contracts: strict native metadata, frontend signature/lifetime guards,
packed-operation keyword classification and canonical plan/log ownership.
No new kernel, ABI or physical schedule in this follow-through.

Not applicable to x86 physical parity: this replay supplies only
CUDA/HIP device proof. Shared operation/specification/log contracts have
WSL gates; existing x86 execution gaps require owning follow-up.

Portable integration remains failing pending remaining source/documentation
repairs. Zero-error mypy, full Python Ruff and focused registry gates pass.
Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md.

NVIDIA device-test placement follow-through: six hardware-marked functions
moved to the owning device root, retaining all numerical assertions. RTX 5070
replay and placement guards pass 62 checks; no kernel, ABI or schedule change.
Not applicable to this backend physical execution: the relocation only organizes CUDA tests; no sibling device or performance claim.




Shared scaled-matmul follow-through: generic logical transpose shape inference
and MLIR free-result dimensions now agree. Native batching/AD remain open.
SM120 normalized NVFP4 admission is repaired without changing sibling dtype
admission or physical schedules. Matching compiler rebuild, 540 focused gates,
34 capability gates and three oracle-exact scheduled NVFP4 benchmark rows pass.
Sibling physical follow-up required: shared semantic checks have WSL proof, but this change adds no new exact-device execution evidence for this backend.

## NATIVE-CONTRACT-TYPE-GATES-2026-10-06: checked native metadata

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / W1.1.
No new operation, dtype, pass, diagnostic code or image ABI. Missing packed
metadata fields produce a contract ValueError; admitted Graph contracts and
attention sequence metadata are checked before projection.

Not applicable to x86 physical execution: packed parsers and movement
admission are ROCm-owned, and resident attention metadata is SM120-owned.
Shared attention parsing guards preserve existing rejection semantics;
no x86 image, schedule, ABI or numerical proof changes.

Validation: WSL focused suite 49 passed, 25 owning skips; module lint passes.
Mypy now passes all 625 source files at zero errors with baseline zero;
full Python Ruff passes. Follow-through frontend/portable/attention/movement/
MXFP8/dynamic projection tests: 125 passed in WSL. Publication and broader
integration gates remain open.



## ROCM-MATH-NATIVE-STAGING-2026-10-06: checked capacity reuse

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. A native synchronous service
launches the existing compiler-owned unary/binary/scan images. It shares the
movement runtime's capacity arena and image leases; no kernels or numerical
algorithms are added. Original descriptors still check typed aliases, shapes,
roles and policy. Native validation checks source widths, exact byte products,
output/input overlap, alignment, dimensions, grid capacity, live chip,
device/context and PID before use. Every invocation uploads all inputs.
A failed completion retains a quarantined arena and lease until explicit
successful clear. Successful completion makes a pre-launch global sync
redundant. Retention is capped at 128 MiB per device/context arena; clear
before context teardown remains required. Older libraries retain the existing
launcher. TESSERA_ROCM_NATIVE_MATH=0 selects its baseline, and
TESSERA_ROCM_MATH_STAGING_REUSE=0 controls native allocation reuse alone.

Not applicable to x86 physical execution: only the checked ROCm math descriptor branch calls this HIP service. Shared runtime binding changes have host gates; no sibling ABI, image, schedule, arithmetic or performance claim. Owning resident composition and AD follow-ups remain required.

Evidence: benchmarks/baselines/rocm_native_math_20261006/README.md.



## ROCM-MATH-LAUNCH-ATTRIBUTION-2026-10-06: measured host costs

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. A checked portable-package
recorder attributes warm HIP calls separately from uninstrumented host walls.
All inputs change at the same addresses on every call; output is compared
with an independent promoted-f32 oracle before and after timing. Three input
storages, unary/binary/scan and two shapes give 18 cases per owning GPU.
Image acquisition/release and allocation/copy/launch call counts are checked.
Wrapper timings include instrumentation overhead and are diagnostic only.

Not applicable to x86 physical execution: this diagnostic recorder measures the ROCm host-array package launcher only. No shared IR, runtime ABI, registry or physical schedule changes. Existing owning integration and performance obligations remain open; no HIP timing transfers.

Evidence: benchmarks/baselines/rocm_native_math_20261006/README.md.



## ROCM-MATH-WIDENING-2026-10-06: exact widening and math recorder migration

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / EVIDENCE-PACKET-1.
Explicit original Graph casts widen same-storage f16/bf16 entry tensors to
f32 before sqrt/exp/add/div/cumsum/cummax. Replay-sealed native Schedule
preserves those casts; native Tile folds exact widening into input loads
without an intermediate tensor allocation. Graph math type-preservation
verifiers are unchanged. Narrow Tile storage requires the ROCm ownership
contract; sibling Tile consumers retain f32 admission. Native Target
output_dtype is optional for legacy same-storage directives and explicit f32
for these checked math products. Six added image ABIs distinguish narrow
input storage from f32 output. Typed descriptors retain byte widths, aliases,
shape guards and roles; native image identity retains both storage types.
The tracer binds positional cast dtype as a static attribute. Capabilities,
manifest fixtures, execution metadata and pass summaries assess this envelope.

Not applicable to x86 physical execution: exact widening Tile admission
requires a ROCm-owned sealed contract. Existing x86 math storage/physical
schedules are unchanged. Shared Graph tracing/Tile/registry changes have host
gates; owning composition/storage/AD parity remains follow-up required.
No ROCm kernel, image, numerical or timing proof transfers.

Evidence: benchmarks/baselines/rocm_native_math_20261006/README.md.



## ROCM-MATH-NATIVE-PACKAGE-2026-10-06: ordinary JIT and portable native math

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. Original isolated static f32
Graph -> verified native Schedule/Tile -> ROCm Target -> ROCDL/LLVM -> HSACO
now reaches ordinary @jit and portable checked packages. Python binds the
frontend/native contract; it does not construct physical kernels. Three
explicit f32 image ABIs cover unary, binary and inclusive last-axis scans.
Native identity removes validated static shape/SSA metadata while preserving
physical kind, storage, architecture and pipeline identity. Descriptor roles
preserve noncommutative reversed operands; each invocation checks exact
dimensions, complete aliases, compact storage and independent output.
Capabilities, numerical fixtures and a math-specific execution row are updated.

Not applicable to x86 physical execution: this native math product and
its ABI projection are ROCm-owned. Shared registry/runtime changes require
host drift gates; architecture-owned composition/storage/AD remain follow-up
required. No ROCm image, physical schedule or device timing transfers.

Evidence: benchmarks/baselines/rocm_native_math_20261006/README.md.



## ROCM-MATH-NATIVE-SCHEDULE-2026-10-06: native math consumers — bounded proof

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. Original Graph sqrt/exp/add/div/
cumsum/cummax -> replay-sealed native Schedule -> typed Tile -> ROCm
Target generators. SSA roles, policy, shape and architecture are checked.
No new operation/dtype/pass/image ABI; existing pass metadata updated.

Not applicable to x86 physical execution: the new recipe is
ROCm-owned and f32-only. Existing shared Tile operations and passes
are reused; their diagnostic/pass/op/dtype host gates pass. Owning
backend composition/storage/AD follow-ups remain required. No ROCm
physical schedule, execution or timing proof transfers.

Evidence: benchmarks/baselines/rocm_native_math_20261006/README.md.


## ROCM-NVFP4-STATIC-PROGRAM-2026-10-06: checked warm contract retention

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared runtime change: retain at most 24 fully validated compiled NVFP4 program
contracts, keyed by detached exact typed metadata plus parent Graph/arguments.
List/tuple, bool/int and signed-zero distinctions are preserved; changed
contracts revalidate. Parsing uses the same detached snapshot as the key,
preventing caller mutation from changing an admitted product. Process guard
precedes the cache lock. No new op/dtype/target/pass/diagnostic/image ABI;
native input validation, all five uploads and native lifetime checks remain.

Not applicable to x86 physical execution: this runtime consumer is the
gfx1201 NVFP4 compiled program. Shared host gates assess callback isolation,
diagnostics and ABI/frontend compatibility. Follow-up required for owning
architecture contract retention and exact-device proof; no HIP timing or
physical schedule transfers.

Evidence: benchmarks/baselines/rocm_nvfp4_allocation_reuse_20261006/README.md.


## ROCM-NVFP4-ALLOCATION-REUSE-2026-10-06: native checked idle ownership

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contracts: additive native full-input update, checked prepare/release and
cache-clear C ABI; ordinary JIT/portable receipts include native allocation
cache hit metadata. Kernel image ABIs, numerical policy, Graph/Schedule/Tile
recipes, operations, dtypes, targets and passes are unchanged. The runtime ABI
audit generator records the additive exports.

Not applicable to x86 physical execution: allocation retention and full
rebinding are confined to the native gfx1201 NVFP4 program. Shared runtime ABI
inventory and frontend receipt metadata are assessed by host drift gates.
Follow-up required for architecture-owned native residency/cache designs and
exact-device evidence; gfx1201 images, lifetime proof and timing do not transfer.

Evidence: benchmarks/baselines/rocm_nvfp4_allocation_reuse_20261006/README.md.


## NVIDIA-RECOMPUTE-GRAPH-2026-10-06: native recompute backward construction

Owner NVIDIA-LSE-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Shared contract:
original recompute backward Graph -> replay-sealed native Schedule -> native
Tile launch, with SSA role bindings, f16/bf16/f32 storage and complete supported
window/softcap/dropout policy. Canonical packaging no longer calls the Python
Tile constructor. The legacy emitter remains an explicit diagnostic/control.
No new operation, dtype, pass or ABI; existing pass metadata is updated.
Benchmark metadata adds a separate recompute timing domain; NVIDIA seeded
dropout lowering avoids signed overflow under the existing modulo-32 policy.

Follow-up required for x86: assess shared Graph/Schedule admission and
serialization in the owning architecture lane. The new recipe is explicitly
SM120 scoped; no x86 physical schedule, image, execution or timing parity
is inferred from RTX5070 evidence. Existing backend obligations remain open.

Evidence: benchmarks/baselines/nvidia_ordinary_attention_20261006/README.md.


## NVIDIA-SAVED-GRAPH-2026-10-06: original checkpoint Graph admission — bounded proof

Owner NVIDIA-LSE-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Shared contract:
saved-LSE forward and backward Graphs retain authored SSA operands and policy
through native Graph-to-Schedule import; Python only copies frontend metadata
and decodes the native physical contract. The caller-owned Graph is not mutated.
The Graph dialect now declares optional forward row LSE and the existing
backward Graph spelling; native verification checks checkpoint shape relations.
This changes dialect/serialization surfaces and requires focused registry,
dialect and generated-dashboard gates before publishing.

Metadata/diagnostics/dialect gates pass (330 checks). Follow-up required for x86: assess shared Graph serialization and
dialect compatibility with owning tests. No x86 physical lowering,
execution or timing parity is supplied by the NVIDIA import. Optional row-LSE
consumers require target-specific admission; no schedule transfers.



Policy compatibility follow-through: 164 host Graph/checkpoint/registry checks
(one environment skip),
57 verifier/dialect checks and 22 route/benchmark/generated-coverage regressions
pass. Qualified NVFP4/storage verifier definitions are now counted by the
coverage scanner. Backward ODS verification preserves recompute admission;
neutral numerical attributes retain their meaning.
No x86 physical parity follows from the 27 RTX5070 cases. Owning
Graph/ODS admission and dtype proof need architecture-specific follow-up.

## NVIDIA-ORDINARY-ATTENTION-2026-10-06: ordinary primal frontend execution

Owner E2E-REAL-6 / NVIDIA-LSE-1 / FRONTEND-IR-MEDIUM-1. Shared contracts:
retained Graph SSA operand-role projection, native distinct-argument admission
and ordinary checked-descriptor JIT dispatch. No new operation, dtype, ABI,
target, pass or stable diagnostic. Existing saved-LSE/JVP/VJP contracts remain.

Shared host attention/backward projection gates pass within 53 checks
(18 environment skips); ordered backward wrappers retain their ABI. No x86
physical schedule or image changes. Architecture-specific argument-role and
ordinary native execution parity require owning exact-device follow-up;
RTX5070 timing and physical execution do not establish x86 parity.

[Evidence](../../../../benchmarks/baselines/nvidia_ordinary_attention_20261006/README.md).


## NVIDIA-W11-CENSUS-2026-10-06: current positive producer reconciliation

Owner W1.1 / FRONTEND-IR-MEDIUM-1. No shared operation, dtype, ABI, target,
pass or physical schedule changes.

Not applicable to x86 physical proof: this census and twelve current
benchmark rows validate SM120 producer recovery and CUDA packages. No schedule
or timing transfers; architecture-owned tensor consumers require separate proof.

[Evidence](../../../../benchmarks/baselines/nvidia_w11_census_20261006/README.md).


## ROCM-NVFP4-ARTIFACT-CACHE-2026-10-06: ordinary warm manifest retention

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Shared contract: bounded 24-entry compiler-product retention keyed by verified
Graph specialization; common-runtime manifest and native ABI validation remain.
Inspection artifacts and per-call input values are independent. No new ABI,
operation, dtype, target or pass.

Not applicable to x86 physical execution: retention is scoped to gfx1201
NVFP4 JIT. Shared JIT source receives host regression gates; sibling architecture
compiler-product retention and exact-device evidence require owning follow-up.
No ROCm image, physical schedule or timing proof transfers.

[Evidence](../../../../benchmarks/baselines/rocm_packed_image_identity_20261006/README.md).


## ROCM-NVFP4-NATIVE-GRAPH-JIT-2026-10-06: native ordinary execution and graph replay

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contracts: sixth native graph C ABI export; ordinary traced JIT and
common-runtime portable replay now bind the native C++ NVFP4 owner. Runtime
library discovery tolerates an absent compiler; portable deployment supplies
the matching native runtime independently. Existing compiler-owned Graph,
Schedule, Tile, Target and HSACO images retain their numerical semantics.

Shared ABI/audit gates: 32 passed, one environment skip. Not applicable
to x86 physical execution: this runtime owns gfx1201 HIP resources and
NVFP4 ingest/storage/consumer images. Backend-owned lifecycle and execution
parity require architecture-specific follow-up; no ROCm timing or image proof
transfers to x86.

[Evidence](../../../../benchmarks/baselines/rocm_packed_image_identity_20261006/README.md).



## ROCM-NVFP4-NATIVE-OWNER-2026-10-06: native resident lifecycle

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contracts: five registered C ABI exports prepare/update/invoke/read/close;
an explicit native_session adapter consumes existing compiler-owned stages.
No kernel, physical schedule, dtype, operation, target or pass is introduced.

Shared ABI inventory regenerated and host gates validated. Not applicable to
x86 physical execution: this owner binds gfx1201 NVFP4 conversion/storage/
packed images and HIP private-stream resources. Existing x86 runtime ABI
and physical routes are retained. Architecture-owned lifecycle parity requires
separate exact-device follow-up; no ROCm image, schedule or timing transfers.

[Evidence](../../../../benchmarks/baselines/rocm_packed_image_identity_20261006/README.md).



## ROCM-PACKED-IMAGE-IDENTITY-2026-10-06: packed-consumer image reuse

Owner ROCM-NVFP4-INGEST-1 / ROCM-MXFP4-W4A8-1.
Shared contracts: optional packed runtime-M/N image projection, fixed-K
whole/partial tile-class admission and separate authored/image Target digests.
Per-shape Graph/Schedule/Tile certificates and checked ABI guards remain static.
Projected consumer lineage also persists through the resident portable product;
compiler-free replay validates all retained authored/projected attributes.
No new operation, dtype, pass, diagnostic or ABI identifier.

Not applicable to x86 physical execution: packed E2M1/E8M0 folded
BM256/BN64 images and HIP admission are gfx1201-specific. Existing x86
routes remain unchanged. Architecture-owned image identity and exact-device
parity require separate follow-up; no ROCm schedule or timing is transferred.

[Evidence](../../../../benchmarks/baselines/rocm_packed_image_identity_20261006/README.md).



## NVIDIA-DYNAMIC-ROW-RHS-2026-10-06: bounded physical RHS integration

Owner W1.1 / FRONTEND-IR-MEDIUM-1. Shared contracts: explicit bounded
rhs_storage_order, conflict-preserving Graph projection, two row-major
strided ABI identifiers, native symbol/storage matching and resident
shape/pitch validation. No new dtype/op/target/pass/stable diagnostic
or C ABI export. The bounded default remains column-major.

Shared target-scoped frontend/storage/ABI contracts assessed by WSL
host gates. SM120 typed gather images and CUDA resident pitch/ownership
are not applicable to x86 physical proof. Architecture-owned native
layout consumers and exact-device parity remain follow-up required.
No NVIDIA physical schedule or timing is transferred.

[Evidence](../../../../benchmarks/baselines/nvidia_dynamic_row_lhs_20261006/README.md).



## NVIDIA-BOUNDED-LHS-JIT-2026-10-06: ordinary bounded tensor reuse

Owner W1.1 / FRONTEND-IR-MEDIUM-1. Shared contracts: public immutable
shape_bounds, source/live-code certification, original Graph verification
before capacity projection, bounded role specialization and context-owned
24-entry lifecycle. No new dtype/op/target/pass/stable diagnostic or C ABI.

Shared frontend/lifecycle contracts assessed by WSL host gates.
SM120 images and CUDA ownership are not applicable to x86 physical
execution. Architecture-owned bounded native consumers and exact-device
parity remain follow-up required; no NVIDIA schedule or timing is transferred.

[Evidence](../../../../benchmarks/baselines/nvidia_bounded_lhs_jit_20261006/README.md).



## NVIDIA-BIAS-JVP-2026-10-06: native bias tangent integration

Owner AD-RESIDUAL-EVAL-1; siblings E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared internal checkpoint JVP, native AD export, Schedule sealing,
saved-generation identity, portable validation and one declared C ABI export
carry full/broadcast score bias and explicit dbias.
Shared Graph/AD/portable/ABI contracts assessed. Existing x86 routes
are retained. SM120 images, arena/context ownership and physical scheduling
are not applicable x86 device proof. Backend-owned bias-JVP consumers
and exact-device parity remain follow-up required.
General composed/dynamic/layout/async/higher AD and wider dtypes remain open.
[Evidence](../../../../benchmarks/baselines/nvidia_bias_jvp_20261006/README.md).


## NVIDIA-PREPARED-ATTENTION-VJP-2026-10-06: native reverse runtime ownership

Owner AD-RESIDUAL-EVAL-1; siblings E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contracts: four registered C ABI exports, immutable reverse pin import,
bounded thread/process registrations, native requested-gradient binding and
saved-generation completion. No new operation/dtype/pass/diagnostic.
Shared ABI/registry changes assessed; existing x86 consumers are retained. NVIDIA CUDA image/arena/context ownership is not applicable x86 physical proof. Backend-owned prepared reverse consumers and exact-device parity remain follow-up required.
General composed/dynamic/layout/resident/async/higher AD remains open.
[Evidence](../../../../benchmarks/baselines/nvidia_prepared_attention_vjp_20261006/README.md).



## NVIDIA-PUBLIC-ATTENTION-VJP-2026-10-06: public native reverse integration

Owner AD-RESIDUAL-EVAL-1; siblings E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared contracts: target-scoped Graph/Schedule family declarations, optional
persisted reverse runtime product, pinned checkpoint identity and checked ABI.
Shared target-scoped family/result/runtime-product contracts assessed. x86 existing consumers are retained; SM120 saved-LSE images and device measurements are not applicable x86 physical proof. Backend-owned generic reverse integration and exact-device parity remain follow-up required.
No new operation, dtype, pass, diagnostic or C ABI is introduced.
[Evidence](../../../../benchmarks/baselines/nvidia_public_attention_vjp_20261006/README.md).



## ROCM-PAGED-SOFTMAX-EDGE-2026-10-06: native intermediate consumer

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1. Shared contracts changed:
public canonical f32 softmax descriptor dispatch, explicit per-op dtype
admission, static paired package binding, two registered C ABI exports and
generation/completion lifetime. 512 WSL tests pass, 13 environment skips.
Shared host dtype/binding/ABI contracts validated. HIP intermediate ownership
and the owning gfx1151/gfx1201 images are not applicable x86 physical proof.
Backend-owned native composed consumers and exact-device execution remain
follow-up required. No ROCm physical schedule or timing is transferred.
[Evidence](../../../../benchmarks/baselines/rocm_paged_softmax_edge_20261006/README.md).


## ROCM-RESIDENT-MOVEMENT-OWNER-2026-10-06: native movement lifecycle

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1. Shared contracts: sealed package
matching, public preparation, common launch binding, five registered C ABI
exports and generation/completion ownership. Focused WSL gates: 394 pass,
13 hardware/environment skips.
Shared host binding/ABI contracts validated. HIP private storage/stream ownership
and the gfx1151/gfx1201 images are not applicable to x86 physical execution.
Architecture-owned resident consumers and exact-device parity require follow-up;
no ROCm schedule or measurement is transferred.
[Evidence](../../../../benchmarks/baselines/rocm_resident_owner_20261006/README.md).


## ROCM-CAPTURED-MOVEMENT-2026-10-06: resident dispatch attribution

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1. Native Graph/Schedule/Tile/Target/LLVM images and checked descriptor symbols drive resident HIP graph replay; adjacent compiler lineage is verified. The benchmark stream helper retains default behavior.

HIP capture is not applicable to x86 physical execution. This changes benchmark stream binding/timing evidence, with no shared runtime ABI or selector change. Its architecture-owned resident routes require independent proof.

Shared WSL gates: 30 pass, 13 hardware/environment skips. Benchmark capture is not ordinary runtime admission. Native resident ownership, general layouts, asynchronous movement, AD and full five-slice closure remain follow-up required.
[Evidence](../../../../benchmarks/baselines/rocm_captured_movement_20261006/README.md).

## NVIDIA-FORWARD-ATTENTION-JVP-2026-10-06: forward-only native product

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1. Public JVP packages a native forward checkpoint plus tangent, omitting reverse executable compilation/serialization. Pinned v2 carries no backward image; historical v1 and VJP paired products remain valid. Native Graph/AD/Schedule/Tile/NVVM/LLVM owns the images. Resident forward frames gate reverse calls before buffer access.

Shared host product/schema/lifetime contracts are validated in WSL. CUDA forward checkpoint images and ownership are not applicable to x86 physical execution. Architecture-owned native tangent consumers and exact-device proof remain follow-up required.

532 host tests pass. Generic VJP dispatch, composed/dynamic/higher AD, reverse intermediate construction and full five-slice closure remain open.
[Evidence](../../../../benchmarks/baselines/nvidia_forward_attention_jvp_20261006/README.md).

## NVIDIA-PREPARED-ATTENTION-JVP-2026-10-06: native runtime ownership

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1. Four private native C ABI exports retain CUDA modules, compiler sizing, aligned storage, role binding and timing events below the Python frontend. Graph/paired AD/Schedule/Tile/NVVM/LLVM images remain authoritative.

Shared host contract/ABI gates validated on WSL. CUDA owner, module lifecycle and physical schedule are not applicable to x86; no new owning-device parity is claimed. Architecture-owned native tangent consumers remain follow-up required.

443 focused host tests pass. Unused reverse compilation, generic VJP/composed/dynamic/higher AD and full five-slice closure remain follow-up required.
[Evidence](../../../../benchmarks/baselines/nvidia_prepared_attention_jvp_20261006/README.md).

## NVIDIA-PUBLIC-ATTENTION-JVP-2026-10-06: canonical family/runtime route

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1; synchronization key NVIDIA-PUBLIC-ATTENTION-JVP-2026-10-06.
Public native_jvp consumes the actual specialized tracer Graph and native paired AD through the canonical family registry. The content-addressed parent carries the pinned native saved-LSE program; its registered runtime consumer owns uploads/capture/download lifetime. No Python GPU body or derivative recipe is added. Shared cache identity now includes captured literal environments, fixing causal/noncausal closure collisions; the frontend differential gate remains mandatory. Target declarations name implemented consumers rather than requiring fictional sibling routes.

Shared cache/registry/runtime guard contracts are parity validated by 444 WSL host tests. CUDA image execution is not applicable to x86; architecture-owned attention tangent consumers and exact-device proof remain follow-up required. No NVIDIA physical schedule or timing is transferred.

[Evidence](../../../../benchmarks/baselines/nvidia_public_attention_jvp_20261006/README.md). Full five-slice closure remains open.


## NVIDIA-JVP-PORTABLE-2026-10-06: pinned native product replay

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1; synchronization key NVIDIA-JVP-PORTABLE-2026-10-06.
Canonical program JSON pins the native checkpoint pair, tangent image/sizer, role mapping, frontend parameter names and manifests. Capture binds positional and keyword inputs to the recorded frontend signature, then projects native Q/K/V roles. Mapping/activity/generation and pointer/scalar/shape/grid contracts are validated before CUDA allocation. No Graph reconstruction, GPU body constructor, new op/dtype/target/pass/stable diagnostic or physical ABI is introduced.

Shared portable contract checks are parity validated by WSL host tests. SM120 images are not applicable to x86 images; architecture-owned native tangent consumers and proof remain follow-up required.

[Evidence](../../../../benchmarks/baselines/nvidia_jvp_portable_20261006/README.md). Full five-slice closure remains open.

## NVIDIA-JVP-ARGUMENT-ORDER-2026-10-06: native frontend permutation integration

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1; synchronization key NVIDIA-JVP-ARGUMENT-ORDER-2026-10-06.
Native forward AD verifies distinct direct Q/K/V argument permutations and retains the paired O/LSE product and sealed activity/role contract. Automatic capture and requested tangent submission follow independently verified native frontend roles; native JVP activity must agree. Repeated/aliased roles remain outside this envelope. No new GPU body, op/dtype/target/pass/stable diagnostic or physical ABI is introduced.

Shared AD and role-mapping contracts are parity validated by WSL host tests. The physical JVP Schedule remains SM120 and is not applicable to x86 images. Architecture-owned tangent consumers and proof remain follow-up required.

[Evidence](../../../../benchmarks/baselines/nvidia_jvp_argument_order_20261006/README.md). Full five-slice closure remains open.

## NVIDIA-COMPACT-GRADIENTS-2026-10-06: native requested-output ABI

Owner AD-RESIDUAL-EVAL-1; siblings FRONTEND-IR-MEDIUM-1 / W1.1 / E2E-REAL-6; synchronization key NVIDIA-COMPACT-GRADIENTS-2026-10-06.
Native paired AD retains the complete logical Graph result product and seals requested physical output roles, launch layout and 64/128-thread geometry into Schedule/Tile. Target lowering removes inactive stores; the checked compact ABI allocates only requested gradients. Host/resident C++ submission validates the projected roles and symbol. No Python GPU body, new op/dtype/target/pass or stable diagnostic is introduced.

Shared AD/registry/runtime contract parity is validated by WSL host tests. The compact SM120 physical ABI is not applicable to x86 native images; requested-gradient native ABI consumers and architecture-owned proof remain follow-up required. No CUDA resource or timing transfer.

[Evidence](../../../../benchmarks/baselines/nvidia_compact_gradients_20261005/README.md). The full five-slice compiler objective remains open.

## ROCM-PREPARED-MOVEMENT-2026-10-05: prepared native call binding

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1; synchronization key ROCM-PREPARED-MOVEMENT-2026-10-05.
The canonical Graph/Schedule/Tile/Target/native image and checked ABI precede native preparation. C++ owns copied image/static ABI and validates host storage metadata, index bounds and context on invocation. Warm typed JIT calls compare a sealed Graph snapshot without serializing Graph IR. Close during invocation preserves image/ABI lifetime; explicit close/rebind and stale-handle/fork/context refusal are proved. Execution receipts are cleared at call entry and emitted after native completion. Three host C ABI exports are regenerated; no new op/dtype/target/pass/diagnostic or Python GPU body.

Reference MoE AD is reconciled with gather semantics: gather tangents, repeated-slot scatter-add cotangents and preserved opaque DispatchPlan tape slots. Independent finite differences, adjoint laws and public eager AD prove those reference contracts; compiled movement AD remains follow-up required.

Shared reference AD/Tape and generic JIT close contracts are parity validated by host tests. HIP prepared execution is not applicable to AVX-512; native CPU binding and exact-device performance remain architecture-owned. No ROCm timing transfer.

[Prepared call evidence](../../../../benchmarks/baselines/rocm_prepared_movement_20261005/README.md).


## ROCM-PUBLIC-MOVEMENT-2026-10-05: public tensor movement

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1; synchronization key ROCM-PUBLIC-MOVEMENT-2026-10-05.
Public physical-page reads and explicit token-of-slot MoE now have concrete eager and catalog shape contracts. Tracing retains static cache bounds and i32 indices without running the movement reference. Native Schedule accepts both distinct entry arguments in either order; semantic operand/binding roles remain sealed. The ordinary static ROCm JIT uses canonical compiler packages and checked descriptor scalars/outputs, with one runtime artifact per compiled specialization. Cache handles retain their two-result interface. No new op/dtype/target/pass/diagnostic or Python GPU body.

Shared reference/shape and tracing parity is validated. Follow-up required for native CPU physical movement/package admission; HIP image and launch contracts are not applicable to AVX-512. No ROCm performance transfers to CPU.

[Public JIT evidence](../../../../benchmarks/baselines/rocm_public_movement_20261005/README.md).


## ROCM-MOVEMENT-SPINE-2026-10-05: canonical native movement

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1; synchronization key ROCM-MOVEMENT-SPINE-2026-10-05.
The main compiler now retains the native movement Schedule artifact and binds packaging to the exact typed caller Graph/target. Adjacent Graph/Schedule/Tile/Target/backend digests and native producer metadata replace the previous bundle gap. Canonical primary/component gate names use the existing op catalog's dotted-cache normalization. Exact movement capabilities, manifest/numerical fixtures and checked descriptor execution rows agree; gfx1151 is no longer wholly unimplemented. Default gfx1201 static paged-read admission respects explicit opt-out. No new op/dtype/target/pass/diagnostic or Python GPU body.

Shared canonical gate-name normalization is parity validated by canonical host tests. Not applicable to CPU physical scheduling: the new movement admission/executor uses checked HIP images. CPU package and numerical contracts remain unchanged; broader frontend retirement remains open.

[Canonical movement evidence](../../../../benchmarks/baselines/rocm_movement_admission_20261005/README.md).


## ROCM-NATIVE-MOVEMENT-2026-10-05: native host staging

Owner E2E-REAL-6; sibling FRONTEND-IR-MEDIUM-1; synchronization key ROCM-NATIVE-MOVEMENT-2026-10-05.
The checked Graph/Schedule/Tile/Target/LLVM movement images and f32/i32 kernel ABI are unchanged. A C++ HIP host service replaces per-launch Python allocation/copy/launch orchestration for synchronous default-stream packaged paged KV and MoE gathers. Context/device/architecture-owned buffers reuse capacity with a 128 MiB retention cap; completion precedes release, failures quarantine buffers and image leases, and explicit clear precedes context teardown. New host runtime exports are recorded by the owning runtime ABI generator. No new op, dtype, target, pass or diagnostic.

Not applicable to x86 physical execution: this service requires HIP contexts and ROCm images; CPU package ABI and caches are unchanged. No ROCm measurements prove x86 performance. Broader CPU frontend retirement and package overhead remain follow-up required.

[Native movement evidence](../../../../benchmarks/baselines/rocm_native_movement_20261005/README.md).


## NVIDIA-VJP-ACTIVITY-2026-10-05: native requested-gradient pruning

Owner AD-RESIDUAL-EVAL-1; sibling FRONTEND-IR-MEDIUM-1; synchronization key NVIDIA-VJP-ACTIVITY-2026-10-05.
The optional native paired-AD checkpoint export validates the frontend wrt indices and maps them through verified Q/K/V/bias SSA argument roles. Schedule hashes seal gradient activity and zero_fill_v1 semantics; native Tile verification and SM120 Target lowering omit inactive gradient arithmetic and deterministically zero-fill those complete physical ABI outputs. The public isolated reverse program enables this native option and checks its requested result mapping. The default complete checkpoint export remains unchanged. No new operation, dtype, target, pass or diagnostic; Python carries the typed request and reads native package metadata.

Not applicable to AVX-512 physical execution: native checkpoint packaging and the selected saved-output/LSE carrier require SM120. General paired AD remains unchanged outside this opt-in export. Native CPU AD/package integration and architecture-owned pruning remain follow-up required; no CUDA proof transfers.

[Gradient activity evidence](../../../../benchmarks/baselines/nvidia_vjp_activity_20261005/README.md).


## NVIDIA-VALUE-JVP-2026-10-05: saved-LSE value-only AD integration

Owner AD-RESIDUAL-EVAL-1; sibling FRONTEND-IR-MEDIUM-1; synchronization key NVIDIA-VALUE-JVP-2026-10-05.
The native isolated attention JVP export binds the general linear checkpoint_forward(Q,K,dV) product to the primal Q/K/V O/LSE generation. General TangentInterface output remains unchanged. Native Schedule seals the value-only active roles and linear algorithm; native Tile lowering omits primal V/O reads and the unused shared moment reduction. The nine-pointer ABI is unchanged; its native sizing companion returns 512 shared bytes for this algorithm. Public compile_native_attention_jvp now accepts V-only activity. No new operation/dtype/target/pass/diagnostic and no Python GPU semantics.

Not applicable to AVX-512 physical execution: the resident value-only schedule is SM120-specific. General native V-only TangentInterface remains unchanged, with host IR regressions. A checked native CPU residual/JVP consumer and exact-device proof remain follow-up required.

[Value-only JVP evidence](../../../../benchmarks/baselines/nvidia_value_only_jvp_20261005/README.md).


## NATIVE-COMPILE-ORCHESTRATION-2026-10-05: measured compiler overhead reduction

Owner FRONTEND-IR-MEDIUM-1; sibling E2E-REAL-6; synchronization key NATIVE-COMPILE-ORCHESTRATION-2026-10-05.
SM120 saved-LSE JVP Graph-to-Schedule-to-Tile runs in one native MLIR pass manager, retaining typed SSA between verified passes instead of Python launching two processes and reparsing Schedule text. Native GPU packaging reuses exact binary SHA-256 only for the same stable file identity (device, inode, size, mtime and ctime), with bounded process memory and read-time rebuild checks. Hash bytes and image/arena/ABI content are unchanged. Python remains the frontend and thin process/package wrapper; native image validation still runs on every package. No new operation, dtype, target, pass or diagnostic.

The exact binary-content helper is validated with same-size timestamp-restored edits and atomic replacement. Separate shared measurement/delegate regression tests pass; outer measurement memos retain their existing policies. The JVP pipeline selection is SM120-only. Existing x86 packaging is separate; x86 compiler-performance/device proof remains follow-up required.

[Compiler overhead evidence](../../../../benchmarks/baselines/native_compile_orchestration_20261005/README.md).


## NVIDIA-JVP-NATIVE-SCHEDULE-2026-10-05: native saved-LSE tangent product

Owner FRONTEND-IR-MEDIUM-1 / AD residual integration; sibling W1.1; synchronization key NVIDIA-JVP-NATIVE-SCHEDULE-2026-10-05.
The registered paired checkpoint JVP now passes through native C++ Graph-to-Schedule and Schedule-to-Tile. The replay hash seals static f32 shapes, scale, causal policy, active tangent slots, primal/tangent argument roles and the SM120 cooperative algorithm. Native MLIR builds the arithmetic, shared buffers, barriers and tensor ABI; Python supplies only a typed Graph frontend or the actual native AD export. The nine-pointer ABI and checked arena/sizing companion remain unchanged. Unrelated functions and differing residual generations cannot be discarded during this isolated export.

Not applicable to AVX-512 physical execution: the JVP materializer uses the SM120 cooperative GPU contract. Follow-up required for a native CPU residual/JVP consumer and numerical proof; no CUDA timing transfer.

[Native JVP evidence](../../../../benchmarks/baselines/nvidia_jvp_native_schedule_20261005/README.md).


## NVIDIA-NORM-ACCURACY-2026-10-05: native FP32 numerical closure

Owner W1.1; sibling FRONTEND-IR-MEDIUM-1; sync NVIDIA-NORM-ACCURACY-2026-10-05.
The SM120 native Target materializer uses MLIR square-root/division and compensated serial FP32 sums, guarded for IEEE Inf/NaN propagation. Graph/Schedule/Tile snapshots and the pointer/scalar ABI are unchanged; no dtype/op/pass/diagnostic registration changes.

Not applicable to AVX-512 physical execution: the source edit is confined to the SM120 NVIDIA materializer. Follow-up required for x86 normalization IEEE/accuracy assessment and any corresponding native schedule optimization. No new CPU execution or CUDA performance transfer.

[Accuracy evidence](../../../../benchmarks/baselines/nvidia_norm_accuracy_20261005/README.md).


## NVIDIA-NORM-NATIVE-SELECTION-2026-10-05: native selection under evaluation

Owner W1.1; sibling FRONTEND-IR-MEDIUM-1; sync NVIDIA-NORM-NATIVE-SELECTION-2026-10-05.
C++ Graph-to-Schedule selects cooperative_128 for SM120 norm columns >= 256 and serial for shorter rows; explicit policies override selection. Python reads the native decision. Shared Schedule/Tile hashes and portable producer provenance retain the policy. No dtype, op, pass, diagnostic or quantized-format policy changes.

Not applicable to AVX-512 physical execution: automatic selection is restricted to SM120; x86 scheduling remains unchanged. No new CPU execution evidence or CUDA performance transfer.

[Selection evidence](../../../../benchmarks/baselines/nvidia_norm_native_selection_20261005/README.md).


## NVIDIA-COOPERATIVE-NORM-2026-10-05: native row schedule candidate

Owner W1.1; sibling FRONTEND-IR-MEDIUM-1; sync NVIDIA-COOPERATIVE-NORM-2026-10-05.
Native Schedule/Tile carries an explicit serial|cooperative_128 norm decision, included in the content hash. The SM120 cooperative materializer uses one 128-thread CTA per row, coalesced strided-column loads, shared partial reductions, centered LayerNorm variance and a scratch-reuse barrier. The pointer/scalar ABI is unchanged; host, resident and benchmark launch geometry recognizes the cooperative entry. Tile verification requires a string schedule and the owning sm_120 architecture. Packaging detects a selected NVIDIA tool that fails to materialize the cooperative schedule.
The explicit candidate preserves serial as the default. FP8, MXFP8 and MXFP4 remain independent correctness/quality/performance gates before any final strategy/default decision.

Not applicable to AVX-512 physical execution: the cooperative decision requires sm_120 and uses CUDA shared memory/barriers. Shared verification retains serial behavior and rejects foreign cooperative Tile IR. Any x86 normalization optimization needs its own physical Schedule and native CPU proof.

[Matched native schedule evidence](../../../../benchmarks/baselines/nvidia_cooperative_norm_20261005/README.md).



## NVIDIA-LHS-JIT-PROGRAM-2026-10-05: ordinary frontend producer-to-matmul execution

Owner W1.1; sibling FRONTEND-IR-MEDIUM-1; sync NVIDIA-LHS-JIT-PROGRAM-2026-10-05.
Ordinary primal @jit verifies the complete typed Graph, retains caller semantics, and partitions static fp16/BF16 RMSNorm, LayerNorm or last-axis softmax LHS edges into existing native Graph/Schedule/Tile/Target/PTX packages. Native tile.view/fragments, private intermediate allocation, checked producer/consumer ABIs, one owned CUDA stream and completion govern execution. Bias, activation, residual and final output dtype remain native consumer contracts; serialized replay validates Graph, argument roles and image lineage before allocation.
The shared Schedule helper resolves unbound tracer bias/residual role markers from typed SSA operand positions, preserving explicit named bindings and existing target gates. No new GPU semantic source templates, dtype, operation, pass or diagnostic.

Not applicable to AVX-512 physical execution: this composed program owns SM120 PTX/CUDA resources. Shared tests confirm the current fused Schedule refusal. Follow-up required for an x86 composed producer/lifetime ABI and CPU numerical proof.
FP8, MXFP8 and MXFP4 retain independent correctness/quality/performance gates; no default-format promotion.

[Frontend program evidence](../../../../benchmarks/baselines/nvidia_lhs_jit_program_20261005/README.md).



## ROCM-INGEST-RECIPROCAL-2026-10-05: exact native candidate normalization

Owner ROCM-NVFP4-INGEST-1; sibling ROCM-MXFP4-W4A8-1; sync ROCM-INGEST-RECIPROCAL-2026-10-05.
The native gfx1201 converter replaces FP64 candidate normalization by power-of-two division with multiplication by the exact reciprocal. Both factors are normal f64 powers of two; reduction order, midpoint rules, candidate search and tie-breaking are preserved. No Graph/Schedule/Tile, ABI, diagnostic, dtype or format policy changes.
Not applicable to x86 physical execution: only the gfx1201 native converter changes. Shared IR/ABI/registries and AVX-512 materialization are unchanged. x86 ingest/performance parity requires its own implementation and exact-device proof.
FP8, MXFP8 and MXFP4 remain independent correctness/quality/performance gates; no selector/default promotion.

[Paired converter packet](../../../../benchmarks/baselines/rocm_ingest_reciprocal_20261005/README.md).


## ROCM-INGEST-JIT-PROGRAM-2026-10-05: ordinary composed frontend execution

Owner ROCM-NVFP4-INGEST-1; sibling ROCM-MXFP4-W4A8-1; sync ROCM-INGEST-JIT-PROGRAM-2026-10-05.
Ordinary Python @jit now traces the named conversion/storage/scaled-matmul chain without eager arithmetic. Catalog inference supplies the BF16 MxN result. The complete typed Graph is verified before native Graph/Schedule/Tile/Target/LLVM stage packaging; SSA, numerical policy, argument roles and private buffer lifetime remain checked. Common runtime execution and fresh-process serialized replay retain all three native packages.
The contract is static and primal: M>64, N16/K64, gfx1201 packed folded storage. Unsupported argument effect/layout/sharding/model and function metadata require an explicit native contract. General AD, dynamic/layout envelopes and model-quality acceptance remain follow-up required. FP8, MXFP8 and MXFP4 remain independent evaluation gates; no default or general uint8 promotion.
Not applicable to x86 physical execution: the program contains gfx1201 HSACO and gfx12 packed storage. Shared Graph/catalog/runtime contracts are assessed; x86 needs its own lowering and numerical/lifetime evidence.

[Frontend native program packet](../../../../benchmarks/baselines/rocm_ingest_jit_program_20261005/README.md).


## ROCM-INGEST-PORTABLE-2026-10-05: portable resident native program

Owner ROCM-NVFP4-INGEST-1; sibling ROCM-MXFP4-W4A8-1; sync ROCM-INGEST-PORTABLE-2026-10-05.
Versioned JSON retains each native stage's Graph/Schedule/Tile/Target IR, HSACO and checked descriptor. Restore validates stage order, shape, semantic policy and ownership before GPU allocation; fresh-process replay needs no compiler. Nested metadata has independent ownership. Content digests check integrity, not origin authentication.
Not applicable to x86 physical execution: images and packed storage are gfx1201-specific. Shared serialization/descriptor contracts are assessed; x86 needs its own native lowering and numerical/lifetime evidence.
Ordinary composed JIT, general frontend/AD, dynamic/layout envelopes and model-quality acceptance remain follow-up required. FP8, MXFP8 and MXFP4 remain independent evaluation gates; no selector/default or general uint8 promotion.

[Portable resident packet](../../../../benchmarks/baselines/rocm_ingest_portable_20261005/README.md).

## ROCM-INGEST-RESIDENT-2026-10-05: owned converter/storage/matmul chain

Owner ROCM-NVFP4-INGEST-1; sibling ROCM-MXFP4-W4A8-1; sync ROCM-INGEST-RESIDENT-2026-10-05.
Not applicable to x86 physical execution: this program uses gfx1201 HSACO, RDNA4 WMMA and HIP ownership. x86 needs its own packed consumer and allocation/lifetime contract plus exact-device proof; shared ABI/ancestry changes are assessed without execution parity.
Shape-only consumer packaging preserves typed Graph/Schedule/Tile/native ownership without fabricated host weight hashes. Host-payload ancestry/content checks remain enforced per producer.
Composed JIT/portable program/general frontend-AD/dynamic-layout integration and model quality remain follow-up required. Matched-source FP8, MXFP8 and MXFP4 controls pass arithmetic checks; ingested folded output error is 15.177% relative RMS. No default/dtype/selector promotion.

[Resident native packet](../../../../benchmarks/baselines/rocm_ingest_resident_20261005/README.md).



## ROCM-INGEST-STORAGE-2026-10-05: lossless compiler storage bridge

Owner ROCM-NVFP4-INGEST-1; sync ROCM-INGEST-STORAGE-2026-10-05.
Follow-up required for x86 physical storage/conversion lowering and exact-device proof. Shared two-result typing, catalog registration and checked runtime are assessed; gfx1201 execution does not establish x86 parity.
The named checkpoint-to-fragment byte operation adds no quantization. General uint8 stays planned/gated and sibling capabilities explicitly remain unsupported.
Resident converter/bridge/consumer lifetime, combined timing and model quality remain follow-up required. FP8, MXFP8 and MXFP4 remain independent mandatory correctness/quality/performance gates; no default promotion.

[Storage bridge packet](../../../../benchmarks/baselines/rocm_ingest_storage_bridge_20261005/README.md).



## ROCM-INGEST-RUNTIME-2026-10-05: canonical JIT conversion

Owner ROCM-NVFP4-INGEST-1; sync ROCM-INGEST-RUNTIME-2026-10-05.
Follow-up required for x86 conversion implementation/exact-device proof. Shared literal-attribute capture, multi-result frontend typing and descriptor runtime are assessed; no gfx1201 numerical/performance parity is inferred.
The exact gfx1201 manifest/capability describes only the named static checkpoint operation; general uint8 remains planned/gated and sibling conversion states remain unsupported.
FP8, MXFP8 and MXFP4 remain mandatory independent correctness/quality/performance gates; no default promotion.

[Canonical JIT/runtime packet](../../../../benchmarks/baselines/rocm_ingest_runtime_20261005/README.md).



## ROCM-CHECKPOINT-NATIVE-INGEST-2026-10-05: native pinned conversion

Owner ROCM-NVFP4-INGEST-1; sync ROCM-CHECKPOINT-NATIVE-INGEST-2026-10-05.
Follow-up required for x86 conversion implementation/exact-device proof. Shared Graph byte spelling is ui8 while uint8 remains planned/gated; the named checkpoint operation explicitly has no sibling execution capability. This gfx1201 packet does not prove x86 numerical or performance parity.
FP8, MXFP8 and MXFP4 remain mandatory independent correctness/quality/performance gates; no default promotion.

[Checkpoint native conversion packet](../../../../benchmarks/baselines/rocm_checkpoint_native_ingest_20261005/README.md).



## ROCM-GRAPH-INGEST-2026-10-05: semantic conversion ownership

Owner ROCM-NVFP4-INGEST-1; sync ROCM-GRAPH-INGEST-2026-10-05.
Follow-up required for x86 semantic registration/AD/conformance and checked conversion ABI assessment; the physical converter is exact-gfx1201 only. No sibling execution parity is inferred.
The shared three-result Graph contract retains explicit lossy policy and projection globals; Schedule replay binds policy, layout and private output ownership.
FP8, MXFP8 and MXFP4 remain mandatory independent evaluation gates.

[Graph ownership checkpoint](../../../../benchmarks/baselines/rocm_graph_ingest_20261003/README.md).



## ROCM-NATIVE-INGEST-LEAF-2026-10-03: native joint-SSE conversion leaf

Owner ROCM-NVFP4-INGEST-1; sync ROCM-NATIVE-INGEST-LEAF-2026-10-03.
Not applicable to x86 execution: this physical converter is exact-gfx1201 only. The future target-neutral loss/scale/boundary contract needs sibling assessment during Graph/Schedule/Tile integration. No x86 conversion or numerical/performance parity is inferred.
FP8, MXFP8 and MXFP4 remain independent mandatory evaluation gates.

[Native ingest leaf packet](../../../../benchmarks/baselines/rocm_native_ingest_20261003/README.md).


## ROCM-PACKED-NATIVE-2026-10-03: compiler-owned packed MXFP4

Owner ROCM-MXFP4-W4A8-1; sibling ROCM-NVFP4-INGEST-1. Sync ROCM-PACKED-NATIVE-2026-10-03.
Not applicable to x86 physical code generation: this materializer is gated to gfx1201. Shared ROCm runtime admission validates static image geometry and expanded memref ABI; x86 requires its own packing/scale/producer and exact-device proof. No sibling parity is inferred.
FP8, MXFP8 and MXFP4 remain mandatory independent evaluation gates before final/default decisions.

[Native packed packet](../../../../benchmarks/baselines/rocm_packed_native_20261003/README.md).


## ROCM-CHECKPOINT-FORMAT-GATE-2026-10-03: pinned format evaluation

Owner ROCM-NVFP4-INGEST-1; sync ROCM-CHECKPOINT-FORMAT-GATE-2026-10-03.
Not applicable to x86 physical execution: this recorder selects exact gfx1201 packages and the pinned ROCm gate/up consumer. Shared benchmark helpers now accept actual source arrays and bounded FP4 batches with layout-preserving scale-plane materialization. x86 needs its own format/quantization/geometry and exact-device comparison before any strategy selection; no sibling parity follows.
No format default is promoted. The folded MXFP4 arm has expanded E4M3 physical weights and a named legacy zero-block scale policy; it is not packed native compiler closure.

[Format packet](../../../../benchmarks/baselines/rocm_checkpoint_format_gate_20261003/README.md).


## NVIDIA-LAYERNORM-RHS-2026-10-03: second normalization producer

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-LAYERNORM-RHS-2026-10-03.
Follow-up required for x86 normalization RHS physical consumer parity. Shared JIT composition now admits LayerNorm and the portable normalization manifest binds kind/epsilon/shape. This new package envelope is exact sm_120 only; no x86 execution claim follows.
Affine/dynamic/general producer and AD integration remain open. FP8, MXFP8 and MXFP4 are mandatory correctness/performance gates before final/default strategy selection.

[LayerNorm RHS packet](../../../../benchmarks/baselines/nvidia_layernorm_rhs_20261003/README.md).


## NVIDIA-RHS-JIT-DISPATCH-2026-10-03: ordinary calls and portable execution

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-RHS-JIT-DISPATCH-2026-10-03.
Follow-up required for x86 composed producer execution. Shared runtime executor results now carry component receipts and stream ownership; existing rows retain their behavior. The new physical package program is CUDA sm_120 only. No x86 exact-device parity is claimed.
FP8, MXFP8 and MXFP4 remain mandatory correctness/performance gates before a final or default strategy decision.

[Runtime packet](../../../../benchmarks/baselines/nvidia_rhs_jit_dispatch_20261003/README.md).


## NVIDIA-RHS-JIT-2026-10-03: traced producer graph integration

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-RHS-JIT-2026-10-03.
Not applicable to this backend's execution: the explicit JIT API requires exact nvidia_sm120 and uses CUDA checked packages. Shared frontend tracing remains unchanged. Follow-up required for an architecture-owned composed producer API and exact-device proof. FP8, MXFP8 and MXFP4 remain mandatory before any default strategy decision.

[Frontend packet](../../../../benchmarks/baselines/nvidia_row_major_b_schedule_20261003/README.md).


## NVIDIA-ROW-MAJOR-B-SCHEDULE-2026-10-03: checked RHS storage selection

Owner W1.1; sync NVIDIA-ROW-MAJOR-B-SCHEDULE-2026-10-03.
Follow-up required for x86 physical producer parity. Shared Schedule selection/replay and checked static RMSNorm RHS composition now represent the SM120 half row-major RHS envelope; explicit requests outside it are refused. Existing x86 profiles retain their default layouts. No sibling execution or performance claim follows from CUDA proof. FP8, MXFP8 and MXFP4 are required evaluation gates before any strategy/default promotion.

[Checked package packet](../../../../benchmarks/baselines/nvidia_row_major_b_schedule_20261003/README.md).


## NVIDIA-ROW-MAJOR-B-CORE-2026-10-03: RHS tensor storage materialization

Owner W1.1; sync NVIDIA-ROW-MAJOR-B-CORE-2026-10-03.
Not applicable to AVX-512 physical lowering: existing shared view/transpose spelling is unchanged; only NVIDIA register materialization changes. CPU RHS tensor storage must be proved through its own package/view consumers, not inferred from this CUDA gather.

[Physical loader packet](../../../../benchmarks/baselines/nvidia_row_major_b_core_20261003/README.md).


## NVIDIA-BROADCAST-CHECKPOINT-PACKAGE-2026-10-03: checked saved-state integration

Owner E2E-REAL-6 / AD-HIGHER-1; sync NVIDIA-BROADCAST-CHECKPOINT-PACKAGE-2026-10-03.
Follow-up required: shared Graph/AD bias semantics remain available, but the new checked package ABI and private saved state are CUDA-owned and admit only SM120. No AVX-512 physical consumer is added. CPU saved-state allocation, deterministic bias reduction and execution proof require a separate native consumer; NVIDIA timings do not establish CPU parity.

[Package and public JIT packet](../../../../benchmarks/baselines/nvidia_broadcast_checkpoint_package_20261003/README.md).


## NVIDIA-BROADCAST-CHECKPOINT-CORE-2026-10-03: physical bias derivative

Owner E2E-REAL-6 / AD-HIGHER-1; sync NVIDIA-BROADCAST-CHECKPOINT-CORE-2026-10-03.
Follow-up required: shared checkpoint Graph/AD verification preserves broadcast bias shape and cotangent, and Tile validates the saved bias-gradient pointer. The native checkpoint recipe remains SM120-only; no AVX-512 converter, package or execution capability is added. Assess native CPU reduction and saved-state ABI separately; RTX 5070 arithmetic proof does not establish CPU parity.

[Native core packet](../../../../benchmarks/baselines/nvidia_broadcast_checkpoint_core_20261003/README.md).


## ROCM-NVFP4-INGEST-1-QWEN3-GATE-UP-2026-10-03: real merged source proof

Owner ROCM-NVFP4-INGEST-1; sync ROCM-NVFP4-INGEST-1-QWEN3-GATE-UP-2026-10-03.
Not applicable to AVX-512 physical execution: gfx1201-only checkpoint recording and ROCm fixture changes add no CPU converter or ABI. Follow-up required for architecture-owned checkpoint ingest/quality and device-versus-host timing evidence. The host checkpoint preprocessing implemented here is not an x86 compiler conversion consumer or physical parity proof.

[Packet](../../../../benchmarks/baselines/rocm_nvfp4_gate_up_20261003/README.md).


## ROCM-MXFP8-LDS-2026-10-03: native wide-grid schedule and guarded image reuse

Owner ROCM-FP8-BLOCKSCALE-1; sibling ROCM-MXFP4-W4A8-1; sync ROCM-MXFP8-LDS-2026-10-03.
Follow-up required for an AVX-512 E8M0 consumer, buffer ABI and matched three-format evaluation. Shared Schedule verification recognizes gfx1201-specific LDS profiles; HIP runtime/image changes are not a CPU implementation. No x86 native lowering or execution capability is added. AMD device proof and schedules do not establish CPU parity.

[Exact-device packet](../../../../benchmarks/baselines/rocm_mxfp8_lds_20261003/README.md).


## ROCM-THREE-FORMATS-2026-10-03: required format evaluation and partial LDS copies

Owner ROCM-FP8-BLOCKSCALE-1 and ROCM-MXFP4-W4A8-1; sync ROCM-THREE-FORMATS-2026-10-03.
Not applicable to AVX-512 physical execution: the repair is confined to the ROCm FP8/folded LDS copy generator and the recorder binds gfx1201-only packages. No shared dialect, ABI, runtime or capability contract changes. The benchmark protocol now separates source quantization, folding approximation and native arithmetic error plus device/E2E time. Follow-up required for a matched AVX-512 three-format evaluation on its owning hardware; RX 9070 XT results do not establish sibling parity.

[Exact-device packet](../../../../benchmarks/baselines/rocm_three_formats_20261003/README.md).



## ROCM-MXFP8-EXPONENT-SCALE-2026-10-03: standard E8M0 scale consumer

Owner ROCM-FP8-BLOCKSCALE-1; sync ROCM-MXFP8-EXPONENT-SCALE-2026-10-03.
Follow-up required for a CPU E8M0 consumer: shared Tile wording permits
native scaling equivalent to the f64 reference with one f32 rounding.
No x86 physical schedule, lowering or ABI changed. Any future CPU consumer
must prove its own IEEE rounding, subnormal and NaN behavior; ROCm LLVM ldexp
timings and RX 9070 XT evidence do not establish AVX-512 parity.

[Exact-device A/B packet](../../../../benchmarks/baselines/rocm_mxfp8_exponent_scale_20261003/README.md).


## ROCM-MXFP8-PACKAGE-2026-10-03: checked runtime and image identity

Owner ROCM-FP8-BLOCKSCALE-1; sync ROCM-MXFP8-PACKAGE-2026-10-03.
Not applicable to x86 physical execution: the MXFP8 package and image
identity changes are gfx1201-specific and add no CPU ABI or Schedule route.
Shared runtime.py edits are confined to ROCm registration/submission.
Follow-up required for an architecture-owned CPU E8M0 consumer and package
before claiming MXFP8 execution; AMD GPU results do not establish CPU parity.

[Checked package packet](../../../../benchmarks/baselines/rocm_mxfp8_checked_package_20261003/README.md).


## ROCM-MXFP8-SCHEDULE-2026-10-03: native compiler integration

Owner ROCM-FP8-BLOCKSCALE-1; sync ROCM-MXFP8-SCHEDULE-2026-10-03.
Follow-up required: shared Schedule/Tile verifiers now recognize named
gfx1201 MXFP8 K32/E8M0 contracts, selected only by the ROCm/gfx1201 rule.
There is no AVX-512 consumer or CPU package proof for this contract. Define
and validate a native CPU consumer or explicit target refusal separately;
gfx1201 and sm_120 results do not establish Zen 5 parity.


## ROCM-E8M0-TILE-2026-10-03: standard E8M0 consumer foundation

Owner ROCM-FP8-BLOCKSCALE-1; sync ROCM-E8M0-TILE-2026-10-03.
Follow-up required: the shared Tile fragment scale operation now admits raw
E8M0 bytes under an explicit format and states its rounding order. x86 has no
fragment consumer or AVX-512 native package proved for this extension.
The ROCm implementation and device proof do not establish CPU parity. Assess
a native consumer or explicit target refusal before claiming execution.


## ROCM-FOLDED-RETUNES-2026-10-02: gfx1201 performance experiment assessment

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-RETUNES-2026-10-02.
Not applicable: AVX-512 has no affected retained IR, memory ABI, or execution route.
ROCm fragment/LDS/prefetch/C-transpose changes are revision-bound experimental
patches, removed from active source. Exact gfx1201 numerical/timing evidence
does not establish x86 parity. Proposed persistent tile scheduling still
needs an explicit verified contract and owning-target validation.
[ROCm packet](../../../../benchmarks/baselines/rocm_folded_c_lds_transpose_20261002/README.md).


## `NVIDIA-NVFP4-SCHEDULE-2026-09`: sibling assessment

Owner E2E-REAL-6; sync `NVIDIA-NVFP4-SCHEDULE-2026-09`.
Follow-up required: Graph IR now registers and prints NVFP4 scaled matmul with
a named NVIDIA block-scale contract. x86 has no physical NVFP4 storage,
Schedule/Tile mapping, or AVX-512 execution path for this format; ensure an
explicit target refusal or design a distinct CPU representation. No Zen 5
execution evidence is implied by sm_120 results.

## `E2E-REAL-6-GFX1201-BF16-NORM-MATMUL-2026-09`: sibling assessment

Owner E2E-REAL-6; sync `E2E-REAL-6-GFX1201-BF16-NORM-MATMUL-2026-09`.
Not applicable to x86: the new bf16 RMSNorm route uses gfx1201 workgroup and HIP ABI contracts. No x86 Schedule, AVX-512 runtime ABI, or Zen 5 execution claim changed; x86 execution remains not applicable to this architecture-scoped HIP ABI.

## `E2E-REAL-6-GFX1201-NORM-MATMUL-2026-09`: sibling assessment

Owner E2E-REAL-6; sync `E2E-REAL-6-GFX1201-NORM-MATMUL-2026-09`.
Follow-up required for x86: shared tracing now preserves result shape/dtype and public `matmul(output_dtype="fp32")` carries the explicit output request into Graph IR. The paired GPU packages and physical schedules do not apply to x86, and no Zen 5 execution was performed in this slice. Existing x86 scheduled matmul support does not establish a low-precision input/fp32 output route; verify or explicitly refuse that dtype combination on the owning Zen 5 host before claiming parity. The later bounded dynamic-M extension is gfx1201-only; no x86 execution proof is implied.

## `SM120-DYNAMIC-MATMUL-EDGE-2026-09-29`: NVIDIA sibling assessment

Owner E2E-REAL-6; sync `SM120-DYNAMIC-MATMUL-EDGE-2026-09-29`.
Not applicable to x86: the referenced SM120 slice changes the NVIDIA CUDA resident PTX bridge and its device-buffer layout metadata. No shared Graph/Schedule operation, x86 ABI, CPU schedule, or x86 execution claim changed.

# x86 backend TODO

## E2E-REAL-6-ALIBI-SHAPE-2026-09-29: traced ALiBi result type

Owner E2E-REAL-6; sync E2E-REAL-6-ALIBI-SHAPE-2026-09-29.
Parity validated on Princess-Luna Zen 5: a public traced explicit-slopes ALiBi now infers f32 [H,S,S], passes the Graph verifier, reaches the native Schedule/Tile package, and launches with the NumPy bias oracle. The earlier four-shape host-wall packet remains diagnostic; this fix adds no performance claim.

## E2E-REAL-6-ROCM-MATMUL-IMAGE-2026-09-29: bounded image identity

Owner E2E-REAL-6; sync E2E-REAL-6-ROCM-MATMUL-IMAGE-2026-09-29.
Not applicable to x86 images: this change keys only gfx1151 HSACO matmul directives and adds a ROCm-specific diagnostic packet. No shared Graph IR, ABI, dtype, or AVX-512 package contract changed.

[Packet](../../../../benchmarks/baselines/gfx1151_matmul_shape_key_20260929/README.md).


## E2E-REAL-6-ALIBI-2026-09-29: explicit slopes native package

Owner E2E-REAL-6; sync E2E-REAL-6-ALIBI-2026-09-29.
The explicit f32 slopes operand now parses as Graph IR, lowers through a
content-addressed native Schedule record and a Tile ALiBi launch, and projects
the unchanged AVX-512 ABI from replayed IR. The Python Graph-owned ALiBi
constructor is retired; its frozen test oracle remains for differential proof.
Princess-Luna passed 1,088 x86 kernel, cohort, and position tests including
exact CPU numerical execution. Four diagnostic host-wall benchmark shapes
passed NumPy; no kernel-time or selector promotion follows.

[Evidence](../../../../benchmarks/baselines/x86_alibi_native_20260929/README.md).

## `CI-LLVM-EXACT-2026-09-29`: hosted compiler toolchain pin

Owner compiler foundation F0; sync `CI-LLVM-EXACT-2026-09-29`.
Hosted x86 MLIR lit coverage now uses exact LLVM/MLIR 23.1.1, matching the fleet pin. No new AVX-512 timing or route promotion follows.

[Compiler log](../../compiler/INTEGRATED_COMPILER_LOG.md).

## `COMPILER-MATH-RESIDUAL-NEXT-2026-09-29`: split residual ABI

Owners AD-RESIDUAL-EVAL-1 / EVIDENCE-PACKET-1 / W1.1.
The strengthened persistent tape contract has CUDA/HIP consumers only; no
x86 runtime or execution claim follows. The gfx1151 math packet and NVIDIA
fragment producers have no x86 physical consumer. Existing x86 native math
packages remain separate evidence.

[Evidence](../../../../benchmarks/baselines/compiler_math_residual_next_20260929/README.md).


## `COMPILER-EVIDENCE-FRAGMENT-RESIDUAL-2026-09-29`: evidence, fragments and residuals

Owners EVIDENCE-PACKET-1 / W1.1 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
The x86 math package code remains on its existing native path; the new gfx1151 `sum` package has no x86 consumer. Public coupled residual tracing passes host-free Graph checks, while CUDA/HIP tape execution does not establish an x86 backend lane. The NVIDIA MMA change has no x86 physical consumer.
No selector or performance promotion.

[Evidence](../../../../benchmarks/baselines/compiler_evidence_fragment_residual_20260929/README.md).

## `FRONTEND-RESIDUAL-FRAGMENT-2026-09-28`: traced residual and typed-loop proof

Owners FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / W1.1.
Shared tensor arithmetic tracing and strict public persistent-tape capture
are covered by WSL frontend regressions. The persistent device-tape API has
CUDA/HIP consumers only; no x86 residual-execution or timing claim follows.
The NVIDIA fragment ABI is not applicable.
No selector or performance promotion.

[Evidence](../../../../benchmarks/baselines/frontend_residual_fragments_20260928/README.md).

## `EVIDENCE-MATH-PACKAGES-2026-09-28`: serialized x86 consumers

Owner EVIDENCE-PACKET-1; sync `EVIDENCE-MATH-PACKAGES-2026-09-28`.
Seven physical-math f32 rows now compile Graph → Schedule → Tile → Target,
reload a serialized native image/descriptor, and bind each launch receipt to
that package. Princess-Luna: 16 focused tests passed and 31 samples per row
passed independent NumPy checks. Host-wrapper timing remains diagnostic.
No promotion eligibility is granted.

[Evidence](../../../../benchmarks/baselines/evidence_math_packages_20260928/README.md).

## `COMPILER-NEXT-SLICES-2026-09-28`: implementation and exact-device loops

Owner E2E-REAL-6; shared synchronization key `COMPILER-NEXT-SLICES-2026-09-28`.

Batched Cholesky and triangular solve now pass matching rank-2/rank-3
Graph verification and native Schedule/Tile admission. The Python batched
constructor is retired. Princess-Luna passed 1,112 differential/breadth/op
registry checks, including independent NumPy comparisons, plus both affected
lit fixtures. Warm batched packages cost 0.88–0.96 ms with zero compiler
subprocesses; cold 59.18–59.69 ms. ALiBi's explicit slopes operand remains open.
Shared Graph changes: ROCm/NVIDIA/Apple follow-up required for their rank-3
physical consumers; these x86 results confer no sibling execution support.
ROCm attention cache changes are not applicable to x86 code generation.

[Evidence packet](../../../../benchmarks/baselines/compiler_next_slices_20260928/README.md).

## `E2E-REAL-6-x86-kernel-2026-09-28`: x86 elementwise / cohort-2 / breadth lower through a native Schedule contract; x86 package compile cache

Owner E2E-REAL-6 (log entry of the same date). Branch `codex/x86-batch3-dedup` (based on merged #875).

- **What moved.** `package_elementwise`, `package_cohort2` and
  `x86_breadth.package_graph_breadth` (and `supports_elementwise` /
  `supports_cohort2` / `supports_graph_breadth`, hence `supports_native_package`)
  admit through `scheduled_kernel.supports_scheduled_kernel(target="x86")` and
  hand `lower_scheduled_kernel` straight to `package_scheduled_kernel`, which
  projects the descriptor from the replayed Tile IR contract
  (`native_x86_kernel.project`). Native owner:
  `src/compiler/programming_model/lib/NativeX86Kernel.h` (table of 69 ops,
  opt-in by `tessera.launch_bindings`), `NativeAbsolute.h` for
  absolute/floor/ceil/trunc/cumsum, `schedule.norm` for the norms (Zen 5 admitted in
  `getSemanticKernelSchedule` and the `NormOp` verifier). 45 unique catalog spellings
  were registered as Graph ODS ops first (the native compiler could not parse
  them). The retired constructors are the oracle `tests/_support/x86_kernel_baseline.py`.
- **Envelope.** Elementwise: all 71 spellings + `where`, any positive static
  rank — carried in full (dashboard: `gap` -> `generic`). Cohort-2: all but
  ALiBi. At this historical slice, breadth still excluded rank-3
  cholesky/tri_solve; the later COMPILER-NEXT-SLICES slice above closes it.
  AVX-512 image only, as before (the base image refuses these families on both routes).
- **Historical gap at this slice.** ALiBi (`_alibi_contract`, retained): the Graph operand
  list is not decodable by position and ODS `tessera.alibi` has no slopes
  operand. Batched linalg was retained at this point because ODS
  cholesky/tri_solve were rank-2 only; the later slice above closes that gap.
- **Refused on purpose (15, pinned in `test_x86_kernel_differential.py`).**
  Unknown keywords, comparison `signedness`, integer `keepdims`, flattened
  rank >= 2 scans, norm `numeric_policy` / non-last `axis`, upper cholesky,
  `trans` / `unit_diag` tri_solve, zero huber `delta`, rank-1 rope, flattened
  keepdims argmax over rank >= 2, repeated operands. **Corrected:** flattened
  argmax over rank >= 2 now describes its real operand (the retired descriptor
  was refused by the runtime); `epsilon=` on a norm is honoured.
- **Package cache.** `x86_compile_cache`: every `tessera-opt` run keyed on
  (compiler SHA-256 via `rocm_native._tool_digest`, pass option, exact source
  text), the `--version` probe on the compiler digest, the shared object on its
  stat signature; failures uncached; descriptors/replays rebuilt every call.
  Princess-Luna, corrected cold-cache package wall time: compiled cold
  53.65-82.10 ms, warm 0.29-0.95 ms with zero compiler subprocesses;
  retired cold 25.44-26.86 ms except absolute at 82.37 ms (`benchmarks/baselines/x86_package_cache_20260928/`).
- **Proof.** On the deduplicated Princess-Luna Zen 5 checkout, 1,049
  differential cases passed, including bitwise native-image execution for two
  seeds per admitted envelope; 122 focused cache, cohort, breadth and #875
  unary regression tests passed. Both new lit fixtures passed with the freshly
  built full Graph compiler. Broader x86 suite and other-host proof remain to
  be refreshed for this branch.
- **Sibling outcomes.** ROCm: follow-up required (the gfx1151 elementwise and
  cohort constructors can now target the registered Graph ops; see the ROCm
  queue). NVIDIA: follow-up required (not evaluated on sm_120). Apple: follow-up required for a fresh Mac registry sweep; no Apple
  route changed.

## `E2E-REAL-6-GFX1151-PAGED-2026-09-28`: sibling outcome — not applicable

The bounded gfx1151 paged-KV physical read changes no x86 Schedule, native
image, ABI or runtime. Cohort, breadth and elementwise migration remain open.

## `E2E-REAL-6-APPLE-X86-2026-09-28`: trunc moves to native Schedule/Tile — landing

Owner E2E-REAL-6; cross-backend sync key
`E2E-REAL-6-APPLE-X86-2026-09-28`. Static same-shape f32 `tessera.trunc`
now has its existing public op declared and verified in ODS. The Zen 5
packager replays the native Graph→Schedule→Tile contract and projects its
numeric policy, shape and bindings; it no longer emits this family from the
Python Tile constructor. Princess-Luna WSL passed 47 focused tests, including
three exact-CPU native image launches with bitwise exceptional-value checks.
The [timing packet](../../../../benchmarks/baselines/e2e_real6_trunc_20260928/README.md)
records ~99–105 ms package calls and ~718–730 µs native launch medians, so
there is no performance promotion. Cohort, breadth and the other elementwise
routes remain open. The image still calls the prepackaged AVX-512 kernel; an
LLVM-generated body and lower-cost launch ABI remain separate work. The shared
Apple Graph division pass and f32 rope status ABI do not alter x86 lowering or
execution.

## `GFX1201-W8A8-M200-SHORTK-2026-09-28`: sibling outcome — not applicable

The bounded gfx1201 FP8 W8A8 LDS panel changes no x86 Schedule, Target IR,
native image, numerical policy or runtime ABI. The GPU timing is not Zen 5
evidence.

## `GFX1201-W8A8-RAGGED97-2026-09-28`: sibling outcome — not applicable

The bounded native Schedule rule selects a gfx1201 FP8 W8A8 LDS panel.
x86 has no ROCm WMMA/LDS consumer for that physical contract, and its
Schedule, Target IR and native ABI are unchanged. No Zen 5 performance claim
follows from the Tajasarus packet.

## `E2E-REAL-6-SM120-SOFTMAX-SAFE-2026-09-28`: sibling outcome — parity unchanged

The shared scheduled-kernel admission adds only `nvidia_sm120`.
The existing x86 `softmax_safe` Schedule/Tile and Zen 5 rows remain the
authority for x86; no x86 ABI, selector or numerical policy changed.
Super-Bear's RTX 5070 passed 14 focused device softmax rows.

## `CI-LIT-EBM-CLIFFORD-2026-09-28`: hosted lit lane covers the EBM / Clifford fixtures — sibling outcome — not applicable

Owner: CI toolchain lanes (PR #874, follow-up to #873 item 1). The hosted `lit` lane now configures `TESSERA_BUILD_{EBM,CLIFFORD}_BACKEND=ON`, so the six fixtures that `REQUIRES: tessera-ebm` / `tessera-clifford` run there and the fleet-union gate passes on one lane: dispatched run 36418280808, LLVM/MLIR 23.1.2 under the CI 23.1.x tolerance (fleet pin 23.1.1), 533/533 passed, `uncovered: []`. Every one of the six already passed on every fleet box, which configures both backends ON; this adds hosted-runner coverage and makes no device claim. None of the six fixtures lowers to x86 Target IR; `tessera_x86` fixture coverage on the hosted lane is unchanged, and the lane still builds the x86 backend as before.

## `E2E-REAL-6-x86-unary-2026-09-28`: x86 softmax / reduction admit and package through native Schedule/Tile

Owner E2E-REAL-6 (x86 unary family; log entry of the same date). Branch
`claude/foundation-batch-2-e2e-x86-unary` (umbrella `claude/foundation-batch-2`).

- **What moved.** `x86_native.supports_softmax` / `supports_reduction` (and so
  `supports_native_package`) now admit through
  `scheduled_kernel.supports_scheduled_kernel(target="x86")`, not the
  Graph-owned `_softmax_contract` / `_reduction_contract`.
  `package_softmax` / `package_reduction` hand `lower_scheduled_kernel(...,
  architecture=zen5-avx512 | x86_64_base)` straight to
  `package_scheduled_kernel`. The contracts and the `emit_softmax_tile_ir` /
  `emit_reduce_tile_ir` constructors left production; they are frozen with the
  pre-2026-09-08 Graph-owned packagers in `tests/_support/x86_unary_baseline.py`,
  the declared oracle Decision #31(a) allows.
- **Envelope, before and after.** Retired: f32 in / f32 out; `softmax` and
  `softmax_safe`, last axis, shape-preserving; `sum` / `mean` / `max` / `amax`,
  last axis (either spelling), keepdims true/false, f32 output; any positive
  static rank; both images. Compiled: the same set. `softmax_safe` was the gap
  (the scheduled contract refused it since 2026-09-08 while the Graph contract
  still selected it for native packaging); it is now admitted for x86 through
  the gfx1151 canonicalization. Refused on purpose, each pinned: an integer
  `keepdims` (was coerced with `bool`), a non-serial reduction `schedule` hint and
  a `schedule` hint on softmax (both ignored before).
- **Carried from IR.** The reduction descriptor now carries `nan_mode` read from
  the replayed Tile op and fails closed on anything but `propagate` (both reduce
  kernels propagate NaN; #21a/#32).
- **Image identity (the shape-free-key assessment).** x86 has no compile to
  cache: the image payload is the prebuilt shared object, identical for every
  shape. But `image_digest` binds the Target IR digest, which on the scheduled
  route carries the launch constants and Graph symbol, and the runtime loaded one
  copy per digest. Measured on Princess-Luna
  (`benchmarks/x86/measure_x86_unary_route_cost.py`, 8 shapes per family): the
  retired route had 1 digest, the compiled route 8, and 16 copies of the
  382 KiB object were loaded; the first launch of each new shape paid ~0.4 ms.
  `runtime._load_x86_native_image` now resolves a digest miss through an
  architecture + payload-sha256 map, so the same run loads **one** object (first
  launch 2.23-2.25 ms vs 1.98-2.03 ms retired, warm 0.78-0.85 ms on both; runtime
  claim, Princess-Luna). A shape-free *package* cache was not added: the
  compiled route costs 96-105 ms per package call vs 29-37 ms retired (compile
  cost, Princess-Luna), all of it lowering + replay subprocesses, and it has been
  the production route since 2026-09-08 — a follow-up, not this cut.
- **Package-cache follow-up in progress (2026-09-28).** The direct x86 unary
  packagers now memoize a completed native package for an exact canonical Graph
  program, pipeline and architecture, keyed also by the compiler and shared
  image file identities. A hit copies the verified package; a miss still runs
  Graph → Schedule → Tile, ancestry replay and Target lowering. The 64-entry
  bound avoids unbounded package retention. This covers repeated calls for the
  *same* shape and symbol. The driver's scheduled unary packager now also
  caches an exact verified Schedule/Tile artifact and pipeline, so a repeated
  driver call skips Target lowering and replay; Graph → Schedule → Tile still
  runs in the driver before that lookup. A new shape still pays its first
  compile. Princess-Luna passed the 23 focused migration/cache tests and the
  625-row unary migration/differential suite. The
  [fresh cost packet](../../../../benchmarks/baselines/x86_unary_package_cache_20260928/README.md)
  measures first compiled packages at 100.33 ms (softmax) and 100.44 ms
  (reduction) over eight new shapes each, then exact repeat calls at 0.20 ms
  for both families. New shapes retain the roughly 100 ms compile cost; the cache
  removes it on exact direct-package repeats.
- **Proof.** Princess-Luna (Zen 5 AVX-512): `test_x86_unary_differential.py` +
  `test_x86_unary_migration.py` + `test_x86_e2e_spine.py` 662 passed / 0 skipped,
  including 298 device rows (288 bitwise retired-vs-compiled rows over every
  envelope point on both images, 8 NaN-propagation rows, 2 shared-image rows) and
  288 host-free descriptor/Tile-attribute parity rows; x86 unit subset
  (`-k x86 -m "not slow"`) 2461 passed / 1 skipped (umbrella head: 1858 / 1, the
  same `owning Zen 5 host` skip); `check-tessera-ir` 462 passed / 67 unsupported.
  Tajasarus (Zen 5 9800X3D, assertions-ON LLVM/MLIR 23.1.1 tree): the same three
  files 662 passed / 0 skipped; x86 subset 2435 passed / 27 skipped / 0 failed;
  the four unary Schedule/Tile x86 lit fixtures pass under assertions. No C++
  changed.
- **Sibling outcomes.** ROCm: not applicable (gfx1151 already migrated; the
  `softmax_safe` gate now names x86 beside gfx1151 and the ROCm test pins the
  rest). NVIDIA: follow-up still required (`softmax_safe` classified as a native
  softmax its scheduled packager refuses; needs sm_120 rows). Apple: not
  applicable (Apple GPU softmax contract unchanged; Apple CPU has no unary
  package). The payload-keyed loader is x86-only.

## `ODS-WIRE-1-4-2026-09-27`: the x86 Langevin executor consumes the Philox op; target_verify runs on the CPU JIT lane

Owner GOV-ODS-CONSUMER-1 (ODS triage WIRE slices 1 and 4). `x86_ebm_langevin_compiled` now accepts exactly `tessera.ebm.langevin_step_philox` (seed / counter from operands; `eta`/`temperature` required, `noise_scale` default `sqrt(2*eta*T)`) as `ops.ebm_langevin_step_philox` emits it; the host-noise `tessera.ebm.langevin_step` is refused there and its x86 manifest row drops to `reference` (its only credit was this Philox test). `tessera.target_verify` reaches libtessera_jit (rewritten to softmax in stage 1a). `tessera-lower-to-x86` runs the rewrite through `tessera-canonicalize` but has no Graph softmax/rope consumer of its own. **Parity validated on Princess-Luna (Zen 5 AVX-512, 2026-09-27):** `test_x86_ebm_langevin_compiled.py` (incl. the traced-op launch), `test_composite_decomposition.py`, `test_native_cpu_jit.py`.

## `ODS-WIRE-B-2026-09-28`: `tessera.cache.commit/rollback` lower through an x86 handle ABI; the ISTFT JVP builds from IR

Owner: [GOV-ODS-CONSUMER-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#gov-ods-consumer-1)
(triage rows [`cache.commit`](../../compiler/ODS_OP_CONNECTION_TRIAGE.md#tessera-cache-commit),
[`istft_jvp`](../../compiler/ODS_OP_CONNECTION_TRIAGE.md#tessera-istft-jvp)).

- **KV-cache cursor handle ABI.** `kv_cache_f32.cpp` gains
  `struct tessera_x86_kv_cache_f32_handle` (`abi_version`, keys, values,
  `max_seq`, `row_len`, `current_seq`) and
  `tessera_x86_kv_cache_{commit,rollback}_f32(handle*, i64) -> handle*`
  (truncate in place, zero the dropped rows, return the same handle; NULL and
  untouched on a rejected count). `TileToX86Pass` lowers the two SD1-3 ops to
  it (`LowerKVCacheCursorToX86`) and threads the result; the artifact-only
  `tessera_x86_kv_cache_op(kind)` bridge is unchanged. The bufferized form
  joins `x86_kv_cache_compiled`. Refusals: `X86_KV_CACHE_CURSOR_REFUSED`
  (constant negative count, compile time), `X86_KV_CACHE_HANDLE_REFUSED`
  (quantized/latent/SSM/non-f32/non-contiguous handle, run time).
- **Proof:** lit `phase2/x86_kv_cache_cursor_{abi,invalid}.mlir`;
  `tests/unit/test_x86_kv_cache_cursor.py` bit-exact against the Python
  references on Zen 5 (Princess-Luna; Tajasarus result in the log entry).
  Open: the function-boundary conversion of `!tessera.kv_cache` arguments (the
  lowering keeps the type at the boundary behind a cast); no backend-manifest
  row was added for `cache_commit`/`cache_rollback` (follow-up, with this proof).
- **ISTFT JVP:** the x86 package now takes its contract from the scheduled
  `tessera.istft_jvp`. `tessera_x86_istft_jvp_f32` has no n_fft/center/length
  parameters, so a centered, cropped or `n_fft != window` window product is now
  refused before launch (it would have overrun the cropped output buffer).


## `X86-GEMM-ALIGN-2026-09-27`: `X86-GEMM-ALIGN-1` closed — the f32 GEMM owns B's alignment

**The fix is in the kernel.** `tessera_x86_avx512_gemm_f32`
(`src/compiler/codegen/tessera_x86_backend/src/kernels/avx512_gemm_f32.cpp`, final
at `86ec9d31`) has two paths, chosen by a measured rule (`packedPathWins`):

- **Packed.** Each block of up to eight 16-column strips × 512 rows of B is copied
  into the kernel's own 64-byte-aligned panel (≤ 256 KiB, L2-resident). Eight
  accumulators run over the panel with aligned loads, and the sum continues through
  C between K blocks. This path is alignment-insensitive.
- **Direct.** The same eight-accumulator loop reads B in place.
- **Rule:** direct iff M == 1, or M ≤ 4 with B = K·N·4 bytes ≤ 1 MiB. It was measured
  on Princess-Luna with a paired TSC-witness probe over M ∈ {1..16}, B from 16 KiB to
  4 MiB and B%64 ∈ {0,16}.
  - Inside that region, direct was never slower than packed, except within the
    ≤ 6% noise of the 64×64 cells on the ctypes floor.
  - Outside it, packing wins by up to 2.6x at B%64 = 16.
- **Allocation fallback:** a failed panel allocation falls back to the direct path.

Why the kernel and not the other options:

- It covers every caller: `runtime.launch`, the matmul-family lane
  (`runtime._x86_gemm_2d`) and `TileToX86Pass`'s `func.call`.
- Staging in the launch path would have covered only `runtime.launch`.
- Declaring `alignment = 64` in the descriptor would have refused misaligned callers
  rather than fixing them.

**The strip loops are fully unrolled.** Found while measuring the rule: at `-O2`,
GCC 15 had left the S ≥ 4 loops rolled and kept the accumulators on the stack. That
made N = 64 1.4–1.8x slower than the pre-fix kernel (kernel-only harness).

**Numerics: bitwise identical to the previous kernel** on both paths and at every
alignment, because the per-element FMA order is unchanged. The checks:

- `test_gemm_f32.cpp` pins the path rule
  (`tessera_x86_avx512_gemm_f32_uses_packed_path`).
- `check_bitwise` compares against the pre-fix kernel, kept in the test as the
  declared oracle, at every 4-byte B offset. It covers both paths, K-block boundaries
  and K = 0. A mutation that restarts accumulators at each K block fails 5 cases.
- The Python tests in `test_x86_matmul_family_compiled.py` cover alignment
  independence, overlap and the path rule.
- Every probe row compares the old and new builds' outputs bit for bit.

**Overlap is enforced, not documented.** The entry point checks byte-range overlap
of C with A and B (`tessera_x86_avx512_gemm_f32_operands_overlap`).

- **On overlap:** it computes into scratch and copies out, bitwise the product of the
  inputs at entry.
- **If scratch allocation fails:** C is filled with NaN and a message goes to stderr.
- **Disjoint operands, including adjacent ones:** they take the fast path. The check
  costs nothing measurable: after/before 1.00 at 256³.

The pre-fix kernel failed all six overlap test cases, so no caller could have relied
on aliasing.

**Measured before/after** with a paired interleaved probe on the TSC witness route.
It loads both builds into one process, uses a fresh process per (shape, B%64), runs
under the timing lock, and packages the fixed build through `package_matmul` →
`runtime.launch`.

- Princess-Luna ran 17 shapes × 4 offsets × 3 processes; Tajasarus ran 7 shapes × 4
  offsets × 2.
- Evidence: `benchmarks/baselines/x86_gemm_align_20260927/`.

The alignment effect is the best process at the worst B%64 divided by the best at
the best B%64:

| Shape | Path | Princess-Luna, before → after | Tajasarus, before → after |
|---|---|---|---|
| 256³ | packed | 1.52 → 1.01 | 1.53 → 1.02 |
| 64×1024×1024 | packed | 1.68 → 1.02 | 3.34 → 1.02 |
| 1024³ | packed | 1.67 → 1.02 | — |
| 2×1024×1024 | packed | 1.67 → 1.03 | 3.32 → 1.04 |
| 256×256×4096 | packed | 1.33 → 1.01 | — |
| 2×256×256 | direct | 1.25 → 1.10 | 1.28 → 1.12 |
| 4×512×512 | direct | 1.32 → 1.43 | 1.29 → 1.36 |
| 1×1024×1024 | direct | 1.64 → 1.21 | 3.09 → 1.22 |

**No shape is slower than before at any alignment, small calls included.**

- Above 10 µs, paired after/before per process is 0.04–0.77.
- The ctypes-dominated calls sit on a ~4.5 µs floor:
  - 32³ reads 0.93–1.05; the 1.05 is one process, inside that cell's own
    before-spread.
  - 8×64×64 reads 0.87–1.03.
- 256³ is 0.42x of before when aligned and 0.28x when misaligned, on both hosts.
- 2×256×256 aligned went from 9.8 to 6.5 µs on Princess-Luna.

**Still alignment-sensitive, recorded not fixed:**

- **The direct path** (M == 1, or M ≤ 4 with B ≤ 1 MiB) has a 1.07–1.43x alignment
  effect, largest at the 1 MiB boundary. Every direct-path cell is still 0.11–0.77x
  of the pre-fix kernel at the same offset, and it is faster than packing there.
- `tessera_x86_avx512_gemm_f32_tiled` (the T1 evidence ABI) is unchanged, because its
  committed baselines measure that loop nest.
- The bf16 / f64 / u8s8 GEMMs are unchanged and their sensitivity is unmeasured.
- The path rule was measured on Princess-Luna only. Tajasarus spot checks (4 of the
  7 shapes) agree, but the crossover was not re-derived there.

**Not investigated:** a per-process level that does not follow B%64 remains. On the
packed path the spread across processes and offsets is up to 1.09x on Princess-Luna
(250³) and ≤ 1.06x on Tajasarus.

**Re-recorded AVX-512 E2E packets.** Both hosts were re-recorded twice at
`86ec9d31`, because the committed matmul row pinned the old kernel. matmul 256³
`kernel_wall`:

| Host | Before (`329fcbf6`) | Run 1 → run 2 (`86ec9d31`) |
|---|---|---|
| Princess-Luna | 731.6 µs | 307.5 → 296.4 µs |
| Tajasarus | 695.3 µs | 293.4 → 290.7 µs |

Other families against the `329fcbf6` packets:

- Princess-Luna attention read 573 / 574 µs against 541 µs (+6%). The flash-attention
  source is unchanged and does not call the GEMM, so this is recording drift, not
  investigated.
- Everything else is within 4%.

The second runs are committed; the first runs are `*_run1/` in the evidence
directory.

Not re-recorded:

- `x86_zen5_profiler_packet_20260926_princess_luna`. Its verdict is
  production/scheduled parity of byte-identical images at launch-dominated shapes,
  and it does not pin the alignment level.
- The `benchmark_x86_t1_cache_model` / `benchmark_x86_e2e_real_matmul` /
  `benchmark_x86_e2e_dtype_matmul` baselines listed below. The first times `_tiled`
  (unchanged). The committed absolute f32 GEMM latencies of the other two time the old
  kernel; their production/scheduled ratios share one image and are unaffected.

Sibling backends: not applicable (the change is x86 kernel code only).
## `E2E-REAL-6-rocm-unary-2026-09-27`: sibling outcome — follow-up required (softmax_safe admission)

ROCm moved its gfx1151 softmax/reduction packagers onto the native Schedule
contract (ROCm queue, same key). The x86 unary contract is unchanged (f32,
last-axis, keepdims as before; `test_x86_unary_migration.py` passes on the Mac
and on Princess-Luna). Same finding as NVIDIA: `x86_native.native_package_kind`
classifies `tessera.softmax_safe` as `softmax`, and the scheduled x86 contract
refuses it, so a `softmax_safe` module is selected for native packaging and then
refused. The canonicalization now exists (gfx1151-gated); admitting it for x86
needs owning-Zen-5 rows. **Closed 2026-09-28** by `E2E-REAL-6-x86-unary-2026-09-28`
(above): x86 admits `softmax_safe`, with bitwise rows on both Zen 5 hosts.
## `SMALL-CORRECTNESS-GAPS-2026-09-27`: sibling outcome — not applicable

Three fixes landed under this key (sm_120 TMA smoke, a validated lit runner for every lit suite, one declaration of the `tessera.neighbors.*` ops; [ROCm](../rocm/todo.md) and [NVIDIA](../nvidia/todo.md) queues). Not applicable here: the lit-runner validator is shared CMake and was exercised on Tajasarus (which also builds the x86 backend: its x86 fixtures are inside the `check-tessera-ir` 454-pass count) and on the Mac. No x86 code changed.

## `TILE-LATENT-DEFECTS-2026-09-27`: sibling outcome — not applicable

The linalg solver annotation passes (`tessera-linalg-mixed-precision`,
`tessera-linalg-iterative-refinement`) now select ops by identity instead of
`contains("solve")` / `contains("lu")`. No x86 pipeline runs them; the x86
linalg lane lowers Graph `cholesky`/`lu`/`tri_solve` through `TilingPass` to
the AVX-512 kernels, untouched here. x86 has no TMEM.

## `SPECTRAL-STALE-HIP-ERROR-2026-09-27`: sibling outcome — not applicable

The ROCm spectral image read HIP's per-thread, sticky last-error slot after
its launches; each device-work entry now discards errors older than the call
once, on entry ([ROCm queue](../rocm/todo.md)). Not applicable: the x86
spectral package makes no HIP/CUDA calls and has no last-error slot. The
streaming-STFT label fix changes only `target="rocm"`; the x86 label stays the
constant `zen5-avx512`, which is truthful only while the x86 streaming package
loads solely on the Zen 5 hosts — not re-verified by this change.

## `AUTOTUNE-LAUNCH-INTEGRITY-2026-09-27`: sibling outcome — not applicable

The change checks emitted CUDA/HIP launches and gives the non-registry
autotune rows (paged-KV, conv2d, ReplaySSM) route identities (NVIDIA and ROCm
queues). `x86_generic_c` makes no device launch, and x86 has no committed
corpus rows of either kind.

## `SM120-AUTOTUNE-FOLLOWUPS-2026-09-27`: sibling outcome — not applicable

This change covers NVIDIA emitted CUDA templates, the NVIDIA scalar-lane
device timers and a `gated_matmul` rule in `autotune._infer_dims`.
`x86_generic_c` has no device runtime error slot and no committed corpus
rows. The gated rule would apply to an x86 gated candidate, but none is
registered.

## `AUTOTUNE-EMITTED-IDENTITY-2026-09-27`: `x86_generic_c` carries a code identity (no committed x86 rows)

Every arbiter candidate of every tier must now carry a code identity or its
verdict misses (ROCm/NVIDIA queues, same key). `x86_generic_c` (T1) is keyed on
the guarded DYNAMIC C source `run` compiles for the workload (with its binding
layouts and `kernel_cache.cache_key`), `-O3 -march=x86-64-v4 -fPIC -shared -lm`
(one flag list, shared with `_x86_compile_fn`), and the host C compiler's
`--version` line -- no pin fixes the host C compiler (the `cpu` family pins only
LLVM/MLIR), so a clang upgrade on a Zen 5 box now misses. `x86_aocl_dlp` keeps
its library identity; the CPU `cpu_stockham` / `cpu_stencil_grad` lanes are keyed
on their checked-in `.cpp`, flags and `$CXX --version`; the native ANN CPU lane
on its MLIR program plus `libtessera_jit` by content. The committed corpus holds
no x86 rows, so nothing needed re-recording. Unchanged and still open:
`X86-GEMM-ALIGN-1` (since closed by `X86-GEMM-ALIGN-2026-09-27`).

**Cache coherence (Codex review P2 on PR #861, same key; inventory in the NVIDIA
queue).** `x86_generic_c`'s `kernel_cache` store key now folds in the C
compiler invoked and its flags, so a `TESSERA_X86_CC` change compiles fresh
instead of serving the artifact the old compiler built. `cpu_stockham` and
`cpu_stencil_grad` compile their checked-in file once per process; they are
now stamped with the identity of the bytes that compile read (checked before
and after it; an edit during the compile is a miss), not the file as it is
later, and the identity covers local headers reached by a quoted `#include`
(`StockhamRadix4.cpp`'s `../Common/FFTPlan.h` was outside it). `x86_aocl_dlp`
and `libtessera_jit` (native ANN CPU) are pinned at load, so a replaced
library after the load is a miss. Host-independent; verified on the Mac only
(no x86 rows to re-check).


**Source memo (hot-path follow-up, same key, 2026-09-27).** `x86_generic_c`'s
`kernel_cache.build` no longer re-runs the C emitter per launch:
`emit_kernel` serves a memoized source while `X86CEmitter.emit` and every
global it reaches by name (`_synthesize_fused_c`, the snippet helpers,
`_MARCH`, ...) are the same objects, and `cache_key` / the store key are
memoized per source object (NVIDIA queue for the mechanism and the Mac
numbers). Sibling outcome: host-independent, covered by the Mac tests; no x86
device claim.
## `FOUNDATION-BATCH-2-2026-09-27`: gfx1201 W8A8 CU authority, ragged-M store, MXFP4 one-row-block test — not applicable

The changes are gfx1201 W8A8 selection (`selectFp8W8A8BlockScalePanel` and
its Python oracle, now reading `rocm_target.compute_units`), the ROCm Tile
consumer's bounded fragment store (`TileToROCM.cpp`, ROCm-only), and MXFP4
recorder options. x86 schedules no `tessera.scaled_matmul` W8A8 contract
and lowers no ROCm Tile store, so nothing here changed for x86.

## `GFX1201-PERF-2026-09-27`: gfx1201 W8A8 LDS body, bf16 store, folded MXFP4 row guard — not applicable

x86 schedules no block-scaled matmul. The shared `schedule.matmul` `staging`
attribute defaults to `global` and is admitted as `lds` only for the gfx1201
W8A8 contract; no x86 schedule or digest changed.

## `GFX1201-LANES-2026-09-27` (ROCM-MXFP4-W4A8-1 folded load schedule): sibling outcome — not applicable

The gfx1201 folded MXFP4 prefill gained a Target-IR-carried load schedule
(raster, register prefetch, vector-scale epilogue, CU mode by row blocks;
[packet](../../../../benchmarks/baselines/gfx1201_mxfp4_prefill_20260927/README.md)).
Not applicable here: no x86 MXFP4 folded route exists; the change is confined to the ROCm Target dialect, TileToROCM and the gfx1201 HIP packager. No shared contract changed.

## `GFX1201-LANES-2026-09-27`: W8A8 block-scaled FP8 — not applicable

ROCM-FP8-BLOCKSCALE-1 is a gfx1201 contract (FP8 WMMA). x86 has no FP8
matmul schedule, never schedules a `tessera.scaled_matmul`, and no x86 path or
schedule digest changed.

## `NVIDIA-GLOBALTIMER-MARKER-2026-09-26`: sibling outcome — not applicable

NVIDIA's `%globaltimer` marker was validated on The-Super-Bear and given the
`nvidia_sm120` device-clock slot in `profiler_timing`. The x86 slots
(`X86_CLOCK_SLOTS`, `tsc_cycles` witnessed by `monotonic_raw_ns`) and their
witness rules are unchanged; witnesses stay intersected with each target's
own slots.

## `AUTOTUNE-TOOLCHAIN-KEY-2026-09-26`: not applicable (no committed x86 autotune rows)

Decisions #11/#12 landed host-independently (MASTER_AUDIT action item 3):
every autotune key now carries the toolchain identity, and benchmark rows carry
a derived `route`. The committed arbiter corpus holds no x86 rows. The x86 family identity is the LLVM/MLIR pin only. The one x86 Tier-3 candidate, `x86_aocl_dlp` (latent, `_ABI_WIRED=False`), now declares its identity: the loaded AOCL-DLP library's content digest and the configured entry.

## AVX-512 E2E release packets, one per Zen 5 host — 2026-09-26

Sync `AVX512-E2E-PACKETS-2026-09-26` (E2E-SPINE-3; uses `RUNTIME-LIB-OPT-1` and the
x86 TSC witness of `WSL-TIMING-ADMISSION-2026-09-26`).

- **Registry split.** The single `("x86", "x86_64_avx512")` fleet key is replaced by
  two host-pinned keys, `x86_64_avx512_strix_halo` (Princess-Luna, Ryzen AI MAX+ 395)
  and `x86_64_avx512_granite_ridge` (Tajasarus, Ryzen 7 9800X3D), each owing
  matmul / softmax / reduction / attention / linalg. `alpha_scoreboard` `luna_cpu` /
  `taj_cpu` read their own key; the "two Zen 5 lanes share one key" limit is gone.
- **Recorder** `benchmarks/e2e_spine/record_x86_avx512_packet.py` maps the hostname
  **and** CPU model (`e2e_fleet.X86_AVX512_HOSTS`, case-insensitive) to the one key that
  host may record and refuses any other host, a host without the AVX-512 image feature
  set, a dirty tree, any override environment (`TESSERA_X86_ELEMENTWISE_LIB`,
  `TESSERA_BUILD_DIR`, `TESSERA_OPT`), a library or `tessera-opt` outside the checkout's
  own `build/`, a `.so` not newer than its `runtime_library_build.json`, HEAD's commit
  time and every tracked source that builds it (the configure-time `-O2` stamp says
  nothing about a library that was not rebuilt), a timed image that does not embed the
  stamped library, and a runtime library whose `record_for_library` stamp is not
  optimized. `kernel_wall` is timed by `profiler_x86_clock.measure` / `witness_sample`
  (TSC calibrated over separate intervals, rdtscp + `CLOCK_MONOTONIC_RAW` around each
  window on one pinned CPU); a window whose witness is refused or does not re-verify
  aborts the recording. Stability uses the fixed policy
  `X86_AVX512_STABILITY_LIMIT_PCT`, not a per-row limit.
- **Validator** `e2e_fleet.validate_x86_avx512_packet` runs at seal and at every
  `validate_packet`: it parses `resources.json`, checks hostname + model against the
  architecture key, checks the environment label against the recorded kernel release,
  re-verifies every witness (`verify_witness_sample`) and recomputes agreement, re-derives
  both domains' run medians from the stored per-window samples, applies the fixed
  stability policy, re-hashes each resource fingerprint and requires every timed image
  to embed the stamped library. `discover_packets` also requires a packet to sit in the
  directory named by its target and architecture. (Review of this branch: a Tajasarus
  packet relabelled and resealed as Strix Halo used to be accepted.)
- **linalg fixture** `cholesky-f32-3x3-spd-v1` added to `benchmarks/e2e_spine/fixtures.json`
  (exact float factor; runs through `x86_breadth.package_graph_breadth`).
- **Sealed** (both at source commit `f8022572`, WSL2, each built from a fresh worktree
  with no build type so the x86 libraries are `-O2` by `RUNTIME-LIB-OPT-1`, the libraries
  force-rebuilt after the final configure; Tajasarus's own `build/` is Release,
  deliberately not mirrored so both lanes are `-O2`):
  `docs/audit/evidence/e2e_spine/x86/x86_64_avx512_strix_halo/` on Princess-Luna and
  `.../x86_64_avx512_granite_ridge/` on Tajasarus, all five families each. Medians live
  in the packets. Every witnessed window re-verifies and agreed with the raw clock
  within 1.4e-4. These replace the first recordings (at `154e7fc9`), withdrawn because
  their witnesses did not carry the calibration they were checked against.
- **Findings, not fixed here.** (1) `end_to_end` through `runtime.launch` costs
  ~0.39 ms (Tajasarus) to ~0.71 ms (Princess-Luna) per call even for a 1 µs reduction,
  so the public launch path, not the kernel, dominates every small family — owed a
  look at the x86 descriptor launch path. (2) The `-O2` `libtessera_x86_elementwise.so`
  was byte-identical on the two hosts (same GCC 15.2.0, same detected flags), so a
  per-host timing gap is not the build; it is not isolated further — the WSL kernels
  (6.18.33.1 vs 6.18.33.2) and the memory systems also differ. (3) Within one recording
  every family is stable to the 4% policy, but **across the two recordings** matmul
  256³ kernel_wall moved ~1.5× on both hosts, in opposite directions (Tajasarus
  0.68 → 1.05 ms on the same pinned CPU 15; Princess-Luna 1.07 → 0.71 ms, CPU 23 → 14),
  and attention 0.71 → 0.59 ms on Tajasarus, while softmax, reduction, cholesky and
  Princess-Luna attention stayed within ~4%. The packet's stability gate
  does not capture recording-to-recording variance; not root-caused. **One confound
  is confirmed by code read (2026-09-26):** the TSC witness pins the recording
  thread to one CPU (`profiler_x86_clock.pin_current_cpu`), and
  `avx512_flash_attn_f32.cpp` spawns `std::thread`s, which inherit that
  single-CPU mask. So on the witness route attention's threads share one CPU,
  which is not the production configuration. The witness therefore changes what
  it measures for threaded kernels. No threading was found in the GEMM kernel
  source, so the matmul shift is not explained by this.
  **`X86-WITNESS-PIN-1` fixed 2026-09-26 (`dcdaf2a9`):** calibration pins itself and
  restores the CPU set; the timed region runs unconfined; each window records its
  CPU-set size, the host CPU count and the kernel clocksource, and
  `verify_witness_sample` refuses a region that did not run on the full set (reads on
  two CPUs are accepted only under a TSC-synchronized clocksource). Both hosts
  re-recorded **twice** at `dcdaf2a9` (since superseded by the `329fcbf6` aligned
  re-recording, `X86-MATMUL-BIMODAL-1` below); those committed packets were the second runs and
  `x86_avx512_unpinned_variance_20260926` (`benchmarks/baselines/`) holds the first runs,
  the one refused attempt (softmax 4.194% > 4% stability) and the run-to-run table.
  Attention is now stable across recordings (0.993 / 1.012).
  **`X86-MATMUL-BIMODAL-1` root-caused; measurement fixed 2026-09-26 (`329fcbf6`; production
  exposure open as `X86-GEMM-ALIGN-1`, closed 2026-09-27):** the level
  is decided by **B's address modulo 64**. `tessera_x86_avx512_gemm_f32` issues one
  64-byte `_mm512_loadu_ps` of B per FMA (A is a scalar broadcast, C is stored once
  per 256 FMAs); a 64-byte load from an address that is not 64-byte aligned spans
  two cache lines. numpy guarantees only 16-byte alignment, and the recorder's
  256 KiB B sat at a heap offset that varied per process in 16-byte steps, so each
  process drew its level. Evidence (all under `flock`, probe and raw JSONL in
  `benchmarks/baselines/x86_matmul_bimodal_20260926/`): (a) **before**, 24 fresh
  processes per host with the recorder's allocation — Princess-Luna 9 at
  698–742 µs / 15 at 1074–1116 µs, Tajasarus 6 at 682–697 µs / 18 at 1040–1057 µs;
  on both, a process is fast **iff** B%64 = 0 (24/24 each). (b) **On-demand toggle**,
  one variable at a time with A and O fixed at page offset 0, three processes each:
  B at offset 0 / 64 / 4096 → fast (PL 693–740, Taj 677–696 µs); B at 16 / 32 / 48 →
  slow (PL 1080–1117, Taj 1051–1054 µs); A or O at 16 / 32 with B aligned → fast. The
  same toggle in a standalone C harness (the kernel source linked directly, no
  Python, no image load) reproduces both levels on both hosts: B at 0/64 → PL
  717.6–740.4, Taj 702.5–706.3 µs; B at 16/32/48 → PL 1021.3–1089.3, Taj
  991.4–1051.4 µs (30 processes per host, raw output with the compile command in
  `gemm_harness_{princess_luna,tajasarus}.txt`, regenerated at `70eee148` because the
  first run's output was not retained). **Ruled out:** CPU/CCD placement (the same
  CPU numbers appear at both levels in (a)); THP (B's mapping had `AnonHugePages 0`
  in every recorder-configuration process at both levels; in the harness a
  `MADV_HUGEPAGE` request that was granted — 2048 kB `AnonHugePages` — did not move
  the level either way); frequency (the harness ALU dependency-chain probe read
  4.95–5.08 GHz on PL and 5.10–5.17 GHz on Taj at both levels); threading (the kernel is single-threaded by code read, and the C harness
  reproduces it); image load address (the C harness loads no image); 4K aliasing
  between A/B/O (all three at page offset 0 is fast); data values (identical data
  gives both levels by B's offset alone). Not measured: why a line-split B load costs
  ~1.5x here (no hardware counters under WSL2). **Fix (measurement):** the recorder
  places every timed buffer of every family 64-byte aligned and records each
  buffer's address mod 64 per resource row (resource schema v3); the validator
  refuses a missing record or a non-zero offset (`X86_AVX512_BINDING_ALIGNMENT`,
  tests in `tests/unit/test_e2e_fleet.py`). **After**, 24 fresh processes per host
  through the recorder's own bindings: Princess-Luna 24/24 at 693–747 µs, Tajasarus
  24/24 at 675–696 µs. Princess-Luna's single level still spans ~7.7% across
  processes (Tajasarus ~3%); that spread is not investigated. Both packets
  re-recorded twice at `329fcbf6`; matmul `kernel_wall` run 1 → run 2: Princess-Luna
  720.0 → 731.6 µs (1.016), Tajasarus 696.6 → 695.3 µs (0.998).
  **Closed 2026-09-27 (`X86-GEMM-ALIGN-2026-09-27`, top of this file): the kernel now
  packs B into its own aligned panels; the three candidates below are kept as the record.**
  **Was open (`X86-GEMM-ALIGN-1`):** the production path still inherits the caller's
  alignment — `runtime.launch` passes contiguous numpy buffers through unchanged —
  so any caller whose B is not 64-byte aligned runs this GEMM ~1.5x slower at 256³
  (only that shape and the f32 kernel were measured). Three candidates:
  - **pack B** into an aligned panel inside the kernel;
  - **stage** misaligned operands in the x86 launch path;
  - **declare it:** the launch descriptor already carries a per-buffer `alignment`
    (`native_artifact.py` `BufferBinding.alignment`, default 1). The runtime derives
    each argument's `address_alignment` (`runtime.py` `_native_buffer_value`) and
    refuses a binding below the declared value (`E_LAUNCH_BINDING_MISMATCH`,
    `native_artifact.py` binding check). x86 descriptors leave it at 1, so declaring
    64 on B would make a misaligned production call fail closed instead of running
    slow. That changes the call contract for every existing caller.

  Pack and stage need their own cross-shape measurement (packing is not free at
  small M). **Other timers exposed to the same per-process lottery on Linux** (their
  absolute numbers; not aligned here, because doing so changes what their committed
  baselines measure and needs a re-recording on both hosts):
  - `benchmarks/x86/benchmark_x86_t1_cache_model.py` — f32 `_tiled` GEMM, A/B from
    `np.ascontiguousarray` (~line 176).
  - `benchmarks/x86/benchmark_x86_e2e_real_matmul.py` — f32 GEMM (~line 184).
    Production and scheduled rows share one A/B, so their ratio shares the draw; the
    absolute latencies do not escape it.
  - `benchmarks/x86/benchmark_x86_e2e_dtype_matmul.py` — the bf16, u8s8 and f64 GEMMs.
    Their alignment sensitivity is unmeasured. **New observation, not investigated:** in the
  re-recording, Princess-Luna reduction `kernel_wall` moved 1.17 → 0.73 µs between
  the two runs (0.62x; each run stable within itself), while the `dcdaf2a9`
  recordings read 0.76 / 0.75 µs; attention read 541 µs (PL) / 520 µs (Taj) against
  625 / 708 µs at `dcdaf2a9`, an unisolated change (the only recorder change is the
  aligned placement). Also owed: `record_x86_base_packet.py` pins its whole
  timing to one CPU the same way and should get the same fix before its threaded rows
  are trusted.
  **Pre-PR review (2026-09-26), open:** `validate_x86_avx512_packet` re-derives
  witnesses, medians, stability and the environment label, but only *compares*
  the host/model, library path, source commit, toolchain fingerprint and the
  library digest — a resealed forgery of those passes, since the packet digest
  is unkeyed. A packet under an unregistered key (e.g. the retired
  `x86_64_avx512`) seals without the AVX-512 checks, though no registration
  credits it. The recorder's freshness check is mtime-based and covers only
  the x86 backend sources and the optimization cmake module (`tessera-opt` is
  checked by path, not freshness). (4) Under WSL2 the raw clock is
  itself TSC-derived; the witness shows a stable TSC scale, not an independent
  oscillator (stated in `profiler_x86_clock`).
- **Zen 5 profiler packet on the witness route** (Princess-Luna, clean tree `f8022572`,
  schema v2, `-O2` library stamp, recorded after — not alongside — the E2E packet):
  `benchmarks/baselines/x86_zen5_profiler_packet_20260926_princess_luna.json` (notes: `x86_zen5_profiler_packet_20260926_princess_luna_README.md`) came out
  `admission_route = tsc_witness`, `verdict = promote`, no ineligibility reasons;
  diagnostic gaps `VIRTUALIZED_HOST`, `WSL_CLOCK_DOMAIN`,
  `TIMING_PROOF_INCOMPLETE:perf_event_open,perf_sample_valid`, `SYMBOL_SAMPLING_MISSING`.
  Its production and scheduled images are byte-identical, so `promote` is a parity check
  under WSL2, not a performance promotion. It replaces the v1 packet recorded at
  `7b3094e9`. Not recorded on Tajasarus. `test_checked_in_princess_luna_packet_validates`
  re-validates it off-host.

**Sibling outcomes.** ROCm / NVIDIA: not applicable (x86 CPU packets; the only shared
changes are the x86 registrations, a new fixture, and a directory-name check in
`discover_packets` that every existing packet already satisfies). **Apple: follow-up
opportunity** — `apple_cpu/apple_m1_max` registers `linalg`, and the new
`cholesky-f32-3x3-spd-v1` fixture is the corpus entry its packet could claim; no Apple
packet was re-recorded here.

## Device-clock markers — 2026-09-26

Sync `DEVICE-CLOCK-MARKER-2026-09-26` (follows `WSL-TIMING-ADMISSION-2026-09-26`). **Shared contracts changed:**

- New `tessera-opt` pass `--tessera-device-clock-span{backend=rocm|nvidia}` (`src/transforms/lib/DeviceClockSpanPass.cpp`) stamps a kernel's span with the target's constant-rate device clock (ROCm `llvm.readsteadycounter` → `s_sendmsg_rtn_b64 MSG_RTN_GET_REALTIME`; NVIDIA `%globaltimer`) into an appended span buffer. It refuses kernels whose return is not the single final terminator, an alloca after work, double instrumentation, and an unnamed backend.
- Its consumer is `tessera.compiler.native_device_clock`: an **empty marker kernel** launched before and after a timing window, so the span covers the window while the measured image stays byte-identical. Stamping the measured kernel directly was measured to change its codegen (gfx1151 serial SSD: 2512 → 924 instructions stamped at the block start, 2.4× faster; ~1230 even after the entry allocas) and was abandoned.
- `profiler_rocm_evidence`: the instrumentation gate is now **two-sided** — an instrumented measurement faster than the clean one by more than the band blocks as `INSTRUMENTATION_CHANGED_THE_KERNEL`.
- `target_perf.apply_corpus`: every selector-eligible corpus carries its raw measurements; the environment is derived from them (a WSL measurement cannot be relabelled bare metal), each overlay must equal its raw record's `results`, the raw architecture must match the device target, and a WSL witness sample counts only if its `artifact_digests` name the computed raw-measurement digest (reviews of #855 and this branch). Binding is by digest, not yet by comparing sample clocks with the measured metric — owed with the first WSL corpus producer.
- `benchmarks/check_ssd_admission.py` now replays calibrations carried in the comparison.

**x86 outcome: not applicable (architecture-specific).** The marker is a GPU kernel; x86 timing uses `tsc_cycles` with its own open follow-up (independent TSC frequency in the probe, `WSL-TIMING-ADMISSION-2026-09-26`). The raw-measurement requirement applies to any future x86 corpus.

## WSL timing admission — 2026-09-26

Sync `WSL-TIMING-ADMISSION-2026-09-26` (owner direction, [MASTER_AUDIT](../../MASTER_AUDIT.md#consolidated-action-list-2026-09-25), 2026-09-25). **Shared timing contract changed.** Missing `/dev/kfd` or bare metal no longer blocks promotion; the independent-witness method does:

- `profiler_timing`: on WSL, promotion is carried only by a kernel-side clock **of the sample's own target** (`promotion_clock_slots`: `device_wall_clock_ns` for ROCm, `tsc_cycles` for x86, none for NVIDIA). Its admissible witnesses are fixed per clock — HIP event or profiler activity for the device clock, `CLOCK_MONOTONIC_RAW` for the TSC, **never host wall** — at least one must be valid in the same sample, and **every** valid one it names must agree within 5% (`|witness − clock| / witness`, the providers' band). A TSC must carry a frequency from an independent source (`cpuid_leaf_0x15` or a separate calibration interval). Environments are matched exactly; an unrecognized one carries no promotion.
- `target_perf.apply_corpus`: a WSL calibration corpus is selector authority only when `timing_witness.samples` carries at least two admissible WSL timing samples per calibrated device, of that device's target and distinct by clock content — derived evidence, not a declared method.
- The ROCm profiler packet gains a derived `admission_route` (`device_clock_witness`); on it, environment and profiler reasons become `diagnostic_gaps`, the witness sample must name the calibrated image, and the validator re-derives reasons, gaps, route and eligibility from the packet's own inputs. SSD admission on gfx1151 consumes it. (An x86 `tsc_witness` packet route was drafted and **withdrawn**: the probe's `clock_agreement_valid` compares steady_clock with monotonic-raw, not the TSC, so it proved nothing about the TSC. **Superseded the same day** by the rebuilt route: per-row TSC vs CLOCK_MONOTONIC_RAW around the real trial region, frequency from separate stored calibration intervals, everything re-derived by `profiler_x86_clock.verify_witness_sample`, and the per-launch samples bound to the witnessed region.)
- `profiler_cuda_window` drops "bare metal required"; its activity-window / event 5% agreement and 5% overhead gates decide. This is an explicit exception recorded in MASTER_AUDIT and **kept by owner decision (2026-09-26)**: the Nsight activity window is profiler-derived, and its validity on WSL2 is unverified until a Super-Bear packet is recorded.
- Recorders that time with events or host wall only now stamp `kernel_clock_witness_required` instead of a bare-metal reason; committed historical packets are unchanged.

This supersedes the WSL half of `GFX1151-CALIB-BAREMETAL-2026-08-16`.

**x86 outcome: follow-up required — the policy admits x86, the probe cannot yet prove it.** In `profiler_timing` the kernel-side slot is `tsc_cycles`, witnessed by `monotonic_raw_ns` within 5%, and it requires a TSC frequency from an independent source. The Zen 5 profiler packet (`TPROF-X86-TIME-1`) is **unchanged**: a `tsc_witness` route was drafted and withdrawn after review, because `tools/profiler/cli/tprof.cpp` computes `clock_agreement_valid` as steady_clock vs monotonic-raw and derives the TSC frequency from `tsc / raw` over the same interval, so TSC-vs-raw agreement holds by construction. Follow-ups: (1) make the probe take the TSC frequency from CPUID leaf 0x15 or a separate calibration interval and measure TSC vs monotonic-raw over the timed benchmark region, bound to that run; (2) then add the packet route and record packets on Princess-Luna and Tajasarus; (3) the packet is Zen 5-only — the Zen 2 AVX2 lane on Super-Bear (an alpha lane) has no adapter yet.


## gfx1201 native spectral JVP — sibling outcome — 2026-09-25

Sync `ROCM-SPECTRAL-JVP-GFX1201-2026-09-25` (#850). **Not applicable.** The
shared `NativeJVPArtifact` admission is now `native_jvp.architecture_admits`,
but x86 remains `zen5_avx512`-only with no per-chip entry. The shared unit
test asserts this.

## Spectral benchmarks: `cold_ms` is the first call — 2026-09-25

Sync `SPECTRAL-BENCH-COLD-2026-09-25` (#849). **Parity validated by code read;
nothing to change.** `benchmarks/spectral/benchmark_x86_fft_algorithms.py`
clears the plan cache and times the first call before its correctness check.
`benchmark_tsol_physical_policies.py --target x86` times the first
`rt.launch` as `cold_ms`. Both already mean first call, so neither was edited
and no x86 packet is affected. This was not re-run on a Zen 5 box.

## Runtime libraries built at -O0 in empty-build-type trees — 2026-09-25

Owner `RUNTIME-LIB-OPT-1` (new, cross-backend; defined here and mirrored in the
NVIDIA, ROCm and Apple queues); sync `RUNTIME-LIB-OPT-1-2026-09-25`.
Raw evidence and reproduction scripts: `benchmarks/baselines/runtime_lib_opt_20260925/`.

**Applied 2026-09-26 (owner decision; this PR).** Items 1 and 3 landed as proposed,
with one stated difference: the level is **`-O2`**, while the table below measured
`-O3`, so the `-O0`→`-O2` gain on these rows is unmeasured until item 4 re-records them.
`cmake/TesseraRuntimeLibraryOptimization.cmake` applies to the ten targets named in
item 1. It acts only in empty-build-type trees and never defines `NDEBUG`. Configure
writes `<build>/runtime_library_build.json` (`tessera.runtime_library_build.v1`), and
`runtime_library_build.record_for_library` stamps it into evidence. It refuses a
library loaded from outside a configured tree. First consumer:
`record_x86_zen5_profiler_packet.py` puts it inside the digest-bound benchmark record.
Verified on the Mac only (Apple runtime and `tessera_jit` compile at `-O2`;
`tessera-opt` translation units unchanged). **Item 4 is still owed:** a packet
recorded before this change keeps its old number until it is re-recorded on its own box.

**Finding (x86).** On Princess-Luna, the primary x86 AVX-512 proof host,
`build/` has an empty `CMAKE_BUILD_TYPE`. `libtessera_x86_elementwise.so` (47
translation units, including the AVX-512 FFT and kernels) and
`libtessera_x86_base.so` compile with **no `-O` flag**. Tajasarus's `build/` is
`Release` (`-O3 -DNDEBUG`).

**Measured on Princess-Luna, `017a54d8`.** Two copies were rebuilt from
`build/`'s own compile commands into `/tmp`. The as-is copy is byte-identical to
the tree's library, so the helper reproduces the build exactly. Loaded through
`TESSERA_X86_ELEMENTWISE_LIB`, 9 trials each, medians:

| Row | `-O0` (as built) | `-O3` | Speedup |
|---|---:|---:|---:|
| `absolute` 1024×1024, retained route | 0.383 ms | 0.166 ms | 2.3× |
| `add` 1024×1024, retained route | 0.459 ms | 0.219 ms | 2.1× |
| `isfinite` 1024×1024, retained route | 0.486 ms | 0.148 ms | 3.3× |
| same three, compiler route | — | — | ~1.33× |
| matmul `[64,128,96]` | 1.037 ms | 0.761 ms | 1.36× |
| matmul `[127,65,79]` | 0.939 ms | 0.732 ms | 1.28× |

Small shapes (130, 32×257) are within noise at this trial count.

**Consequence.** x86 native timing rows recorded from Princess-Luna's
`build/` measured an unoptimized kernel library. Retained-vs-compiler
comparisons from that box are biased toward the compiler route, because
compiler-emitted code gets its own optimization and the hand-written kernels
did not. That is exactly the comparison Decision #28's arbiter relies on.
Tajasarus x86 rows are `-O3`, so rows from the two Zen 5 boxes are not
comparable until re-measured.

**Proposal (applied 2026-09-26, see the banner above):**

1. **Per-target optimization for the runtime libraries only.** Add a
   `tessera_runtime_library_optimization(<target>)` helper under `cmake/`. It
   acts only when `NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES` and
   adds `-O2` for C/CXX/OBJCXX, `-Xcompiler=-O2` for CUDA host code (device
   code is already optimized) and `-O2` for HIP (host and device). It must not
   define `NDEBUG`. Apply it to these CMake targets (target names, not
   output names): `tessera_nvidia_{fft,gemm,rng,ptx_launch}`,
   `TesseraSpectralHIP` (output `libtessera_spectral_rocm.so`),
   `TesseraAppleRuntime`/`TesseraAppleRuntimeShared`,
   `tessera_x86_elementwise`, `tessera_x86_base` and `tessera_jit`
   (`tools/tessera-jit`, also built without `-O` on the Mac and on
   Princess-Luna).
2. **Why not a top-level `RelWithDebInfo` default.** It defines `NDEBUG` for
   every Tessera translation unit. That switches off the MLIR/LLVM header
   assertions (`cast<>`, interface-promise checks) that today run inside
   Tessera's compiler code on every empty-build-type tree, including the three
   boxes whose LLVM is NDEBUG. The runtime library directories contain no
   `assert()`, so optimizing only them costs no checks.
3. **Stamp the level into evidence.** Have each runtime library export its
   compile flags, and have benchmark rows record them beside `route`
   (Decisions #11/#12). A latency from an `-O0` library is not comparable to
   one from `-O3`.
4. **Re-measure, never re-stamp.** Once this lands, every packet whose
   host-side time came from an unoptimized library is stale. Those packets
   must be re-recorded, not relabelled. Until then, cross-box comparisons are
   invalid where one box is `-O0` and the other `Release`: Princess-Luna vs
   Tajasarus x86, and gfx1151 vs gfx1201 composite rows.

**Intentional?** No evidence of it:

- CI, `scripts/build.sh` (default `Release`) and the documented assertions
  recipe (`RelWithDebInfo`, `COMPILER_REFACTOR_PLAN.md`) all set a type. The
  empty trees trace to the canonical configure commands in CLAUDE.md and
  `GETTING_STARTED.md`, which omit `-DCMAKE_BUILD_TYPE`.
- Assertions do not depend on it. In Tajasarus `build-assertions/` (`Release`)
  the assertions LLVM's trailing `-UNDEBUG` follows `-O3 -DNDEBUG`, so
  `NDEBUG` stays undefined.
- The only empty-by-choice-looking tree is Tajasarus
  `build-assertions-nvidia/` (empty + `-UNDEBUG`). It builds the
  `tessera-nvidia-opt` driver, not runtime libraries.

Unverified side note: `src/compiler/autotuning/CMakeLists.txt` sets
`CMAKE_BUILD_TYPE Release` as a directory-scoped normal variable. Its effect on
a single-config generator was not checked.

**Inventory** (`CMakeCache.txt` plus the runtime libraries'
`ninja -t commands`, 2026-09-25):

| Box | Tree | Build type |
|---|---|---|
| Mac | `build` | empty |
| Princess-Luna | `build` | empty |
| Tajasarus | `build` | Release |
| Tajasarus | `build-assertions` | Release |
| Tajasarus | `build-assertions-nvidia` | empty |
| Super-Bear | `build`, `build-nvidia-cuda`, `build-nvidia`, `build-nv` | empty |
| Super-Bear | `build-assertions` | RelWithDebInfo |

Every runtime library in an empty tree compiles with no `-O` flag.

## ROCm spectral FFT policy paths — sibling outcome — 2026-09-25

Sync `ROCM-SPECTRAL-FFT-POLICY-2026-09-25`. **Follow-up required
(semantics).**

The ROCm change found that a non-centered STFT frame past the signal under
`pad_mode="reflect"` must be zero-filled, as `tessera.ops.stft` and the
reference VJP define it. `avx512_fft_f32.cpp` carries the same unconditional
`(source < 0 || source >= samples) && padMode == 1` reflect in its policy
STFT forward and reverse loops. Nothing canonicalizes `pad_mode` when
`center=False`.

This was not run on a Zen 5 host. It needs an AVX-512 repro against
`vjp._VJPS["stft"]` before and after the fix.


## CUDA spectral deepening — 2026-09-25

Sync `NVIDIA-SPECTRAL-DEEPEN-2026-09-25`. **Not applicable.** The change is
confined to the cuFFT-backed CUDA runtime (`libtessera_nvidia_fft`); the x86
spectral lane uses its own AVX-512 FFT (`avx512_fft_f32.cpp`) and shares no
code, ABI or IR contract with it.


## ROCm executable-pipeline follow-ups — 2026-09-24

Sync `ROCM-EXEC-PIPELINE-2026-09-24`. **Not applicable.** The x86 JIT lowers host memrefs with no GPU
address spaces, so the `convert-vector-to-llvm` workgroup-memref error cannot
arise there and the CPU pipeline keeps the upstream pass; the LDS knob
diagnostic and spectral image caches are ROCm-only.

## ROCm review fixes: spectral composite + Quark W4A4 — 2026-09-24

Sync `ROCM-REVIEW-SPECTRAL-QUARK-2026-09-24`. x86 parity is not applicable: no x86 spectral or MXFP4 code changes. Princess Luna's review build had no x86 backend, so its AVX-512 spectral lanes skipped and were not evaluated by this work.

## ROCm Gumiho native step — 2026-09-23

Owner COMPILER-DEVEX-1 / DK1; sync `ROCM-GUMIHO-NATIVE-STEP-2026-09-23`.
The NumPy oracle and Apple CPU example paths retain their existing contracts.
No x86 compiler route or AVX-512 proof changes; x86 parity is not applicable.


## ROCm spectral target feedback and MLA example — 2026-09-23

Owner COMPILER-DEVEX-1 / DK1; sync
`ROCM-SPECTRAL-MLA-EXAMPLE-2026-09-23`. HIP spectral target selection and the
native-or-refused ROCm MLA example do not alter the x86 FFT, MLA, or AVX-512
execution paths. x86 parity is not applicable; no CPU-native proof follows
from the Tajasarus run.

## ROCm spectral live-architecture fix — 2026-09-23

Owner COMPILER-DEVEX-1 / ROCM-FFT-PREBUILT; sync
`GFX1201-SPECTRAL-LIVE-ARCH-2026-09-23`. The changed availability probe
guards only the HIP Stockham candidate. CPU/AVX-512 FFT planning, native
image, ABI, and selector are unchanged; x86 parity is not applicable.

## Quark W4A4 independent projection probe — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-QUARK-INDEPENDENT-W4A4-2026-09-23`. The bounded independent
dequantization fixture is host-portable numerical evidence. The new manual
packed W4A4 ABI and exact BF16 launch proof are ROCm-specific; there is no
AVX-512 packing, dynamic-activation producer, CPU execution or performance
proof. The x86 selector remains unchanged.

## Quark byte-oracle preflight — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-QUARK-BYTE-ORACLE-2026-09-23`. Pinned byte ranges and the
host-only candidate oracle establish no AVX-512 packing, W4A4 route,
or CPU performance proof. The x86 selector remains unchanged.

## GPT-OSS-20B ROCm full-expanded capacity packet — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-GPT-OSS-20B-MXFP4-CAPACITY-2026-09-23`. The pinned expert
dimensions are model facts, but the no-fit packet compares Tessera's
ROCm expanded layout to one gfx1201 VRAM capacity. It does not govern
x86 RAM capacity, AVX-512 packing, or CPU selection.

## GFX1201 MXFP4 prefill sweep schema — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-PREFILL-SWEEP-2026-09-23`. Not applicable to AVX-512:
the manual gfx1201 TN2/TN4 schedules and HIP-event/HSACO evidence change
no x86 kernel, numerical policy, or selector. The model-memory inventory
is ROCm evidence and does not establish CPU capacity or performance.

## Quark MXFP4 checkpoint metadata and W4A4 refusal — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-QUARK-MXFP4-CHECKPOINT-2026-09-23`. The Quark metadata reader
and ROCm route refusal introduce no AVX-512 packing, W4A4 execution,
or CPU capacity proof. The x86 selector remains unchanged; Qwen/GLM
checkpoint metadata cannot be transferred to an x86 schedule.

## GFX1201 folded-prefill experiments and runtime guard — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-PREFILL-EXPERIMENTS-2026-09-23`. Not applicable to AVX-512:
the HIP safe-scale ABI, RDNA4 BN128 schedule, HSACO timing schema, and ROCm
launch guard alter no x86 execution or selector contract. The model-level
weight-byte assessment is informational, not an x86 performance claim.

## GFX1201 bounded A-offset benchmark schema — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-PACKED-A-OFFSET32-2026-09-23`. Not applicable to AVX-512: the
RDNA4 lane-local A arithmetic and v6 HIP-event/HSACO ISA census do not
alter x86 runtime, numerical, or selector contracts. No x86 performance
result transfers from Tajasarus.

## GFX1201 A-base benchmark and provenance correction — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-PACKED-A-BASE-2026-09-23`. Not applicable to AVX-512: the HIP
A-stage address ablation and v5 HSACO/event schema do not alter x86 runtime
or numerical selection. The vector-pair sync-key correction is ROCm-only
artifact provenance; no x86 device result transfers.

## GFX1201 paired-lane MXFP4 benchmark schema — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-PACKED-VECTOR-PAIR-2026-09-23`. Not applicable to AVX-512:
the opt-in RDNA4 fragment-word loads and v4 HIP-event/HSACO benchmark
schema do not alter x86 numerical, runtime, or selector contracts. No
x86 exact-device performance result transfers.

## GFX1201 model-owned MXFP4 graph and producer ablation — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-GRAPH-MODEL-PRODUCER-2026-09-23`. Not applicable to AVX-512:
HIP device-buffer leases, graph capture, wave32 reduction, and the ROCm
device-time packet have no x86 runtime counterpart. Shared numerical
and public selector contracts remain unchanged; no x86 proof transfers.

## GFX1201 three-kernel MXFP4 graph pipeline — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-GRAPH-PIPELINE-2026-09-23`. Not applicable to AVX-512:
retained HIP buffers, E4M3 producer, GEMM/consumer graph nodes, and
exact-M HIP executable caching have no CPU runtime counterpart. Shared
numeric and selector contracts are unchanged; no x86 proof transfers.

## GFX1201 device-owned MXFP4 HIP graph — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-DEVICE-GRAPH-2026-09-23`. Not applicable to AVX-512:
HIP graph nodes, GPU streams, and retained HSACO buffers have no CPU
executor or benchmark consumer. Shared numerical and selector contracts
are unchanged; no x86 proof is implied.

## GFX1201 resident MXFP4 HIP lifecycle — 2026-09-23

Owner ROCM-MXFP4-W4A8-1 / IKF-1; sync
`GFX1201-MXFP4-RESIDENT-HIP-2026-09-23`. Not applicable to AVX-512
execution: retained HSACO/stream/device buffers and HIP event timing do not
define a CPU schedule or launcher. The shared numerical policy is unchanged;
no x86 route or performance proof transfers.

## GFX1201 packed-word permute decode — 2026-09-23

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-PACKED-PERMUTE-DECODE-2026-09-23`.
Not applicable to AVX-512 execution: RDNA4 word permutation, LDS staging,
and HSACO ISA counts do not transfer to a CPU physical schedule. Benchmark
v3 changes only the gfx1201 evidence schema; no x86 route is implied.

## GFX1201 packed producer staging ablation — 2026-09-23

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-PACKED-STAGING-ABLATION-2026-09-23`.
Not applicable to AVX-512 execution: A/B LDS producer ordering and the
matched HSACO/ISA benchmark schema are gfx1201-specific. No CPU schedule
or numerical evidence transfers.

## GFX1201 packed-folded decode proof — 2026-09-23

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-PACKED-FOLDED-DECODE-2026-09-23`.
Not applicable to AVX-512 execution: this adds a gfx1201 HSACO/manual
launcher and AMD-specific packed-fragment benchmark schema. No CPU ISA,
layout, numerical, or selector evidence transfers.

## GFX1201 packed-folded physical ABI — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-PACKED-FOLDED-ABI-2026-09-22`.
Not applicable to AVX-512 execution: the fragment order, E8M0 scale-plane
layout, and Target ABI are RDNA4-specific. Shared Graph verification adds an
explicit physical branch only; no x86 schedule or numerical proof transfers.

## GFX1201 folded K64 staging codegen — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-FOLDED-K64-STAGING-2026-09-22`.
Not applicable to AVX-512 execution: the specialization is a gfx1201 HIP
copy-loop codegen choice, and its HIP-event packet has no x86 runtime or
selector consumer. No CPU physical schedule or proof transfers.
The timed-HSACO ISA evidence schema has no x86 machine-code consumer.


## GFX1201 MXFP4 receipt and device coverage — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-MXFP4-RECEIPT-COVERAGE-2026-09-22`.
Not applicable to AVX-512 execution: HSACO-byte and artifact-image receipts,
the folded gfx1201 Target ABI, and refreshed Radiance packet have no x86
materializer or timing consumer. No CPU route or numerical promotion changes.


## GFX1201 folded frontend and matched-census correction — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync `GFX1201-FOLDED-FRONTEND-2026-09-22`.
Not applicable to AVX-512 execution: the typed folded package author,
schedule-to-HSACO receipt, Radiance layout validation, and AMD ISA census
have no CPU materializer, numerical-policy selection, or benchmark consumer.
No CPU parity follows from the Tajasarus results.
The single AMD B non-temporal ablation has no AVX-512 cache-policy consumer.

## GFX1201 external phase-probe preflight — 2026-09-22

Owners IKF-1 / ROCM-MXFP4-W4A8-1; sync
`GFX1201-FOLDED-PROFILER-CARRIER-2026-09-22`. Not applicable to AVX-512:
the rocprofv3 `/dev/kfd` refusal packet changes no CPU profiler clock,
counter, numerical policy, or selector contract. The shared carrier now
distinguishes full-K folded semantics, but this physical E4M3/E8M0 ABI has
no AVX-512 materializer or CPU parity claim.

## GFX1201 folded scale fix and phase-probe refusal — 2026-09-22

Owners ROCM-MXFP4-W4A8-1 / IKF-1; sync
`ROCM-MXFP4-IKF-DIAGNOSTIC-2026-09-22`. Not applicable to AVX-512.
The scale repair, including its rare FP64 fallback, and synchronized
compile-time-only clock trace are gfx1201 HIP physical code. The refused
diagnostic packet adds no x86 timing schema consumer,
selector, or CPU cost-model coefficient; TPROF-X86 remains independently owned.
The proposed cross-IR feedback lineage is plan-only; no x86 carrier or
selector is added by this ROCm diagnostic.

## GFX1201 folded MXFP4 ABI and benchmark schema — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync `ROCM-MXFP4-FOLDED-PREFILL-2026-09-22`.
Not applicable to AVX-512 execution. The approximate row-reference payload,
versioned HIP launch ABI, and BM256/TM4 schedule add no x86 physical lowering,
numeric promotion, selector, or host timing claim. The ROCm evidence packet
has no x86 consumer.

## GFX1201 MXFP4 K-step and benchmark-evidence schema — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync
`ROCM-MXFP4-KSTEP-PREFILL-2026-09-22`. Not applicable to x86 execution. The
portable isolated-scale-group attributes are shared IR vocabulary, but this PR
adds only an AMD lowering and gfx1201 native package. Alternating timing order
and retained HSACO ISA/resource fields change the ROCm evidence schema only;
no AVX ABI, schedule, numerical policy, selector, or host-proof claim changes.

## GFX1201 MXFP4 versioned layout ABI — 2026-09-22

Owner ROCM-MXFP4-W4A8-1; sync
`ROCM-MXFP4-FRAGMENT-ABI-2026-09-22`. Not applicable to AVX-512 execution.
The checkpoint conversion, gfx12 lane-word ABI, selector receipts, and HIP
graph-capture proof are architecture-specific. No x86 ABI, vector lowering,
dtype, numerical policy, selector, or performance claim changes.

## Shared scaled-partial carrier and MXFP4 policy — 2026-09-21

Owner ROCM-FP8-BLOCKSCALE-1 / ROCM-MXFP4-W4A8-1; sync
`ROCM-MXFP4-SCALED-PARTIAL-CARRIER-2026-09-21`. The shared Graph/Schedule/Tile
carrier and host approximation metadata are structurally visible, but the
packed physical contract and Target ABI are gfx1201-only. No AVX-512 package,
dtype row, numerical promotion, or exact-device claim changes. The MXFP4
evidence packet's added generic-materializer row is not applicable to x86 and
changes no shared benchmark semantics.

## GFX1201 scheduled-proof provenance schema — 2026-09-21

Owner ROCM-2; sync `GFX1201-SCHEDULED-SKIP-CLOSURE-2026-09-21`. Not
applicable to AVX-512 execution. The evidence extension binds a gfx1201 run to
one selected ROCm toolkit and its loaded HIP runtime library. It changes no
x86 ABI, runtime, dtype, numerical policy, or device row, and no ROCm proof
transfers to x86.

## GFX1201 exact MXFP4 execution — 2026-09-21

Owner ROCM-MXFP4-W4A8-1; sync
`ROCM-MXFP4-PHYSICAL-CONTRACT-2026-09-21`. Not applicable to AVX-512 physical
execution. The exact K32 packages and proof registry entries are
ROCm/gfx1201-only. The subsequent shared carrier is assessed above; no x86
ABI, dtype, runtime, or exact-device claim changes.

## GFX1201 dtype and exact-executor closure — 2026-09-21

Owner ROCM-2 / NUMPOL-CARRIER-1; sync
`GFX1201-DTYPE-EXACT-EXECUTOR-2026-09-21`. Not applicable to x86 physical
execution: the exact-executor guard and dense dtype-state split are ROCm-only,
and the shared inventory only attaches existing gfx1201 proof metadata. No x86
IR, ABI, dtype, numerical, runtime, or device claim changes.

## ROCm MXFP4 physical-contract sibling assessment — 2026-09-21

Owner ROCM-MXFP4-W4A8-1; sync
`ROCM-MXFP4-PHYSICAL-CONTRACT-2026-09-21`. The new host reference and layout
permutation specify a gfx1201 W4A8 physical route below Graph IR. No x86 dtype,
AVX-512 ABI, numerical policy, candidate, or execution row changes, and no ROCm
proof transfers to x86.

## GFX12 public projection and D=128 load batching — 2026-09-21

Owner ROCM-2 / ROCM-4; sync
`GFX12-PUBLIC-LINEAR-LOAD-BATCH-2026-09-21`. The shared capability/execution
registries gain only exact `rocm_gfx1201` rows, and load batching changes only
the ROCm generator. No x86 IR, ABI, runtime, dtype, numerical, or performance
contract changed. AVX-512 proof is not inferred; `gfx1200` remains separately
blocked on matching hardware evidence.

## GFX12 exact-target alias correction — 2026-09-21

Owner ROCM-2 / ROCM-4; sync `GFX12-EXACT-TARGET-SUPPORT-2026-09-21`. Shared
target normalization now maps RX 9070 products to `rocm_gfx1201`, RX 9060/RX
9050 products to `rocm_gfx1200`, and refuses ambiguous RDNA4 family aliases.
Not applicable to x86 physical execution: no x86 IR, ABI, dtype, numerical, or
runtime contract changed, and no ROCm proof transfers to this backend. The
ROCm-only post-launch selected-HIP-device attestation fix does not affect
AVX-512 attestation. The shared dtype-flow audit gained only the missing exact
`rocm_gfx1201` ISA row; x86 rows and generated states are unchanged.

## Compiler-example MoE optional binding — 2026-09-20

Owner E2E-REAL-6; sync `EXAMPLE-MOE-OPTIONAL-BINDING-2026-09-20`. Shared
Graph/runtime artifact metadata now names the optional `scores` / `route`
operands of `tessera.moe`; the AVX-512 executor already consumes that `extras`
contract. Host-free artifact tests cover the x86 target. No Zen 5 execution or
performance claim is added; the compiler-example manifest uses Apple CPU as
its portable runtime rung and leaves x86 exact-device qualification to this
queue.

## Logical sparse matrices, reader release and floor migration — 2026-09-13

Owner E2E-REAL-6 / ROCM-2; sync `LOGICAL-SPARSE-OWNERSHIP-FLOOR-2026-09-13`. F0 still finds cohort, elementwise and breadth Graph-to-emitter paths. The selected static f32 floor branch now registers its existing public Graph op, derives a durable Schedule contract, replays Schedule/Tile ancestry and projects bindings/layout/numerical policy. It bypasses the historical elementwise emitter only for floor, alongside absolute. Owning Zen 5 descriptor execution passes three ranked/ragged shapes with signed-zero, subnormal, infinity, NaN and fractional checks. Tajasarus now builds the x86 Target backend and shipped runtime alongside ROCm with LLVM assertions enabled. No sparse x86 execution is inferred; cohort and other elementwise/breadth routes remain open.

Evidence: [bounded compiler/device packet](../../../../benchmarks/baselines/sparse_ownership_migration_20260913/README.md).

## Selected HIP device follow-through — 2026-09-13

Owner ROCM-2; sync `HIP-SELECTED-DEVICE-2026-09-13`. Shared runtime change assessed: selected-device discovery and GEMM specialization are HIP-only. No x86 ABI, device execution or numerical policy change; no sibling execution proof is inferred.

## PR 747 review follow-through — 2026-09-13

Owner ROCM-2; sync `GFX1201-SAVED-SPARSE-SCHEDULE-2026-09-13`. Not applicable to this backend runtime: the correction is confined to HIP attention module identity and selected-device compilation. No sibling device proof or ABI change is claimed. The CPU CI test double now accepts and verifies the architecture passed to ROCm device-library selection.

## Saved LSE and sparse Schedule handoff — 2026-09-13

Sync: `GFX1201-SAVED-SPARSE-SCHEDULE-2026-09-13`; owner E2E-REAL-6 / ROCM-2. Shared Schedule/Tile registration assessed; the new sparse fragment verifier admits only gfx1201. Host packing and parser checks do not establish x86 physical execution. No x86 policy or native ABI change.

Evidence: [saved/sparse Schedule packet](../../../../benchmarks/baselines/gfx1201_saved_sparse_schedule_20260913/README.md).

## GFX1201 streams, readers and sparse Target IR — 2026-09-13

Sync: `GFX1201-STREAM-SPARSE-IR-2026-09-13`; owner E2E-REAL-6 / ROCM-2. Host execution does not consume HIP streams or RDNA4 fragment operations; CPU sparse packing tests are contract evidence only. Shared-contract assessment: no public operation or dtype was added; the sparse op is an internal ROCm Target primitive. Sibling device validation is not claimed. Follow-up required for any adoption of the external-reader lifetime interface.

Evidence: [stream/sparse IR packet](../../../../benchmarks/baselines/gfx1201_stream_sparse_ir_20260913/README.md).

## GFX1201 resident ownership and sparse packing — 2026-09-13

Sync: `GFX1201-RESIDENT-SPARSE-2026-09-13`; owner E2E-REAL-6 / ROCM-2. Shared runtime ownership and bounded-dynamic Schedule admission assessed. x86 LLVM/ABI remains unchanged; no AVX-512 owning-device validation in this wave. No sibling parity or performance closure is claimed.

Evidence: [resident/sparse packet](../../../../benchmarks/baselines/gfx1201_resident_sparse_20260913/README.md).

## GFX1201 public attention AD — 2026-09-13

Sync: `GFX1201-PUBLIC-AD-2026-09-13`; owner E2E-REAL-6 / ROCM-2. Shared attention package/certificate identity changes assessed. The x86 package and certificate target remain unchanged; AVX-512 device execution was not revalidated in this ROCm run. No sibling device or performance closure is claimed.

Evidence: [public AD packet](../../../../benchmarks/baselines/gfx1201_public_attention_ad_20260913/README.md).

## GFX1201 scheduled package integration — 2026-09-13

Sync: `GFX1201-PACKAGES-2026-09-13`; owner E2E-REAL-6 / ROCM-2. Shared driver/Tile contracts assessed. The new gfx1201 profiles and ROCm launch ABIs are not applicable to this backend; its numerical, physical scheduling and runtime evidence remain independent. No sibling performance or device closure is claimed.

Evidence: [package packet](../../../../benchmarks/baselines/gfx1201_scheduled_packages_20260913/README.md).

## RDNA4 WMMA datatype audit — 2026-09-13

Sync `GFX1201-WMMA-DTYPES-2026-09-13`.

ROCm integer sign modifiers and low-precision accumulators are target-owned;
no CPU vector/dot lowering changes. Public uint4 remains unregistered and the
new ISA table cannot make planned unsigned Graph storage first-class. CPU
numerical/error-budget consumers require separate validation.

Evidence: [dtype packet](../../../../benchmarks/baselines/gfx1201_wmma_dtypes_20260913/README.md).

## Attention pairing and loading experiment — 2026-09-13

Sync `GFX1201-ATTENTION-PAIR-2026-09-13`.

The shared projection retains x86 f32 result behavior. Compiler/contract
checks pass; native x86 execution is outside the ROCm-only validation lane.
No CPU package admission or performance promotion follows from HIP saved-LSE
composition. Broader automatic paired-AD ownership remains a separate gate.

Evidence: [paired attention packet](../../../../benchmarks/baselines/gfx1201_attention_pair_20260913/README.md).

## gfx1201 integration sibling assessment — 2026-09-13

Sync `GFX1201-INTEGRATION-2026-09-13` (F0/F2/EVIDENCE-PACKET-1).
Shared unary ancestry projection retains x86 keepdims/layout policy while
adding the bounded ROCm workgroup/reduction envelope. Host contract regressions
pass; two native x86 package executions are unavailable in the ROCm-only
Tajasarus build. Follow-up required for independent x86 device execution;
HIP/WMMA evidence does not promote CPU kernels.

Evidence: [integration packet](../../../../benchmarks/baselines/gfx1201_integration_20260913/README.md).

## gfx1201 sibling assessment — 2026-09-13

Cross-backend sync `GFX1201-FOUNDATION-2026-09-13` (ROCM-2 / F0 / F2).
The x86 host companion remains part of the serialized GPU storage identity;
gfx1201 admission does not establish x86 numerical or vector performance.
RDNA4 register maps/HIPRTC are not applicable to x86 code generation.
Assertions-enabled LLVM on Tajasarus adds a compiler validation host; CPU
package migration and native performance still require their own evidence.

## Host-assumption cleanup sibling assessment — 2026-09-20

Cross-backend sync `HOST-ASSUMPTION-CLEANUP-2026-09-20` (PR #785, follow-on to #784). Shared surfaces
changed: `scripts/_rocm_env.sh` (arch detection), `cmake/TesseraToolchainPins.cmake`
+ top-level `CMakeLists.txt` (LLVM/CUDA/HIP pins made EXACT and wired for the
first time), `scripts/bump_toolchain_pins.py` (new), `scripts/install_test_deps.sh`
(interpreter default), `tests/tessera-ir/lit.cfg.py` (new `tessera-clifford`
feature), and `tests/unit/test_foreign_target_host_claims.py` (new drift gate
over every backend's tests). No IR, ABI, dtype/op registration, diagnostic
code, or numerical-policy change on any backend.

**x86 outcome: parity validated; no execution change.**
`tests/unit/test_x86_fft_benchmark.py` asserted `max_abs_error == 0.0` while
monkeypatching `rt._x86_fft_c2c_rows` to *be* `scipy.fft` — i.e.
`|scipy - scipy| == 0`, which would pass with the real kernel arbitrarily
wrong because the real kernel never ran. It was also the one x86 FFT test with
no hardware gate, so it ran on the arm64 Mac, which does not execute x86 at any
macOS version. Replaced with a test that proves the harness's numerical gate
FIRES on a deliberately wrong stand-in.

No change to the AVX-512 kernels, the `tessera_x86` Target IR dialect, or any
x86 lowering. `test_x86_fft_compiled.py` continues to gate correctly (40
skipped on arm64, `libtessera_x86_elementwise.so not built/loadable`).

**Not applicable:** x86 exact-device proof belongs on the Zen 5 hosts and none
was taken or needed for this change. AMX remains closed by direction.
## Current integrated-plan handoff

[The integrated compiler plan](../../compiler/INTEGRATED_COMPILER_PLAN.md) owns
sequencing; [the backend audit map](../README.md) defines document authority.
This queue owns architecture-specific execution and evidence. Start with the
[2026-09-05 native checkpoint, packed/state boundaries and ownership audit](#native-checkpoint-packedstate-boundaries-and-ownership-audit--2026-09-05)
entry below (sync `IR-NATIVE-FOUNDATION-1`, E2E-REAL-5 / W2.4 / W2.4a).

That entry assesses the bounded saved-LSE, INT4 and paged-read migrations and
ownership spike. Allocation-scoped release, control-flow lifetime, remaining
Graph-owned constructors and architecture-specific performance proof stay open.
Earlier synchronization notes retain their original scope and date; statements
such as “no follow-up owed” apply to that increment, not the whole backend.


## Cross-backend sync `FRONTEND-DTYPE-BOUNDARY-2026-09-03`

A **shared Graph IR diagnostic boundary and dtype annotation contract** landed
in [PR #706](https://github.com/gstoner/tessera/pull/706), so all four backends
are assessed here per the integrated plan's PR rule 4.

Three shared changes, none backend-specific:

1. **`GRAPH_IR_UNRESOLVED_ELEMENT_TYPE`** (`graph_ir.unresolved_element_type_diagnostics`)
   — a tensor with no element type renders `tensor<...x?>`, which MLIR rejects.
   The Apple value lane now consults this preflight *before* rendering, so the
   recorded reason names the argument and the missing semantic key (Decision
   #21a) instead of the parser's symptom. Renders are byte-unchanged.
2. **Tracer `loc`** — every traced op carries the user's call site, emitted as
   repo-relative `loc("file":line:col)` in the canonical (parser-bound) render
   only. Decision #13; the paren/golden render is byte-identical.
3. **Dtype annotations** — `Tensor["M","K","bf16"]` binds a trailing dtype
   instead of reading it as a third dim name; `tessera.bf16["M","K"]` keeps its
   `dim_names` and renders symbolic dims as `?`. `tf32` and the planned/gated
   set (`uint*`, `complex*`, `mxfp*`) are refused **by name** rather than
   demoted to a dimension (#15a/#21a).

Verification for all three was on the **Mac**, host-independent lanes only. No
device claim is made or transferred by this entry; the outcomes below are
contract assessments, not exact-device results (Decision #26).

**x86 outcome: not applicable as written; the underlying rules still bind.**
The AVX-512 route consumes Tile IR and its own package ABI, so neither the
preflight nor the `loc` suffix reaches x86 codegen, and the static annotation
render (`tessera.bf16[16, 32]` → `tensor<16x32xbf16>`) is byte-unchanged —
deliberately, so no x86 golden moves. The dtype refusals (`tf32`,
planned/gated) are frontend-side and precede any x86 lowering. Zen 5 exact
lanes were not run for this PR and no x86 claim is made. **No follow-up owed.**

## Cross-backend sync `DEVICE-CLOCK-DISCIPLINE-2026-08-31`

A **shared runtime timing contract** now decides which clock a device latency
may be read from, so all four backends are assessed here per AGENTS.md.

`runtime._select_rocm_latency_ms` ranks up to three clocks for one timed loop:

1. **`wall_clock64` (in-kernel)** — a device-side counter at a constant,
   queryable rate (`hipDeviceAttributeWallClockRate`; 100 MHz / 10 ns ticks on
   gfx1151). The only one that is both kernel-only *and* independent of the
   host event API. Unlike `clock()`, its rate does not move with DVFS.
2. **HIP events**, accepted only inside a two-sided band against the host wall
   clock.
3. **The host wall clock**, which includes launch overhead and can therefore
   only make a kernel look slower. A benchmark must not be able to flatter
   itself.

**Measured on gfx1151, 20 launches of the generic fused kernel — all three
agree to four significant figures:**

| shape | wall | event | `wall_clock64` | device/event |
|---|---|---|---|---|
| 256³ | 82.6946 ms | 82.5909 ms | 82.5600 ms | 1.000 |
| 512³ | 498.0912 ms | 497.9570 ms | 497.8904 ms | 1.000 |

The ordering `wall > event > device` is exactly right: wall includes launch
overhead, the event brackets the stream, `wall_clock64` measures the kernel
span. This is a mutual validation with an **independent witness**, not the
weaker "the event agrees with the host clock".

**Two rules that came out of this and generalize beyond ROCm.**

* **`hipEventSynchronize` is mandatory; `hipDeviceSynchronize` is not the way
  to get it.** Launches are async, so without an event (or stream) sync the
  wall clock times the *enqueue*, producing a catastrophically small number
  that then drags the acceptance band down with it. A device-wide barrier does
  work, but halts every stream — it is now kept strictly as the fallback for a
  host whose event API is unusable.
* **Never time on the default stream.** Stream 0 implicitly serialises against
  every other stream, so a measurement taken while other GPU work is in flight
  is distorted by it. The generated bench entry creates a dedicated
  `hipStreamNonBlocking` stream and synchronises *that*.

**x86 outcome: not applicable as written; the underlying rule still binds.**

There is no device clock, no event API and no stream on a CPU backend, so
`_select_rocm_latency_ms` has nothing to rank — an x86 "device latency" is a
host timer around resident work. Neither x86 candidate implements
`measure_device_latency` at all yet (`x86_generic_c` T1, `x86_aocl_dlp` T3), so
nothing here regresses.

What does carry over is the reason the ranking exists: **a timer must exclude
the marshalling that differs between candidates.** On NVIDIA, end-to-end wall
time was ~91% numpy conversion and ranked two kernels backwards. An x86 timer
that wraps the numpy round-trip would reproduce exactly that, on a backend
where the host path is the largest term. Time the resident call, not the call
plus its conversions.

## Cross-backend sync `AUTOTUNE-RACED-FIELD-SYNC-2026-08-30`

PR (this branch) changes a **shared measurement contract**: an autotune
`MeasureRecord` must now declare which applicable candidates it did *not* race
(`unmeasured`), and `corpus_winner` refuses a verdict whose race was smaller
than the one the live registry would hold. All four backends read this corpus,
so all four are assessed here per AGENTS.md.

**The defect, measured in the committed corpus.** Every device-timed row was
missing exactly the candidates that had no `measure_device_latency`: matmul
raced 2 of 4, attention 5 of 6, fused_region 6 of 10, gated_matmul 6 of 7.
`_measure` scored an untimeable candidate `float("inf")`, so it lost silently,
and the record stored a `winner` with nothing to say the field had been
reduced. The verdicts read as "the compiled kernel is faster"; they meant "the
compiled kernel was the only one that could be timed". End-to-end rows are
unaffected — `measure_latency` just calls `run()`, so they raced the full field.

**Why it matters more than bookkeeping (sm_120, f16, device-resident):** with
all four NVIDIA matmul candidates raced for the first time, the
**compiler-emitted PTX lane wins at every shape** — 0.0095 / 0.0291 / 0.1930 /
1.4719 ms at 256/512/1024/2048³ against the hand-tuned delegate's 0.0155 /
0.0431 / 0.3202 / 2.4509 ms, i.e. **1.5–1.7× faster**. That candidate had been
excluded from every device measurement ever recorded. A biased corpus did not
merely mis-rank; it hid the fastest kernel in the registry.

**x86 outcome: follow-up required — no committed rows today, but the same gap.**

x86 has no rows in the corpus, so nothing is refused and no AVX-512 re-proof is
owed for the change itself. The contract still applies the moment x86 records
one, and the precondition is unmet: **neither x86 candidate implements
`measure_device_latency`** (`x86_generic_c` T1, `x86_aocl_dlp` T3). Any x86
device-timed row recorded today would skip both and cache an empty race — which
the new rule now catches (an all-untimeable race caches nothing) instead of
storing an arbitrary registration-order pick as a verdict.

For a CPU backend "device latency" means a host-side timer that excludes the
numpy marshalling, which is the same distinction that made the NVIDIA numbers
meaningful: end-to-end there was 91% host overhead and ranked the lanes
backwards. Owed on Princess-Luna (Zen 5, AVX-512) — **not gated on
`hardware_amx`**, which would skip on the only host that can produce it.

## Cross-backend sync `DELTA-OPERAND-ABI-SYNC-2026-08-30`

PR #653 changes a **shared Graph IR ABI**: the delta-rule family
(`gated_deltanet`, `kimi_delta_attention`, `modified_delta_attention`) now
declares its optional tensor operands in `graph_ir._KEYWORD_OPERANDS` as
`(gate, beta, decay)` and emits `has_gate`/`has_beta`/`has_decay` presence
flags from both frontends. All four backends consume this ABI, so all four are
assessed here per AGENTS.md.

**What was wrong.** Undeclared, the AST emitter appended keyword operands
*sorted by name*, so `gated_deltanet(q, k, v, gate=g, beta=b, decay=d)` emitted
them as `(beta, decay, gate)`. Order alone would not have been enough either:
with `[Q, K, V, %x]` the lone optional sits at index 3 whichever slot it fills.

**Load-bearing fact for every backend: no producer had ever set these flags.**
`has_gate`/`has_beta`/`has_decay` were read by four executors and written by
none. The compiled ROCm, NVIDIA and x86 deltanet lanes all compute
`need = 3 + has_gate + has_beta + has_decay` and raise when that disagrees with
the operand count — so with the flags absent they accepted **only** the
three-operand form and raised on any traced call carrying `beta`/`decay`. This
PR is therefore what makes those lanes reachable with optionals at all. That is
a behaviour change on three backends and each owes its own exact-device proof;
the Apple result does not transfer to any of them.

**x86 outcome: follow-up required — exact-device proof owed on AVX-512.**

`_execute_x86_compiled_deltanet` (and its backward peer) read the same three
flags and document the same operand order, so x86 is affected identically to
ROCm: the compiled lane accepted only the three-operand form and now becomes
reachable with `gate`/`beta`/`decay`.

Owed on Princess-Luna (Zen 5), which is the fleet's only AVX-512 host. **AMX is
not a Tessera target and no fleet box has it** — do not gate this evidence on
`hardware_amx`, or it will skip on the one machine that can produce it.

## Cross-backend sync `DELEGATE-CONTRACT-SYNC-2026-08-30`

PR #652 changed two **shared** runtime contracts, so all four backends are
assessed here per AGENTS.md:

1. `Candidate.accuracy_budget(region)` — a new hook on the shared arbiter
   base class. `candidate._as_runner()` now resolves the F4 oracle's budget
   through it instead of reading `accuracy_atol` off the class.
2. `DelegatedCandidate` gained a `name` override and a per-dtype contract
   *family* (`variants`), so one delegate may bind a different callee per
   storage dtype and still derive tier and budget from declared IR.

**Measured blast radius (37 registered candidates: nvidia 32, rocm 3, x86 2,
apple 0): exactly one overrides `accuracy_budget`** — `nvidia_mma_gemm_shipped`.
Every other candidate inherits the base implementation, which returns
`(self.accuracy_atol, self.accuracy_rtol)`: the same two values the arbiter
previously read directly, at the same call site. That equivalence is static,
not a measurement, so no sibling backend owes a device re-proof for change (1).

**x86 outcome: follow-up required.**

Change (1) is behaviour-identical for both x86 candidates (`x86_generic_c` T1,
`x86_aocl_dlp` T3): neither overrides the hook. No AVX-512 re-proof is owed.

Change (2) is unused, and x86 has the clearest case for it in the fleet.
**`x86_aocl_dlp` is a Tier-3 lane into AMD's AOCL-DLP — an actual vendor
library, so it is the canonical `provenance="vendor_library"` delegate**, the
one arm of `DelegateContract` that no delegate exercises yet (NVIDIA's is
`handwritten_kernel`). Declaring it would put a versioned third-party artifact
behind the contract, which is also the case Decision #11's amendment cares
about: a delegate's ABI/library version belongs in the autotune key, or an
AOCL upgrade silently invalidates stored measurements without invalidating the
cache.

Do not reuse the sm_120 tolerance numbers. AOCL-DLP is a CPU library with its
own accumulation order, and the delegate's budget must be measured on
Princess-Luna (Zen 5, AVX-512). **AMX is not a Tessera target and no fleet box
has it**, so x86 proof here means AVX-512 — never gate this on `hardware_amx`.

## Standing: AMX is retired, not merely unavailable (project direction, 2026-08-30)

**AMX is a dead end and is not a Tessera target.** It was Intel-only, and it
is superseded by **ACE (AI Compute Extensions)**, the matrix-instruction spec
agreed jointly by AMD and Intel. Read every "AMX not applicable (no fleet
hardware)" row below in that light: those rows are **closed by direction**,
not parked pending a hardware purchase. Do not scope AMX enablement,
benchmarking, or box acquisition, and do not treat an AMX row as owed work.

Consequences that bite in practice:

* **x86 native execution proof means AVX-512.** Zen 5 (Princess-Luna) has
  AVX-512 and no AMX; the NR2 Pro's Core Ultra 7 265F has neither.
* **Never gate a test on `hardware_amx` to mean "x86 hardware".** It skips the
  test on the only box that could run it. The two files noted in the sync
  block below were nearly marked that way.
* The compiler-side position is unchanged and already recorded in CLAUDE.md's
  Decision #19 discussion: the `tessera_x86` AMX ops stay an **IR-level
  contract with no `amx.*` lowering**, and only the `x86vector.*` / AVX-512
  half is live follow-on work. When a matrix lane is next needed here, the
  target is ACE.

Cross-backend sync `HOLLOW-GREEN-GATES-2026-08-30` — **shared test infra
changed; this backend has the one open gap.**
A pytest session ledger (`tests/_support/device_accounting.py`) now tallies
executed-vs-skipped per hardware family and fails the session when a family
skipped everything on a host that plausibly has the device.

Cross-backend sync `AVX512-MARKER-AND-AMX-CONSUMER-2026-08-30` — **this
backend owns the change.**

*x86 outcome: **closed 2026-08-30** (was follow-up required).*
`hardware_avx512` now exists across every registry that owns a marker —
`policy.MARKERS`, the PR expression and its four verbatim copies
(`validate.yml`, `validate.sh`, `setup_ubuntu.sh`, `tests_manifest.py`),
`pyproject.toml`, and a device family with a `/proc/cpuinfo` `avx512f` probe.
The x86 native lane is no longer invisible to the ledger. Measured:
Princess-Luna `avx512=True, amx=False` and `tests/device/x86/` **executes**
there (its one failure is identical on `main`, so pre-existing); the Mac
skips all three honestly.

**Only `test_native_vjp_execution_certificates.py` carries the marker, and
that boundary is the point.** It drives the AVX-512 elementwise runtime
directly (`device_arch == "x86_avx512"`, and it skips when either production
`tessera-opt` or the runtime is absent). `test_mpi_rank_collectives.py`
deliberately does **not** carry it: its schedule functions are `target="cpu"`
and it exercises MPI collectives, not the AVX-512 runtime. Marking it was a
review finding on PR #646 and was reverted — because
`DeviceLedger.hollow_lanes()` clears a family as soon as *any* of its tests
executes, a generic CPU test in the avx512 family would clear the lane on a
two-rank MPI run that never touched AVX-512 at all. That is precisely the
hollow state the ledger exists to detect, reintroduced through the marker.
**Rule this establishes: a test may only carry a hardware marker if it
exercises that hardware's runtime**; needing the same *host* is not enough.
The MPI packet keeps its honest `importorskip("mpi4py")` gate and remains
untracked by the ledger; giving it a marker of its own is a separate change.

Also corrected here: the same review found that the scripted edit which added
these markers had **duplicated the body of both files** (352 vs 182 and 121
vs 61 lines). CI did not catch it — the tests skip without `mpi4py`, and
duplicate `def`s merely shadow. Both files were restored from `main` and the
one legitimate marker re-applied by hand.

That work also fixed a live false red it turned up: `test_amx_int8_gemm.py`
is marked `hardware_amx`, but **nothing consumed that marker**, so on arm64
it FAILED at the AMX compile step instead of skipping. `conftest` now
consumes `hardware_avx512` and `hardware_amx` centrally, mirroring the
`hardware_nvidia` boundary — `tests/device/x86/` on the Mac goes
1 failed / 2 skipped → 3 skipped.

*Historical note on why the two files were left unmarked in #645:*

Two files under `tests/device/x86/`
(`test_mpi_rank_collectives.py`, `test_native_vjp_execution_certificates.py`)
were deliberately **left unmarked** rather than given `hardware_amx`. They
need AVX-512 and MPI, not AMX — and per the standing section above AMX is a
**retired** target, not a pending one, so `hardware_amx` will never be
satisfiable on any fleet box. Marking them that way would make them skip on
the only box that can actually run them, permanently. That would have
manufactured exactly the failure this work exists to prevent. Both
already skip honestly today (verified on the Mac: "production tessera-opt
and AVX-512 runtime are required"), so the gap is coverage of the ledger,
not a live false green.

Closing it means adding a `hardware_avx512` marker plus a `/proc/cpuinfo`
probe and a family entry, then marking those two files — a small change,
but one that alters selection for existing `compiler_avx512` tests and so
wants its own PR and its own before/after count on Princess-Luna.
`tests/unit/test_device_accounting.py::test_every_hardware_marker_belongs_to_a_family`
is the drift gate that will fail if a marker is added without a family.

*x86 execution evidence in this batch (Princess-Luna, Zen 5 AVX-512):*
`tests/unit/test_x86_optimizer_compiled.py` is **10 passed / 0 skipped**, and
re-run under `-W error::RuntimeWarning` after the Adafactor fixtures declared
`v_representation` it is 32 passed alongside the ROCm file — so the marked
representation now executes on this backend rather than only the legacy one.

Cross-backend sync `ADAFACTOR-BIAS-CORRECTION-2026-08-30` — **shared numerical
policy changed; per-backend outcome below.**
`optim.adafactor_decay` makes the Adafactor second-moment decay step-dependent
(`b2_t = b2*(1 - b2^(t-1))/(1 - b2^t)`), removing an early-step update
inflation of 1/sqrt(1 - b2^t) — 31.6x at step 1, 10.0x at step 10, 1.26x at
step 1000 for the default beta2. The correction is applied HOST-SIDE as a
scalar decay, so **no kernel ABI moves**: every physical kernel already takes
`beta2` as a scalar and receives the effective value instead of the nominal
one. The flat op gained an optional `step` kwarg matching the `adam`/`adamw`
ABI beside it.

Two contract details a backend owner needs to know. `state["v"]` now carries
the DEBIASED estimate rather than the raw EMA, so the state dict grew a
`v_representation` marker and a state without one is migrated on load rather
than misread. And an absent `step` is NOT treated as step 1 — `decay(b2, 1)`
is exactly 0, so defaulting would have made a stateful caller that never
passes one discard its own moments; such a caller keeps the legacy
uncorrected decay.

*x86 outcome: parity validated 2026-08-30 (was follow-up required).*
`tessera_x86_avx512_adafactor_*` takes `beta2` as a scalar and is unchanged;
`tests/unit/test_x86_optimizer_compiled.py` was migrated to pass `step`.
**The owed exact-device run is done.** On Princess-Luna (Zen 5, AVX-512, the
box that owns x86 execution) that file is **10 passed, 0 skipped**, including
`test_adafactor_factored_forward_and_backward` and
`test_adafactor_full_forward_and_backward`, which assert
`execution_kind == "native_cpu"` against the numpy reference. As on ROCm, the
hand-built state was unmarked and took the legacy `v_representation` branch;
the fixtures now declare the marker.

Cross-backend sync `P2-REVIEW-SHARED-PASSES-2026-08-29` — **15 shared MLIR
passes changed; only the Mac's fixture set could be run.**
The P2 code-review batch touched passes every backend lowers through:
`TesseraToLinalgPass` (rejection checks moved before IR creation),
`SymbolicDimEqualityPass` (transposeA/B in the contract + flow rules, and
malformed `dim_bindings`/`dim_sizes` now fail closed),
`AdjointCollectiveInsertionPass` (cotangent-array bounds),
`AutodiffPairedPass` (dynamic while state refused; erase re-checks use_empty),
`RegionAdjointInterface` (O(1) dense-checkpoint slot),
`ActivationRematerializationPass` (difference-array peak),
`WarpSpecLegalityPass` (transitive staged-data provenance),
`TileBufferArenaPass` (non-scalar element types),
`IRContractLegalityPass` (narrowing-accum restricted to same-domain pairs),
`MaterializeControlPayloadPass` (shared body-stub conflict),
`InsertRecomputePass` (real live-set), `LegalizeSpaceTime` + the CPU stencil
hook (orders 6 and 8 implemented; unimplemented orders refused), and
`AsyncPrefetch` (memory-write dependence).
Evidence produced: `lit tests/tessera-ir/` **437 discovered, 396 passed, 41
unsupported, 0 failed** on the Mac (M1 Max, brew LLVM/MLIR 23.1.0, assertions
OFF), plus per-finding reproductions with controls. **Not evidence for this
backend's own fixtures.**

*What this queue must run.* `test_x86_plugin.py::test_x86_kernel_runs_and_matches_numpy`
including the new `FusedRegion(epilogue=("bias","relu"), prologue=("gelu",))`
chain added to `_CHAINS` — those lanes skip honestly on the Mac. The fused
scalar body now emits k-outer with a zeroed row accumulator whenever a prologue
is present, so the prologue activation runs K times per row rather than N*K;
the epilogue-only path is byte-for-byte unchanged. Host-compiled with clang on
the Mac and checked against `FusedRegion.reference` across 9 region shapes
(<=2.4e-7), which is a numerics check, not an AVX-512 one.

Cross-backend sync `LINUX-BASELINE-2604-LLVM231-2026-08-29` — **this is the migrated host; AVX-512 execution unchanged.**
The Linux baseline moves to **Ubuntu 26.04 LTS** and the compiler-backbone pin
tightens from "LLVM/MLIR 23.x" to **23.1.x exactly**; `scripts/setup_ubuntu.sh`
now FAILS on any other Ubuntu release rather than warning. `CLAUDE.md`'s host
record moved in the same change, because leaving it at 24.04 pointed this
project's own instructions at a bootstrap command that exits immediately.

Measured on the migrated box (`Princess-Luna`): Ubuntu 26.04.1, LLVM/MLIR
23.1.0 (assertions OFF), ROCm 10 series (HIP 7.15), repo at
`~/programming/tessera`, ssh on the default port.
*x86 outcome.* The x86 backend shares this box, so the same migration
applies. Native AVX-512 kernels build and the full `lit` suite is 425/425 there
post-migration, so nothing in the x86 lane depends on the 24.04 baseline.
Cross-backend sync `DEVICE-PROOF-DELIVERED-2026-08-29` — **the native
half this queue owed is DONE.**

Run on Princess-Luna (Zen 5, AVX-512, Ubuntu 26.04.1, LLVM/MLIR 23.1.0), from a
clean worktree at `f65f9b3b` configured with `TESSERA_BUILD_X86_BACKEND=ON` —
i.e. with the native AVX-512/AMX kernels actually compiled, which arm64 cannot
do.

**`lit tests/tessera-ir/` is 425/425.** That closes the open question on the two
x86 P0s from PR #635 (f16 refused rather than decoded as bf16; `fused_epilogue`
refusing rather than dropping the activation). Both are *refusals*, so the risk
was never that they fail — it was that they narrow a configuration which
previously lowered AND executed correctly. On the host that builds the real
kernels, nothing regressed.

Also confirmed here: the `CMAKE_SYSTEM_PROCESSOR` gate added for arm64 still
selects the native kernels on an x86 host — the build compiled them and no
"x86 native kernels skipped" line appeared.

Cross-backend sync `SHARED-CONTRACTS-P1-REVIEW-2026-08-29` — **follow-up required on the native half.**
PR #638 changes four SHARED contracts, so each backend records its own
outcome rather than letting the queues drift:
1. **Float `ne` is now UNORDERED** (`TesseraToLinalgPass`). `arith.cmpf one`
   is false when either operand is NaN; IEEE-754 and numpy define `!=` as the
   negation of `==`, so `NaN != NaN` is true and `x != x` — the idiomatic NaN
   test — silently never fired. eq/lt/le/gt/ge stay ordered.
2. **Control-flow predicate forms** (`LowerControlFlowToSCFPass`): boolean and
   signless-integer conditions lower instead of crashing; explicitly
   signed/unsigned integer predicates are refused, because `arith.cmpi`
   requires signless operands and cannot express them at all.
3. **Symbolic-dim while results** (`SymbolicDimEqualityPass`) are seeded from
   the condition's forwarded values, not the init/yield position.
4. **Recompute purity is derived** (`InsertRecomputePass`): an op with no
   effect attribute must be provably memory-effect-free, so an RNG draw or an
   opaque call is no longer marked recomputable.
*x86 outcome.* Three of the four are shared-IR only, but the composed-layout
fix in this PR is x86-specific and needs this box: `materializeX86ComposedLayouts`
applied rem/div to EVERY basis leaf, wrapping coordinates at the declared
extent so two distinct coordinates aliased one address. The slowest leaf now
keeps the whole remaining quotient, matching what `TileToROCM.cpp` has always
emitted for the same shared carrier. Verified by lit on arm64; **the native
AVX-512 lane still owes an execution check** that no address aliasing survives
in a real kernel.

Cross-backend sync `FOUNDATION-LLVM231-REVIEW-P0-2026-08-29` — **action
required: two lowering P0s landed and a new host-architecture build gate needs
confirmation on a real x86 host.**

*Foundation (all backends).* The LLVM/MLIR major pin is unchanged at **23**;
the Mac moved from a manual pre-release `23.1.0git` prefix to Homebrew's
production `llvm` keg **23.1.0** (the old prefix is deleted). This box stays on
apt.llvm.org `/usr/lib/llvm-23`. **No fleet box has an assertions-enabled LLVM
any more** — which matters here specifically: the open `TileToX86Pass`
in-pass `getOrLoadDialect` item below is an assertions-only hard error and is
now invisible on *every* machine, so its "does not reproduce" status is
provisional (Decision #19). Python/deps: the `numpy<2.2` venv cap **can be
dropped** — `pyproject.toml` now skips numpy/scipy stubs
(`follow_imports = "skip"` **plus** `follow_imports_for_stubs = true`), keeping
`python_version = "3.10"` while making the mypy ratchet independent of the
installed numpy. Also: `check-{clifford,ebm,spectral}` no longer hardcode
`llvm-lit`, and driver discovery now requires a candidate binary to **start**,
not merely exist (a tree from an uninstalled toolchain otherwise wins).

*The build gate that needs this box to confirm it.* `src/CMakeLists.txt` now
adds the native `tessera_x86_backend` kernel subdirectory only when
`CMAKE_SYSTEM_PROCESSOR` matches `x86_64|AMD64|amd64|i[3-6]86`; the
hardware-free `tessera_x86` Target IR dialect (a separate subdirectory) is
always built. On arm64 this makes `ninja -C build` complete with
`TESSERA_BUILD_X86_BACKEND=ON` and takes `lit tests/tessera-ir/` from **414/425
to 425/425** — the 11 phase2 x86 fixtures now run on the one fleet host
*without* AVX-512, which per Decision #19's standing lesson is the only host
whose green result on them is evidence of portability. **Confirm on this box
that the regex still selects the kernels**: a gate that silently skipped them
here would disable the AVX-512 kernel build on the only machine that has the
ISA. Check `cmake` prints no "x86 native kernels skipped" line, and that
`build/src/compiler/codegen/tessera_x86_backend/` still produces its library.

*The two P0s this box owns.* Both in `src/transforms/lib/TileToX86Pass.cpp`,
both previously **silent wrong answers**, now fail closed via a completeness
walk after pattern application (an `emitError` inside a pattern that returns
`failure()` prints but does not fail the pass — the driver exited 0):
1. **f16 routed to the bf16 kernel.** The patterns accepted `isF16()` but
   called `tessera_x86_{amx,avx512}_gemm_bf16`, whose ABI carries no dtype
   selector and whose kernel decodes each `uint16` as bf16. f16 `1.0`
   (`0x3C00`) is read as bf16 `≈0.0117` — every element wrong, with all IR
   types self-consistent so no verifier objected. Now rejected with a named
   diagnostic; operand element types must also match.
2. **`fused_epilogue` dropped the activation.** The epilogue was emitted only
   inside `if (hasBias)` and only for a static bias, and RELU was mapped to
   `tessera_x86_epilogue_bias_fp32`, which applies **no activation**
   (`kernels/epilogue.cpp`). Unsupported configurations replaced the op with
   the bare GEMM result. Now diagnosed and refused (Decision #21).
   Only `none` and `gelu` have kernels; adding a RELU kernel would widen what
   lowers and is the natural follow-up.

Verified so far by lit on arm64 only
(`tests/tessera-ir/phase2/x86_dtype_and_epilogue_fail_closed.mlir`, plus the
existing 11 fixtures). **This box owes the native half**: `ninja -C build` with
the kernels actually compiled, `lit tests/tessera-ir/`, and the AVX-512 device
lane, to confirm the guards did not narrow a configuration that previously
lowered and executed correctly.

Cross-backend sync `IKF-INTRA-KERNEL-CONTRACT-2026-08-27` — **deferred with
reason; AVX-512 execution unchanged.** The IKF-1 intra-kernel measurement
plan (`docs/audit/compiler/INTRA_KERNEL_FEEDBACK_PLAN.md`, PR #634) targets
GPU-style pipelined kernels first (ROCm gfx1151). On x86, intra-kernel
visibility is already owned by the TPROF-X86 lanes (independent
host/raw/TSC/perf clocks, permission- and multiplex-aware `perf_event_open`,
ASLR-safe IBS symbol correlation) with claim-disciplined artifacts.
Indexed-slot instrumentation of tiled CPU kernels is coherent in principle —
invariant TSC via `rdtscp` is the constant-rate clock analog — but has no
consumer until a measured need appears; adopting it without one would violate
Decision #29. Revisit when a CPU cost-model coefficient needs per-region
labels that perf/IBS sampling cannot provide.

Cross-backend sync `X86-AVX512-IMAGE-ADMISSION-2026-08-27` — **load safety and
post-change Zen 5 numerical closure complete.** The monolithic
AVX-512 image no longer constructs four `__m512i` FFT permutation vectors at
ELF load time: their bit-identical lane maps are constant-initialized scalar
tables and are loaded only inside admitted AVX-512 entry points. The legacy
runtime loader now consults the canonical complete-feature authority before
`ctypes.CDLL`, matching content-addressed native-image admission. On the local
AVX2 Threadripper the rebuilt image has no FFT translation-unit initializer,
direct `dlopen` returns normally, runtime admission declines the image, and the
formerly crashing solver test collection completes without SIGILL. A clean
Ryzen AI Max+ 395 native rebuild produced digest
`5aee2d5a98c7abc899c765436a7b505c53b9c544f60d92da07697b0c7dab287c`;
its symbol audit has no FFT static initializer, direct `dlopen` succeeds, and
the pinned-image packet passes all 41 FFT plus 38 solver cases (79/79). This is
exact post-change evidence, not a corollary from the prior image or source lane
maps.

Cross-backend sync `CUDA-SOLVER-KRYLOV-SCALE-2026-08-27` — **NVIDIA-owned
physical expansion; AVX-512 execution unchanged.** The additive shared
packager contract is target-locked to `nvidia_sm120`; cooperative CUDA grids,
resident Arnoldi state, CTA reductions, and native f16/bf16 `mma.sync` matmul
have no x86 runtime or ISA consumer. Existing host matrix-free solver evidence
does not inherit the dense CUDA performance result, and CUDA evidence does not
promote an AVX-512 CG/GMRES row. A future x86 resident solver requires its own
threading/reduction schedule, numerical packet, and performance ratchet.

Cross-backend sync `CUDA-SOLVER-FAMILY-2026-08-27` — **NVIDIA-owned physical
expansion; AVX-512 execution unchanged.** Shared residual-product packaging
now retains authored matmul numeric policy, and a generic `linear_solver="cg"`
contract no longer silently executes GMRES. CUDA's unary/reduction/predicate/
where/IEEE-matmul children and single-launch diagonal-SPD CG state are not x86
evidence and change no host ABI, AVX-512 kernel, or performance row. A future
x86 CG promotion requires an x86-owned package and runnable host evidence.

Cross-backend sync `CUDA-SOLVER-IFT-PILOT-2026-08-27` — **NVIDIA-owned
physical corollary; AVX-512 solver evidence unchanged.** The shared
diagonal-sqrt and general solver contracts gained explicit SM120 admission,
CUDA binary residual replay, and architecture-owned CUDA packages. No x86 ABI, AVX-512 kernel, selector, or
performance row changed, and the CUDA packet is not evidence for the x86
general solver.

Cross-backend sync `CUDA-BINARY-SPECTRAL-JVP-2026-08-27` — **NVIDIA-owned
physical closure assessed; AVX-512 parity unchanged.** The new SM120 binary
package and CUDA spectral tangent accumulator change no x86 ABI or schedule.
x86 retains its independently proven binary arithmetic and compound spectral
JVP routes; CUDA device numerics and reduced-storage evidence transfer no host
claim.

Cross-backend sync `CUDA-SPECTRAL-JVP-NUMPOL-2026-08-26` — **CUDA closure
assessed; AVX-512 parity remains independent.** NVIDIA's public digest-bound
JVP child, cuFFT Schedule→Tile profile, and f16/bf16 CUDA ABIs change no x86
kernel or schedule. Existing AVX-512 spectral evidence remains authoritative;
no SM120 result is counted as host proof.

Cross-backend sync `CUDA-OPTIMIZER-VJP-2026-08-26` — **shared plugin/lineage
carrier updated; x86 disposition unchanged.** NVIDIA is now an exact owner for
the shared optimizer and Adafactor reverse families. AVX-512 retains its own
SGD, Momentum/Nesterov, and full/factored Adafactor packages; Adam/AdamW remain
explicitly fail closed on x86 because no physical reverse consumer exists.
CUDA PTX and `sm_120` certificates transfer no host evidence.

Cross-backend sync `TSOL-CUDA-POLICY-V1-2026-08-26` — **NVIDIA-owned physical
package assessed; AVX-512 parity remains independently validated.** The CUDA
spectral ABI and SM120 logical-complex capability row do not alter the x86 v8
ABI, schedules, dtype policy, or host certificates. The CUDA host cannot load
or execute this workspace's AVX-512 entry points, so no x86 numerical rerun or
evidence is claimed here; after `X86-AVX512-IMAGE-ADMISSION` it safely declines
the image before `dlopen` instead of taking an illegal instruction. The
existing target-owned packet remains the x86 proof. CUDA JVP/Schedule admission was subsequently closed under
`CUDA-SPECTRAL-JVP-NUMPOL` without changing the x86 row.

Cross-backend sync `TSOL-POLICY-PHYS-1-8C8G-2026-08-26` — **Order 8c–8g
AVX-512 bounded package landed and is independently host-proven.** The v8 x86
package consumes rank/shape/element-stride descriptors without Python
`ascontiguousarray`, including negative and interior-axis strides. Forward and
reverse support explicit `n_fft >= window` (including n=20/window=15), odd
lengths, and one-sided or full-complex spectra. Independent NumPy/Python-VJP
packets cover non-contiguous axis-1/axis-2 operands and full-spectrum adjoint
weighting; the reverse Schedule→Tile digest binds
`native_runtime_stride_descriptor_v1`. Streaming state now chains policy,
window, tail, counters, and parent-state digests and rejects lineage drift, but
that target-neutral oracle is not an AVX-512 streaming execution claim.
Per-batch windows now right-align and broadcast across transform batches in
forward, inverse, and both native adjoints; `dwindow` reduces exactly over the
broadcast axes and that identity is Schedule→Tile digest-bound. The physical
streaming entry consumes original chunk strides plus a canonical tail and
emits frames/next-tail without Python framing or concatenation. Runtime-origin
state certificates bind the artifact and parent lineage. Independent forward,
Python-VJP, and chunk/monolithic packets pass on this AVX-512 host. No x86
evidence transfers to gfx1151, CUDA, or Metal. The separately executed
gfx1151 expanded reverse packet is architecture-owned and does not replace or
augment these AVX-512 certificates.

Cross-backend sync `TSOL-POLICY-PHYS-1-8B-2026-08-26` — **Order 8b parity
validated on the AVX-512 host.** Centered STFT and centered/cropped ISTFT now
execute arbitrary normalized logical axes for C-contiguous tensors. Native
package packing uses Schedule→Tile-bound `outer`/`inner` dimensions rather than
a Python transpose, and both forward and reverse pass the nontrivial
`(outer, inner)=(2,3)` NumPy/Python-VJP packet for f32/f16/bf16; f32 also
satisfies the native forward/adjoint identity. Negative-axis normalization and
extent-overflow ABI regressions are pinned. Non-contiguous views still fail
closed and are not claimed as physical stride support. Full spectrum, broader
lengths, broadcasting, true strides, and streaming remain open; gfx1151
evidence was not transferred.

Cross-backend sync `TSOL-POLICY-PHYS-1-8A-2026-08-26` — **Order 8a parity
validated on the AVX-512 host.** The native compound package now owns centered
constant/reflect padding and centered or explicitly cropped ISTFT output for
the bounded n=16/n=18 final-axis envelope. f32, f16, and bf16 storage execute
with f32 accumulation; the native reverse matches the independent Python VJP
and centered-reflect STFT satisfies the forward/adjoint inner-product identity.
The Schedule→Tile digest binds center, pad mode, crop, and output length.
Non-contiguous storage, unsupported lengths, and altered identities fail
closed. Full-spectrum, broader explicit transform lengths, broadcasting, true
strides, and streaming state remain open in Order 8. No x86 evidence transfers
to ROCm, CUDA, or Metal.

Cross-backend sync `AD-TSOL-STFT-GFX1151-2026-08-26` — **gfx1151 Order 7
closure assessed; x86 parity remains independently proven.** The AMD direct-DFT
kernel and its certificates transfer no AVX-512 evidence. The existing x86
packed-C2R n=16/n=18 f32/f16/bf16 package retains its own host proofs. The
shared compound-spectral Schedule→Tile carrier now binds
`numeric_policy={storage,accum=fp32}` separately from reduction order; x86
metadata regeneration and Tile identity validate it. Order 8 owns broader
policy on both architectures.

Cross-backend sync `E2E-REAL-6F-EXACT-CERT-2026-08-26` — **all 10 declared x86
native-VJP families exact-host certified on AVX-512.** The all-family packet
runs independent numerical oracles and requires runtime-origin
`x86_avx512` attestations before exact set equality with the live plugin
registry can pass. This includes factored Adafactor, SGD/Momentum, Lion,
attention, normalization, losses, sequence mixer, and spectral reverse.
Test-double launches remain `runtime_unattested`. No ROCm, SM120, or Apple
evidence is inferred; those targets retain their own packets and hardware
requirements.

Cross-backend sync `BOUNDED-GATE-RELAXATION-2026-08-26` — **AVX-512
STFT/ISTFT backward expanded through stored-bin vectorization and low-precision
envelopes; MPI rank transport started.** Content-addressed native packages execute the exact transpose
of uncentered, one-sided, last-axis f32 STFT/ISTFT with explicit hop,
`n_fft == window`, and uncropped ISTFT length. Signal/spectrum and window
cotangents match the independent Python VJP oracle. The STFT frame adjoint now
uses packed C2R with proven interior-bin half weights and real DC/Nyquist
projection; n=18 mixed-radix ragged batches and explicit f16/bf16 two-byte
storage ABIs pass with f32 accumulation. Factored Adafactor also executes via
the public family plugin and emits a tamper-evident execution certificate
binding its topology and compiler spine. Unsupported policy,
shape, dtype, axis, target, or altered digest fails before launch. The shared
bounded symbol-body `control_scan` reverse also lowers and passes its direct
compiler regression. DIST-NATIVE-1 now lowers all five explicit collective SSA
forms through Schedule→Tile into a content-addressed rank-local MPI artifact.
The artifact binds Schedule hash, communicator, ordered subgroup, reshard plan,
issue ordinal, topology, dtype, and shape. A project-local bundled MPICH
4.1.2/`mpi4py` environment executed the checked-in two-process numerical packet:
all five collectives and a reordered two-rank derived communicator pass, while
order, subgroup, artifact/topology digest, dtype, and shape mismatches fail in
shared admission before transport. This is exact x86 host MPI evidence, not an
NCCL/RCCL or mock promotion; a >2-rank proper-subgroup packet remains open. The composed-layout
review changed only the duplicated ROCm/CUDA physical emitters; x86 already
uses the canonical quotient-retaining layout algebra, so no x86 schedule or
ABI change was required.

Cross-backend sync `W4-EFFECTS-1-E5-2026-08-25` — **one physical family carrying an admissible effect, end to end; x86 outcome: **parity VALIDATED (AVX-512 host)**.** Same family through `x86_rng_compiled` with `execution_kind=native_cpu` asserted exactly. Replay from the recorded product is bit-identical, and the cross-target row shows this host and gfx1151 produce the same bits from the same product.


Cross-backend sync `W4-EFFECTS-1-E4-2026-08-25` — **ordered-collective
recorded products (identity only); x86 outcome: parity validated (host-side analysis only).** The product
binds communicator, issue order, reduction algorithm and topology; the
verifier rejects a permuted order and a changed tree under an identical
order. Order evidence comes from the deterministic mock-mesh executor.
Nothing in the AVX-512 lane changes: this slice is host-side recording and verification with no kernel or numerical effect. The mock-mesh order evidence runs here.


Cross-backend sync `W4-EFFECTS-1-E3-2026-08-25` — **shared state-lineage
identity change; x86 outcome: parity validated, no behaviour change.** Same
change as the rocm entry, and the same evidence: the f32 default keeps every
existing lineage id byte-stable, so the AVX-512 stateful packages
(Lion/Adafactor/sequence-mixer) keep their digests. The E3 content-digest
binding is additive.


Cross-backend sync `W4-EFFECTS-1-E2-2026-08-25` — **shared autodiff gate
change (AutodiffPairedPass); x86 outcome: parity validated, no behaviour
change on this backend.** Same gate split as the rocm entry; it is a
diagnostic refinement over a fail-closed check, not a relaxation. Validated
on the AVX-512 host with the same lit and autodiff suites. The Python-side
call-form classifier that decides which draws may carry a product lives here
too (`stochastic_product_for_call`), and its verdicts are pinned against the
op's MEASURED behaviour rather than a convention.


Cross-backend sync `W4-EFFECTS-1-2026-08-25` — **UPDATED 2026-08-25 (slice E1
landed): shared recorded-product carrier + verifier implemented in Python;
x86 outcome: still follow-up required, no x86 surface consumes it yet.** Same
carrier as the rocm entry. E1 is host-neutral Python with no target coupling,
so nothing in the AVX-512 lane compiles through it and no evidence is claimed.
x86 remains the natural home for the E2 keyed-RNG slice, whose acceptance bar
is bit-identical replay of a recorded dropout region; E1 already demonstrates
that property against the live S4 generator at the library level.

Cross-backend sync `SPECTRAL-PAYLOAD-CHAIN-2026-08-25` — **shared
Schedule->Tile spectral identity contract + pipeline carrier ordering; x86
outcome: parity validated (AVX-512 host).** Same contract change as the rocm
entry; x86 is the producer target exercised end to end here (the spectral
suite runs `target="x86"`, arch `zen5-avx512`). Validated: spectral suite 12/12
with `tessera-opt` live, including the new co-edit and payload-swap rejections;
x86 spectral compiled lane green; no numerical change (identity verification
only).


Cross-backend sync `SCHEDULE-AUTHORITY-RESHARD-2026-08-24` — **SO-3 exact Zen 5 regression and shared W5.4 mock boundary closed; native multi-rank remains open.** Compound spectral producers now infer their fused-stage action DAG, bind roles/resources into one Schedule Object, and stamp its digest through Schedule→Tile; the complete compiled AVX-512 spectral suite remains numerically unchanged on the Ryzen AI Max+ 395. Placement emits exact mesh-sized local-shard/collective SSA and executes every movement form on the deterministic mock mesh. Mock execution transfers no MPI/OFI/SHMEM proof and cannot satisfy DIST-NATIVE-1. `NUMPOL-CARRIER-1` (queue row 3b) owns the generalized S5 carrier; no x86 Target policy change is implied.


Cross-backend sync `SO3-INFER-EDGES-2026-08-24` — **shared W2.1/W5.2e
dependence-inference semantics + MegaMoE R3 producer; x86 outcome: parity
validated (AVX-512 host).** Same shared-analysis correction as the rocm
entry. x86 hosts the R3/composition analysis itself, so this backend is the
regression gate for the change: the composition-cost, graph-dataflow, and
MegaMoE suites pass on this host against the corrected semantics, with no
generated code or numerical change (analysis is prune/rank-only).


Cross-backend sync `NUMPOL-CARRIER-1-2026-08-24` — **shared Schedule→Tile
`numeric_policy` carrier contract (integrated-plan queue row 3b); x86
outcome: follow-up required.** Newly owned row, nothing implemented yet.
x86 has no fragment type, so it has NO carrier today — the accumulator
contract stated at Graph IR does not exist by the time the AVX-512 emitters
pick an instruction (Decision #32's original defect, on this backend in its
purest form). The row's acceptance names bit-identical existing x86 outputs,
so this backend is both a consumer of the contract and a regression gate for
it. Clean Zen 5 evidence required for any realizability verdict (FORGE §1.3).


Cross-backend sync `LAYOUT-ALG-APPLE-PHYSICAL-2026-08-24` — **shared ABI
assessed; no x86 physical change.** Apple now exports the existing C++ rank-2
plan through the native layout ABI for its MSL emitters and owns fresh M1 Max
proof. The four x86 core GEMMs continue to include the header authority
directly; Metal source templates, simdgroup scheduling, and Apple evidence
transfer no CPU ISA, host-admission, or performance claim.

Cross-backend sync `LAYOUT-ALG-L5-X86-2026-08-24` — **x86 composed-layout
consumer and exact CPU proof closed for the shared materializable set.**
`tessera-tile-to-x86` now re-runs the native C++ layout proof, expands tuple
codomains only as products of independently proven scalar maps, and emits exact
i64 mixed-radix `div/rem` arithmetic for static, bounded-dynamic, nested, and
static tuple-product layouts. CPU-owned guards reject negative or out-of-range
coordinates, nonpositive dynamic extents, and negative dynamic strides before address arithmetic. The generated
LLVM returns the independent expected values on both the local AVX2
Threadripper and the AVX-512 Ryzen AI Max+ 395 host; four malformed-runtime
controls fail closed on each. Non-affine and non-separable tuple codomains stay
outside the shared admissible set rather than being flattened.

Cross-backend sync `LAYOUT-ALG-L4-X86-2026-08-24` — **core AVX-512 GEMM index
authority and exact-host proof closed.** The f32, f64, bf16, and u8s8/VNNI
microkernels now derive every A/B/C rank-2 offset through the same header-only
C++ authority used by Tile materialization; their architecture-owned loop
nests and intrinsics are unchanged. Odd dimensions and vector tails pass an
independent scalar oracle on the AVX-512 Ryzen AI Max+ 395 host. The local
Threadripper AVX2 host now rejects AVX-512 images before `dlopen` instead of
risking `SIGILL`; deterministic admission tests cover both outcomes. This
closes the x86 core-matmul part of L4, not a composed-layout Target consumer or
an AMX claim.

Cross-backend sync `LAYOUT-ALG-L3-L5-DYNAMIC-2026-08-24` — **shared proof,
carrier parity, and x86 physical materialization are closed for the shared
admissible set.**
Factorization/residency and Schedule Object v2 proof fields are portable. The
new tuple-product Tile carrier is registered and the x86 target pass now
materializes it through exact scalar CPU arithmetic. CUDA/ROCm device results
and GPU schedules do not transfer. The core AVX-512 GEMM templates consume the
shared rank-2 authority independently.

Cross-backend sync `DYNAMIC-COMPOSED-SM120-2026-08-24` — **shared carrier
parity and x86 scalar-affine materialization are closed.** Nested outer
shape/stride trees with dynamic scalar-affine leaves now verify in Tile IR and
the x86 target pass consumes that canonical operand order with runtime guards.
The CUDA strided ABI and RTX proof still transfer no AVX-512 schedule or host
evidence. Non-affine carriers remain fail closed.

Cross-backend sync `SCHEDULED-MATMUL-TAIL-EPILOGUE-LDS-2026-08-24` — **shared
Graph lineage assessed; GPU physical work not applicable.** Optional matmul
bias and residual are now ordered Graph SSA operands, but the scheduled x86
consumer rejects the fused form until an AVX-512-owned descriptor/epilogue is
implemented. CUDA K-tail staging, reduced f16 stores, ROCm LDS ownership, and
RTX/Radeon evidence change no CPU loop nest or selector. Dynamic/nested
composed-layout materialization remains carrier-only for x86 too.

Cross-backend sync `SM120-MACRO-CTA-2026-08-24` — **not applicable to x86
physical lowering.** CUDA CTA/warp ownership, f16/bf16 two-stage `cp.async`
shared A/B staging, M/N zero-fill tails, barriers, launch geometry, and RTX
5070 profiling change no CPU loop nest, cache blocking, AVX-512/AMX ABI, or
exact-host evidence. The shared composed-layout carrier itself is unchanged.

Cross-backend sync `SM120-SCHEDULED-LICM-2026-08-24` — **not applicable to x86
codegen.** This is a private NVIDIA MLIR-to-PTX pipeline optimization with RTX
5070 evidence. x86 retains its CPU tiling/vectorization authority; CUDA warp,
CTA, shared-staging, and selector conclusions do not transfer.

Cross-backend sync `SM120-BLOCK-COORDINATE-2026-08-24` — **not applicable.**
The target-owned CUDA CTA coordinate operation changes no x86 loop nest,
AVX-512/AMX address calculation, runtime ABI, or exact-host evidence.


Cross-backend sync `CUTE-LAYOUT-MATERIALIZE-1-2026-08-23` — **shared static
affine coordinate ABI; x86 outcome: not applicable to physical lowering.**
The linear-base producer changes no AVX-512 address form, host ABI, or Zen 5
evidence. NVIDIA's SM120 view mapping and RTX 5070 proof are not an x86 layout
consumer or host proof.

Cross-backend sync `ROCM-CI-HSACO-SERIALIZE-2026-08-23` — **ROCm-owned host-free
CI serialization lane; x86 outcome: not applicable.**
x86 emits host code through the LLVM/JIT path rather than a separate GPU code
object, so there is no hsaco-equivalent artifact to serialize and no analogous
blind spot: the x86 Target IR is already exercised in CI by the lit lane
(`TESSERA_BUILD_X86_BACKEND=ON`). No AMX/AVX-512 evidence is involved.

Cross-backend sync `CI-BACKEND-CAPABILITY-SKIP-2026-08-23` — **Apple-owned
pytest capability gate; x86 outcome: not applicable by design.**
x86 deliberately cannot use a `--help` probe: the x86 executable pass is
**always** registered so it fails closed with a rebuild diagnostic, which is
exactly why `tests/tessera-ir/lit.cfg.py:137` probes the dialect directly with a
`!tessera_x86.tile` load-time fixture instead. That mechanism also guards the
assertions-enabled registration regression behind Decision #19, so it is
intentionally kept, not replaced. No AMX/AVX-512 evidence is involved.


Cross-backend sync `NVIDIA-AOT-PACKAGE-V1-HARDEN-2026-08-22` — **NVIDIA-owned
fatbin/cubin runtime admission; x86 outcome: not applicable.** CUDA image
metadata, driver admission, and NVRTC fallback transfer no x86 shared object,
cache identity, physical schedule, AVX-512/AMX ABI, or exact-host evidence.

Cross-backend sync `NVIDIA-FFT-WORKSPACE-1-2026-08-22` — **NVIDIA cuFFT
foundation landed; x86 outcome: parity validated/no physical change.** The CUDA
package's reusable-plan and explicit-workspace contract transfers no cuFFT
handle, device workspace, schedule, or RTX evidence to AVX-512. x86 retains its
architecture-owned FFT package and bounded digest-keyed workspace.

Cross-backend sync `NVIDIA-RNG-PHILOX-CORE-2026-08-21` — **NVIDIA parity
exact-device validated; x86 outcome: parity validated/no physical change.** The CUDA backend's
new typed four-mode directive consumes the shared explicit Philox4x32-10
key/counter identity. x86 retains its architecture-owned distribution package,
runtime ABI, and exact-host evidence; no AVX-512 image, schedule, or evidence
transfers to sm_120.

Cross-backend sync `JIT-CACHE-BLOCK-2026-08-23` — **vectorize-lane
cache blocking landed: flat ~139-161 GFLOP/s across n=512-2048 (was
77/45/43 decaying), plus two structural fixes the loop surfaced.**
Sweep result (Strix Halo/Zen 5, env `TESSERA_JIT_CACHE_TILES`): tiling
M or N at the cache level made things WORSE (18-35 GFLOP/s — strided
cache-tile views defeat the inner kernel's vector loads); K-only
chunking won, and shrinking KC to the register k-tile (16) won
outright — 161/144/139 at 512/1024/2048. That config is really a loop
interchange: the k-chunk loop hoists outermost so a (16 x N) B
row-panel stays cache-resident across the whole (i,j) sweep. Pinned as
the default `{0,0,16}`. Structural fixes: **(1)**
`ConvertVectorToSCF` staged transfers through `memref.alloca`s INSIDE
the loop nest (scf.for is no AutomaticAllocationScope) — per-iteration
`llvm.alloca` overflowed the stack at invoke under two-level tiling
(~65k inner iterations at n=512) and was silently costing the
single-level lane too; switched to `full-unroll`, which alone lifted
single-level n=512 from 69 to 94.5 GFLOP/s. **(2)** The vectorizer
unconditionally rewrites the cache-level `tensor.insert_slice` into a
whole-tile transfer pair (64 KB vector SSA values); a
`demoteLargeFullTileTransfers` rewrite restores insert_slice form for
pairs ≥8 KB so bufferization makes them in-place. **(3)** Acceptance
check: `vectorize_children` "succeeds" having vectorized nothing (a
non-dividing KC left the matmul as scalar loops at ~1 GFLOP/s); a
candidate now counts only if no `linalg.matmul` survived, else the
chain falls back (two-level → single-level → scalar). Correctness:
odd/rectangular shapes (130x257x64, 257³, 1000³) verified; full packet
green with the lane on and off; HIP dlopen coexistence retained.


Cross-backend sync `JIT-VECTORIZE-UNGATED-2026-08-23` — **the
`TESSERA_JIT_VECTORIZE` GEMM lane now actually vectorizes on LLVM 23:
3.4 → 106.6 GFLOP/s at n=256 (AVX-512 host; 69.0 at 512, 44.4 at 1024,
correctness within the reassoc GEMM tolerance).** Deep-loop findings,
each with a control: **(1) the LLVM-23 scalar carve-out was closed on a
wrong root cause and had never been re-checked** — every fleet box is
LLVM 23 and the compat test was Darwin-gated, so the gate itself kept
the vectorized path unexercised everywhere (the Decision #19
standing-lesson pattern); the recorded bufferization abort no longer
reproduces (verified with the registration absent — the gate removal,
not the registration, unblocked the lane). The tensor
SubsetOpInterface external models are now registered at engine setup
regardless (their absence is MLIR's abort-not-failure path when
bufferization queries an insert_slice).

> **Corrected 2026-08-23 (M1 Max, apple plan `APPLE-VECTORIZE-1`).** The
> abort *does* still reproduce, and the tensor-only registration was
> incomplete. The lane emits `vector.transfer_write` into a tensor, and
> the `vector` dialect promises `SubsetInsertionOpInterface` for it;
> `linalg` carries the same promise. On Darwin the first vectorized
> compile died with `LLVM ERROR: ... promised by dialect 'vector' but
> never implemented`. **This host could not have falsified the claim:**
> the promise check is `#ifndef NDEBUG` (`mlir/IR/OpDefinition.h`,
> `getInterfaceFor`) and the apt.llvm.org LLVM 23 used here is an NDEBUG
> build, so it silently loses the interface (conservative extra copies,
> still correct) instead of aborting. The Mac's LLVM 23.1.0-rc1 has
> assertions on and is currently the only box in the fleet that can
> falsify an MLIR contract claim of this kind — treat any "this MLIR
> abort no longer reproduces" conclusion reached here as provisional
> until it is re-run there. All three registrations (`tensor`, `linalg`,
> `vector`) are now in `tools/tessera-jit`.
>
> **Re-taken on this host the same day, so this is not a Mac-only claim.**
> `llvm-config --assertion-mode` here reports **OFF**, confirming the
> mechanism rather than assuming it; and the *control* — same commit, clean
> tree, unmodified tensor-only registration — passes
> `test_native_cpu_jit.py` **27/27**, i.e. the defect really is invisible
> here. With the patch applied, `tessera_jit` rebuilds clean and the
> native-CPU-JIT / signature-guard / totality / boundary-discovery /
> native-required packet is **73/73**. An alternating A/B of the two
> shared libraries at n=512, three reps each, is **indistinguishable**
> (60.0 / 67.6 / 74.2 pre-fix vs 75.7 / 86.9 / 55.3 GFLOP/s post-fix):
> run-to-run variance on this box swamps the effect, so **no performance
> change is claimed in either direction** — an earlier single-shot pair
> looked like a 24% regression and did not survive repetition. **(2) With the env var set,
every non-matmul module failed to compile** (the transform's empty
matmul match hard-failed stage 1b — measured 114 packet failures). The
lane now engages only for matmul-bearing modules, transforms a CLONE,
and swaps it in only on full success — any transform failure falls
back to the always-correct scalar pipeline. Pinned by
`test_vectorize_env_does_not_break_non_matmul_modules`. **(3) The
lane's `libmlir_c_runner_utils` dlopen was process-fatal beside HIP:**
that library links the dynamic `libLLVM.so`, and loading it alongside
libtessera_jit's static LLVM made a later `dlopen("libamdhip64.so")`
(comgr embeds a third LLVM) segfault — the ROCm state-machine tests
died the moment they loaded HIP after a vectorized compile (staged
probe: compile/invoke/heap all clean, dlopen fatal; runner-utils + HIP
without tessera_jit coexist fine). Fixed by implementing `memrefCopy`
in-process and registering it via ORC `registerSymbols`; the engine no
longer dlopens anything, which also deletes the hardcoded Homebrew
path. Full packet green with the lane ON and OFF (incl. the ROCm
state-machine suite + HIP loads). Mac note: the un-gating affects
Darwin too (also LLVM 23) — the vectorized path there is UNPROVEN
until the Darwin compat test is re-run on the M1 Max (recorded in the
apple plan). Follow-on opportunity: throughput falls with size (106 →
44 GFLOP/s at 1024) — no cache-level blocking above the 8x16x16
register tiles yet.


Cross-backend sync `JIT-MATH-AUDIT-2026-08-23` — **x86 host-JIT boundary
hardening + math-correctness pass: CLOSED (AVX-512 host).** Two defects
fixed, both measured on this host. **(1) `jb.invoke` boundary now fails
closed on signature mismatch.** The identity-layout ABI bakes static
extents into the generated indexing math, so a wrong-shape buffer was
guaranteed out-of-bounds (reproduced: a 2-element array against a
`tensor<7xf32>` module corrupted the heap and aborted in
`malloc_consolidate`). `tessera_jit` now records each function's
tensor-level signature at compile time (new `tessera_jit_signature` ABI),
`tessera_jit_invoke` validates arity + static extents from the
descriptors (memory-safety backstop for any caller), and Python
`invoke()` validates arity/rank/extents/dtype with actionable errors;
dynamic extents stay unconstrained.
`tests/unit/test_jit_invoke_signature_guard.py` (12 tests) pins both
layers, including the heap-corruption repro. **(2) The pipeline's
blanket `fastmath<fast>` stamp is narrowed to `reassoc|contract`.**
`fast` (nnan|ninf|nsz|arcp|afn) applied to every float add/sub/mul/div/neg
in the module: `arcp` measurably rewrote elementwise x/y into x*(1/y)
(1-ulp divergence vs correctly-rounded division), and nnan/ninf made
NaN/Inf inputs (e.g. -inf attention-mask biases) poison — latent on this
toolchain, legal to break. With reassoc|contract, division is bit-exact
vs numpy, NaN/Inf propagate bit-exactly through all four ops, and GEMM
throughput is retained (n=256 scalar lane: fast 3.34, narrowed 3.45,
no-fastmath control 2.7-2.8 GFLOP/s; n=512 was not comparable — WSL2
process-level timing variance swamped it). New regression tests pin
NaN/Inf propagation and correctly-rounded division in
`test_jit_tensor_elementwise_totality.py`. Full packet after both
changes: 219 passed (Darwin-only lanes skipped). Cross-target note: the
gfx1151 binary lane's signed-zero tie semantics deliberately differ —
see the rocm entry under this key.


Cross-backend sync `JIT-ELEMENTWISE-LINALG-2026-08-21` — **shared
`tessera_jit` pipeline change; x86 outcome: parity validated, widened
family included (AVX-512 host, 2026-08-23).** `tessera_jit` rebuilt on the
Strix Halo box against the module-scope `convert-elementwise-to-linalg` +
residual legality gate; the widened packet passed:
`test_jit_tensor_elementwise_totality.py` **22/22**, native CPU JIT +
production phase 1/3 lanes **182 passed** (all 160 skips are Darwin-only
Apple/MTL4 lanes, correctly unevaluable on this host), and the paired
state machines re-ran green (x86 3/3 native; the sibling gfx1151 rows
5/5 exact-device, recorded in the rocm plan).  The rerun surfaced one
defect — in the test, not the lane: the totality suite's signed-zero
min/max assertions used numpy as oracle, whose ±0 tie resolution is
host-dependent (SSE returns the second operand; NEON orders the zeros),
so the assertion encoded the test host's ISA and failed 4 cases here
while passing on M1 Max.  Probed on this host, the JIT is
contract-correct per the arith ODS: `maximumf`/`minimumf` order signed
zeros (ties → +0.0 / −0.0), and `maxnumf`/`minnumf` ties are "either of
them".  The test now keys signed-zero expectations off the arith
contract (num-variant tie signs unasserted, as the contract specifies
neither); NaN propagation and finite-value checks keep the numpy oracle,
which is host-stable for those.


Cross-backend sync `APPLE-MINMAX-1-2026-08-23` — **Apple closed the
contract on its own hardware; x86 outcome: no change required, one open
question inherited.** The M1 Max audit found MPSGraph's max/min
non-conforming on both NaN and the ±0 tie and fixed it with the *same*
bitwise AND/OR tie blend this backend's AVX-512 vector body uses, so the
two agree by construction rather than coincidence. Apple has no
Adafactor device kernel and no `max(stat, eps)` floor anywhere, so the
NaN-laundering half of `JIT-MATH-AUDIT-2026-08-23` had no Apple sibling.
Metal evidence transfers nothing here. **Inherited open item:** the Apple
audit measured `relu(NaN) = 0` on device against a `np.maximum(0.0, x)`
reference that returns NaN, and deliberately did not fix it — the x86
relu lane is equally unaudited for this. Decide the `relu` NaN contract
fleet-wide before fixing any single backend.

Cross-backend sync `IEEE-MINMAX-CONTRACT-2026-08-23` — **x86 outcome:
VALIDATED (AVX-512 host).** The fleet-wide IEEE-754-2019 ±0-tie
decision (rocm plan owns the key) lands here in three routes: the
AVX-512 binary shim (`avx512_binary_f32.cpp` — scalar tail was
`a > b ? a : b`, vector body `vmaxps`, both second-operand-on-tie; now
signbit-select / bitwise AND-OR tie blend), and the two
backend-neutral numpy routes the codex review caught as still
route-dependent: the eager op namespace (`__init__.py` maximum/minimum)
and the Apple-lane numpy fallback (`_apple_gpu_binary_numpy`) now share
one reference implementation (`tessera/_ieee_minmax.py`, Decision #31)
instead of delegating to np.maximum/np.minimum, whose tie sign is
host-ISA-dependent (SSE second operand, NEON IEEE). Pinned by
`test_x86_binary_max_min_signed_zero_ties_are_ieee_ordered` (n=19:
vector body + scalar tail) and the route-consistency tests in
`test_ieee_minmax_reference.py`.


Cross-backend sync `JIT-MATH-AUDIT-FIXES-2026-08-23` — **x86 outcome:
VALIDATED (AVX-512 host).** The Adafactor NaN-floor fix (rocm plan owns
the key): the AVX-512 optimizer shim floored second-moment statistics
with `std::fmax` (NaN-suppressing), laundering a NaN statistic into eps
— identical to the ROCm maxnumf defect. All 13 floors now go through a
NaN-propagating helper; exact-host test
(`test_adafactor_factored_nan_gradient_propagates_like_reference`)
proves a NaN gradient poisons the full row+col exactly as the optim.py
reference does. The softmax maxnumf change is ROCm-kernel-only — no
x86 surface compiles through it.


Cross-backend sync `W4-SM-ROCM-2026-08-21` — **W4-PRODUCT-1 x86 outcome:
VALIDATED (AVX-512 host, 2026-08-21).** The sibling row landed: the same
paired `bounded_state_machine_v1` functions (forward + recompute_all
backward, both entry paths of the two-entry irreducible SCC, plus the
per-element cmpf→select machine) compile through `tessera_jit`'s
MLIR→LLVM→ORC chain and execute natively — digest/residual-policy bound,
native `cf.assert` bound trap (stronger than ROCm's host-checked STATUS),
proof-of-execution counter (`tests/unit/test_x86_state_machine_exec.py`).
One shared fix rode along: `convert-elementwise-to-linalg` joined the
tessera_jit pipeline (tensor-typed arith from the paired cotangent
accumulation had no bufferization interface). Correctness-only rows;
clean Zen 5 timing remains open per W4.3. Original follow-up text: gfx1151 landed the
first irreducible-state-machine execution rows (see the rocm entry). The
W4-PRODUCT-1 acceptance names native x86 rows too: an AVX-512-host
consumer for the same paired `bounded_state_machine_v1` functions (the
per-thread scalarization model ports directly; the x86 lane can execute
the structurized SCF via the existing compiled-kernel path or an
LLVM-lowered CPU kernel) plus the same digest-binding and host-enforced
bound check. Same box as ROCm — schedulable in a follow-up session.


Cross-backend sync `AD-DATUM-POLYGAMMA-2026-08-21` — **autodiff reference
numerical policy, wave 3; x86 outcome: parity validated (AVX-512 host).**
Same contract change as the rocm entry (lgamma/digamma datum-derived over
the polygamma tower; rmsnorm γ operand). Validated on the AVX-512 primary
box: all six `test_x86_*_loss_compiled.py` backward lanes green against
the switched registry (part of the 95/96 device-lane run recorded in the
rocm entry).


Cross-backend sync `AD-RETIRE-2-2026-08-20` — **autodiff reference numerical
policy, wave 2; x86 outcome: parity validated (AVX-512 host).** Same
contract change as the rocm entry (structured trio jet-derived; six ops
datum-grown and switched). Validated on the AVX-512 primary box: 169 tests
across the six `test_x86_*_loss_compiled.py` backward lanes green against
the switched registry. AMX half not applicable (no fleet hardware).


Cross-backend sync `AD-RETIRE-1-POINTWISE-2026-08-20` — **autodiff reference
numerical policy; x86 outcome: parity validated (AVX-512 host).** PR #600
retires the ODE-family pointwise hand rules behind the `DerivativeContract`
datum (dtype-preserving reference rules; unified log/sqrt boundary guard —
see the rocm entry for the full contract statement). x86 impact: the
compiled-loss backward lanes compare against this reference; validated on the
AVX-512 primary box — 169 tests across
`test_x86_{loss,binary_loss,class_loss,metric_loss,ebm_loss,rl_loss}_compiled.py`
green against the retired registry. The AMX half remains not applicable (no
fleet hardware; capability-gated as before).


Cross-backend sync `APPLE-RUNTIME-SINGLE-IMAGE-2026-08-19` — **Apple runtime
loading; x86 outcome: not applicable.** The single-image slice fixes duplicate loading of the Apple GPU runtime.
`_apple_gpu_dispatch._prebuilt_candidate` decided whether a prebuilt dylib was
current by `ctypes.CDLL`-ing it and probing sentinel symbols. Loading is not a
read-only probe: it registers the runtime's Objective-C classes process-wide,
and skipping the candidate afterwards does not unregister them (the ObjC
runtime pins an image that has defined classes). A stale candidate therefore
stayed resident and the from-source dylib compiled next registered the same
classes again -- two images of one runtime, each with its own copy of every
file-static, including the thread_local last-error channel that
`_apple_gpu_run_checked` reads to decide whether a kernel failed. Staleness is
now read from the file's symbol table via `nm`, so a stale candidate is never
loaded; an undecidable probe (no `nm`) keeps the previous load-and-probe
behaviour rather than rejecting a library it cannot fault.
x86 impact: none. The AVX-512 lane loads `libtessera_x86_elementwise.so`
through its own path, not through `_apple_gpu_dispatch`. No Zen 5 retest
required and no device evidence is produced or claimed.


Cross-backend sync `APPLE-STUB-BINARY-OPCODES-2026-08-19` — **shared runtime
contract; x86 outcome: not applicable today, but one follow-up recorded.**
The portable-stub opcode slice fixes a silent wrong-answer class in the Apple
GPU elementwise-binary lane. `apple_gpu_runtime_stub.cpp` — compiled on every
NON-Darwin host so the C symbol exists — implemented opcodes 0-8 and its
`default:` arm assigned `out[i] = x`, so `mod`(9), `floor_div`(10), the six
comparisons(11-16), and the logical/bitwise ops(17-22) returned the LEFT operand
instead of computing. Because the symbol exists,
`_apple_gpu_dispatch_mpsgraph_binary` takes the kernel branch rather than its
numpy fallback, so those values came back as if computed, with no diagnostic
(Decision #21). Fixed by implementing opcodes 9-22 to match
`mpsg_binary_node` and the declared host reference
`runtime._apple_gpu_binary_numpy`, and by rejecting an unknown opcode through
the stub's last-error channel (new kind 3) so it routes to the host fallback
instead of returning a plausible buffer.
x86 impact: none from this change. The AVX-512 elementwise binary lane is
separate code (`_execute_x86_compiled_binary` →
`tessera_x86_avx512_binary_f32` / `tessera_x86_reference_binary_f32` in
`src/compiler/codegen/tessera_x86_backend/src/kernels/avx512_binary_f32.cpp`)
and does not call the Apple symbol.

**Follow-up recorded (not fixed here):** that kernel carries the SAME
silent-fallthrough shape — `scalar_binary` ends `default: return a;` and the
vector loop ends `default: y = a; break;`, both returning operand A for an
unrecognised kind. It is **latent, not live**: the kernel implements kinds 0-7
(`kSub`/`kDiv`/`kMax`/`kMin`/`kAdd`/`kMul`/`kMod`/`kFloorDiv`) and
`_X86_BINARY_OPS` maps exactly onto that range, so no reachable call hits the
default today. It becomes live the moment an opcode is added on one side only —
which is precisely how the Apple stub defect arose. Fixing it belongs in an x86
change with AVX-512 evidence from the Zen 5 box; no Zen 5 retest is required for
the present change and no device evidence is produced or claimed.
Cross-backend sync `ZERO-FUNCTION-CANDIDATE-2026-08-19` — **shared frontend ABI
and diagnostics; x86 outcome: not applicable today; parity by construction.**
The zero-function-candidate slice (PR #590) changes `JitFn`'s call ABI recovery
and adds one diagnostic code. A `@jit` function whose AST lowering produced no
function raised a bare `IndexError` from `_establish_tracer_authority`, and the
same absence left `_call_arg_names`/`_constraint_ir_args` empty — silently
mis-binding keyword calls and skipping call-time constraint re-checking. The ABI
is now derived from the Python signature via the shared
`graph_ir.ir_args_from_signature` (Decisions #30/#31), and the apple_gpu tracer
lane lifts foreign interpreter exceptions into the new registered
`JIT_APPLE_GPU_TRACE_FAILED` code (Decision #21). `TesseraTraceError` passes
through unwrapped.
x86 impact: none today, for the same reason as ROCm — a non-apple_gpu target
re-raises at decoration instead of deferring to the tracer. No Zen 5 retest
required and no device evidence is produced or claimed.


Cross-backend sync `SCALAR-SIDE-ORDERING-2026-08-19` — **shared Graph IR
runtime contract; x86 outcome: not applicable today, fails closed by
construction.** The `scalar_side` slice (PR #589) makes the Graph IR lifted-scalar form carry
operand order. `graph_ir._OpExtractor._try_map_binop` lifts a literal out of
either side of a `BinOp` into the `scalar` attribute and records the side; until
now no code in `python/`, `src/`, or `tools/` read that record (Decision #29), so
`2.0 - x` and `x - 2.0` emitted indistinguishable IR and any consumer binding
`scalar` as the right operand computed `x - 2.0` for both — sign-flipped for
`sub`, reciprocal for `div`, with no diagnostic. Shared contract changed: a lone
`scalar` means the RIGHT operand, `scalar_side="left"` requests the mirrored
binding, and any other value is rejected rather than guessed (Decision #21).
x86 impact: none. `runtime._execute_x86_compiled_binary` binds both operands
positionally and raises `"binary math requires two operands (a, b)"` when fewer
are present, so the lifted-scalar form cannot reach the AVX-512 elementwise
kernel. No Zen 5 retest required and no device evidence is produced or claimed.
Follow-up: `_X86_BINARY_OPS` covers sub/div/mod/floor_div, so if that lane later
accepts a scalar kwarg form it must honor `scalar_side` first.


Cross-backend sync `AD-LAW-SERIES-2026-08-19` — **shared reference rules and
test infrastructure; X86 outcome: parity validated, no AVX-512 evidence changed.** The AD-LAW series (PR #588)
closes the swallowed-kwarg class registry-wide and adds the AD-WEIL-1 algebra
substrate plus all six executable laws. Reference-rule changes in this slice:
`stft`/`spectral_conv` JVPs **deleted** in favour of derivation from the
forward (both are bilinear, so every configuration key is honored by
construction); `jvp_istft` rewritten to honor axis/center/length/onesided/norm
while preserving its window quotient; `dequantize_nvfp4` fixed to accept the
per-block scale array its canonical forward takes (both modes previously
crashed); `jvp_lgamma`/`jvp_digamma` replaced (a dead zero-returning stub and
an identity placeholder); `jvp_cast` fixed for canonical dtype strings; the
shared polygamma helpers given reflection formulas (previously an O(n) loop
that hung on valid negative input — a live defect in the REVERSE path too).
x86 impact: the AVX-512 backward packages (incl. the selective_ssm `bwd_hardware_proven` row) compare against these oracles. Same split as ROCm — forward-mode references moved, VJP-side values did not. No Zen 5 retest required; no device evidence produced or claimed. The previously recorded open spectral/quantize swallow findings are
therefore CLOSED; `_OPEN_FORWARD_KEY_SWALLOWS` (42 entries from the tape
positional-routing scan) remains the open set.


Cross-backend sync `AD-LAW-1-SHARED-ORACLE-2026-08-18` — **shared test
infrastructure; x86 outcome: parity validated, no AVX-512 evidence
changed.** AD-LAW-1 (PR #584) adds law oracles (adjoint `⟨Jv,u⟩ = ⟨v,Jᵀu⟩` +
canonical-forward chain check) over the shared numpy reference JVP/VJP
registries — the oracle lane the AVX-512 backward packages (incl. the
selective_ssm `bwd_hardware_proven` row) differentially compare against —
plus the byte-gated `autodiff_law_audit` dashboard. Reference-rule fixes in
the same PR: `jvp_rmsnorm` eps default (1e-6 → the forward's 1e-5) and
`jvp_clamp` swallowing canonical `min`/`max`. x86 impact: norm bindings pass
`eps` explicitly and VJP-side defaults did not move, so no Zen 5 retest is
required; no device evidence is produced or claimed by this gate. Open
shared follow-up: 20 pinned swallowed-kwarg findings
(`test_autodiff_laws.py`) await triage. *Triage update, same key (AD-LAW-1b):* reference JVP fixes landed for `clip` alias deafness, `add`/`mul` unary-`scalar`, and fft/ifft/rfft/irfft `norm` handling (√n-wrong under `norm="ortho"`); five entries benign-classified with recorded reasons; the open set is now the stft/istft/spectral_conv and quantize families only, riding their owning family reviews. *Spec-growth update, same key (AD-LAW-1c):* law coverage roughly doubled (109 adjoint / 87 chain rows green incl. attention, spectral-complex, structural, and loss families); two more silent reference JVP defects found and fixed — `lgamma` (derivative was a dead stub returning 0) and `digamma` (whole JVP was an identity placeholder) — plus `jvp_cast` crashing on canonical dtype strings. Forward-mode reference oracles for those three ops changed; reverse-mode VJPs are untouched, so no backend backward package is affected. Reflection formulas added to the shared polygamma helpers (`_digamma_positive`/`_trigamma_positive`): the upward recurrence advanced by 1 per step, so a valid input like -1e9+0.5 spun for ~10^9 iterations — a live defect in the **reverse** path too, since `vjp_lgamma`/`vjp_digamma` already call these. Now O(1) on the whole real line, exact against the canonical forward, poles -> nan..

Cross-backend sync `W4-DYNAMIC-EFFECT-NONLINEAR-CFG-2026-08-18` — **shared
contract parity; AVX-512 evidence unchanged.** Dynamic region state now uses
bounded per-slot data tapes plus recorded logical-shape tapes. Polynomial shape
guards require complete concrete witnesses and do not enter Presburger proofs.
Variadic branch state reaches the structured CFG carrier. Only compiler-owned
extent assertions are replay-safe; mutation/RNG/I/O/ordered collectives remain
fail closed. A clean Zen 5 irreducible/dynamic-state packet is still required.

Cross-backend sync `W2.4-E2E6-SYMBOLIC-2026-08-18` — **shared parity
validated; AVX-512 evidence unchanged.** Relational Tile legality now has one
staged production authority, while old CLI passes are wrappers. Pure static
annotations abstract-trace before AST compatibility capture. NVIDIA
Lion/DeltaNet dispatch moved into family plugins; x86 keeps its independent
AVX-512 state-lineage packages and inherits no CUDA evidence.

Cross-backend sync `W1-W3-AUTHORITY-CLOSEOUT-2026-08-18` — **shared and x86
plugin parity validated; no Zen 5 timing claim.** Bare Tile fragments and unknown
semantic selectors fail closed, whole-program memory activity is conservative,
and regression/BCE/class-loss VJPs use explicit x86 plugins. The x86 no-async
path is unchanged. Remaining public-module/frontend decomposition and clean
AVX-512 evidence are independent follow-ups.

Cross-backend sync `W4-PRODUCT-1-RESIDUAL-CONTRACT-2026-08-17` — **shared
carrier and bounded AVX-512 correctness consumer landed.** SAVE/HYBRID selection now
retains its exact checkpoint, CFG, and residual identity through Graph→SCF.
Shared paired AD now consumes dynamic branch-local residual extents through
zero-extent inactive sentinels, bounded SAVE and sparse HYBRID `while` state
tapes, and bounded-dynamic counted-loop tapes. Source-CFG SCC analysis now
distinguishes acyclic, reducible, and true multi-entry irreducible graphs.
Bounded pure native graphs lower to a typed program-counter state machine with
nested canonical structured bodies and mixed control/tensor state. Saved
dynamic slots now require total data/shape-tape envelopes; unbounded,
unsupported-region, and unrecorded effectful forms remain fail closed. The committed Zen 5
WSL packet binds paired-IR/CFG/residual digests and executes AVX-512 children
without Graph re-entry or predicate replay. It is correctness evidence only;
clean bare-metal timing remains required for performance promotion. An exact
Zen 5 irreducible-state-machine row remains required before physical x86
execution of that new form is claimed.

Cross-backend sync `E2E-REAL-6F-OPTIMIZER-VJP-2026-08-17` — **bounded
AVX-512 SGD and Momentum/Nesterov reverse authority complete.** The plugins
bind one-execution tracer proof and functional state lineage through typed
`schedule.optimizer_vjp` → `tile.training_kernel` packages before the existing
AVX-512 calls. Adam/AdamW remain fail closed on x86 because no physical reverse
consumer exists; clean Zen 5 timing remains a separate evidence gate.

Cross-backend sync `E2E-REAL-6E-STATEFUL-VJP-2026-08-17` — **bounded AVX-512
Adafactor and sequence-mixer reverse authority complete.** Explicit plugins
now own full/factored Adafactor and causal gated/Kimi/modified DeltaNet
backward; the compiler route binds tracer identity, one-execution proof,
state/workspace lineage, Schedule, and exact Tile identity without passing
Graph metadata to the runtime. Existing AVX-512 numerical tests remain valid;
clean Zen 5 selector-grade timing is a separate evidence gate and no AMX claim
is implied.

Cross-backend sync `E2E-REAL-6D-LION-VJP-2026-08-17` — **bounded AVX-512
Lion reverse authority closed.** The flat functional Lion Graph ABI now has
exactly two results, `(new_param, new_moment)`, and concrete tracing executes
that source once. A structural non-reexecuting certificate binds the retained
AST candidate to tracer Graph IR; the family plugin then builds the existing
`schedule.lion_vjp` → `tile.training_kernel` state-lineage package. Runtime
receives no Graph operation metadata and validates the frontend certificate,
state lineage, Schedule identity, and exact Tile digest before the AVX-512
call. Public numerical, one-execution, and tamper tests pass. Clean Zen 5
performance evidence remains independent.

Cross-backend sync `E2E-REAL-6C-ATTENTION-VJP-2026-08-17` — **bounded public
AVX-512 canonical rank-4 attention reverse authority closed.** `flash_attn`,
GQA, and MQA now enter one native-VJP family plugin from tracer-produced Graph
IR. The plugin builds the exact `schedule.attention_backward` →
`tile.attention_backward_kernel` package, preserves x86’s saved-LSE identity,
and binds parent Graph, Schedule, Tile, native-image, and aggregate digests
before runtime. `JitFn` no longer constructs the x86 attention package. Public
ragged GQA numerical proof and lineage/tamper negatives pass for the explicit
zero-dropout differential envelope; active dropout remains fail-closed until
keyed replay can be certified without duplicate effects. The rank-3
`multi_head_attention` wrapper remains a compatibility path until its
reshape/transpose product is explicit; clean Zen 5 performance evidence is
independent and remains open.

Cross-backend sync `E2E-REAL-6B-SPECTRAL-VJP-2026-08-17` — **bounded AVX-512
compound spectral reverse execution closed.** `spectral_filter` and
unbroadcast full `spectral_conv` now enter one native-VJP family plugin from
tracer-produced Graph IR. Source, Schedule, and Tile digests are validated
before the existing AVX-512 adjoint ABI executes; public numerical and
fail-closed tests cover filter, convolution, unsupported broadcasting, and
tampered lineage. Broader axes/dtypes and STFT/ISTFT backward remain separate
work, and clean Zen 5 performance evidence remains open.

Cross-backend sync `GFX1151-CALIB-BAREMETAL-2026-08-16` — **shared calibration
authority parity validated; no x86 evidence transfers.** `target_perf` now
rejects explicitly provisional and WSL-hosted corpora from its measured
selector registry while exposing a non-mutating pruning reader. *(Superseded 2026-09-26 by `WSL-TIMING-ADMISSION-2026-09-26`, top of this file: a WSL corpus is now admitted when it carries admissible kernel-clock witness samples.)* AVX-512 code
and selectors are unchanged; clean Zen 5 perf/IBS evidence remains the x86
promotion authority.

Cross-backend sync `LAYOUT-SCHEDULE-OBJECT-2026-08-16` — **shared layout and
SO-1 parity validated; SO-2 no-async proof explicit.** The versioned C++
layout ABI is host-free and the GQA-fold consumer is common. Schedule Object
digests now bind R3 actions, edges, roles, residency, and resource vectors. x86
has no asynchronous-copy/mbarrier lane, so every typed family plugin declares
`async_role_policy = no_async_noop`; the SO-2 role carrier remains a verified
no-op for AVX-512 lowering. No x86 index template or raster output is
changed until L4, and no Zen 5/AMX evidence transfers.
Nested Schedule resource metadata is now frozen before hashing, and dynamic
rearrange/GQA-fold inference preserves ranked `?` dimensions. Neither change
selects a new x86 layout or raster policy.

Cross-backend sync `ATTN-BWD-ARCH-2026-08-16` — **deterministic parallel VJP
implemented; bare-metal selector packet remains open.** AVX-512 attention
backward partitions query rows into deterministic contiguous worker ranges,
uses bounded private dK/dV partials, and reduces workers in fixed order. MHA,
GQA/MQA, saved/recomputed LSE, bias, window, softcap, ragged shapes, and repeated
bit-determinism pass. An equal-flags Zen 5 WSL comparison measured 1.85x median
speedup at B2/Hq8/Hkv2/S128/D64 with 1.67e-6 maximum absolute delta. This is
regression evidence only; clean bare-metal timing remains required for a
selector-grade claim.
Allocation and thread-construction failures are contained inside the C ABI:
started workers are joined, outputs reset, and the deterministic serial path
replayed, so no exception or joinable-thread destructor can terminate a caller.

Cross-backend sync `PDE-EXACT-CONTRACT-2026-08-14` — **shared exact semantic
authority landed; AVX-512 physical follow-up required.** The compiler now owns
a typed constant-coefficient PDE carrier, exact-rational principal-symbol
classification, and a fail-closed centered-FTCS diagonal-diffusion certificate
with non-unit spacing. This adds no x86 Target record, vector package,
transport, or clean Zen 5 packet.

Cross-backend sync `DIST-SHARD-HVP-2026-08-14` — **shared SSA/product
foundation landed; native process transport remains open.** Planned bulk
reshards now become real Graph→Schedule→Tile SSA carrying digest, subgroup,
region, and deterministic all-to-all matching-round identity. Exact compiler
forward-over-reverse HVP is also live. This adds no MPI/OFI/SHMEM launcher,
native AVX-512 HVP package, or multi-rank/Zen 5 performance packet. Local-shard
result typing and process-transport evidence remain architecture-owned gates.

Cross-backend sync `E2E-REAL-6-NATIVE-VJP-2026-08-14` — **AVX-512
normalization ownership migrated.** RMSNorm and LayerNorm reverse execution
now enters one native-VJP family plugin with explicit Graph/Schedule/Tile/x86
Target consumers. `JitFn` binds inputs and records the result but no longer
constructs the normalization backward package. Existing Zen 5 correctness
evidence remains authoritative; this synchronization adds no performance or
AMX claim. Other x86 backward families remain compatibility paths.

Cross-backend sync `AMD-ISA-DTYPE-2026-08-14` — **parity assessed; no x86
physical change required.** The shared change is confined to AMD architecture,
datatype-role, and matrix-instruction selection. It changes no Graph dtype
spelling, public operation, Schedule contract, AVX-512/VNNI ABI, or AMX gate;
x86 evidence remains independent.

The shared `OP-DTYPE-FLOW-1` generator now audits every x86 operator/storage
pair from frontend through physical manifests. Accumulator-compatible dtypes
derived from target-wide AVX-512 legality remain `legal_only`; only explicit
x86 per-operation rows can claim a physical consumer or execution evidence.

## P0 root-caused — x86 dialect load was a build-flag leak, not an IR defect

`X86-DIALECT-LOAD-CRASH-2026-08-12` was **reopened by CI on 2026-08-15** (run
31893492411) after being closed on the Strix Halo host, and is now root-caused.
Both observations were correct; the host is what differed.

The dialect and its `TileType` registration were never at fault. The x86 kernel
project applied its detected AVX-512/AMX flags with **`add_compile_options`**,
which is *directory* scoped, and `add_subdirectory(lib/IR)` sat below that call
— so the hardware-free Target IR dialect was compiled with `-mavx512f
-mavx512bw … -mamx-tile …`. The compiler was then entitled to emit an AVX-512
encoding into dialect registration itself (confirmed by disassembly:
`vpbroadcastq %rgpr, %xmm`, a GPR-source broadcast that exists only under
AVX-512). On Zen 5 that instruction is legal, so the Strix Halo build ran
clean and the P0 read as closed. On the GitHub runner it is not, and
`tessera-opt` died the first time it touched the dialect.

The tell was in the exit status all along: **all 14 fixtures failed with signal
4 (SIGILL) at one identical address**, not SIGSEGV. An illegal instruction is a
build-configuration fact, not a memory-safety one — a crash *inside*
`Dialect::addType<TileType>()` was the first code from that translation unit to
execute, not the code that was wrong.

Fix: the flags are collected into `TESSERA_X86_ARCH_FLAGS` and applied with
`target_compile_options` to this directory's kernel targets only, enumerated via
`BUILDSYSTEM_TARGETS` so a later kernel target is covered automatically while
subdirectories are structurally excluded. `lib/IR/CMakeLists.txt` additionally
**fails configure** if any host-specific ISA flag is in scope, so the next
occurrence is a build error naming the cause rather than a runtime SIGILL that
reads as a corrupt MLIR install (Decision #21a, fail closed).

Standing lesson for this backend: a host that *has* the ISA cannot falsify a
host-portability claim. Decision #19's "lit-testable on any host" is only
evidenced by a host without AVX-512 — which, in the current fleet, means CI.

The named `x86_dialect_load.mlir` regression isolates dialect initialization
from operation lowering, so a future `TileType` registration failure cannot hide
behind the larger lit suite. Acceptance evidence for this fix is the green
`Validate / lit` lane on a non-AVX-512 runner, not a local rebuild.

## P0 fixed 2026-08-16 — `TileToX86Pass` declares its dialect dependency

Found while verifying the fix above, on an **assertions-enabled** LLVM/MLIR 23.
Distinct defect, same code path, and **CI structurally cannot see it**.

`src/transforms/lib/TileToX86Pass.cpp:1045` calls
`getContext().getOrLoadDialect("tessera_x86")` from inside `runOnOperation()`,
by name, to avoid linking the optional backend library. MLIR forbids loading a
dialect during pass execution:

```
LLVM ERROR: Loading a dialect (tessera_x86) while in a multi-threaded execution
context (maybe the PassManager): this can indicate a missing `dependentDialects`
in a pass for example.
```

That guard is `#ifndef NDEBUG`. The CI lit lane builds Release against apt
LLVM/MLIR 23 (assertions off), so the check is compiled out and the load becomes
silent undefined behaviour that happens to survive. On an assertions-enabled
build it is a hard error that fails **12 of the 15** x86 fixtures — i.e. the
whole x86 lit suite is currently unrunnable on a normal assert-enabled developer
toolchain, which is the second reason this backend's Decision #19 claim has been
easy to overstate.

The layering decision is now explicit. The hardware-free `TesseraX86IR` target
is created before `TesseraPasses` when x86 is enabled; the pass links that small
IR library, declares `TesseraX86Dialect` from `getDependentDialects()`, and is
compiled with `TESSERA_HAS_X86_TARGET_IR`. Native AVX-512/AMX kernel targets
remain later and do not enter the shared pass dependency. Builds without x86
retain the pass registration but fail before rewriting with an instruction to
enable `TESSERA_BUILD_X86_BACKEND`; there is no permissive unregistered marker
path. The forbidden `getOrLoadDialect("tessera_x86")` call is deleted.

The final composite-pipeline failure was a second namespace-authority defect:
`DistributionLoweringPass` defined a permissive private `schedule` dialect in
parallel with the ODS Schedule dialect. Composite x86 pipelines attempted to
register both classes and aborted. The canonical dialect is now isolated in
`TesseraScheduleIR`, both the programming-model and transform libraries link
that one target, and the private dialect is deleted.

Host LLVM/MLIR 23 validation rebuilt both x86-present and x86-absent drivers.
The positive Target fixture, negative verifier fixture, direct dialect-load
fixture, and executable family pipeline pass 4/4; the absent driver returns the
named fail-closed diagnostic before mutation. The installed WSL LLVM reports
assertions `OFF`, so an assertions-enabled toolchain rerun remains required as
the final external evidence packet; the source regression test independently
forbids reintroducing a runtime dialect load.

The production HIP build was also rebuilt with both
`TESSERA_BUILD_ROCM_BACKEND=ON` and `TESSERA_BUILD_X86_BACKEND=ON`. Its feature
ledger reports both `rocm-backend` and `x86-target-ir`; the complete shared lit
suite reports 329 enabled passes, 52 configuration-gated tests, and zero
failures across 381 discovered tests; the x86 verifier pair plus all twelve explicitly
gated ROCm fixtures execute 14/14 rather than becoming unsupported. This is
host-free compiler proof, not clean Zen 5 performance or AMX evidence.

---

Cross-backend sync `CI-LIT-BACKEND-DIALECTS-2026-08-12` — **x86 and combined
host proof closed; host-free lit coverage restored, no Zen 5 timing evidence
added.** The
`Validate / lit` lane was dead from 2026-08-11 to 2026-08-12 (pytest collection
aborted on a missing `ml_dtypes`, fixed in #554). The first green-collection run
discovered 367 fixtures, passed 318, and failed 27 — all from one cause: the
lane's `tessera-opt` was configured with `TESSERA_BUILD_APPLE_BACKEND=ON` only,
so `TesseraX86IR` never existed and `tessera_x86` went unregistered
(``error: Dialect `tessera_x86' not found for custom op
'tessera_x86.amx_tile_zero'``). x86 Target IR has therefore had **zero CI lit
coverage since the W0.10 dialect landed (2026-08-02)** — Decision #19's
"lit-testable hardware-free layer" was asserted but never exercised on CI.

This PR adds `-DTESSERA_BUILD_X86_BACKEND=ON` to that configure, recovering:
`phase2/x86_target_ir{,_invalid}.mlir` (including the negative fixture Decision
#19 requires), `phase2/tile_to_x86.mlir`, `phase2/tile_x86{,_base}_e2e.mlir`,
`phase2/x86_executable_pipeline.mlir`, `phase2/x86_kv_cache_lowering.mlir`,
`phase2/e2e_matmul_scheduled_x86_consumer.mlir`, and the x86 half of
`phase_f4/{es_low_rank_correction,spectral_backward}_x86_native.mlir`.

Scope limits, stated explicitly: this is **host-free IR/registration coverage
only**. It adds no AVX-512 physical consumer, no Zen 5 timing packet, and no
AMX evidence (no AMX hardware exists in the fleet; that lane stays
capability-gated). The flag does not gate on `CMAKE_SYSTEM_PROCESSOR`
(`src/CMakeLists.txt:44`), so it builds the dialect on the runner without
requiring AMX/AVX-512 at build time. Green-on-CI is the acceptance evidence;
if any recovered fixture fails, it is a real x86 defect that this lane was
previously hiding and it outranks the CI change.

**Sequencing note — x86 and ROCm share one host, so schedule them together.**
Strix Halo is Zen 5 + gfx1151 in a single box: it is the fleet's x86 host and
its ROCm host at once. Because `TESSERA_ENABLE_HIP=ON` avoids the `:95` lean
condition, one configure there carries core + ROCm + x86 in a single
`tessera-opt` — the only fleet configuration that runs both fixture families in
one `lit` invocation. Whoever picks up the ROCm side of
`CI-LIT-BACKEND-DIALECTS-2026-08-12` should add `-DTESSERA_BUILD_X86_BACKEND=ON`
and close the x86 host-side verification in the same session rather than
scheduling a second visit to the same machine; the procedure lives in
`docs/audit/backend/rocm/todo.md` under this sync key. Two caveats that do not
change: the box runs under WSL2, so host-wall timing there stays
**regression-only** and does not satisfy the clean AVX-512 timing packet still
open above; and Zen 5 has AVX-512 but **no AMX**, so nothing on this host can
retire the AMX lane.
Cross-backend sync `CI-LIT-DEPS-2026-08-12` — **parity validated; no physical
follow-up required.** PR 554 made the shared opt-in MLIR lit lane install the
workflow-owned Python dependency set before `lit`/FileCheck collection. This is
backend-neutral test infrastructure, changes no compiler/runtime contract, and
requires no x86 package or exact-device evidence.

Cross-backend sync `PDE-STENCIL-FOUNDATION-1-2026-08-12` — **CPU gradient
correctness landed; broader AVX-512 follow-up required.** The executable CPU
gradient ABI consumes explicit axis spacing and passes non-unit-grid numerical
tests. General stencil apply, boundary, and halo primitives remain
artifact-only; x86 still owns their typed consumers and a clean Zen 5 packet.
No gfx1151 evidence transfers.

Cross-backend sync `BLOCK-ATTNRES-ROCM-2026-08-12` — **follow-up required.**
The shared Block AttnRes numerical-policy, balanced-partition, VJP, and
softmax-merge oracle contracts apply to x86. The exact static all-f32 Graph
contract now lowers through the same content-addressed
`schedule.depth_attention` → `tile.depth_attention_kernel` boundary, with an
x86-owned workgroup policy included in its digest. This adds no AVX-512 Target
consumer or Zen 5 evidence. After the gfx1151 contract is proven, x86 must own
its vectorized stats-attention/merge package and independent correctness and
performance packet; ROCm schedules and evidence do not transfer.

Cross-backend sync `MODEL-FUSED-PHYS-1-2026-08-12` — **MiniMax MSA now owns a
digest-bound AVX-512 package; clean Zen 5 evidence remains open.** The package
binds Graph, Schedule, Tile, and Target identities and executes the declared
`x86_msa_compiled` lane without legacy Graph `ops` metadata or runtime
resynthesis. Structural and differential execution tests pass in WSL, but this
host cannot provide the required clean AVX-512 timing packet. DeepSeek MLA/DSA
remain separate family migrations.

Cross-backend sync `MODEL-WEIGHT-PHYS-1-2026-08-12` — **shared physical-byte
weight ABI landed; AVX-512/VNNI consumption remains follow-up required.** The
content-addressed carrier preserves INT4/FP8 checkpoint bytes and separate fp32
scales while prohibiting full-weight materialization. This slice adds no x86
packed-byte GEMM package and transfers no gfx1151 evidence. x86 still needs an
architecture-owned AVX-512/VNNI physical consumer and a clean Zen 5 packet.

Cross-backend sync `W4-PRESBURGER-SHARD-2026-08-12` — **shared typed shape and
placement analyses landed; AVX-512/MPI physical follow-up remains open.** The
C++ compiler consumes coefficient-vector integer-affine and exact
modular/divisibility constraints with MLIR Presburger analysis. Shared placement
propagation now distinguishes replicated, tiled, partial-reduction, and unknown
states; catalog pointwise/reduction/collective rules feed an explicit fail-closed
reshard planner. Lowered `control_scan` has shared JVP/VJP products under
`recompute_all`; saved checkpoint policies remain rejected. No MPI/OFI/SHMEM
reshard materialization, native region product, or clean Zen 5 packet was added.

Cross-backend sync `W4-CFG-RESIDUAL-W5.2G-2026-08-14` — **shared compiler
carriers and scalable scheduler landed; AVX-512 physical follow-up required.**
The tracer-owned structured CFG, block-wide Presburger identity, and executable
SAVE/HYBRID residual ABI change shared lineage only. The action-DAG model now
uses deterministic critical-path/list scheduling with safe lower-bound pruning
and a small-DAG exhaustive oracle. No native region-product package,
inferred-edge producer wiring, clean Zen 5 calibration, or selection claim was
added.

Cross-backend sync `E2E-AUTH-DAG-2026-08-12` — **shared reduction and
normalization product authority landed; exact AVX-512 rerun is blocked.**
Reduction now requires exact `schedule.reduce → tile.reduce_kernel → native
descriptor` children, and normalization owns a content-addressed composite
Schedule/Tile action program. Mandatory tracer/AST differential gates cover
pure native JVPs and VJPs. This WSL process cannot load the production AVX-512
shared image, so it cannot refresh the Zen 5 packet; no ROCm result transfers.
A clean bare-metal Zen 5 run with that image and calibrated timing remains the
architecture-owned gate.

Cross-backend sync `E2E-AUTH-DAG-2026-08-11` — **shared frontend authority and
automatic dependence-edge contracts landed; AVX-512 physical evidence is
unchanged.** Pure straight-line tensor signatures now cache tracer-owned Graph
IR and can be differentially certified against the retained AST candidate.
Native-JVP plugins declare Graph/Schedule/Tile/AVX-512 disposition and own parent
package construction; compatibility gaps are explicit. W2.1 facts now generate conservative Tile action-DAG
edges with reason and analysis digests. The existing JVP children remain the
physical implementation; this slice adds no selector promotion. Carrying the
generated edges through x86 family pipelines and a clean Zen 5 calibrated
packet remain follow-up; the no-async path stays valid.

Cross-backend sync `AD-SOLVER-ISTFT-PHYSICAL-2026-08-11` — **bounded general-
residual and exact ISTFT-window products execute on AVX-512.** A content-
addressed solver parent binds five native child packages and performs restarted
GMRES with a true-residual check. The compiler now derives all five packages
from a verified typed residual Graph. Pointwise, sum/mean, rank-2 matmul,
transpose, distinct parameter/solution spaces, bounded-dynamic dimensions,
mixed f16/bf16 storage with explicit f32 widening, and statically bounded
`control_for` are represented in the content-addressed child program. Pure
scalar predicates also lower data-dependent `if` and bounded `while` to
digest-bound compare/select SSA with deterministic recomputation in every
primal and product child; the nonlinear
`R=x*x+sin(x)-theta` proof executes without a dense Jacobian. The new
`tessera.istft_jvp` carrier reaches one AVX-512 package
that reuses packed inverse frames and differentiates both overlap-add numerator
and quadratic window-energy normalization. The committed 30-sample WSL packet
records cold/warm state, resources, device/toolchain identity, artifact
digests, and numerical error for nonlinear, reduction, reduced-storage matmul,
bounded-dynamic mixed-storage, data-dependent `if`, data-dependent `while`, and
ISTFT-window products (maximum error 2.33e-6). Timing remains
regression-only because this is not a clean bare-metal run and has no
independent device clock. Odd/low-precision ISTFT products and the clean Zen 5
selector packet remain open.

Cross-backend sync `E2E-REAL-6-JVP-SOLVER-2026-08-11` — **the first frontend/
family-plugin cohort is landing.** Native forward-product specialization now
binds tracer-produced canonical Graph IR and dispatches through explicit family
plugins outside `JitFn`. General solver contracts bind exact residual/JVP/VJP
identities and support exact matrix-free reference actions without numerical
re-entry. The six-case AVX-512 native forward-product cohort, including DCT-IV
with corrected logical-length normalization, passes on this Zen 5 WSL host.
General residual child-composite packages now execute and the typed residual
compiler derives all five children automatically for pointwise, reduction,
rank-2 matmul, bounded-dynamic/mixed-storage, and counted-region programs.
Architecture-owned packets for that expanded envelope and a clean bare-metal packet remain open. The AST lane stays available
for unmigrated families until their differential gates close.

Cross-backend sync `AD-FWD-DIST-3-2026-08-11` — **shared exact JVP and
structured-region products landed; CPU process transport remains open.** Public
JVP/jacfwd no longer substitutes finite differences, and compiler forward mode
carries primal/tangent state through bounded SCF. The typed
`collective_permute` contract executes in the portable runtime, but it does not
constitute MPI/OFI/SHMEM execution. x86 still needs subgroup-aware process
launch plus a clean multi-rank Zen 5 correctness/performance packet.

Cross-backend sync `W4-SOLVER-REGION-2026-08-11` — **shared bounded-region
adjoints and general matrix-free solver policy landed; AVX-512 now has a
bounded child-composite proof.** Portable tracing now emits bounded SCF, and the paired compiler
differentiates effect-safe single-block `if`, counted `for`, and canonical
bounded `while` with implicit captures. General residual execution uses
restarted GMRES/CG policy and exposes convergence work; counted-region evidence
executes SAVE/RECOMPUTE/HYBRID cohorts. The monolithic diagonal-sqrt pilot is
retained, while the general parent now consumes compiler-derived, digest-bound
nonlinear product children. Typed reduction/matmul and statically counted-region
lowering is now shared software; pure scalar predicate-bearing residuals and
the expanded-family WSL correctness packet are now closed. Selected-checkpoint
lowering and a clean Zen 5 selector packet remain open; AMX is
unaffected.

Cross-backend sync `COMP-GRAPH-DATAFLOW-W2.1-2026-08-11` — **shared
analysis substrate landed; AVX-512 remains the proven no-async path.** Graph IR
now has one fail-closed, invalidatable shape/alias/liveness/memory-dependence/
activity analysis with C++ and Python query surfaces. Reverse AD and await
sinking consume it. No physical x86 schedule changes, and clean Zen 5 overlap
or performance evidence remains architecture-owned.

Cross-backend sync `AD-FWD-FAMILY-2-2026-08-11` — **affine normalization,
compound spectral, and matrix-free solver products execute on AVX-512.** The
multi-active product ABI carries named child outputs. Affine LayerNorm binds
data/scale/bias tangents to AVX-512 norm and binary lanes; spectral-filter JVP
executes both bilinear terms through the typed TSOL artifact; and the solver
artifact carries residual-JVP/non-transposed-solve lineage distinct from VJP.
All three pass numerical tests on the WSL-visible Zen 5 CPU. The native
multi-rank collective product requires a live NCCL hardware adapter and world
size >= 2; clean bare-metal Zen 5 timing and native process-transport evidence
remain open.

Cross-backend sync `AD-FWD-NATIVE-1-2026-08-11` — **the first native AVX-512
JVP package is executable; clean-host promotion remains open.** The
content-addressed parent binds compiler-emitted paired JVP IR to ordered native
child packages without Graph redispatch. Sum, non-affine RMSNorm, and packed
RFFT primal/tangent products pass independent formulas on this Zen 5 WSL host
(**3/3**). The packet records architecture and artifact lineage, but it is not
a clean bare-metal timing packet. Broader products and process-collective
hardware evidence remain architecture-owned.

Cross-backend sync `COMP-EFFECTS-W2.2-2026-08-10` — **shared registered-effect
analysis closed; AVX-512 remains a no-async path.** Canonical Graph records now
carry effect, alias, mutation, and stochastic identity; Python and C++ consume
the same fail-closed facts and internal calls reach a fixed point. Await
sinking remains a proven x86 no-op. Native process transport and Zen 5 overlap
evidence remain x86-owned.

Cross-backend sync `COMP-SCHED-OVERLAP-1-R4-2026-08-10` — **shared functional
MegaMoE plan consumption landed; native CPU transport remains open.** The
content-addressed plan binds chunk slices, per-expert capacity, two-live-frame
workspace limits, true-use dependencies, ordered collectives, and deterministic
combine order. R3 only prunes complete measured records; scalar clean-host
latency selects. Mock multi-rank execution is not MPI/OFI/SHMEM proof. x86
still needs native transport integration plus Zen 5 correctness/performance
evidence with stable affinity.

Cross-backend sync `COMP-SCHED-OVERLAP-1-R3-2026-08-10` — **shared prune-only
Tile action-DAG model landed; no AVX-512 selection claim.** R3 validates
explicit dependencies and calibration identity, uses deterministic
critical-path/list scheduling, and composes compute/memory/communication lanes
with queue serialization. Exact small DAGs and proven lower-bound losers may be
pruned; every estimate is promotion-ineligible
and scalar measured latency remains authoritative. WSL timing and blocked PMU
access do not become calibration evidence; clean Zen 5 vectors remain required
before architecture-owned composition analysis or R4 transport overlap.

Cross-backend sync `COMP-SCHED-OVERLAP-1-R2-2026-08-10` — **shared measured
resource-vector schema landed; Zen 5 evidence remains architecture-owned.**
Successful measured autotune rows may record compute time, dtype-correct bytes
moved, communication bytes, queue/resource identity, timing provenance, and
the measured-candidate digest. Analytical rows cannot claim the vector, and
scalar measured latency remains selector authority. The contract does not
upgrade WSL wall-clock or blocked PMU observations; clean-host AVX-512 timing,
affinity, and resource identity remain required before R3 composition use.

Cross-backend sync `COMP-SCHED-OVERLAP-1-R1-2026-08-10` — **shared explicit
async lineage landed; x86 is a proven no-op path.** Python Schedule→Tile no
longer emits internal `tessera.queue.*` markers, and the registered collective
await pass sinks only across operations proven memory-effect-free. Mutation,
RNG, aliases/casts, regions, and ordered collectives remain barriers. A direct
no-async function test records zero moved awaits; no AVX-512 package, ABI, or
performance claim changes. Future MPI/OFI/SHMEM overlap remains separately
architecture-owned.

Cross-backend sync `AD-STOCHASTIC-RNG-1-2026-08-10` — **native x86 base RNG
transforms landed; clean Zen 5 packet remains required.** Explicit key/counter
Graph ops, estimator provenance, dropout replay, fixed-key EGGROLL JVP, and the
shared derivative proof matrix are compiler contracts. The x86 library now owns
uniform scaling, Box–Muller normal, and dropout masking instead of applying the
transforms in Python. Uniform words are bit exact and normal is one-f32-ULP
bounded. This local WSL host is not a clean Zen 5 evidence environment, so no
new AVX-512 performance or target-JVP promotion is claimed.

Cross-backend sync `AD-FWD-PRODUCT-2-2026-08-10` — **public JVP ABI landed;
AVX-512 execution remains follow-up required.** Forward/JVP requests now carry
mode-neutral provenance and stable `wrt_indices`, and the compiler emits only
requested tangent terms. Tanh/sigmoid add direct CPU-oracle proof. No native
JVP package or Zen 5 evidence is claimed; target promotion remains fail-closed.

Cross-backend sync `AD-FWD-CORE-1-2026-08-09` — **shared compiler JVP
foundation landed; x86 physical consumption remains architecture-owned.** The
Graph dialect now exposes compiler-owned tangent rules and a paired
`--tessera-autodiff-forward` function contract. Matmul/mul has independent CPU
IR numerical proof, while unsupported active operations and regions fail
closed. The generated ledger distinguishes compiler `ir_tangent` evidence from
Python JVP registration. This changes no AVX-512 package or Zen 5 evidence; x86
must lower and prove any native JVP package independently.

Cross-backend sync `X86-TYPED-FAMILY-PLUGIN-2026-08-09` — **the production
AVX-512 native packager now crosses one registered, closed-family executable
pipeline.** `tessera-x86-executable` validates the semantic family against
exactly one primary Tile carrier, binds `x86_64_avx512`, records the Tile producer,
registered `tessera_x86` Target consumer, and prebuilt native-image boundary,
then rejects surviving Tile operations or packages without both the typed
Target marker and native ABI call. Python package producers use
`X86ExecutablePipeline`; the former direct construction of
`--tessera-tile-to-x86=...` is gone from production packaging. The base x86
profile remains limited to its proven softmax/reduction subset, and AMX remains
access-gated. Spectral backward, solver IFT, scheduled matmul, attention, and
the broader AVX-512 ABI families all use the same boundary. Standalone legacy
pass fixtures remain only to test the underlying lowering pass, not as a
production configuration escape hatch.
Attention backward explicitly admits one forward-recompute companion carrier;
all other families remain single-carrier. This keeps LSE recompute identity in
the same content-addressed program without weakening family discrimination.

Cross-backend sync `EGGROLL-ES-LOWRANK-2026-08-09` — **the shared Graph,
Schedule, Tile, lineage, member-RNG-v1, and fp32 numeric-policy contract has
landed; rank-1 fp32 Zen 5 AVX-512 consumption is complete.** The typed x86
family lowers the exact architecture-bound Schedule→Tile artifact to
`tessera_x86_avx512_es_low_rank_correction_f32`; runtime execution preserves
the shared SplitMix64/Philox4x32/Box–Muller member identity, caches only
O(in+out) factors, and never materializes the perturbation matrix. The durable
packet `benchmarks/baselines/x86_zen5_es_low_rank_2026_08_09.json` records
correct aligned, ragged, and 16×32×1024→1024 cases (0.844 ms median for the
largest case) on Ryzen AI MAX+ 395. The separate integer lane remains
fail-closed: VNNI u8×s8→s32 cannot implement the Gaussian fp32 correction until
Graph/Schedule carry explicit quantization scales and saturating requantization.
W4 scalar-gather/member reconstruction passes mock-mesh proof; native x86
transport integration remains open.
Contract: `docs/audit/compiler/EGGROLL_SUPPORT_PLAN.md`.

Cross-backend sync `COLLECTIVE-RCCL-ADVANCED-LANES-2026-08-09` — **shared
fail-closed artifact vocabulary adopted; not applicable to AVX-512.** Zero-CU
Copy Engine, GIN/RMA, and gfx1250 DDA are distinct RCCL lanes and cannot be
selected by the x86 runtime. The eventual MPI/OFI/SHMEM transport keeps its
own communicator, one-sided-memory, and evidence contracts.
The registered window and put/signal/wait Target operations are RCCL-gated;
they do not create an x86 RMA implementation or replace the future OFI/SHMEM
lane.
The launcher-neutral RCCL GIN harness is not an x86 transport. Only its explicit
rank/rendezvous and dual-clock evidence discipline is reusable by the future
MPI/OFI/SHMEM lane.

Cross-backend sync `COLLECTIVE-NATIVE-FOUNDATION-2026-08-09` — **shared
artifact vocabulary adopted; no x86 accelerator transport claim.** Target
collective artifacts now bind initiation, registration, ordering, capture
policy, backend/source identity, and capability evidence. NCCL/RCCL host calls
and AMD LSA/Copy Engine/DDA paths do not apply to AVX-512. The portable
CPU/software adapter remains the x86 path until a separately owned
MPI/OFI/SHMEM transport and multi-rank evidence are introduced. Shared
runtime/artifact capability-digest rejection applies to that future transport.

Cross-backend sync `COLLECTIVE-ASYNC-UNIFY-2026-08-09` — **shared software
contract closed; process transport evidence open.** Active transform producers
now use the registered async `tessera_collective` dialect, explicit awaits, and
real SSA rewiring instead of unregistered marker strings. Runtime mesh-axis
validation fails closed when the adapter cannot implement a subgroup. x86
still needs a production multi-process transport and exact Zen 5 multi-rank
packet; AVX-512/AMX selectors and performance claims are unchanged.

Cross-backend sync `DIST-SHARD-ALIAS-1-2026-08-09` — **portable alias bridge
landed; native x86 transport unchanged.** Three public entries are compiler
placement/region contracts; `psum`/`pmean`/`pmax`/`pmin` and
`broadcast_to_axis` now resolve to the registered collective runtime instead
of remaining nine undifferentiated backend rows. `collective_permute` remains
an ordered point-to-point gap and fails closed. MPI/OFI/SHMEM binding and exact
multi-rank Zen 5 evidence remain open; AVX-512/AMX selectors are unchanged.

Cross-backend sync `AD-SOLVER-RESIDUAL-EVAL-2026-08-08` — **bounded AVX-512
physical pilot and packet landed.** The diagonal-sqrt residual lowers as one
content-addressed `schedule.solver_ift` → `tile.solver_ift_kernel` package and
executes residual, transposed diagonal matrix-free solve, and parameter adjoint
in the native AVX-512 image. The committed [Zen 5 3×257 f32 packet](../../../../benchmarks/baselines/x86_zen5_solver_ift_evidence.json)
reports 4.58e-7 maximum residual error, exact linear/adjoint outputs, 30 complete-
backward samples, and 3,084 retained bytes. General residuals and
iterative/Krylov solvers remain open and fail closed; AMX is unaffected.

Cross-backend sync `AD-CORE-EFFECT-CONTROL-COLLECTIVE-2026-08-08` — **shared
effect/control parity and native x86 consumption validated; multi-rank
transport open.** The native x86 spine passes 31 tests on the AVX-512 host;
three availability-gated cases skip. The loader now preserves
content-addressed base/AVX-512 image identity when the host Python lacks
`memfd_create` by using a unique unlinked temporary image. The four typed Tile
collectives now lower into a content-addressed portable Target queue and run
through the deterministic two-rank adapter. A production process transport
and exact multi-rank x86 proof remain open. No new performance or selector
promotion is made; AMX is unaffected.

Cross-backend sync `GRAPH-VERIFY-SIGNED-1-2026-08-08` — **shared legality
parity validated; AVX-512/AMX packages unchanged.** Graph and canonical-
attention verifiers now inspect signed `IntegerAttr` values before enforcing
positive and non-negative bounds, so MLIR 23 unsigned value accessors cannot
admit negative schedules, cache windows, seeds, or control bounds. Direct
negative IR cases cover both dialects. No native ABI, schedule, selector,
package, or Zen 5/AMX evidence changes.

Cross-backend sync `AD-TSOL-SPECTRAL-NATIVE-2026-08-09` — **bounded AVX-512
backward packages and exact-host correctness landed; performance open.** The
content-addressed multi-output carrier now lowers complex-f32 spectral-filter
and unbroadcast last-axis full-f32 spectral-convolution adjoints to native x86
ABI calls without returning to Graph IR. Both gradient outputs pass direct
numerical checks on the local Zen 5 AVX-512 host; convolution preserves the
artifact-selected `backward`, `forward`, and `ortho` scale. Native STFT/ISTFT
backward, broader axes/dtypes/broadcasting, and a clean timing/resource packet
remain open and fail closed. Existing forward AVX-512 TSOL packages are
unchanged; AMX is not implicated.

Cross-backend sync `AD-CORE-LINEAR-1-2026-08-08` — **shared Graph-IR parity
validated; AVX-512 package unchanged.** Both compiler autodiff passes now
consume compiler-owned transposes for structural views, broadcast, and
operand-wise matmul. Paired CPU execution proves the emitted inverse view chain
and all matmul transpose-flag combinations. This transfers no AVX-512/AMX
schedule, selector, performance, or exact-device claim.

Cross-backend sync `COMPILER-DASHBOARD-PROOF-TRUTH-2026-08-08` — **portable
CPU and native AVX-512 proof separated; no x86 physical change.** The x86 row
now uses the `x86` manifest grain instead of accidentally reporting only five
portable-CPU runtime rows. Implementation-present entries remain distinct
from exact Zen 5 proof; AMX access state and selectors are unchanged.

Cross-backend sync `X86-BUILD-ARTIFACT-DISCOVERY-2026-08-08` — **runtime and
packager discovery closed.** Both x86 entry points now honor the explicit
library override, then the common fail-closed `TESSERA_BUILD_DIR`, before
canonical defaults. The current clean LLVM/MLIR 23 tree loads the production
AVX-512 image and compiler together: the exact-host FFT suite passes 41/41.
The repaired comparison runner measures both normalized forward and inverse
C2C paths; a 64/256/1024, batch-4 smoke passes numerically. Its short WSL
host-wall samples are validation only, not a new performance promotion packet.

Cross-backend sync `STANDALONE-COVERAGE-TRUTH-2026-08-08` — **Zen 5 package
evidence is now represented without changing a selector.** The standalone
dashboard generates its registry and compiler-layer counts, exact-target
manifest summary, and open queues. The audit no longer hides the verified
Adafactor Schedule→Tile/native package behind a single-GPU terminal override,
and the benchmark inventory now names the physical TSOL and Adafactor
harnesses. This is an audit correction only; AMX and clean bare-metal timing
gates remain unchanged.

Cross-backend sync `TSOL-NATIVE-REAL-FFT-2026-08-08` — **Zen 5 packed-real
lane retained.** The v3 FFT artifact distinguishes logical and physical
lengths and hashes its Hermitian policy. Supported even RFFT/IRFFT shapes now
enter architecture-owned native C ABI functions using an N/2 complex FFT;
odd or unevidenced factorisations retain an explicit full-complex fallback.
Cached Hermitian twiddles were required: recomputing sin/cos made the sum of
the parts slower than the old lane. After caching, WSL synchronized-host-wall
measurements at batch=32 show 1.33x/2.23x RFFT/IRFFT at N=256 and
1.76x/2.53x at N=1024. All 66 Schedule/Tile and x86 numerical tests pass.
Bare-metal timing remains required for a performance-promotion packet.

Cross-backend sync `ROCM-BUILD-ARTIFACT-DISCOVERY-2026-08-07` — **parity
validated; no x86 physical change.** Shared compiler-test discovery now accepts
fail-closed `TESSERA_BUILD_DIR` selection while retaining explicit
`TESSERA_OPT` precedence. The migrated runtime-library and backend-tool users
are ROCm-owned; AVX-512/AMX packages, evidence, and selectors are unchanged.

Cross-backend sync `AUTODIFF-RELAXATION-1-2026-08-07` — **shared
Python-reference contract; x86 physical follow-up required.** `sparsemax`,
`entmax15`, `soft_top_k`, `gumbel_softmax`, and `perturbed_argmax` now have
storage-preserving reference semantics and autodiff rules, but no AVX-512
lowering or exact Zen 5 evidence. They remain explicitly reference-only until
an x86-owned physical package is selected and proven.

Cross-backend sync `MATH-PHYSICAL-2-2026-08-06` — **Zen 5 scan selector and
dtype boundary retained.** The f32 scan ABI now selects a 16-lane AVX-512
Hillis--Steele prefix for `cumsum` and `cumprod`; paired interleaved measurement
against the scalar reference records 1.48x and 1.47x speedups on Ryzen AI Max+
395. The same implementation regressed extrema, so `cummax` and `cummin`
deliberately retain the scalar recurrence. NaN propagation and signed-zero
behavior are exact-tested. The complete x86 physical math cohort passes 167
tests, and the benchmark packet covers unary, transcendental, binary,
reduction, and scan families. General x86 math remains an explicit f32 ABI;
target-wide bf16 capability does not imply bf16 support for these packages.
Binary packages now reject mixed input dtypes. Evidence:
`benchmarks/baselines/math_physical_zen5_2026_08_06.json`.

Cross-backend sync `TSOL-CONTRACT-GENERALIZE-2026-08-06` — **Zen 5 physical
policy expansion implemented and retained.** The v3 contract specializes
bounded dynamic shapes into exact content-addressed packages, packs arbitrary
axes inside the native AVX-512 package, admits fp32/fp16/bf16 real storage with f32
accumulation, and carries backward/forward/ortho scaling into the native
package. ABI v4 and 36 focused contract/package/evidence tests pass on AMD Ryzen AI
Max+ 395. The policy
packet `benchmarks/baselines/tsol_physical_policies_zen5_2026_08_06.json`
now contains 30 numerical-and-performance rows across all five compound
operations, including seven digest-changing bounded specializations and
combined dynamic-axis-reduced-storage-ortho cases. Warm medians span
0.058--0.177 ms; every row meets its recorded error limit. Reduced storage
conversion and arbitrary-axis pack/unpack are package-owned host-side work
around f32 native FFT accumulation, not claims of reduced-arithmetic FFT
instructions or device-side packing.

Cross-backend sync `X86-WELFORD-PARITY-2026-08-06` — **native implementation
and exact Zen 5 validation complete.** `var`/`std` now call a dedicated
`tessera_x86_avx512_welford_f32` ABI. It accumulates independent SIMD-lane
f64 Welford states and merges them deterministically after the existing
arbitrary-axis fold, replacing the cancellation-prone `mean(x²)-mean(x)²`
composition. On the AMD Ryzen AI Max+ 395 Zen 5 host, the native image rebuilt
with LLVM/MLIR 23 and all 17 focused tests passed, including
large-offset/low-variance data, ragged extents, multiple axes, and tuple axes.
Cross-backend sync `TPROF-MULTICLOCK-2026-08-06` — **shared schema and native
`TPROF-X86-TIME-1` timing provider landed; exact-host evidence open.** The ROCm
work establishes the shared
rule that every applicable clock is an independent provenance/validity record;
it does not require HIP-specific slots in x86 packets. The existing `cpu`
provider already exposes runtime callback spans and `steady_clock` timestamps,
but that is not yet an AVX-512 PMU or sampling profiler.

`TPROF-X86-TIME-1` now extends the same tprof artifact/CLI with four independently
validated x86 records:

1. `host_wall_ns`: raw `steady_clock` batch time with one terminal
   synchronization plus separate empty-call/dispatch calibration.
2. `monotonic_raw_ns`: Linux `CLOCK_MONOTONIC_RAW` for OS-adjustment and clock-
   agreement checks where available.
3. `tsc_cycles`: fenced `RDTSCP` entry/exit with invariant-TSC capability,
   calibrated frequency, start/end logical CPU, and migration invalidation.
4. `perf_task_clock_ns`: `perf_event_open` task-clock timing with explicit
   permission, multiplexing, enabled-time, and running-time fields.

The first portable PMU group is cycles, reference cycles, instructions,
branches, branch misses, cache references, and cache misses. Model-specific Zen
5 events, IBS samples, PEBS, raw event encodings, and derived cache-level claims
remain capability-gated by vendor/family/model, kernel support, and an exact-
machine event-map digest. Unsupported or permission-denied events are explicit
unavailable records, never zero counters.

The x86 provider runs the canonical typed AVX-512 package in a fresh subprocess
with recorded affinity, NUMA node, SMT state, governor/frequency context,
microcode, kernel, compiler, image/artifact digests, warm/cold state, and sample
distribution. Sampling uses Linux perf IP/callchain/branch-stack or AMD IBS only
when advertised; it must correlate samples to the package image and symbol
range. Instrumented and uninstrumented images stay paired so probe overhead is
visible.

WSL host timing may support same-host regression and retain/reject decisions.
PMU- or sampling-dependent promotion requires a non-virtualized exact Zen 5
host, non-multiplexed or correctly scaled counters, stable affinity, and an
independent clock-agreement packet. Intel AMX remains a separate named-host
evidence obligation. HIP `wall_clock64()`, `rtg_hsa_dispatch`, ROCprofiler, and
gfx1151 evidence do not transfer to x86.

Execution order:

1. **Complete:** generalize the TPROF clock-record validator and CLI away from
   GPU-only names.
2. **Complete:** add x86 host/raw/TSC timing with migration and invariant-TSC
   checks.
3. **Complete:** add the `perf_event_open` provider, permission diagnostics,
   scaling, portable PMU group, `tprof x86 timing-status`, and optional native
   proof snapshot workflow.
4. **Landing:** `tprof_x86_event_map.py` now digests the exact CPU identity,
   microcode, sysfs PMU encodings, and `perf` catalog. `tprof_x86_sample.py`
   embeds that map, pins the command with `taskset`, and records perf samples against an image
   build ID, DSO-aware symbolization, and the matching static ELF symbol range,
   avoiding invalid ASLR-relative comparisons. AMD IBS is admitted only for
   family 26 with AVX-512 and an advertised `ibs_op`/`ibs_fetch` event. Exact
   perf/IBS samples remain open because this WSL host has no `perf` executable
   and denies `perf_event_open`. The truthful host packet
   [`../../../../benchmarks/baselines/x86_zen5_event_map_2026_08_07.json`](../../../../benchmarks/baselines/x86_zen5_event_map_2026_08_07.json)
   identifies AMD family 26/model 112 and captures the visible sysfs event
   sources, but marks the catalog and promotion gates unavailable under WSL.
5. **Landing:** the exact-host runner now binds the existing aligned/ragged
   E2E-REAL-4 comparison to clock, sampling, source-commit, dirty-worktree, and
   artifact provenance. The current packet is
   [`../../../../benchmarks/baselines/x86_zen5_profiler_packet_2026_08_06.json`](../../../../benchmarks/baselines/x86_zen5_profiler_packet_2026_08_06.json):
   scheduled/production is 1.018x aligned and 1.008x ragged with exact route
   parity. Verdict `retain`; WSL clocks, denied PMU access, unavailable symbol
   samples, and the development worktree block promotion. A clean bare-metal
   rerun with real samples remains open; AMX stays access-gated.

The next exact-host action is one clean bare-metal Zen 5 run with a fixed CPU,
stable governor/NUMA placement, working `perf_event_open`, the model-specific
event-map digest, and symbol-correlated cycles plus advertised IBS samples.
That packet must be regenerated from the same commit as the aligned/ragged
benchmark; WSL timing and the event-source inventory cannot satisfy it.

Cross-backend sync `TSOL-ROCM-E2E-1-2026-08-06` — **shared typed carrier and
x86/Zen 5 physical consumer complete.** `tessera.scheduled_spectral.v5`
materializes one verified `schedule.spectral_program` →
`tile.spectral_program_kernel` edge and binds child FFT digests plus the full
compound policy. The native AVX-512 package now owns DCT mirroring,
padding/cropping, framing/windowing, half-spectrum expansion/compaction,
complex multiplication, deterministic overlap-add, and a bounded thread-local
digest-keyed workspace; runtime no longer reconstructs these programs with
host NumPy. Exact Zen 5 aligned, ragged, and prime/Bluestein cases agree with
NumPy. This is architecture-owned evidence and does not inherit gfx1151
performance or scheduling choices.

Cross-backend sync `TSOL-GFX1151-FUSED-BATCH-2026-08-08` — **shared artifact
truth assessed; no x86 physical change.** The FFT artifact can now identify
gfx1151's batched fused-LDS residency and v4 native family, but Zen 5 retains
its independently selected AVX-512 FFT/package policy. The HIP image build
dependency, LDS schedule, and WSL timings do not transfer to x86; no x86
correctness or performance claim changes.

Cross-backend sync `TSOL-SPECTRAL-POLICY-2026-08-08` — **DCT physical coverage
expanded on Zen 5; clean-host promotion remains open.** DCT-I/II/III/IV now
carry distinct public, autodiff, Graph, Schedule, and Tile identities.
`tessera.x86.spectral_composite.v6` phase-corrects the FFT-backed type-II path
and provides separately hashed direct cosine kernels for types I/III/IV; exact
Zen 5 correctness coverage passes. The causal chunked-STFT state now binds its
policy digest and overlap lineage; centred streaming fails closed pending
explicit lookahead. The new DCT direct paths have no performance promotion.
The same boundary audit preserves scalar convolution and one-sample
STFT/ISTFT through explicit scalar and odd full-complex paths; native AVX-512
regressions pass on the Zen 5 host.

Cross-backend sync `ROCM-MATH-EVIDENCE-2026-08-06` — **shared atan2 semantic
fix and x86 Welford parity apply; ROCm physical kernels are not applicable.** Shared quadrant logic
now preserves signed-zero origins, infinity diagonals, and NaN propagation.
The x86 atan kernel remains the magnitude consumer and requires its existing
Zen 5 differential gate. The x86 statistical path now has an independently
implemented and Zen 5-tested native Welford ABI under
`X86-WELFORD-PARITY-2026-08-06`; it does not inherit gfx1151 evidence.

Cross-backend sync `ROCM-FFT-PREBUILT-2026-08-05` — **not applicable; x86
parity assessed.** The opaque device-plan ABI, persistent HIP allocations, and
prebuilt ROCm shared image are architecture-owned. x86 retains its existing
content-addressed native package and thread-local cached Bluestein plan; no x86
schedule or numerical policy changed.

Cross-backend sync `FFT-PERF-2-2026-08-05` — **Bluestein cache and work-gated
mixed-radix Stockham promoted; Rader conditional; Bailey rejected.** Immutable
chirp/kernel FFT plans plus thread-local padded workspaces improve warm
Bluestein by 1.57x--1.76x at N=127--1009. The native mixed-radix ABI caches
stage matrices/twiddles and executes 16 contiguous butterflies per AVX-512
codelet. It beat Bluestein on 12/13 measured composite shapes; representative
speedups are 1.91x at N=68, 3.75x at N=289, and 2.82x--4.90x at
N=768--5120. A factor-work gate promotes those wins through the exact
Schedule→Tile artifact while rejecting N=255 to cached Bluestein.

Rader is retained as a named candidate only: it wins at N=257 because its
convolution and workspace are half Bluestein's, but loses at N=127/509/1009.
The native Bailey candidate fuses its middle transpose with twiddle
multiplication yet remains 1.66x--2.23x slower at N=64K--1M, so it is rejected
without coefficient tuning. The sweep also fixed a correctness defect where
the out-of-place runtime helper mutated contiguous caller inputs.

Cross-backend sync `FFT-PERF-FOUNDATION-2026-08-05` — **AVX-512 plan/twiddle
cache, generated permutation, and every planner-admitted mixed-radix codelet
are retained.** The production C2C ABI now keeps a
bounded thread-local immutable plan containing gather offsets and all
per-stage twiddles, removing allocation and transcendental work from warm
execution. Same-host ratios against `scipy.fft(workers=1)` improved from
8.63x/22.75x/17.20x to 3.46x/3.85x/3.10x at N=1024/8192/65536, with the
existing numerical gates passing. The former scalar random-swap bit reversal
is now a cached AVX-512 gather into reusable thread-local workspace; the gap
improved again to 2.92x/1.86x/2.73x with the C++ correctness corpus passing.
This is a retain, not library parity. The runtime-radix DFT loop is now a
compile-time specialization for radices 2/3/4/5/7/9/11/13/15/17, including
AVX-512 butterfly batches and unrolled scalar tails. Native tests cover every
radix plus a multistage N=68 round trip. The 2026-08-09 packet records correct
N=68/225/289/768/3072/5120 transforms: native is 2.79× and 2.65× faster than
NumPy at N=3072 and N=5120, while smaller rows remain slower. Therefore the
existing work gate is retained and no global selector promotion is made.
Remaining expansion is nontrivial stride, dtype, and larger-transform coverage.

The v2 content-addressed artifact records `cooley_tukey_dit`, host-inplace
residency, cached-f32 twiddles, workspace policy, radix sequence, and the
complex64/f32 numeric policy. Evidence is in
`benchmarks/baselines/fft_plan_cache_radix17_2026_08_05.json`.

Cross-backend sync `E2E-REAL-FFT-2026-08-05` — **typed artifact consumption
implemented; physical package parity validated on Zen 5.**
ROCm's public runtime now consumes its proven Stockham/Bluestein package rather
than a duplicate O(N²) DFT. x86 keeps its existing AVX-512 radix-2/Bluestein
package unchanged and remains numerically covered. It now consumes the exact
content-addressed `schedule.fft`→`tile.fft_kernel` identity without Graph
metadata or a second planner decision. The contract preserves x86's radix-2,
tiny-DFT, and Bluestein choices rather than transferring gfx1151's physical
stage sequence. Focused Schedule/Tile tamper tests and exact Zen 5 FFT tests
pass. The remaining shared packaging action is ROCm-specific runtime-`hipcc`
removal; x86 keeps its existing prebuilt native ABI.

Cross-backend sync `FFT-MIXED-RADIX-BLUESTEIN-2026-08-03` — **parity validated on host; the reference lane for the family.**
Tessera's own FFT (Stockham, `TargetHooks/`) extends from powers of two to
every length: a generic radix-r stage for the odd small primes and Bluestein
for the rest. Shared contracts changed, so all four backends are affected:

* **Planning is now one implementation** (`TargetHooks/Common/FFTPlan.h`).
  CPU, AMD and NVIDIA each carried their own `while (n%4) ... while (n%2)`
  driver loop, and all three silently returned a HALF-FINISHED transform for
  any other N while reporting success. `LegalizeSpectral::pickRadixSequence`
  was a fourth copy, factoring over radices 7/5/3/4/2 and pushing a residual
  prime as a "stage" of that radix -- a stage nothing could execute.
* **Compiler routing was wrong independently of the kernels.**
  `LowerToTargetIR::stageSymbolFor` mapped every radix other than 4 to
  `ts_stockham_r2_*`, so a static N = 12 = 4x3 emitted a radix-2 call for a
  radix-3 stage. The runtime driver was correct; the compiler path was not, and
  direct driver tests could not see the difference.
* **New C ABI surface:** `ts_stockham_rn_<backend>(in, out, N, L, r, sign)`
  (note the extra radix argument, which r4/r2 do not take), plus
  `tessera.target_ir.stage_radices` carrying it, and a
  `tessera.target_ir.bluestein` marker routing those lengths to the driver.

The CPU hook is the F4 reference every other lane is checked against, so its
correctness gates the others. Verified against a naive fp64 DFT across 63 sizes
(51 mixed-radix, 12 Bluestein), zero failures, round trips to ~3e-6.

Its generic radix-r stage precomputes the r-point DFT matrix once per stage and
reuses it across every butterfly -- the opposite of the GPU choice, and the
clearest evidence the shared/per-target split is drawn in the right place.

No AVX-512 specialisation: the stages are scalar C++. Vectorising the butterfly
is open work, and this change neither helps nor blocks it.


Cross-backend sync `SHAPE-RULE-REGISTRY-2026-08-03` — **parity validated at the capability level; device evidence missing.**
PR #493 closed the Graph IR shape-rule registry: **303 declared / 6 deliberately
undeclared / 0 unexamined**, with the `MAX_UNCLASSIFIED` ratchet dropped 106 -> 0.
Shared contracts changed; all four backends are affected equally at the
reference level:

* **Result contracts.** Multi-result ops now emit every SSA result
  (`kv_cache.read -> (K, V)`, `top_k`, `qr`/`svd`/`lu`/`nonzero`), and tuple
  destructuring (`v, i = ...`) lowers. The emitter previously called the
  single-result `_infer_result_type`, so a declared multi-result contract
  stopped at Graph IR.
* **Stateful handles.** `!tessera.kv_cache` is now reachable from Python; the
  emitter had been printing `tensor<*x?>` for a type the ODS has always
  declared.
* **dtype policy.** An integer input to a float-producing op promotes to the
  declared `COMPUTE_FLOAT_DTYPE` (fp32) instead of NumPy's width-derived float
  (`cos(int8) -> f16`, `cos(int32) -> f64`); index/count results use a declared
  `INDEX_DTYPE`; complex is a LOGICAL dtype carried in an interleaved real pair,
  not a storage format.
* **Diagnostics.** The whole `GRAPH_IR_*` family (17 codes) is registered - the
  drift gate's scanner did not know the prefix, so it reported green while the
  family accumulated unregistered.

**This is the Python reference lane, not generated device code.** Complex FFT is SUPPORTED on `x86` - one of three targets (with `cpu` and
`apple_cpu`) declaring an `fft` capability entry, and complex maps onto the
interleaved fp32 pair AVX-512 already handles. No storage-contract change:
appending complex to any target's `supported_dtypes` was tried and correctly
broke `test_x86_dtype_contract`, because that tuple answers "what STORAGE has
this backend proven" and complex is not a storage format the ISA has. Complex is
declared on the transform ops that carry it, not on the target.

`x86_ready_storage_dtypes()` is unchanged. The reduced-precision compute contract
(promote -> compute at f32 -> store back) is reference-level; **the AVX-512 lane
has no exact-device proof that generated kernels honour it.**


Cross-backend sync `SUBBYTE-STORAGE-PATH-2026-08-03` — **follow-up required, emulated path.**
The x86 dtype contract records `fp8_e4m3` as `emulated`: packed-byte storage
with software conversion and fp32 compute, since Zen 5 has no native FP8
arithmetic. So x86 CAN carry real sub-byte STORAGE even though it cannot
compute in it — which makes it a useful place to prove the storage path
independently of native arithmetic. x86 owns deciding whether to materialize
packed fp8 storage or keep the f32 fake-quant reference.

Cross-backend sync `REDUCED-PRECISION-COMPUTE-2026-08-03` — **follow-up required, reference-level only.**
The reference lane now computes reduced-precision ops at f32 and stores back.
x86's AVX-512 kernels are the executable lane on this fleet and were not
re-verified against the corrected reference; the fp16/bf16 accumulate contract
is now stated explicitly, so a mismatch would be a real divergence rather than
an ambiguity. x86 owns an AVX-512 execute-and-compare — obtainable on the
Strix Halo box, unlike the AMX lane.

Cross-backend sync `TILE-MMA-DATA-OPERANDS-2026-08-03` — **not applicable, with a reason.**
x86 has no `tile.mma` consumer: `TileToX86Pass` lowers through the C-ABI shim
and the `tessera_x86` Target IR models the boundary with `abi_call`. The shared
`tessera::tile::dataOperands` helper is available to it but currently unused,
so there is nothing to migrate. Re-assess when the `x86vector.*` (AVX-512)
lowering lands, since that is where x86 would gain a matrix-op consumer.

Cross-backend sync `TARGET-IR-CONFORMANCE-2026-08-02` — **parity validated, new dialect landed.**
W0.10 closed x86's Decision #19 gap: it was the one backend with no Target IR
dialect at all (`TileToX86Pass` lowered to 21 `func::CallOp`s into a
hand-written C shim, and the Python emitter named a `tessera_x86.func` op no
dialect defined). No carve-out was granted. `tessera_x86` now exists with a real
`!tessera_x86.tile` type, is registered in `tessera-opt`, and separates
value-carrying AMX ops from directives; `abi_call` models the C-shim boundary
instead of hiding it. Positive and negative lit fixtures ship — the negative one
proves the verifier rejects a dot-product whose operands never came from a tile
load. The Python x86 emitter now parses, loads the dialect, and verifies.
**Scope limits:** AMX *lowering* is optional per project direction (expected
supersession by ACE), so the AMX ops are the IR-level contract only. The live
follow-up is `x86vector.*` (AVX-512) lowering instead of terminating in
`func.call` — that changes generated code and needs AVX-512
execute-and-compare, which IS obtainable on the Strix Halo box. No AMX
execution evidence is claimed: no machine in the fleet reports AMX.

## X86 attention and training closeout

Cross-backend sync `CORE-ATTENTION-TRAINING-X86-2026-07-30` — **closed for
Zen 5 AVX-512; no AMX claim.**

The pre-existing inventory is now explicit:

- AVX-512 rank-4 attention forward, Lion forward, SGD and
  Momentum/Nesterov VJPs, loss-to-SGD/AdamW fusion, and physical DeltaNet
  backward were already complete.
- `X86-ATTN-CANON-1` is complete. Canonical x86 packaging begins from
  `tessera.flash_attn`, runs the shared rank-4 batch/query-head/KV recurrence,
  fails closed unless the streaming `scf.for` structure is present, and only
  then selects the established typed AVX-512 attention ABI. The package source
  no longer presents a freshly synthesized `tile.attention_kernel` as its
  semantic authority. Existing f32 MHA/GQA, bias, causal/window, and softcap
  numerical behavior remains covered on the Ryzen AI MAX+ 395.
- `X86-ATTN-BWD-1` is complete. The x86 package structurally consumes the
  canonical tensor-valued dQ, split-dK/dV, and ascending fixed-order reduction
  loops. Its AVX-512 ABI executes MHA/GQA/MQA gradients with optional bias,
  causal/window, and softcap modifiers.
- `X86-LSE-1` is complete for this Zen 5 target. A 21-sample resident packet
  compares the established forward plus recomputed-LSE backward with the
  forward-with-LSE plus saved-LSE backward at sequence lengths 32/64/128.
  Saved LSE wins by 1.45x/1.23x/1.06x, so x86 selects `save_lse`. Evidence:
  [`../../../../benchmarks/baselines/x86_avx512_attention_lse_2026_07_30.json`](../../../../benchmarks/baselines/x86_avx512_attention_lse_2026_07_30.json).
- `X86-LION-BWD-1` is complete. One AVX-512 call implements the canonical
  stop-gradient-through-sign VJP for parameter, gradient, and carried moment.
- `X86-ADAFACTOR-1` is complete. AVX-512 factored row/column and lower-rank
  full-moment forward execution and analytic physical adjoints match the shared
  optimizer/VJP oracles.

The x86 work does not transfer physical schedules or evidence to sibling
backends. ROCm parity was already complete; Apple and NVIDIA retain their
architecture-owned canonical attention/backward and training materializer
items. Validation for this closeout is recorded by the owning PR.

## X86-SPINE-1: reconcile C synthesis with the MLIR/LLVM lane

Cross-backend sync `EXECUTION-SPINE-2026-07-29` — **AVX-512 lane landing; AMX
remains planned/access-gated.** Canonical target `x86` now has one meaning:
Graph/Tile IR lowered by `TileToX86Pass`, packaged with the C++ backend shared
image and typed launch descriptor. Vendor-family selection moved out of the
shared driver into `x86_native.native_package_kind()` / `package_native()`.
Apple CPU/GPU now use the same backend-owned admission shape while retaining an
explicit Value Target-IR compatibility/probe opt-out; this does not transfer any
AVX-512 ABI, schedule, or exact-device evidence.

APPLE-RASTER-1 subsequently consumed the shared mapping in emitted MSL and
retained row-major after mixed Apple7 timing. X86 remains not applicable because
CPU work partitioning is not GPU workgroup rasterization.

The former `emit/x86_llvm.py` implementation never emitted LLVM IR. It is now
`emit/x86_c.py`, registered under source target `x86_c`, and remains a measured
fused-region candidate under the canonical x86 arbiter. A compatibility import
preserves old module imports without reclaiming target `x86`. Its artifact
profile is explicit `x86-64-v4` rather than build-host-dependent
`-march=native`; the source carries that profile into the content-addressed
cache identity and the runner declines on hosts lacking the required AVX-512
feature set. Its execution tag is `x86_c_native`, distinct from the canonical
descriptor lane.

The native loader also keeps each memfd alive with its image. Previously Linux
could reuse an fd number and glibc could return the base-x86 handle for a later
AVX-512 `/proc/self/fd/N` load, making valid descriptor symbols appear absent.
A base-then-AVX-512 regression test guards distinct handles and symbols.

**Zen 5 proof.** The Ryzen AI Max+ 395 WSL host reports the complete
`x86-64-v4` AVX-512 feature set. The broader 2026-07-30 cleanup run passed 261
focused Python candidate/canonical/native/audit tests with one expected
capability skip. A fresh spine verification on the same host passes **63/63**
canonical-x86/native-descriptor plus explicit-`x86_c` source-candidate tests.
The current x86 dtype/ISA/capability and manifest gate is **26/26** (superseding
the earlier recorded count of 24), and all **18/18** rebuilt C++ backend
executables pass.

The seven x86-owned Tile-to-x86 MLIR fixtures pass **7/7**. The expanded
cross-target set now discovers 12 fixtures: **11 pass and 1 is expected
unsupported**. The unsupported `layout_target_materializers.mlir` fixture
requires the Apple backend; it is not an x86 failure. The native GEMM executable
reports `AMX not available; skipping` and runs the AVX-512 path. No AMX
readiness, numerical, or performance claim is inferred.

## X86-CALIB-1: split verdict on the hardware-free score calibration

Cross-backend sync `COSTMODEL-CALIB-2026-07-29` — **retired step-distance;
bank-conflict not applicable; T1 hierarchy rejected for latency ranking.** Owning host
Zen 5 (Ryzen AI Max+ 395 CPU complex, AVX-512, no AMX).

The original two static device-free scores were assessed against measured latency
([`../../compiler/AMD_KERNEL_COMPILER_SURVEY.md`](../../compiler/AMD_KERNEL_COMPILER_SURVEY.md)
§3.7–3.8; motivation in
[`TILESIGHT_ASSESSMENT.md`](../../compiler/TILESIGHT_ASSESSMENT.md) §2). They do
not get the same verdict here, and reporting one blended state would hide that.

**Bank-conflict analyzer — not applicable, architecture-specific reason.** It
counts N-way conflicts across a fixed number of software-managed scratchpad banks
under a wave's phase-grouped access. The x86 lane has no software-managed
scratchpad and no wave phases: AVX-512 loads go through a hardware-managed
L1/L2/L3 hierarchy where the analogous hazards are 4 KiB aliasing, cache-set
associativity conflicts, and store-forwarding stalls. Those are real, but they
are a different model with different inputs — not this analyzer with different
constants.

**Step-distance locality — rejected fleet-wide.** It failed on the ROCm
architecture from which it was derived, so x86 will not retune or revive it.

**T1 reuse/cache model — rejected for ranking, retained as a pruning
diagnostic.** The measured model now represents independent L1D/L2/L3 LRU
levels plus DRAM, using sysfs capacities, CPU-pinned resident-copy bandwidths,
and an architecture-derived single-core peak. Ten physically distinct blocked
AVX-512 GEMM candidates were measured on three workloads. The durable packet
`benchmarks/baselines/x86_zen5_t1_cache_model_2026_08_09.json` records median
Spearman rho -0.4062 and 0/3 measured-winner matches. This fails the
predeclared rho>0.25 promotion threshold. No coefficients were tuned, the
production selector is unchanged, and measured latency remains authoritative.

**Fleet outcome (2026-07-29).** ROCM-CALIB-1 reproduced 0/6 measured winners on
the AMD home architecture (median rho -0.1381, 0% positive), triggering the
agreed no-retuning stop rule. x86 no longer owes a calibration run for adoption
of this score. CPU cache-blocking or reuse-distance research remains valid as a
different model; it must not be presented as a resurrection of the rejected
step-distance latency ranker.

Cross-backend sync `RASTER-CONTRACT-2026-07-28` — **not applicable, with an
architecture-specific reason.** Schedule IR gained `raster_order` /
`raster_group` on `schedule.tile` / `schedule.knob` (arch-neutral definition in
`compiler/tile_rasterization.py`; rationale in
[`compiler/TILESIGHT_ASSESSMENT.md`](../../compiler/TILESIGHT_ASSESSMENT.md)
§3.2). The knob permutes *block ids across a 2-D launch grid* so that the set of
workgroups resident at one instant shares operand panels in a hardware-managed
L2. The x86 AMX/AVX-512 lane has no launch grid: `tessera_x86_backend` emits
loop nests over tiles executed by OpenMP threads, so there is no block id to
permute and no equivalent of a wave of co-resident workgroups contending for a
shared last-level cache in that pattern. The analogous x86 lever — loop order and
cache blocking in the C/LLVM emitter — already exists as a separate mechanism and
is not expressible as this permutation.

**This is a not-applicable for the *contract*, not for the underlying idea.**
Tile-granular reuse-distance analysis, the T1 item the same assessment proposes,
*does* port to AMX/AVX-512 cache blocking — that literature is a CPU literature
(Lam/Rothberg/Wolf 1991 on blocked algorithms). T1 v1 is now built; revisit x86
through `X86-CALIB-1` when the hierarchy inputs and Zen 5 corpus correlation are
ready, not by consuming `raster_order`. No exact-device evidence is owed for the
raster contract itself.

Cross-backend sync `APPLE-AOT-METALLIB-2026-07-28` — **not applicable**. Apple
added `apple_gpu_air`, a precompiled-artifact lane behind the shared
`register_compiler(target, compile_fn)` seam, measured against its compile-on-
launch lane (cold pipeline creation 29.7 ms -> 15.2 ms, ~1.95x; host-wall
timing on Apple M1 Max, not device-event evidence). x86 needs nothing here:
`_x86_compile_fn` already returns a real `.so` from clang, and the x86 lane has
no runtime-compilation path to compare it against. Recorded so the fast-path
shape is documented fleet-wide; the measurement method transfers when X86-1 is
proven on a Zen 5 host. No shared IR, ABI, dtype/op registration, or numerical
contract changed.

The fourth architecture queue, alongside
[`apple/todo.md`](../apple/todo.md), [`nvidia/todo.md`](../nvidia/todo.md), and
[`rocm/todo.md`](../rocm/todo.md). Opened 2026-07-28 because x86 work was being
discovered on an Apple Silicon host, where none of it can be proven.

**Owning-host rule.** x86 lanes are proven on an x86 host — the Zen 5 box for
AVX-512 (Core Ultra 7 265F has neither AVX-512 nor AMX; see the fleet notes).
Nothing in this queue may be marked complete from a Mac. An arm64 host can
author and structurally gate; it cannot produce device evidence.

**Scope split.** The exact-device target of this queue is `x86_avx512`, proven
on the Zen 5 host. AMX is **planned, access-gated**, and cannot inherit AVX-512
evidence: no AMX-capable owning host is currently named. X86-3 may reconcile
the compiler-lane architecture, but its AMX half remains open until a separate
AMX host, target identity, numerical packet, and performance evidence are
recorded. The access-gated correctness command now exists at
`scripts/run_x86_amx_release_gate.sh`; its existence is not device evidence.

## X86-1: close the portable-C plugin provenance and host gate

**Status: closed for the Zen 5 AVX-512 host.**

Historically `tests/unit/test_x86_plugin.py` asserted
`execution == "x86_native"` in 15 places. On the original Apple Silicon audit
host every one returned `"reference"`. The historical cause was not a defect:

* the former `emit/x86_llvm.py::_x86_compile_fn` compiled emitted C with
  `clang -O3 -march=native -fPIC -shared`;
* `platform.machine()` was `arm64`, so `-march=native` targeted ARM. The
  produced `.so` was not an x86 kernel, the runner declined, and it reported
  `reference` — the honest answer.

These failures were invisible until 2026-07-28 because `clang` was not on
`PATH`; the lane skipped for the wrong reason. Putting LLVM 23 on `PATH`
un-gated them. They fail identically on `main`.

Required work, on an x86 host:

1. **Complete.** `X86CEmitter` → `_x86_compile_fn` → `X86CRunner` returns
   `x86_c_native` with numerics matched against the F4 numpy oracle.
2. **Complete.** `native` baked in the build host, which made
   a cached artifact non-portable across the fleet and interacts badly with the
   content-addressed `kernel_cache` key (the key hashes source + dtype + target,
   *not* the host ISA — two hosts would collide on one entry). The selected
   profile is explicit `-march=x86-64-v4`, recorded in emitted source/cache
   identity and guarded before execution.
3. **Corrected.** AOCL-DLP registers only an unavailable hand-tuned candidate;
   it never registered a compiler. The C compiler now registers for `x86_c`,
   leaving canonical target `x86` unambiguous.

**Interim (landed 2026-07-28):** the assertions are host-gated so an arm64 host
skips instead of failing. The gate is `platform.machine()`, not a capability
probe — it says "this host cannot prove an x86 kernel", which is exactly the
claim. Removing the gate is not the fix; proving the lane on x86 is.

## X86-2: `_LANG = "c"` — the file name says LLVM, the emitter says C

**Status: closed.**

`emit/x86_c.py` sets `_LANG = "c"` and emits C for `clang`, matching its name.
`emit/x86_llvm.py` is a compatibility-only re-export.
That is the selected design: source-synthesis modules emit vendor source text
(CUDA C, HIP C++, MSL, C), while canonical `x86` reaches LLVM through the typed
C++ compiler spine. The compatibility shim preserves imports without restoring
the misleading compiler authority.

## X86-3: reconcile the two x86 lanes

**Status: AVX-512 half closed on Zen 5; AMX correctness lane landed but remains
planned/access-gated. A separately named AMX-capable host is still required.**

x86 reaches hardware two ways, and nothing arbitrates between them:

* **C++ MLIR** — `src/compiler/codegen/tessera_x86_backend/`, AMX BF16 +
  AVX-512 GEMM. Decision #1 records the existing end-to-end architecture;
  this plan may revalidate AVX-512 on Zen 5 but cannot refresh the AMX claim
  without an AMX-capable host.
* **Python C candidate** — `emit/x86_c.py` + optional `emit/x86_aocl_dlp.py`
  behind the arbiter; it no longer owns canonical target `x86`.

This is the same two-compiler split documented for Apple in
[`apple/todo.md`](../apple/todo.md); x86 has it too, and the resolution should
be consistent across the fleet rather than decided per backend. Blocked on the
spine decision in
[`../../compiler/COMPILER_THEORY_OF_OPERATION.md`](../../compiler/COMPILER_THEORY_OF_OPERATION.md).
The two required terminal outcomes are now explicit: AVX-512 is selected and
proven on Zen 5; AMX is planned/access-gated until a named capable host supplies
its own packet. Neither architecture promotes the other.

The AMX regression is now owned by
`tests/device/x86/test_amx_int8_gemm.py` and selected by
`scripts/run_x86_amx_release_gate.sh`. The gate fails closed on missing
AMX-TILE/AMX-INT8, runs native execution in a crash-isolated child, repeats the
K>64 numerical comparison twice without xdist, and retains identity, JUnit,
collection, and status artifacts. This closes the validation-ownership gap; it
does **not** close X86-3. A named Intel AMX host must still produce the packet,
and a separate measured-performance gate and baseline remain open.

Cross-backend sync `X86-AMX-DEVICE-2026-08-02` — **not applicable to Apple,
NVIDIA, and ROCm.** This change moves one x86-native regression and adds an
x86-owned local proof command; shared IR, runtime ABI, marker policy, and peer
backend device commands are unchanged.

## Cross-backend sync

`TESSERA-OPT-CAPABILITY-SKIP-2026-07-27` — **parity validated**. x86 tests that
drive `tessera-opt` route through the shared capability-aware helper, so a build
without the owning backend skips with the missing pass named. No x86 pass body,
ABI, or numerical contract changed; no exact-device evidence claimed.

## Cross-backend sync `TILE-FRAGMENT-TYPE-PARAM-2026-08-03` — `!tile.fragment` parameterized (W1.1 step 1)

Shared Tile IR type changed: `!tile.fragment` gained `(m, n, k, elem, acc, role, layout, family)` and a domain verifier. **No behaviour changes in this PR** — the bare `!tile.fragment` still parses AND still prints bare, so every existing producer and fixture is unaffected. All 7 C++ `FragmentType` uses are `isa<>` checks, so there were no construction sites to migrate.

**Outcome: not applicable — architecture-specific reason.** Zero files under `tessera_x86_backend/` reference `FragmentType` or `!tile.fragment` (measured 2026-08-03), and x86 has no cooperative-matrix fragment to model: it carries its own `!tessera_x86.tile` value type over AMX/AVX-512 ops (Decision #19, built typed from the start in W0.10).

That backend is in fact the reference shape for where W1.1 is heading — 0 `AnyType` / 0 `Variadic<AnyType>`, with a negative fixture proving the verifier rejects a dot-product whose operands never came from a tile load. Per project direction the AMX half stays an IR-level contract with no `amx.*` lowering, so no follow-up is created here.

## Cross-backend sync `TILE-FRAGMENT-KLOOP-ACCUM-2026-08-03` — typed `tile.mma` K-loop (W1.1 step 2)

Shared Tile IR contract changed: `MMAOp::verify()` (and the `fragment_pack` / `fragment_zero` producers) now read the operand contract from the fragment TYPE when it is parameterized, falling back to producer-chasing for the bare form. `#tile.mma_desc` is optional on the typed path and cross-checked when present. **The canonical K-loop now verifies.** No lowering changed in this PR, and no existing IR is affected — the bare form keeps its old path.

**Outcome: not applicable — architecture-specific reason.** Unchanged from `TILE-FRAGMENT-TYPE-PARAM-2026-08-03`: no cooperative-matrix fragment on this backend (it carries `!tessera_x86.tile`), so neither the typed `tile.mma` contract nor the accumulator-threading follow-up applies. AVX-512 K-loop accumulation is expressed in its own ops and is unaffected.

## Cross-backend sync `NVWGMMA-ACCUMULATOR-GUARD-2026-08-03` — WGMMA accumulator drop (W1.1 step 2b guard)

A `tile.mma` carrying an accumulator was lowered by `NVWGMMALoweringPass` to a **two-operand** WGMMA call: the accumulator was discarded, the shape hardcoded `m64n64k16`, and the dtype inferred through `dyn_cast<ShapedType>` (which a `!tile.fragment` is not, so it defaulted to bf16) — with **rc=0 and no diagnostic**. A K-loop recomputed A×B from nothing each step and returned the last partial product.

Measured on merged main, this was **not** specific to the typed fragment form: a legacy bare `tile.mma(A, B, C)` — what `LowerKReductionAddToTileMMA` emits for the canonical K-step — was dropped identically. **No fixture in the tree covered either case**, which is how it survived. The guard therefore keys on *has an accumulator*, not *is typed*.

**Outcome: not applicable — architecture-specific reason.** Probed: `--tessera-lower-to-x86` leaves `tile.mma` unlowered. x86 has no cooperative-matrix MMA path; AVX-512 K-loop accumulation is expressed in its own ops and never routes through this lowering.

## Cross-backend sync `ROCM-COMPILED-STRICT-DISPATCH-2026-08-04` — compiled-lane failures stop masquerading

Runtime dispatch contract changed. A compiled-ROCm **failure** (tessera-opt ran and serialized no kernel, or emitted a non-ELF blob) now routes through the existing `_note_dispatch_fallback` funnel, so `TESSERA_STRICT_DISPATCH=1` raises instead of degrading. **Envelope limits** (no libamdhip64, hipInit failed, tessera-opt not built, dtype/rank/arch out of range) are unchanged and still degrade silently — making those raise would break strict runs on every CPU-only host.

Measured before the fix: a deliberately broken pass pipeline returned `ok=True, compiler_path="rocm_compiled", execution_kind="native_gpu"` with correct numbers. Strict-mode suite results are identical before and after (18 fail both ways, all pre-existing), so this adds no new failures.

**Outcome: not applicable — architecture-specific reason.** x86 elementwise lanes raise `_RocmCompiledUnavailable` only for `lib is None` / missing-symbol conditions — envelope limits by construction, since there is no compile step whose output could be malformed. No x86 site was reclassified.

## Cross-backend sync `ROCM-PIPELINE-TILE-LOWERING-2026-08-04` — the compiled pipeline can lower `tile.mma`

Both ROCm compiled pipelines (plain and canonical) now run `lower-tile-to-rocm{arch=<chip>}` after `generate-wmma-gemm-kernel`. Verified byte-identical hsaco with and without the pass on the default path, so the production lane is unchanged.

**Outcome: not applicable — architecture-specific reason.** x86 carries `!tessera_x86.tile` and has no cooperative-matrix `tile.mma` path; its pipelines are untouched.

## Cross-backend sync `TILE-VIEW-BOUNDED-CONTRACT-2026-08-04` — bounded `tile.view` is a shared contract

`ViewOp::verify` now defines the pointer-backed operand contract: exactly 3 `(base, rowOrigin, colOrigin)` or 5 with `(rowBound, colBound)`. It previously accepted any count >= 3, so a 4-operand view was legal and meaningless and the bounded form's validity was decided by whichever backend looked.

**Outcome: not applicable — architecture-specific reason.** x86 carries `!tessera_x86.tile` and has no `tile.view`-backed fragment path.

## Cross-backend sync `TILE-VIEW-LINEAR-BASE-2026-08-05` — should `tile.view` carry a precomputed linear base?

ROCm W1.1 step 3 (`W1_1_TYPING_DESIGN.md` §4.7) established that isolated
fragment address derivation could not express the direct lane's shared row
offset. Measurement selected an optional precomputed `linear_base` operand on
`tile.view`; logical row/column origins remain present for bounds.

ROCm implemented explicit `tile.view` linear-base sharing. Its new same-run
final rebuilt measurement improves typed/direct from 0.685x to 0.711x, but does not close the
gap; load scheduling/wait overhead remains the ROCm-owned follow-up.

**Outcome for x86: NOT APPLICABLE.** This backend consumes neither `tile.view`
nor `tile.fragment_pack` (0 files). AMX/AVX-512 operands come from
`tessera_x86.amx_tile_load` over the `!tessera_x86.tile` type (Decision #19),
which addresses its own source directly; there is no `tile.view`-backed fragment
path whose base could be hoisted. If a future x86 path adopts Tile fragments,
re-open under this key.

## Cross-backend sync `TILE-DYNAMIC-LEADING-DIM-2026-08-04` — generic typed fragment addresses

Shared `tile.view` / `tile.store` can now carry an SSA leading dimension when
`#tile.memory_layout` states zero. **Outcome for x86: NOT APPLICABLE.** AVX-512
and access-gated AMX consume `!tessera_x86.tile`, not Tile fragments or
pointer-backed `tile.view`; no x86 lowering changed. Host Zen 5 validation:
x86 dtype + matmul-family suites, 21 passed.

## Cross-backend sync `E2E-REAL-LINEAGE-SCHEDULE-2026-08-05`

Shared compiler orchestration now records explicit artifact ancestry and
production `tessera-opt` registers the generated Schedule dialect. **x86
outcome: follow-up required under E2E-REAL-3.** Canonical x86 packaging still
accepts `GraphIRModule` and re-derives its launch Tile program, so the recorded
Graph→package-Tile edge exposes the fork and `lineage_complete` remains false.
No AVX-512 ABI, generated code, selector, or AMX gate changed. The consumer PR
must accept the canonical launch-Tile artifact and rerun Zen 5 exact execution;
this does not supply the separately access-gated Intel AMX packet.

## Cross-backend sync `E2E-REAL-SCHEDULED-MATMUL-2026-08-05`

The shared C++ spine now preserves a bounded static Graph matmul behind a
content-addressed `schedule.matmul` SSA edge and lowers it exactly once to the
portable A/B/D/M/N/K `tile.matmul_kernel` contract. The x86 instance is f32
storage/accumulation/output with m16n16k16 row/col layout and explicit
pipeline/raster fields. **x86 outcome: structural parity validated; physical
follow-up required under E2E-REAL-3.** No AVX-512 execution or performance is
claimed by this host-free conversion. Canonical x86 packaging must accept this
exact Tile artifact, run TileToX86, and repeat the Zen 5 numerical/performance
ratchet without reconstructing the launch contract from Graph IR. Intel AMX
evidence remains separately access-gated.

## Cross-backend sync `E2E-REAL-PHYSICAL-CONSUMERS-2026-08-05`

The bounded f32 matmul package now accepts `ScheduledMatmulArtifact` and
consumes its exact launch-level Tile text through TileToX86. The compile bundle
records adjacent Graph→Schedule→Tile→Target→backend digests rather than a
Graph-owned package fork. **x86 outcome: parity validated for E2E-REAL-3.**
Exact Zen 5 descriptor execution agrees numerically on the established
`1x1x1`, `5x17x9`, and `16x31x19` corpus, and the physical lit fixture proves
no Graph, Schedule, or launch-level matmul op survives. E2E-REAL-4 still owns
the AVX-512 performance ratchet and promotion decision. This is not Intel AMX
evidence; that named-host packet remains access-gated.

## Cross-backend sync `E2E-REAL-PERFORMANCE-2026-08-05`

The scheduled artifact now separates the physical 16x16 instruction tile from
an architecture-owned macro tile; x86 selects 16x16 for both. **x86 outcome:
promote.** On the exact Ryzen AI MAX+ 395 Zen 5 host, the established aligned
`64x128x96` and ragged `127x65x79` rows are bit-identical to the production
AVX-512 package. Scheduled/production median ratios are 1.031x and 0.988x,
inside the existing 10% ratchet. The report records compiler/toolchain and all
Graph/Schedule/Tile/Target/image digests, compile state, image size, CPU
features, and host-wall operation-total timing:
[`../../../../benchmarks/baselines/x86_avx512_e2e_real4_matmul_2026_08_05.json`](../../../../benchmarks/baselines/x86_avx512_e2e_real4_matmul_2026_08_05.json).
This is AVX-512 evidence only; Intel AMX remains access-gated.

## Cross-backend sync `E2E-REAL-SEMANTIC-KERNELS-2026-08-05`

The bounded canonical f32 softmax/reduction route now crosses real
Graph→Schedule→Tile boundaries. `schedule.softmax` and `schedule.reduce` bind
architecture, numeric policy, axis/kind, launch width, and durable SHA-256
identity; `ScheduledKernelArtifact` feeds the exact Tile text to TileToX86
without Graph re-entry. Static last-axis softmax and last-axis rank-reducing
sum/mean/max are lineage-complete, and tampered policy fails closed. Exact Zen
5 AVX-512 descriptor launches for scheduled softmax and reduction agree with
NumPy. **x86 outcome: parity validated for the bounded E2E-REAL-5 slice; no new
selector or performance promotion.** `keepdims=true` remains on the explicit
Graph-owned descriptor route because canonical `tessera.reduce` is presently
rank-reducing. This is AVX-512 evidence only; the named Intel AMX lane remains
access-gated and unchanged.

## Cross-backend sync `E2E-REAL-ATTENTION-2026-08-05`

`schedule.attention` now binds the shared static rank-4 online-softmax
recurrence, modifiers, launch contract, and architecture-owned backward-LSE
policy into one SHA-256 identity. The x86 package consumes the exact emitted
`tile.attention_kernel` through TileToX86 without returning to Graph IR and
preserves `save_lse/saved`. **x86 outcome: parity validated for E2E-REAL-5A.**
On the exact Ryzen AI MAX+ 395 Zen 5 host, the scheduled AVX-512 descriptor
launch agrees with the NumPy oracle for ragged `Sq=5/Sk=7` f32 attention.
This changes no selector and supplies no Intel AMX evidence. Canonical
attention backward was the next x86 family boundary.

## Cross-backend sync `E2E-REAL-ATTENTION-BACKWARD-2026-08-05`

`schedule.attention_backward` now carries the canonical tensor-valued dQ,
split-dK/dV, and ascending-reduction loops as one content-addressed three-result
program artifact. The exact Tile program lowers to
`tessera_x86_flash_attn_bwd_f32`; its descriptor requires the forward-owned
`row_lse` buffer, so `save_lse/saved` is explicit data identity rather than an
untracked policy string. **x86 outcome: parity validated for E2E-REAL-5B.**
Exact Zen 5 tests pass for MHA, GQA, and MQA; aligned and ragged shapes; and the
combined causal, symmetric-window, bias, and softcap envelope while preserving
the established AVX-512 modifier contract. No AMX evidence or selector
promotion is inferred.

## Cross-backend sync `E2E-REAL-5C-STATE-LINEAGE-2026-08-05`

The Zen 5 Lion VJP, factored/full Adafactor VJP, and sequence-mixer backward
launchers now enforce the shared content-addressed logical-buffer lineage and
consume exact typed Schedule→Tile artifacts before native launch. Runtime
consumers no longer retain or reconstruct Graph-op metadata. **x86 outcome:
parity validated for the bounded E2E-REAL-5C slice.** Exact Zen 5 Lion,
factored/full Adafactor, and gated/modified DeltaNet backward tests pass. No AMX
evidence is inferred.

## Cross-backend sync `ROCM-TYPED-EXECUTABLE-PIPELINE-2026-08-07`

The configuration schema makes the Tile producer, Target-IR consumer, and
backend image boundary explicit instead of accepting Python-composed pass
strings. **x86 outcome: parity validated.** The architecture-owned
`tessera-x86-executable` registry now applies the same closed-family rule while
preserving Schedule→Tile→`tessera_x86` identity and the stable AVX-512 shared
image. AMD async-copy/waitcnt semantics remain not applicable; Intel AMX stays
separately access-gated. No ROCm schedule or evidence transfers.

## Cross-backend sync `TSOL-PACKED-FUSION-2026-08-08`

`tessera.x86.spectral_composite.v5` consumes the new hashed compound-fusion
topology directly. Even-length convolution uses two packed N/2 RFFTs, a
Hermitian-bin multiply, and packed IRFFT; STFT frames into real storage before
the N/2 transform; ISTFT sends the half spectrum directly through packed IRFFT
before deterministic overlap-add. Odd windows retain a separately identified
full-complex fallback so the public shape envelope is unchanged.

**x86 verdict: retain.** All 16 native AVX-512 composite tests pass on the
Ryzen AI MAX+ 395 Zen 5 host. The 20-sample synchronized-host-wall packet is
[`../../../../benchmarks/baselines/tsol_packed_fusion_zen5_2026_08_08.json`](../../../../benchmarks/baselines/tsol_packed_fusion_zen5_2026_08_08.json);
baseline f32 maximum errors are `2.87e-6`, `9.71e-7`, and `8.77e-6` for
convolution/STFT/ISTFT. This changes no AMX claim. A same-run comparison with
the retired full-complex composite is still required before calling the v5
package a performance promotion rather than a correctness/workspace win.

That same-process comparison is now runnable through the comparison-only
full-complex symbols in the v6 native image; production artifacts cannot select
them. A pinned WSL Zen 5 20-sample run at batch 32 measured packed speedups of
1.470x, 1.525x, and 1.557x for `(input,kernel)` lengths `(256,65)`,
`(1024,257)`, and `(4096,513)`; maximum packed error was 3.05e-5. The runner
records cold and warm samples,
Schedule/Tile/child digests, CPU identity, affinity, governor visibility,
worktree state, and timing provenance. **Retain, not promote:** this checkout
was dirty, the prior model-specific event map remains promotion-ineligible,
and WSL exposes neither a frequency governor nor valid PMU provenance. A clean
pinned bare-metal Zen 5 `tprof` timing/symbol packet is
still required; the historical v5 selector packet is not relabeled as v6.

## Cross-backend sync `TILE-SYNC-RECONCILE-2026-08-10`

`tile.async_copy`/`tile.wait_async` now have one declared contract (ODS dual
form, `TileOps.td`); shared diagnostic `TILE_ASYNC_STAGE_NEGATIVE` added.
**x86 outcome: core parity validated; the async-copy model is not applicable
to physical x86 execution.** The x86 lane lowers tiled
matmul through `TileToX86Pass` `func.call`s and emits no
`tile.async_copy`/`tile.wait_async` — CPU lanes have no async-copy
double-buffering stage model to reconcile. PR #544's required build and unit
lanes validated the shared Tile dialect on an x86 CI host. This transfers no
AVX-512 schedule, Zen 5 performance result, or AMX evidence.

## TILE-SYNC-TYPED-2026-08-15 — shared Tile sync ABI assessment (PR #566)

**Not applicable.** x86 has no asynchronous-copy or mbarrier lane: the
x86/no-async path is a recorded no-op in the await-sinking contract (W5.2a),
and no x86 lowering consumes `tile.mbarrier.*`, `tile.tma.*`, or the new
registered sync ops. The shared Tile dialect still builds and verifies on
this configuration (combined-driver lit run green in the same 324/0 suite);
no AVX-512/AMX evidence transfers or is claimed.

## REF-TIER-OPS-2026-08-15 — reference-tier op registration assessment (PR #568)

PR #568 registered ten new public operations through the canonical op catalog
and the primitive coverage registry — `tridiagonal_solve` (Thomas recurrence,
PDE plan §III.1 / TSOL-A1) and the nine-op coalition-lattice family
(`game_subset_zeta`, `game_subset_mobius`, `game_superset_zeta`,
`game_superset_mobius`, `game_coalition_marginal`, `game_semivalue`,
`game_boltzmann_value`, `game_coalition_excess`, `game_mex`). Op registration
is a shared contract, so this queue records the outcome per AGENTS.md
"Cross-backend work coordination"; PR #568 itself landed without these records.

**2026-08-16 physical follow-up (`REF-TIER-PHYS-2026-08-16`): implemented for
the solver and four lattice transforms.** `schedule.tridiagonal_solve` selects
`batch_vector_thomas_v1`; the native kernel packs recurrence rows and executes
eight independent systems per AVX-512 fp64 vector before the final fp32 store.
`schedule.coalition_butterfly` carries `(half, sign, stage_order)` and one
AVX-512 Yates consumer implements all subset/superset zeta/Mobius variants in
fp64 working storage. Direct numerical tests cover scalar/tail/full SIMD
batches, non-power-of-two rejection, zero-pivot rejection, and all four
butterfly modes. This is a correctness retain, not a performance promotion;
a clean Zen 5 benchmark packet remains open. Coalition marginal, semivalue,
Boltzmann value, excess, and MEX remain reference/composition follow-ups rather
than five new one-off emitters. No AMX evidence is claimed.
Native solver and butterfly calls now assert their returned status in Target
IR, and the manifest records the shipped C symbols as `device_verified_abi`
rather than overclaiming generated-JIT proof. This is ABI/package evidence;
the existing direct fixtures remain the numerical authority.

## APPLE-SCHEDULED-REDUCE-NAN-2026-08-16 — shared reduce NaN semantics (PR #571)

**Shared contract changed; assess before relying on extrema reductions.** The
synthesizer's reduce vocabulary (`compiler/fusion_core.py::_PW_REDUCE_KINDS`)
emitted `max(acc, v)` / `min(acc, v)` for `amax`/`amin`. Metal's `max`/`min` are
IEEE maxNum/minNum-style and **suppress** a NaN operand, so the emitted kernel
disagreed with the table's own numpy reference (`a.max(-1)`, which propagates)
and with the `nan_mode = "propagate"` the reduce Schedule artifact declares.
With the `-INFINITY` seed an all-NaN row reduced to **`-inf`** — missing data
silently becoming a finite extreme. The accumulators now propagate explicitly.

**x86 outcome: not applicable — no consumer.** `_PW_REDUCE_KINDS` supplies MSL
accumulate expressions consumed only by `compiler/emit/apple_msl.py`; the Zen 5
AVX-512 scheduled reduction consumes its own `tile.reduce_kernel` lowering and is
unaffected. No x86 schedule, ABI, selector, or evidence changes. Same caution as
NVIDIA for any future `emit/x86_llvm.py` reduce emitter: `maxps`/`maxss` also
suppress NaN, so propagation must be explicit to honour `nan_mode = "propagate"`.

Also recorded for coordination: PR #571 admits Apple GPU into the shared
scheduled reduce contract (`scheduled_kernel.py`, last axis only) and closes
APPLE-DEVICE-EVENT-1 by giving the Apple MPSGraph BMM route an owned command
buffer. Both are Apple-guarded — the shared `scheduled_kernel` gate adds an
`apple_gpu` branch beside the existing x86/ROCm ones and changes neither — and
the runtime edit is in `apple_gpu_runtime.mm`, which no sibling links.

## APPLE-ATTN-BWD-PERF-1-2026-08-16 — backward row-prepass assessment (PR #572 merged)

**Outcome: not applicable to this architecture — no shared contract changed.**
Apple's attention-backward dK/dV split kernel became key-parallel by finally
implementing the `row_prepass` stage that
`attention_contract.plan_attention_backward_workspace` **already declares**
(`row_lse`, `row_delta`, consumed by `dkdv_split` and `dq`). The change is
confined to Apple-private MSL in `apple_gpu_runtime.mm` and its dispatch; no
shared IR, Schedule contract, workspace plan, dtype, ABI, or sibling schedule
was modified. The declared schedule is unchanged — still `split_count = 2` with
ascending `reduction_order = (0, 1)`; only Apple's thread mapping changed, which
is architecture-owned.

**Worth reading anyway, because the shape of the bug is portable.** The declared
workspace stage existed and had no consumer, so every kernel recomputed the row
statistics inline. That is not merely duplicated work: because the statistics
reduce over the whole key axis, an inline-recompute kernel must own an entire
query stream, which capped the dK/dV split at one thread per (partial, KV batch)
— 4 threads at `B1 Hq4/Hkv2 S64`. Implementing the declared prepass raised it to
`2 * kv_outer * Sk` and moved backward from 195 ms to 6.0 ms (~32x), while
keeping single-owner determinism. Any backend whose backward recomputes row
statistics inside its dK/dV kernel should check whether it has the same
structural cap before attributing slowness to memory or instruction mix.

## APPLE-NORM-VJP-1-2026-08-16 — Apple native-VJP registration assessment

**Outcome: not applicable — no shared contract changed.** Apple registered as a
Target consumer in the existing native-VJP normalization plugin and added its own
Metal MSL VJP kernels. The shared registry schema, the `_parse_compiled_norm_backward`
contract, the Graph/Schedule contracts, and every sibling executor are unchanged;
the new code is Apple-private (`apple_gpu_runtime.mm`, one runtime executor, two
`execution_matrix` rows behind one new Apple executor id). This target's own
normalization VJP rows, evidence and selectors are untouched.

Recorded because the *scoping* lesson is portable: the item was scoped as
"registry wiring", but the target had no normalization-backward ABI at all, so
the entry would have been an unconsumed declaration (Decision #29). Any backend
asked to join this boundary should confirm it owns an executable VJP before
declaring a consumer.

## APPLE-NORM-VJP-2-2026-08-16 — reduced-precision normalization VJP assessment

**Outcome: not applicable — no shared contract changed.** Apple's normalization
VJP gained f16/bf16 storage: four new Apple-private C ABI exports
(`tessera_apple_gpu_{rmsnorm,layer_norm}_bwd_{f16,bf16}`), their MSL, the
non-Darwin stub returning 0, and Apple's own ABI registry rows. The shared
native-VJP registry schema, `_parse_compiled_norm_backward`, the Graph/Schedule
contracts, the execution-matrix executor id, and every sibling executor are
unchanged. This architecture's normalization VJP dtype support, evidence and
selectors are untouched.

Two portable notes, recorded because both are cheap to get wrong:

1. **Store rounding is part of the numeric contract.** The kernel accumulates in
   f32 and stores back at the operand's own dtype, and bf16 stores use
   round-to-nearest-even. Truncating instead would bias every gradient in one
   direction — a systematic error, not noise. Any sibling adding reduced-precision
   gradients should match its own runtime's established rounding convention
   rather than defaulting to a shift.
2. **A tolerance derived from storage epsilon is what proves the accumulator.**
   Measured error is ~0.5-0.65 ulp of each format's epsilon, i.e. one rounding on
   store; storage-format accumulation would land near `sqrt(cols)` ulps. A test
   asserting against that second level catches a silently dropped f32
   accumulator, where a hand-picked loose tolerance would absorb it.

A third note is Apple-specific but the shape recurs: adding an export obliges
updating the dylib **freshness gates**, or a runtime built between two landings
exports the older names, passes the staleness check, and then fails at the call
site — which reads as a broken consumer rather than the stale build it is.

---

## Cross-backend record — MC1 matrix-function family (PR #596, 2026-08-20)

**Owning item:** MATRIX-CALCULUS-MC1 · **synchronization key:** `MC1-LINALG-FAMILY`

**Shared contracts changed.** Ten public op registrations (`det`, `logdet`,
`inv`, `solve`, `trace`, `eigh`, `kron`, `vec`, `matrix_power`, `norm`); two
new Graph IR lowering kinds (`linalg_function`, `linalg_multilinear`) with four
new shape rules (`matrix_scalar`, `vec`, `kron`, `eigh`); numeric-policy
entries for both kinds; two diagnostic codes (`E_LINALG_CONTRACT`,
`E_METRIC_CONTRACT`); the `degeneracy_policy` semantic key extended to
eigenvalue gaps and to the nuclear norm's rank condition.

**Outcome for this backend: `not applicable — no lane attempted or implied`.**

The family landed as a *derivative contract* — closed-form VJP+JVP pairs under
the AD law sweep — because that was the gap in the AD stack. No Tile IR
lowering, Target IR op, or kernel was added for any backend, and none is
implied: every one of the ten is registered `backend_kernel: partial` /
reference tier, and each is listed in the Apple no-lane golden and the
single-GPU closeout classifier as an *intentional* reference-only decision with
a stated rationale, so none of them appears on this backend's promote queue as
a phantom blocker.

**What a sibling picking this up would need to decide, per op.** The reference
implementations delegate to LAPACK through numpy, so a native lane is a
vendor-library question rather than a codegen one for `eigh`/`inv`/`solve`
(rocSOLVER / cuSOLVER / Accelerate / MKL), and a "probably never worth it"
question for `det`/`logdet`/`trace`/`matrix_power`, which reduce a small matrix
to one number. `kron` and `vec` are layout/contraction shaped and would ride
existing lanes if anything.

**Numeric policy this backend must match if it does build a lane.**
`linalg_function` and `linalg_solver` declare **f64 accumulate with f32 storage
admitted** — the same conditioning-sensitive policy `linalg_decomposition`
already carries, because `det`/`logdet`/`inv`/`matrix_power` carry a factor of
the condition number. `linalg_multilinear` (`trace`, `kron`) declares the
ordinary f32 accumulator, since neither carries one. A lane that accumulates in
storage precision would silently lose the digits these rules exist to keep.

**Degeneracy contract that travels with the rules.** `eigh`'s eigenvector
coupling `1/(w_j - w_i)` and `svd`'s `1/(s_j^2 - s_i^2)` have no limit at a
crossing; both fail closed under the declared `degeneracy_policy` rather than
emitting `inf`/`NaN`. Any native lane must reproduce that refusal, not paper
over it with an epsilon — a damped coupling returns a finite, plausible, wrong
gradient, which is the failure mode the key exists to prevent.

**Exact-device evidence: none, and none claimed.** Everything in PR #596 was
validated on the host-independent Python reference lane on an M1 Max, where no
AMD GPU, no CUDA device and no AVX-512 exist. No parity claim is made for any
backend.

**x86-specific note.** This backend already models a delegated boundary
explicitly (`tessera_x86.abi_call`, Decision #19), which makes it the natural
place to prototype how a LAPACK-backed matrix-function lane should be
represented in Target IR without hiding the delegation.

## Cross-backend sync `NVIDIA-BARRIER-AT-BIRTH-2026-08-21`

**Not applicable to x86 physical lowering.** The shared role-bearing Tile
contract remains compatible, while barrier binding and local TMA slots are
CUDA-owned. No CPU schedule, runtime ABI, or x86 evidence state changes.

## Cross-backend sync `TARGET-IR-CONFORMANCE-2026-08-21`

**NVIDIA-only conformance closure.** NVIDIA's Target-value restriction and
registered-dialect test leave the x86 ABI/call vocabulary and AVX-512 evidence
unchanged.


## Cross-backend sync `NVIDIA-SPECTRAL-PHILOX-JVP-2026-08-22`

**Outcome: parity already validated; no x86 physical change.** NVIDIA joined the
existing shared spectral and native-product contracts with CUDA-owned cuFFT and
Philox consumers. x86 retains its AVX-512 spectral/Philox packages and evidence;
no CUDA workspace or physical schedule is shared.


Cross-backend sync `NUMPOL-CARRIER-1-SCHEMA-AND-REDUCTION-2026-08-25` — **the
policy gets a schema and the reduction family carries its accumulator;
x86 outcome: shared contract landed; AVX-512 is where it was PROVEN.** Two measured defects closed, both shared,
neither architecture-specific.

*Schema.* `numeric_policy` was a bare `DictionaryAttrBase` whose ODS predicate
checked only "is a dictionary". Measured before the change: five malformed
policies were all ACCEPTED while the documented TF32-as-storage violation
correctly failed, so the pass was running and simply had nothing to say. The
sharpest was a typo — `getAs<StringAttr>("accum")` returns null for a
misspelled key exactly as for an absent one, so an op carried a policy that
looked like it stated an accumulator contract and stated none. Seven new
diagnostics now refuse unknown keys, non-string values, unknown dtypes/modes, a
math_mode that does not reduce its storage, and an accumulator NARROWER in
significand bits than its storage.

*Reduction carrier.* `{storage="bf16", accum="fp32"}` on rmsnorm / softmax /
layer_norm lowered to `arith.addf … : bf16` — the emitted code contradicted the
declared contract on the very op that performs the accumulation. Executed on
Zen 5 through `--tessera-to-linalg` → LLVM → native object: a 4096-wide softmax
row summed to **1.466** (a 47% violation of the function's defining property)
versus **1.000169** once the declared accumulator is honoured. The whole
derived chain now runs in the accumulator with a single truncation at the
result — chosen by measurement over truncating the reduced value, which is 326x
worse. With no policy the emitted IR is byte-identical, so nothing widens
without being asked. The Graph→Linalg boundary is now bracketed by the
Decision #32 record/verify pair and declares `represented_in_type` /
`re_expressed`.

This backend supplied the executed evidence: the native object was built and run on the Ryzen AI Max+ 395. That is a CPU correctness result on this host's toolchain and is not a timing claim.

---

## Cross-backend sync `DELTANET-BOUNDED-VJP-2026-08-31`

**Owning item:** the bounded ("modified"/Kimi) DeltaNet reverse rule ·
**PR:** #660 · **synchronization key:** `DELTANET-BOUNDED-VJP-2026-08-31`

**Shared contract changed — the bounded VJP's correction term.** The bounded
variant scales the rank-1 update by `f = 1/(1 + n)` with `A_de = k_d·target_e`
and `n = ‖A‖_F`, so the reverse rule for `U = b·A·f` is

```
∂L/∂A_ij = b·dU_ij·f  −  b·(Σ_de dU_de·A_de)·f²·A_ij / n
```

This is a *shared numerical contract*, not a per-backend schedule: three
backends implement the same closed form independently against one reference
(`get_vjp("modified_delta_attention")`). Two of them divided that correction by
**`max(n, 1)`** instead of `n`, understating it by a factor of `n` whenever
`n < 1` — which, with L2-normalised keys, is the ordinary case rather than an
edge case. No clamp is needed or wanted: the numerator is `O(n²)` (both
`update` and `projection` scale with `A`), so the quotient vanishes as `n → 0`,
and the existing `norm > 0` select already covers `n == 0` exactly.

**Why the failure was silent in four of six gradients.** At `erase=False` the
bounded update reaches only `dk` and `dv`; `dq`, `dgate`, `dbeta`, `ddecay` do
not consume `du` and stayed exact to ~1e-9. A wrong *bound* derivative
therefore presents as two gradients off by 19–33% while the other four are
perfect — which is what ruled out precision loss and pointed at a missing term.

**Outcome for this backend: `parity validated` — defect present here and fixed
here, with exact-device evidence.** `src/compiler/codegen/tessera_x86_backend/
src/kernels/avx512_deltanet_f32.cpp:291` held
`const float safe_norm = std::max(norm, 1.0f);`; the correction now divides by
`norm`. Verified on **Princess-Luna AVX-512** (Zen 5 — no AMX here and none
coming, so x86 proof means AVX-512): `tests/unit/test_x86_deltanet_compiled.py`
went from **2 failed / 16 passed** to **18 passed**.

**This is the two-transcription failure mode, not a copied bug.** ROCm and x86
reached the identical wrong divisor independently, in different languages
(MLIR builder vs C++ intrinsic kernel). A per-backend patch would have left the
other wrong, which is why the fix landed against the shared formula in one PR
and was re-measured on both lanes rather than inferred from one. Both lanes
happen to live on the same host; they were still rebuilt and run separately,
because sharing a box is not sharing evidence.

---

## Cross-backend sync `NVIDIA-TIMER-DRAIN-2026-08-31`

**Owning item:** the NVIDIA half of the three-clock timing discipline
(`AUTOTUNE-RACED-FIELD-SYNC-2026-08-30`'s recorded follow-up) ·
**synchronization key:** `NVIDIA-TIMER-DRAIN-2026-08-31`

**Shared contract changed — what makes a device latency believable.** Every
backend's autotune verdict rests on one, and the corpus compares them across
architectures, so the rule for accepting a device clock is shared even though
each host's clocks are not.

**The finding: the drain and the cross-check are *ordered*, and adding the
second without the first is worse than adding neither.** Measured on sm_120
(RTX 5070) with 2500 2048³ GEMMs resident on a blocking stream, timing 40
launches of a 1024³ GEMM:

| start event recorded | wall ms/rep | event ms/rep | event/wall |
|---|---|---|---|
| without a preceding drain | 63.3338 | 0.3227 | **0.005** |
| after a drain | 0.3263 | 0.3255 | **0.998** |

The event is correct in both rows. Undrained, the start event is queued behind
the contending work, so the *wall* spans that drain and the event does not —
the two clocks bracket different regions and comparing them is meaningless.
Apply the two-sided band to the undrained row and it rejects the correct
0.3227 ms event (its lower bound is 31.7 ms) and falls back to the 63.33 ms
wall: a **196× overstatement**. In review, "adds a wall cross-check" reads as
strictly safer; here it would have been strictly worse.

**Outcome for this backend: `not applicable` — no device clock exists to be
cross-checked.** The x86 lane times on the host, where the wall clock is not a
*witness* for a separate device counter but the measurement itself. There is no
event API, no asynchronous launch queue, and therefore neither of the two
failure modes this key is about: nothing can be queued behind a start marker,
and there is no second clock that could disagree.

**The one thing that does carry over is the shape of the mistake, not its
mechanism.** This key exists because a rule was ported between architectures by
analogy and its precondition was left behind — the band travelled, the drain
did not. x86 is the backend most exposed to that pattern, because it has the
fewest hardware-specific constraints of its own and so is the likeliest place
for a GPU-shaped rule to be adopted wholesale. Before importing any timing
discipline from the NVIDIA or ROCm plans, check which of its steps exist to
defend against a hazard this lane actually has.

**No AVX-512 evidence is claimed** — no x86 code changed.

---

## Cross-backend sync `AUTOTUNE-SEPARATION-2026-08-31`

**Owning item:** the arbiter's measured-verdict contract ·
**synchronization key:** `AUTOTUNE-SEPARATION-2026-08-31`

**Shared contract changed — a `MeasureRecord` must now say whether its ranking
survives its own noise.** All four backends write into and read from this
corpus, so the rule for what counts as a verdict is shared even though the
hardware producing the numbers is not.

**The defect.** `measured_arbitrate` took one median per candidate and picked
`min`. A margin was a margin; nothing recorded how noisy the lanes were, so a
19% gap between two lanes whose own spreads were 14.5% and 39.1% was stored
exactly like a 40% gap between lanes spread 2.2% and 0.6%. Measured on sm_120
at 256³:

| lane | median | spread |
|---|---|---|
| delegate (`nvidia_mma_gemm_shipped`) | 0.01300 ms | 14.5% |
| emitted PTX | 0.01057 ms | 39.1% |

That was recorded as a clean **1.63× win**. The same *ratio* at 2048³ is real.
The ratio is not what distinguishes them — the spread is, and the record did
not keep it.

**Measured over the committed corpus, so this is not a hypothetical:** 87 rows,
of which **75 assert a ranking** (two or more candidates timed), **none**
declares a separation, and **11 of the 75 — 15% — picked a winner that beat the
runner-up by under 2%**, the tightest at **0.07%**. That is inside ordinary
end-to-end wall jitter; those eleven verdicts record which lane was luckier.

**The rule.** The margin must exceed `SEPARATION_FACTOR` (2×) the *noisier* of
the two fastest lanes. `None` — not `True` — when fewer than two candidates were
timed: a sole candidate is chosen by applicability, not by a race, so there is
no margin to defend. As with `unmeasured`, absence is not the favourable
answer, and a publisher must treat `None` and `False` alike.

**A tie never blocks dispatch** — something has to run. It blocks two things:
*claiming* one candidate is faster, and re-picking by noise on every run. An
unseparated re-race now keeps the incumbent; a separated one still displaces it.

**Outcome for this backend: `parity validated by construction` — x86 gets the
dispersion for free, and is the one lane where the fix required no new
measurement.** The end-to-end path already collected per-rep samples inside
`measure_latency` and threw them away to return a median;
`measure_latency_samples` simply stops discarding them. x86 times on the host
through that path exclusively — there is no device-event lane here — so every
x86 row acquires a real noise floor on its next regeneration with no extra
timing cost. The `device_repeats` multiplier does not apply.

**The one thing worth watching on this backend.** Host wall-clock timing is the
noisiest of the fleet's clocks: no device counter isolates the kernel, so
scheduler jitter, frequency scaling and page faults all land in the spread.
That is not a defect of the metric — it is what the caller actually pays, which
is why this lane times end-to-end by choice — but it does mean x86 rows will
separate *less often* than GPU rows at the same true speed difference. An
unseparated x86 row is therefore weaker evidence of "the lanes are equal" than
an unseparated device-timed row would be, and should not be read as one.

**No AVX-512 evidence is claimed** — no x86 code changed, and no x86 row has
been regenerated.

---

## Cross-backend sync `APPLE-TIMER-WITNESS-2026-08-31`

**Owning item:** the Apple half of `NVIDIA-TIMER-DRAIN-2026-08-31`, recorded
there as follow-up required · **synchronization key:**
`APPLE-TIMER-WITNESS-2026-08-31`

**Shared contract changed — a device latency must be checked against a clock
that did not produce it.** ROCm and NVIDIA already did; Apple did not, and had
no host clock at all to check against.

**Two findings from the measurement, both of which changed the design.**

*The witness must bracket the same region the device clock does.* The first
version instrumented `commit_and_wait_with_timeout` only — and the lane this
workload actually takes (`metal4_mpsgraph_envelope`) does not go through it.
It reported a null wall, which the acceptance rule reads as "no witness
available" and passes the device number through unchecked. The failure was
silent: telemetry looked healthy, the band existed, and it was checking nothing.

*A witness scoped to the wrong region produces a wrong rule, not an obvious
failure.* Measured device/wall against a **Python-level** wall — which carries
numpy marshalling and array conversion no GPU interval could contain — was
**0.35–0.60**, and that argued for a one-sided band, since 0.35 fails a 0.5×
floor. Against the **runtime** witness the same dispatches run **0.568–0.937**
over 100 samples from 8² to 2048². The symmetric band was fine all along; the
one-sided version was defending against an artifact of its own denominator.

**Corrected after review (2026-08-31): the band is ONE-SIDED, and the two-sided
version was wrong twice for the same reason — generalising from one route.** A
second route family, resident batched sessions on `metal_kernel_interval`,
measures **0.037–0.101** once warm: a 25 µs kernel inside a 265 µs
submit-to-signal window. Nothing is wrong there — `kernelStartTime`/
`kernelEndTime` is kernel execution only and legitimately excludes queueing.
Across routes the honest range is **0.037–0.937**, so no wall-derived floor can
separate a small kernel from an under-reading clock. That is exactly what ROCm
already states in `_select_rocm_latency_ms`.

What survives is containment, which is exact: GPU execution is a strict subset
of commit-and-wait, so **`device <= 1.25 × wall`** (1.25 rather than 1.0
because the two are independent clocks over nested regions and the measured max
of 0.937 leaves a strict bound only 6.3%). **The under-reading direction — the
dangerous one, since an under-estimate inflates throughput and gets published —
is now explicitly unguarded**, and asserted as such in the tests so the gap is
visible rather than assumed covered. It closes against Apple's *second* device
clock, not the wall; see the follow-up below.

**Outcome for this backend: `not applicable` — there is no second clock to
witness.** x86 times on the host, so the wall clock is the measurement rather
than a check on something else; the two failure modes this key is about (a
self-reported device interval believed unchecked, and a witness scoped to the
wrong region) both need a device clock this lane does not have.

**What does apply here is the clock-selection evidence, and it is directly
reusable.** Measured on Apple Silicon while grounding the witness:
`std::chrono::steady_clock` **is** `high_resolution_clock` on libc++, and is
backed by the same constant-frequency counter as `CNTVCT_EL0` — mach timebase
125/3 ns per tick = 41.67 ns = **exactly 24.000 MHz**, confirmed against a
direct `mrs cntvct_el0` read over the same span. Constant rate is the property
that matters: it does not move with DVFS, so a sample taken under one power
state is comparable to one taken under another. The register read is cheaper
(0.3 ns vs 16.3 ns) but that is 0.00003% versus 0.0016% of a 1 ms span.

**Where that stops being negligible is this backend.** 16 ns of read overhead
against a ~1 ms GPU dispatch is nothing; against an AVX-512 microkernel it is
not, and a tick period is a *resolution floor* as well. An x86 timing lane
measuring individual kernels should size its region against that floor — or
batch reps until the span clears it — rather than assume host timing is free.
**Measure that floor on the ROCm box before designing around it**: 41.67 ns is
Apple Silicon's figure, and the Zen 5 host's differs.

**The Linux equivalents, so this is not re-derived from the Apple entry.**

| need | Apple Silicon | Linux (Zen 5, the x86 host) |
|---|---|---|
| monotonic wall | `steady_clock` → 24 MHz `CNTVCT_EL0` | `steady_clock` → **VDSO**, so the hardware clock is read with no real syscall |
| constant-rate raw counter | `mrs cntvct_el0` | `rdtsc` / `rdtscp` |
| CPU time excluding idle | `clock_gettime(CLOCK_THREAD_CPUTIME_ID)` | same POSIX call, natively TSC-backed and correspondingly cheaper |
| timeline probes | `os_signpost` → Instruments | `STAP_PROBE` (`sys/sdt.h`) → `perf`/eBPF, or Tracy |

Two consequences specific to this lane. First, `high_resolution_clock` is
usable on both hosts for the same reason — no syscall in the hot path — so a
shared timing helper needs no per-OS branching for the wall clock, only for the
raw-counter and probe layers.

Second, and more important: **`CLOCK_THREAD_CPUTIME_ID` is the more interesting
clock here than any wall clock.** An AVX-512 kernel timed on a shared,
frequency-scaling host has scheduler idle charged to it by a wall measurement,
and thread CPU time excludes exactly that — it is the closest thing this
backend has to the *isolation* a GPU device counter provides, which is the
property the whole three-clock discipline exists to obtain. It also gives this
lane a witness relationship it currently cannot form at all: for a
single-threaded region thread CPU time cannot exceed wall time, so the two
bound each other the way a device clock and a host clock do on the GPU
backends. That is the concrete route to an x86 acceptance rule, and it is
available today without new hardware.

`rdtsc` carries the same caveat as `cntvct_el0` — its rate is fixed and
unrelated to the core's current frequency, which is what makes it comparable
across power states and equally what makes it *not* a cycle count.

**No AVX-512 evidence is claimed** — no x86 code changed.

---

## Cross-backend sync `APPLE-DEVICE-CLOCK-2026-08-31`

**Owning item:** Apple's device clock · **synchronization key:**
`APPLE-DEVICE-CLOCK-2026-08-31`

**Shared contract changed — what makes a device clock a *measurement*.**
`APPLE-TIMER-WITNESS` added a host witness and a containment bound. This closes
the direction that bound provably cannot reach: a clock that under-reads looks
exactly like a small kernel, since both sit far below the host wall.

**The defect.** `ts_record_dispatch_gpu_elapsed` preferred
`cb.kernelStartTime`/`kernelEndTime` and treated `GPUStartTime`/`GPUEndTime` as
a fallback, on a comment asserting the first pair was "the completed
compute-kernel interval". **The SDK says the opposite by omission**:
`GPUStartTime` carries an `@abstract` — *"the host time in seconds that GPU
starts executing this command buffer"* — and `kernelStartTime` is a bare,
undocumented declaration. Measured on an M1 Max with only a kernel's loop count
varying:

| iters | `kernelS/E` | `GPUS/E` | encoder stage | host wall | kern/wall |
|---|---|---|---|---|---|
| 5,000 | 54,583 | 498,375 | 498,375 | 764,417 | 0.071 |
| 320,000 | 65,833 | 9,390,833 | 9,390,792 | 9,833,750 | **0.007** |

`kernelStartTime` is **flat across a 64× workload**. `GPUStartTime` tracks the
wall *and* agrees with an independent stage-boundary counter-sample clock **to
the nanosecond** — two mechanisms agreeing that closely is what distinguishes a
measurement from a plausible number.

**A second bug hid behind the first.** `GPUStartTime` is documented to read zero
until the GPU starts and to be readable "in command buffer completion handler".
Every dispatch path here waits on a *shared event*, which proves the GPU
finished but does not publish those properties. Simply preferring the documented
pair therefore changed nothing — it read zero and fell straight back. The
recorder now forces publication itself (`ts_gpu_interval`), so no caller can
forget.

**The generalisable finding is the check, not the property.** No bound catches
an under-reading clock. What caught this is **metamorphic**: vary the workload
and require the device clock and the host wall to move *together*. They may
diverge in magnitude — the wall carries submission overhead — but not in
direction. Under the defect that ratio was 0.32–0.40; healthy it is 0.86–1.14.

**Outcome for this backend: `not applicable` — no device clock to mis-select.**
x86 times on the host, so there is no pair of properties where one measures GPU
execution and the other does not.

**But the trap generalises to this lane's own clock pair, and it is the one
already recommended here.** `APPLE-TIMER-WITNESS` recorded that
`CLOCK_THREAD_CPUTIME_ID` is the more interesting clock for x86 because it
excludes scheduler idle a wall measurement charges to the kernel. That is
exactly a "two clocks, different regions" situation, and the Apple defect is
what it looks like when the wrong one is chosen and nothing checks: a number
that is plausible, stable, and not a measurement of the work. **Before that
pairing is built, wire the metamorphic tracking check with it** — vary the
problem size and require thread-CPU time and wall time to move together. It is
a handful of lines and it is the only check that would have caught this class.

**No AVX-512 evidence is claimed** — no x86 code changed.

---

## Cross-backend sync `PACKET-PROVENANCE-2026-08-31`

**Owning item:** exact-device evidence provenance ·
**synchronization key:** `PACKET-PROVENANCE-2026-08-31`

**Shared contract: a packet may not claim a commit it was not generated from.**
Every lane's recorder stamps `tested_commit` from `git rev-parse HEAD` and
**none of the four checked that HEAD is what was actually measured.** Recording
from a modified working tree therefore produces a packet whose measurements
came from edited sources while its `tested_commit` names the parent — false
provenance that then propagates into `docs/audit/generated/e2e_fleet.*` as
though it were a device result for that commit (AGENTS.md:87-90).

**Found by doing it.** The Apple packet on PR #665 was sealed from a dirty tree:
its `source_fingerprint` hashed the *edited* `apple_gpu_runtime.mm` while
`tested_commit` named the parent, whose runtime hashes to something else. It was
review that caught it, not any gate.

**Apple is the only lane where the contradiction is visible at all**, because
only its packet carries a `source_fingerprint` of a runtime source file. The
other three fingerprint measured *resources*, not sources — so a packet built
from modified kernels is internally consistent and silently wrong. **The lane
with the strongest self-check is the one that got caught; the weaker three
would not have surfaced it.**

**Outcome for this backend: `follow-up required` — same defect, unfixed.**
`record_x86_base_packet.py:98` stamps `tested_commit` from `git rev-parse HEAD` with no dirtiness
check, exactly as Apple's did.

**Why it is not fixed in this PR.** The Apple guard works because that packet
declares which file it fingerprints, so the set to check is unambiguous. This
lane fingerprints measured resources rather than sources, so choosing the right
file set — plausibly the AVX-512 kernel sources — is a judgement about what this backend's
measurement actually depends on, and getting it wrong fails in the worse
direction: a too-narrow set is a guard that passes while the provenance is
false, which reads as protection and is not. That call belongs with someone
looking at this backend's build, on **Princess-Luna (AVX-512)**.

**The cheap interim** is the whole-tree form: refuse when `git status
--porcelain` is non-empty for this backend's source directory. Cruder than
Apple's and more likely to be bypassed, but it cannot be wrong in the
dangerous direction.

---

## Cross-backend sync `SPECTRAL-CONV-RANK-2026-08-31`

**Owning item:** `tessera.spectral_conv` operand contract ·
**synchronization key:** `SPECTRAL-CONV-RANK-2026-08-31`

**Shared contract enforced (not changed): `spectral_conv` takes equal ranks.**
It was already stated in two places — the host reference in `__init__.py`, which
raises on a mismatch, and the `conv_full` shape rule, which returns *unknown*
rather than deriving `n + m - 1`. **No dispatch lane stated it.** Each computes
`rfft(x) * rfft(w)` and so inherited numpy broadcasting for free, silently
admitting a rank-1 kernel against a rank-2 signal.

**The divergence was in what the lanes ADMIT, not in what they compute.** The
broadcast and rank-matched forms are **bit-identical** (max |Δ| exactly 0.0),
and both match `np.convolve(..., mode="full")` to 2.4e-07. That is precisely why
it survived: nothing was ever numerically wrong, so no accuracy check could see
it. What it produced instead was a GPU lane that accepted input the CPU
reference rejects.

**And it had already caused a hollow test.**
`test_apple_gpu_spectral::test_composites_match_host_reference` was written
against the permissive lane, passing a rank-1 kernel — so its
`assert_allclose` **never executed**: the reference raised while building the
expected value. The test had been red long enough to be repeatedly triaged as
"pre-existing".

**Fixed by stating the rule once** — `_check_spectral_conv_ranks` in
`runtime.py`, called by every dispatch lane — rather than adding a check per
lane. There are **three** dispatch implementations of this op
(`_spectral_composite`, shared by NVIDIA and ROCm; `_apple_gpu_dispatch_spectral`;
and the host reference), and a rule copied three times is a rule that will hold
in two of them.

**Outcome for this backend: `follow-up required` — x86 has its own spectral
kernels and was not touched.** `avx512_fft_f32.cpp` and
`avx512_spectral_backward_f32.cpp` implement this family natively, and
`TileToX86Pass.cpp` lowers to them, so the Python-level check does not
necessarily gate the x86 route.

**What to check on Princess-Luna:** whether the AVX-512 spectral path validates
operand ranks at all, or whether it too computes something for a mismatch. The
host-side tests that exercise it (`test_autodiff_spectral_target_binding.py`)
all use equal ranks, so a permissive native path would be untested in exactly
the way the dispatch lanes were — and this defect's whole shape is that a
permissive path is invisible until something written against it collides with a
strict one.

---
## Cross-backend sync `HSACO-NEGATIVE-CACHE-2026-08-31`

**Owning item:** compiled-family build caching ·
**synchronization key:** `HSACO-NEGATIVE-CACHE-2026-08-31`

**`_build_rocm_family_hsaco` cached successes and not failures.** It invokes
`tessera-opt` through `subprocess.run`, so a host that HAS the binary but
cannot serialize ROCm — any dev box without the toolkit, and this Mac — forked
a process, waited for it to fail, and discarded the answer **on every single
launch**. **74 call sites** funnel through it.

**Measured on an M1 Max**, `rt.launch` of a draft-block workload:

| | direct | launch | ratio |
|---|---|---|---|
| before | 0.1042 ms | **70.5963 ms** | **677×** |
| after | 0.1141 ms | 0.1481 ms | 1.3× |

**477× faster**, and 0.347 s of a 0.354 s profile was the subprocess.

**It was hidden by a test that ratified it.** Five perf baselines assert
`launch_ms < max(75.0, direct_ms * 4.0)`. The oracle arm is ~0.4 ms, so `max()`
always selected **75.0** and the self-calibrating comparison was dead code —
while launch sat at **94% of that limit on an idle machine**. The constant had
been sized to accept exactly the overhead it claimed to bound, and tipped over
under any load, which is how it read as five flaky tests rather than one defect.

**The floor is now 2.0 ms, chosen by the only criterion that makes a constant
worth having: it FAILS on the old code.** Verified by mutation — with the
negative cache removed, all five report `71.3 < 2.0`. The old 75.0 accepted
70.6 ms in silence.

Caching the failure is sound because the causes are host properties, fixed for
the process. A genuinely transient failure would be remembered until exit — the
right trade against re-forking per call, and why the stored value keeps the
original message. Every attempt still records a dispatch fallback:
`_rocm_compiled_failed` is re-raised through its own funnel on a cache hit, so
`TESSERA_STRICT_DISPATCH=1` still raises. Only the subprocess is skipped.

**Outcome for this backend: `follow-up required` — same question, and x86 is
the lane where a per-call compile would be least visible.** Nothing x86-side
changed here.

x86 kernels are AOT-compiled into the extension rather than built per launch, so
the exact defect is unlikely. What is worth confirming is the *shape*: any
lane that attempts an expensive operation, fails deterministically on this host,
and does not remember the failure. The x86 timing lane is host wall-clock only
(see `APPLE-TIMER-WITNESS`), so a fixed per-call cost lands directly in every
measurement this backend reports rather than being isolated to a device counter.

---

## Cross-backend sync `APPLE-COMPLETION-HANDLER-2026-09-01`

**Owning item:** how a device timestamp is *obtained* ·
**synchronization key:** `APPLE-COMPLETION-HANDLER-2026-09-01`

**Shared lesson: when a value is only valid after an event, take it from the
event — do not block waiting for the value.** `APPLE-DEVICE-CLOCK` established
that `GPUStartTime`/`GPUEndTime` is the clock that measures work; it published
those values by forcing them with `[cb waitUntilCompleted]`, which has **no
timeout**. Both resident-session paths invoke the recorder *after* their 30 s
shared-event wait expires, so on a hung GPU that turned a bounded failure into
a permanent hang — in code whose only job is telemetry.

The first repair gated the wait on a `completed` flag threaded through six call
sites. That contained the hang but surrendered the clock on exactly the paths
that had timed out, and put a correctness-critical boolean into six places
where it could be passed wrongly (it was: one site passed a literal `true`).

**`addCompletedHandler` removes the dilemma instead of containing it**, and is
what the SDK prescribes — `GPUStartTime` is documented as readable *"in command
buffer completion handler"*. Metal fills a slot on completion; the reader waits
on a semaphore with a **bounded** timeout. A hung buffer never fires its
handler, the wait expires, telemetry reports no device number. No hang, and the
flag is gone.

**Two traps worth carrying to any backend doing the same.**

*The callback runs on another thread.* The slot is heap-shared and deliberately
**not** `thread_local` like the other 15 telemetry globals — a `thread_local`
write from Metal's callback thread lands in storage the reader never sees.

*Removing a wait can silently re-route the fallback.* Three tile recorders have
no slot of their own (they run after `commit_and_wait_with_timeout` already
waited) and would have fallen straight through to `cb.kernelStartTime` — the
clock measured **flat across a 64× workload**. The change would have undone
`APPLE-DEVICE-CLOCK` on three paths while every test stayed green. A direct,
non-blocking property read now precedes that fallback.

**Outcome for this backend: `not applicable` — nothing changed here, and the
specific API is Apple's.** Recorded because the *reasoning* transfers and the
question is cheap to ask of the host lane: no callback exists and none is needed — the value is available the moment the call returns.

**The test worth applying, whatever the API.** Does the timestamp read path
contain a wait that has no timeout? On Apple the answer was yes, twice — once
outright, once behind a flag that six call sites had to pass correctly. Neither
was visible as a failure until a reviewer traced what happens when the shared
event times out, because the hang only occurs on a GPU that is already broken.

**If this is ever checked on Princess-Luna**, the control that made the Apple answer
trustworthy is the one to reuse: measure dispatch variance with and without the
change on the same box, before attributing instability to either.

---

## Cross-backend sync `CAPABILITY-GUARDS-2026-09-01`

**Owning item:** host-capability gating in the unit suite ·
**synchronization key:** `CAPABILITY-GUARDS-2026-09-01`

**Three tests failed on a host that cannot evaluate them, instead of skipping.**
CLAUDE.md's claim-integrity rule is explicit that a host lacking a device or
toolchain must say so; these did the inverse, and one of them (`gfx1151`) had
been carried as "pre-existing" for the whole session.

| test | what it needed | what happened |
|---|---|---|
| `..._sm120_tile_fragment_lowers_to_real_nvvm_mma` | a runnable `tessera-nvidia-opt` | `dyld: Symbol not found` from a binary linked against a prior LLVM keg |
| `..._attention_package_rejects_stale_parent_and_tile_lineage` | the AVX-512 shared image | `RuntimeError: X86 native packaging requires ...` |
| `..._gfx1151_scheduled_attention_backward_packages_exact_tile_program` | AMD clang | `RuntimeError: ROCm native packaging requires AMD clang ...` |

**One family: a guard that checks PRESENCE rather than USABILITY.** And in
every case **the helper that prevents it already existed, and the caller did
not use it** — which is the part worth carrying, because writing the helper
felt like fixing the problem:

* `compiler_tool.is_runnable`, whose docstring describes this exact dyld
  failure, gated only `tessera_opt` discovery. `_tool_path` — which resolves
  `mlir-opt` *and* `tessera-nvidia-opt` — checked `is_file()` alone.
* `rocm_native.native_packaging_available`, whose docstring says checking tools
  without AMD clang "reads as a broken test on any host without ROCm rather
  than an absent toolchain", was not called by the gfx1151 test.
* `rt._x86_elementwise_available` is used by a sibling test one function away.

**The skip has to be proven narrow, not just present.** A guard that skips too
much is the hollow-green pattern wearing a fix's clothes, so each was verified
on a host that HAS the capability:

| host | result |
|---|---|
| Princess-Luna (AVX-512 + ROCm) | both tests **PASSED**, not skipped |
| Super-Bear (CUDA) | nvidia-opt test **PASSED**, not skipped |
| Princess-Luna, resolver control | **771 passed / 85 skipped before and after** — the `_tool_path` change adds zero skips where tools work |

**Outcome for this backend: `parity validated` — fixed and verified on
Princess-Luna, where the test PASSES rather than skips.**
`test_attention_package_rejects_stale_parent_and_tile_lineage` now checks
`rt._x86_elementwise_available()` alongside `find_tessera_opt()`, matching the
sibling test one function away that already did both.

**Not restructured to be host-free, deliberately.** The test builds a *real*
package through `build_native_attention_vjp_package` and mutates copies of it,
and `package_x86` needs the shared image before `validate()` is ever reached.
Mutating a genuinely-built package is stronger evidence than mutating a
synthetic one, so the right answer is an honest skip on hosts without AVX-512 —
not a weaker test that runs everywhere.

---
## Cross-backend sync `AUTOTUNE-SEPARATION-NVIDIA-2026-09-01`

**Owning item:** `AUTOTUNE-SEPARATION`, NVIDIA half ·
**synchronization key:** `AUTOTUNE-SEPARATION-NVIDIA-2026-09-01`

**The corpus was re-raced on sm_120 with #663's separation verdicts recorded,
and 42 of 51 freshly-raced rankings (82%) turn out to be unsupported.** The
earlier estimate — "11 rows with margins under 2%" — understated it badly,
because a margin cannot be judged without the noise beside it. That is the
whole content of #663, now measured rather than argued.

**Two recorded verdicts are retired by evidence, not by opinion.** At 512³ and
1024³ device-timed matmul, the compiler-**emitted** PTX lane wins by ~38%
against **0.15–1.86%** noise, racing the full four-candidate field. The prior
rows named a *tile* lane and pinned the 1024³ field to exactly two candidates —
which encoded the biased race #655/#662 removed: the GEMM lanes had no device
timer, `_measure` scored them `inf`, and they lost silently. "The tile lane
wins" meant "the tile lanes were the only ones that could be timed".

**`device_repeats=3` overstates the noise floor it reports.** Measured at
128×512×64 bf16: sd **48.31% / 30.74% / 19.34%** over 3 / 10 / 30 whole
measurements, with a 2.3× min–max range even at 30. The lane genuinely is ~19%
noisy, so the *unseparated* verdicts hold either way — but a recorded floor
2.5× the truth is a number someone will act on. The corpus recorder now uses
10; `measured_arbitrate` keeps 3, which is the right cost trade for runtime
selection rather than published evidence.

**An independent mechanism agrees, which is what makes this trustworthy.**
`finalize_test5_corpus` replaces a row only when **two** runs pick the same
winner. The one row it refuses — `bfloat16 [128, 256, 64]` device — is exactly
the row separation flags at margin 9.92% against 102.96% noise. Two checks
built years apart, from different premises, rejecting the same ranking.

**Outcome for this backend: `not applicable` — x86 has no rows in this corpus
and no device timer.** Its lane times end-to-end on the host, where
`measure_latency_samples` already collects per-rep samples, so it gets a real
noise floor for free and `device_repeats` does not apply.

**The transferable warning is about the CONSTANT, not the clock.** This run's
central finding is that a sample count chosen for cost (3) produces a noise
estimate 2.5× the truth, and that the estimate is *published*. x86's timing
constants have the same property: `reps`/`warmup` are chosen for suite speed,
and whatever spread they yield becomes the floor every x86 separation verdict
is judged against. Before x86 rows enter this corpus, measure how its reported
sd moves with sample count — the NVIDIA curve (48% → 31% → 19%) took one probe
and changed what the recorder does.

---

## Cross-backend sync `AUTOTUNE-SEPARATION-ROCM-2026-09-01`

**Owning item:** `AUTOTUNE-SEPARATION`, ROCm half, and the dispatch tightening
it unblocks · **synchronization key:** `AUTOTUNE-SEPARATION-ROCM-2026-09-01`

**All 16 gfx1151 rows now carry a verdict — zero never-asked**, where all 12
previously had `separation: None`. 15 separate cleanly (margins 34–99.9%
against 0.10–14.24% noise); the single refusal is `paged_kv_decode 8192
end_to_end` at 6.52% margin vs 5.59% noise, which is genuinely marginal.

**That is the opposite of sm_120's 82%-unsupported result, and the reason is
structural rather than a hardware difference.** ROCm races two candidates that
are far apart (generic HIP vs WMMA); NVIDIA races four that often sit within a
few percent. A backend with a *narrow* field gets clean verdicts almost for
free — which is worth knowing before reading either number as a quality signal
about the backend.

Verified the numbers come from `device_event`, not the wall-clock fallback this
backend is prone to, so the noise floor is genuine rather than inflated.

**The dispatch rule is now tightened, and it is deliberately not "reject
`None`".** `corpus_winner` refuses a row that ranks **two or more** candidates
and has no verdict. `separation_verdict` returns `None` when fewer than two
were timed — a sole candidate is chosen by *applicability*, not by a race, and
has no margin to defend. Refusing those would be a category error: 12 of the 23
remaining `None` rows are exactly that shape. `inf` is likewise not a
competitor (it marks "could not be timed"), so a row with one latency and one
`inf` is a sole-candidate row wearing a pair's clothes.

Committed corpus: **113 rows — 67 refused as dispatch hints, 34 with a
supported verdict, 12 sole-candidate.**

**Outcome for this backend: `not applicable` — no rows in this corpus.** The
tightening cannot affect a backend with nothing recorded.

**What it changes is the bar for entry.** A row that ranks two or more
candidates must now arrive with a separation verdict or it will never be
served. For a backend building its first device-timed rows, that makes the
sample-count decision load-bearing at the point of writing rather than
something to fix later: a single measurement yields a spread of zero and earns
`separated: True` automatically — which is exactly the defect
`record_paged_kv_corpus` had, discovered only because its rows were re-raced.

## Cross-backend sync `APPLIES-TO-SHAPE-BLIND-2026-09-01`

**Owning item:** `applies_to(region)` shape-blind (NVIDIA plan, "Follow-up
owned here", now closed) · **synchronization key:**
`APPLIES-TO-SHAPE-BLIND-2026-09-01`

**Shared contracts changed** — arbiter selection and autotune measurement, so
all four backends are assessed here per AGENTS.md:

* `Candidate.applies_to_inputs(region, *inputs)` — new, additive, defaults
  `True`. Every existing `applies_to` implementation is untouched.
* `candidate.live_candidates(region, op, target, inputs)` — one statement of
  "who is racing", replacing the copy that `arbitrate`, `measured_arbitrate`
  and `corpus_winner` each kept.
* `arbitrate(..., inputs=())` — additive keyword; omitted, selection is
  byte-for-byte what it was.
* `autotune._measure` now reads the execution tag it was already producing.

**The defect: a region carries structure, not dimensions.** `MatmulRegion` has
a dtype and transpose flags; `FusedRegion` an epilogue chain. M/N/K arrive with
the operands and are inferred separately. So `applies_to(region)` could not
express "aligned shapes only", and the F4 oracle could not cover for it either
— its probe shape is fixed (32×16×32 for matmul) and its verdict is cached
under a key with **no shape in it**. An aligned-only lane therefore declined
inside `run`, by returning the numpy reference, *after* it had already won.

**Two harms, both reproduced against the real
`NvidiaMmaGemmEmittedCandidate` before the fix:**

| | before | after |
|---|---|---|
| ragged-shape winner | `nvidia_mma_gemm_emitted`, tag `reference` | the lane that can run the shape, real tag |
| its recorded latency | `0.00525 ms` (numpy) vs a real `0.00196 ms` rival | absent from the field |

The second is the one that propagates. A fabricated latency does not sit
inert — it **ranks**. With the backstop disabled the same record comes back
`separated: True, margin 0.59, runner_up: nvidia_mma_gemm_emitted`: the
separation machinery from #663/#671 confidently certifies a 2.4× loss for a
kernel that never ran. Separation judges the numbers it is given, and this is
a second, independent mechanism for the corpus bias recorded in
`NVIDIA-TIER-PRIORITY-IS-WRONG-AT-SCALE-2026-08-30` — where a biased race hid
the fastest kernel in the registry.

**The tag was already there and nothing read it.** The D3 arbiter log has
described this since it was written: *"the arbiter selects a candidate, but
that candidate's `run` may still decline to the numpy reference at execution
time (a device error, **an unsupported shape**) — a silent degrade the tag
reveals."* Observability without a consumer, which is Decision #29 wearing a
diagnostic's clothes.

**Fix, layered deliberately.** `applies_to_inputs` fails **open** on absent or
malformed operands — the question cannot be answered there, and refusing would
disable every shape-anonymous caller, while a malformed pair is an operand
error that must still raise through `run` rather than be silently excluded
(Decision #21). The fail-**closed** backstop sits one level down: `_measure`
refuses to record a latency for a run that came back with a reference tag,
whether or not the candidate declared itself. A lane that never adopts the
hook is therefore still safe from the fabricated-measurement half.

**Host-free evidence:** `tests/unit/test_arbiter_workload_applicability.py`
(10 tests). Mutation-verified — four independent mutations, each killing only
its own tests: disabling the selection filter (3 fail), disabling the tag
backstop (1), removing the NVIDIA producer (1), removing the ROCm producer (1).

**Outcome for this backend: `not applicable` — no x86 candidate declines by
shape.** Both registered lanes were audited: `x86_aocl_dlp` gates on
`_aocl_epilogue(region)`, which is purely structural, and `x86_generic_c`
serves any shape. Notably `x86_aocl_dlp.available()` already cites the same
PR #289 review this PR's ROCm half invokes — "which would let it win by tier
and demote a supported fused GEMM to the reference" — so this backend had
internalized the lesson on the availability axis before the shape axis existed.
The new seams are inherited and cost nothing here.

Follow-up if AOCL-DLP later gains an alignment-restricted microkernel: state it
in `applies_to_inputs`, not in `run`.

**Blast radius, measured: no committed corpus row is invalidated.** Every
persisted matmul bucket is aligned (0 of 28 rows ragged) and every attention
bucket uses head_dim 64 (0 of 18 ragged), so neither producer's decline was
ever exercised during a recorded race. The defect was live in the *dispatch*
path and had not yet reached the evidence.

That is luck, and it points at the real gap: the recorders only ever race
power-of-two shapes, which is why nobody hit this and also why **the ragged
path has no measured coverage at all**. The device follow-ups above should
add a ragged bucket rather than only re-checking an aligned one — a re-race
of the existing buckets would pass identically before and after this change.

**Two follow-on findings from the same code path, both now covered.**

*The two consumers had to move together, and it is not obvious why.* Buckets
are coarse — `bucket_key` maps both `(24,12,20)` and `(32,16,32)` to
`(32,16,32)` — so a ragged workload genuinely reads the aligned workload's
corpus row, and `run_arbitrated` passes a corpus hint to `arbitrate` as
`force`, which restricts to that one name. Making `arbitrate` shape-aware
*without* `corpus_winner` therefore converts the silent degrade into an
`ArbiterError` (verified, not inferred). `corpus_winner` withholds the hint
because its own `live` set excludes the lane — that coupling is now pinned by
a regression test rather than left to be rediscovered.

*The `force` diagnostic named the wrong gate.* One message — "not available" —
covered not-registered, wrong-region and unavailable-here alike, and once a
shape axis existed it was actively wrong for the commonest case: the lane IS
available, on a host that has it, for a shape it cannot serve. It now names
which of the four gates rejected the candidate (Decision #21).

## Cross-backend sync `ROUTE-LEDGER-RULES-UNCONSUMED-2026-09-01`

**Owning item:** Apple strict route ledger re-seal · **synchronization key:**
`ROUTE-LEDGER-RULES-UNCONSUMED-2026-09-01`

Apple's `promotion_rules` block turned out to be a declaration no code read;
fixed there (see the Apple plan). Assessed here because the pattern travels.

**Outcome for this backend: `not applicable` — x86 has no route ledger.** The
committed x86 baselines (`x86_avx512_e2e_*_comparison.json`, the
`core_compiler_*_avx512.json` family) are direct measurement comparisons, not
promotion ledgers: there is no incumbent-vs-candidate selector, so there is no
promotion to certify and no rules block to leave unread. If an x86 route
selector is ever added, the Apple loader's shape is the one to copy —
**re-derive the promotion from the retained evidence at load time**, rather
than trusting a status string and carrying the thresholds as documentation.
## Cross-backend sync `PROMOTION-EVIDENCE-REDERIVED-2026-09-01`

**Owning item:** the NVIDIA/ROCm half of
`ROUTE-LEDGER-RULES-UNCONSUMED-2026-09-01` ·
**synchronization key:** `PROMOTION-EVIDENCE-REDERIVED-2026-09-01`

Apple's `promotion_rules` was a declaration nothing read; its loader now
re-derives each promotion from the evidence the ledger retained. The same
question was then put to the other backends' evidence artifacts, and the
answers differ enough to be worth stating one by one.

**A near-miss that shaped the whole exercise, recorded because it would have
been convincing.** The first NVIDIA checker modelled promotion as *"the winner
beats the runner-up by more than `noise_fraction`"* — the obvious reading — and
it flagged **7 of 11 committed promotions as violations**, complete with a
tidy table. Reading the producer settled it: `finalize_low_precision_native_routes._near`
promotes a candidate that is **within** `noise_fraction` of the fastest in
every run of every domain, tie-broken by total time. Every one of those 7 is
correct under the rule that was actually applied. A plausible model of someone
else's gate, checked against committed evidence, produces confident and wrong
findings — so both checkers here mirror their producer's own predicate rather
than a reasonable-looking substitute.

**Outcome for this backend: `not applicable` — no promotion artifact.** The
committed x86 baselines are direct measurement comparisons with no
incumbent-vs-candidate verdict, so there is no promotion to re-derive. If an
x86 selector is added, copy Apple's shape: put the thresholds **in the
artifact** and re-derive the verdict from retained evidence at load time, so
the gate does not live only in the recorder that produced the file.

## Cross-backend sync `MATRIX-LANE-RAGGED-SHAPES-2026-09-01`

**Owning item:** the matrix-core lanes decline ragged shapes ·
**synchronization key:** `MATRIX-LANE-RAGGED-SHAPES-2026-09-01`

**One gap, found three times while fixing other things.** Every backend's
matrix-core lane — the *fast* one — declined ragged shapes and fell back to a
much slower path:

| backend | lane | gate | fallback |
|---|---|---|---|
| NVIDIA sm_120 | emitted `mma.sync` GEMM | `M%16, N%8, K%16` | numpy |
| ROCm gfx1151 | WMMA flash-attention | `head_dim % 16` | numpy |
| Apple M1 Max | coopmat `simdgroup_matrix` reduce | `N % 8` | scalar path |

What made it worth doing now is the measurement from the corpus work: the
compiler-**emitted** PTX GEMM beats the hand-tuned delegate **1.5–1.7x at every
shape** on sm_120. The alignment gate was not costing a little — it was
excluding the fastest kernel in the registry from every ragged workload. The
`applies_to_inputs` declines added in #672 made that *honest*; they did not make
it *fast*.

Both fixes share one idea and split on which axis a dimension plays:

* **A contraction dimension is zero-padded** — exact, because a zero operand
  contributes nothing to the dot product.
* **An output dimension is store-suppressed** — zero-padding is wrong there; a
  lane past the edge would write a correct-but-zero value into someone else's
  slot.

Getting that backwards is silent corruption rather than a fault, which is why
it is stated as the rule rather than left implicit in each kernel.

**Outcome for this backend: `not applicable` — no matrix-core lane to gate.**
AVX-512 is the live x86 ISA here and its GEMM microkernel is not a
fixed-fragment matrix unit, so there is no 16x8x16-style tile whose edges need
predicating; the AMX ops that would have one are closed by direction (ACE
supersedes AMX, and no fleet box has it).

If an ACE matrix lane is ever added, the rule above is the one to apply from
the start: **zero-pad a contraction dimension, suppress the store on an output
dimension.** Getting that backwards is silent corruption rather than a fault.

## Cross-backend sync `PRIMITIVE-ROUTE-MAP-2026-09-01`

**Owning item:** the coverage ↔ MLIR/LLVM route join
(`generated/primitive_route_map.md`) · **synchronization key:**
`PRIMITIVE-ROUTE-MAP-2026-09-01`

A shared registry and generated dashboard reporting, per primitive and per
target, whether the mainline compiler or the Python bootstrap packager serves
it. All four backends are assessed here per AGENTS.md — the first landing
(#677) updated only the NVIDIA plan, which is the omission this entry closes.

**It shipped with six false rows, and how they got there is the useful part.**
`depth_attn` was published `compiled` on NVIDIA and x86 although `driver.py`
dispatches it only under `target_kind == "rocm_gfx1151"`; `min`/`amin` were
published as ROCm and x86 reduction routes although both contracts accept only
`sum/mean/max/amax`. Both came from the same mistake: a membership that was
described as "grounded in the `tessera.*` literals each backend names" but was
actually one global tuple applied to every target, plus a compiled-route
fan-out whose comment claimed it "keeps the claim no stronger than the source"
when the source is target-aware and the fan-out made it strictly stronger.

Three guards now make that class of error mechanical rather than editorial:

* **membership is per target**, and every declared member is cross-checked
  against the `tessera.*` literals of that target's own native module (either
  the canonical Graph IR name or the public alias — `sum` is `tessera.reduce`
  in coverage and `tessera.sum` in `x86_native`, and both are real);
* **a compiled route is claimed only where `driver.py` dispatches it**
  (`COMPILED_ROUTE_TARGETS`), never fanned across targets;
* **a target that cannot be classified says so** rather than vanishing.

**Outcome for this backend: `parity validated`.** `x86` is fully classified and
is the only classifier of the `elementwise` family. Its two false rows
(`min`/`amin`) and the false `depth_attn` compiled claim are removed. Its
`sum` route is the reason the literal check accepts both spellings:
`x86_native` names `tessera.sum` while coverage records the canonical
`tessera.reduce`.

## LAUNCH-OVERHEAD-BOUND-1 — cross-backend assessment (recorded 2026-09-02)

`tests/_support/launch_overhead.py` (PR #686) is shared test infrastructure: it
bounds `rt.launch` overhead against the `execution_kind` the launch reports.
A device dispatch gets a flat ceiling; every other lane keeps the
self-calibrating `max(2.0, direct_ms*4)` against the oracle arm. Review on #686
asked for a per-backend verdict, and the four are NOT the same.

**x86 — not applicable by construction, and deliberately so.** `native_cpu` is
reachable (`runtime.py` selects it for `target == "x86"`) but is excluded from
the flat-ceiling set. A native CPU lane executes on the same silicon as the
`direct` oracle arm, so the self-calibrating ratio stays meaningful and is far
tighter than any GPU-derived ceiling: at the first cut `native_cpu` was inside
the ceiling set, and an AVX-512 launch regressing from ~0.15 ms to 19 ms would
have passed a 20 ms bound. That hole is closed. If an x86 row ever needs a flat
floor it must be measured on an AVX-512 host and given its own constant --
never by widening the GPU one.

## MSW-4A-CODIFF-SIGN-1 — cross-backend assessment (recorded 2026-09-02)

`ga.calculus.codiff` changed from the unsigned `⋆d⋆` composition to the true
codifferential `δ = (-1)^(n(k+1)+1) ⋆d⋆` (PR #688), and its `clifford_codiff`
VJP changed with it. That is a shared numerical contract, so each backend gets
an explicit verdict.

**x86 — parity validated, no native change required.** Same shape as ROCm: the
AVX-512 Clifford lanes call `_clifford_ops.clifford_codiff`, which delegates to
the signed `ga.calculus.codiff`; no x86 symbol implements the codifferential
directly, so nothing carries the old convention. Covered by the same
Princess-Luna sweep (that host runs both the ROCm and AVX-512 lanes).

## Cross-backend sync `DISPATCH-BREAKER-RESIDENT-2026-09-03`

**Owning item:** `APPLE-DISPATCH-WEDGE-1` (Apple plan) · **synchronization
key:** `DISPATCH-BREAKER-RESIDENT-2026-09-03`

**Shared contract changed.** `runtime._apple_gpu_run_checked` gained an
optional `silent_failure_timeout_s`, and a new
`runtime._apple_gpu_device_call_checked` routes the eight device-resident
(`DeviceTensor`) Apple dispatch paths through the dispatch circuit breaker.
Shared test infrastructure changed with it: `test_apple_gpu_dispatch_breaker.py`
gained a per-dispatch AST drift gate. Nothing outside the `_apple_gpu_*`
namespace is touched, and no IR, ABI, dtype, diagnostic code or benchmark
schema changes.

**The premise that makes this Apple-shaped.** The breaker exists because Metal's
`waitUntilSignaledValue:timeoutMS:` **returns** when its deadline expires. The
caller then falls back to host, the next dispatch asks the device again, and
each one pays the full 30 s — an observed 70-minute sweep against a 4-minute
healthy run. The repeated cost, not the hang, is what a breaker cuts.

**x86 — not applicable, and structurally so.** There is no device and no
asynchronous dispatch: the AVX-512 lane is a synchronous host function call
that either returns a result or raises. There is no wait to bound, no deadline
to expire, and no streak to accumulate, so neither the breaker nor the
duration-based silent-timeout classifier has anything to apply to. This entry
exists to record that the assessment was made rather than skipped; no x86
change is expected under this key now or later.

**Extended 2026-09-03 for the runtime-side follow-ups (#710, #711).** The
earlier note above covers the Python dispatch helpers. Three further contract
changes landed in the Apple runtime itself, and each is assessed here:

1. **A bounded wait now publishes timeout kind 1.** `ts_enc_commit_wait` used
   to print an expiry to stderr and touch nothing, so the Python accounting had
   to infer a stall from wall time. It now reports on the shared error channel,
   as the other bounded waits already did.
2. **Each bounded wait owns its event.** Both Apple wait helpers reserved
   increasing values on one context-wide `MTLSharedEvent` under a lock released
   before commit, so a later dispatch could signal first and satisfy an earlier
   waiter while its own command buffer was still running.
3. **A timed-out dispatch quarantines its pooled buffers.** A guard whose
   acquire predates a timeout drops its buffer instead of returning it to the
   shared pool, since the stalled command may still read or write it.

**x86 — not applicable, structurally.** The CPU backend runs synchronous host
calls: there is no device to stop answering, so no wait to bound, no expiry to
publish, no event to share and no device buffer pool to quarantine. All three
changes are about what happens when a device stalls, which is not a state this
backend can enter.

**Validation performed:** none required; no x86 code changed. **Missing
exact-device evidence:** none.

**Extended again 2026-09-03 — the event-less fallbacks are bounded.** Four
Apple waits fell back to an untimed `waitUntilCompleted` when `newSharedEvent`
failed. That is the case where the device is already in trouble, so the one
path taken *because* it was unhealthy was the only one that could hang
forever. They now poll `status` against a deadline and, on expiry, report
timeout kind 1 and quarantine their pooled buffers.

**x86 — not applicable, structurally.** Synchronous host calls, no device, no
command buffer, so there is no wait to bound and no completion status to poll.

**Validation performed:** none required; no x86 code changed. **Missing
exact-device evidence:** none.


## Cross-backend sync `FRONTIER-MSW-2026-09-04`

Owners: `FRONTEND-IR-MEDIUM-1`, `APPLE-DISPATCH-WEDGE-1`,
`APPLE-MOE-ROUTE-1`, and `MSW-5` through `MSW-9`.

Shared changes: pending metadata snapshots are verified before a new record and
the preceding boundary's drop declarations are retired; einsum execution and
AD/trace recording consume one alpha-normal equation; sampled reference fields
carry orthogonal coordinate contracts with registered diagnostic
`FIELD_COORDINATE_CONTRACT`. Coordinate laws extend the existing field-calculus
registry. MSW-6/MSW-8 are host-free examples; MSW-9 is a design spike, with the
native program-pair evaluator/fusion gate still open. No new ODS operation,
backend candidate, physical schedule or native metric ABI is introduced.

**x86 outcome:** Shared-contract parity validated by host-free tests only. The coordinate and contraction additions are Python reference/front-end algebra; no native x86 lowering or schedule is added. No AVX-512 result is claimed from these tests.

Validation records live in `MATH_SOURCE_WORKSTREAM.md` and the focused review
fixtures. The metadata pass was rebuilt on WSL; the positive/negative lifecycle
fixtures pass. Reference proof does not transfer exact-device status.

## Cross-backend sync `FRONTEND-RECIPE-2026-09-04`

Owner: `FRONTEND-IR-MEDIUM-1`, staged rank/prune acceptance. Shared contracts:
AST location fidelity and location-sensitive capture caching; argument-local
symbolic dimension consumption; opt-in native parametric CSE with one recipe
digest across constraint-checked buckets; strict source-loop matmul candidate
raising. Existing passes and operations are reused; execution selection is
unchanged. The validation spine now binds checkout fingerprints, and coverage
conflicts are regenerated after authored inputs are resolved.

x86 outcome: host-free compiler contract validation only; native recipe selection and performance evidence remain follow-up required.

## Engineering sync `EVAL-TELEMETRY-IKF-2026-09-04`

Owners: MSW-9, APPLE-DISPATCH-WEDGE-1 and IKF-1. Program-pair evaluator
comparison keeps both native provenance gates; ANN composition and ReLU
identity checks are separately registered reference laws. IKF-1 is now bound
in the integrated plan: P0 timing first, P2 after validated clocks and
Schedule-Object region identity, P1 host schema/math independently.

x86: not applicable to Apple capture state and GPU wait mechanics. Native
ANN fusion remains follow-up required. IKF indexed-slot instrumentation stays
deferred to a measured CPU need under the existing TPROF-X86 owner.


## Cross-backend sync `EVIDENCE-POLICY-20260904`

Decision #26 coverage snapshots move to revision-bound CI artifacts with source
commit/tree fingerprints and output hashes. The canonical renderer and semantic
coverage checks remain shared; this changes evidence delivery, not backend
capability or execution status. Host-free validation applies to this contract.
No device measurements or schedule parity are inferred.

The optional median bound is Apple-route-only and is not applicable here:
this backend does not consume the Apple route ledger or inherit its timings.

IKF-1 admission guard: the shared D2 cache and persisted-record consumer refuse
L2/L3 intra-kernel timings (`evidence.instr_level`) and malformed levels as
dispatch evidence. L0/L1 and existing pre-instrumentation records retain their
semantics. This is a host-contract check for this backend, not a device-clock
or instrumentation implementation claim.

Sync `APPLE-POLICY-COMPARE-20260904`: not applicable to x86 selection. The Apple
experiment keeps observed and synthetic sensitivity data separate; no CPU timing
policy, runtime contract or execution claim changes.


## Compiler foundation sync `IR-NATIVE-FOUNDATION-1` — 2026-09-04

Migrate Graph-owned cohort/elementwise/breadth packages to verified IR inputs; use the existing MLIR-to-LLVM JIT for general bodies and preserve explicit tuned-library calls as distinct routes. Follow-up required for Zen 5 exact-host proof. A prebuilt shared-library call is native execution, not proof of a generated LLVM kernel body.

Sequencing and acceptance are owned by
[`INTEGRATED_COMPILER_PLAN.md`](../../compiler/INTEGRATED_COMPILER_PLAN.md#foundation-program).
Shared change in this slice: architectural migration plan only; runtime, ABI,
selector and physical schedules are unchanged. Historical routes have explicit
replacement and deletion gates, not permanent compatibility exemptions.

## Compiler archive handoff — 2026-09-04

The [August review](../../compiler/archive/CODE_REVIEW_2026-08-29.md)
and [historical typing census](../../compiler/archive/W1_1_TYPING_INVENTORY.md)
are archived. Their [reconciliation](../../compiler/COMPILER_AUDIT.md#archive-reconciliation--2026-09-04)
retains unresolved work in live owners; archival does not close this backend's
`P2-REVIEW-SHARED-PASSES-2026-08-29` proof obligations. This is a documentation
and diagnostic-specification link change; runtime parity testing is not
applicable, and no new device evidence is claimed.

No backend execution contract changes in this archive handoff; existing
shared-pass and native-foundation follow-ups retain their current status.

## Foundation F1 — `IR-NATIVE-FOUNDATION-1` — 2026-09-04

NVIDIA scheduled matmul packaging now consumes its scheduled artifact without a
`GraphIRModule` argument or a base-package compilation. Descriptor fields are
checked against the durable Schedule record and Tile entry signature; the driver
records adjacent Graph → Schedule → Tile → Target → PTX ancestry. Runtime ABI,
physical kernels and numerical policy are unchanged.

Sibling outcome: not applicable to execution parity. x86 scheduled packagers and LLVM/library execution paths are unchanged.
The driver change is confined to the NVIDIA branch; no device evidence transfers
to this backend. Its F2 migration obligations remain open.

## Foundation F2 unary slice — `IR-NATIVE-FOUNDATION-1` — 2026-09-05

Owning item: E2E-REAL-5 / foundation F2. The shared native scheduling passes now
admit SM120 f32 softmax and serial rank-reducing sum/mean/max. They emit a raw
LLVM launch wrapper with the established NVIDIA symbol/ABI, and retain the
Schedule hash in Tile IR. NVIDIA packaging consumes that artifact directly.
NVIDIA's existing `approx_exp2` policy is explicit and hashed; other architectures
retain `accurate`. The verifier rejects a policy inconsistent with its architecture.
The wrapper consumer refuses extra function work rather than erasing it.

Sibling outcome: not applicable to native execution changes. The x86 schedule
policy is unchanged; shared compiler fixtures cover its existing boundary.
No new x86 exact-device evidence is claimed. Its F2 families remain open.

## F2 direct unary clients — `IR-NATIVE-FOUNDATION-1` — 2026-09-05

The public NVIDIA unary package APIs now enter the same native Schedule/Tile
boundary as the driver for the migrated f32 envelope. Missing `tessera-opt` is
an explicit failure for that envelope, not a return to Python kernel emission.
Private Graph constructors remain for unmigrated dtype/policy cases and retained
differential baselines; they are not new production routes.

Sibling outcome: not applicable. The x86 package APIs, native passes,
runtime ABI and numerical policy are unchanged; no device proof transfers.

## F2-U1–U10 unary closure — `IR-NATIVE-FOUNDATION-1` — 2026-09-05

NVIDIA unary packaging now consumes native Schedule/Tile for f16/bf16/f32
softmax and sum/mean/max/min reductions with f32 accumulation/output, arbitrary
static axes, keepdims and serial/cooperative_128 policy. Production Graph
constructors were removed; differential baselines live only under test support.
The shared Graph reduce verifier admits narrow-to-f32 and retained dimensions;
reverse AD refuses those new envelopes explicitly. Generic Linalg lowering still
declines them. No new dtype, operation, runtime ABI or physical schedule is added.

Sibling outcome: follow-up required for any expansion to the new Graph reduce
envelopes. Existing x86 schedules and runtime ABI are unchanged and shared
compiler fixtures remain gated. No new x86 exact-device evidence is claimed;
NVIDIA's cooperative schedule does not transfer to this architecture.

## F2 norm/attention — `IR-NATIVE-FOUNDATION-1` — 2026-09-05

The shared compiler adds `schedule.norm` for SM120 unweighted f16/bf16/f32 row
normalization and admits SM120 forward `schedule.attention` with explicit
recompute policy. NVIDIA direct package/driver paths consume native Tile wrappers;
old constructors are test-only baselines. Runtime ABI and physical kernels are
unchanged. Norm rejects unsupported policy overrides and epsilon that cannot be
represented as positive finite f32.

Shared finding fixed: forward attention hashes now encode exact f32 policy bits
instead of six-decimal strings. Regenerate old forward Schedule artifacts;
stale serialized hashes fail closed. Backward hash encoding remains follow-up.

Sibling outcome: shared forward hash correctness is regression gated; no new
x86 exact-device proof is claimed. Physical policies and runtime ABI are
unchanged. Follow-up required for old Schedule regeneration, backward hash review
and remaining direct Graph-package migration. NVIDIA norm admission is not
x86 execution support.


### F2-A2/A3/P1/S1 package-contract synchronization — 2026-09-05

Owner: E2E-REAL-5; synchronization key `IR-NATIVE-FOUNDATION-1`.
Shared backward Schedule hashes now encode exact f32 policy bits. Regenerate
older backward Schedule artifacts; no runtime pointer ABI changes. Shared
ReplaySSM geometry and spans reject lossy integer inputs and overflowing native
workspace sizes. Native packed/stateful producers remain follow-up required.
x86 native Schedule replay and adjacent-f32 backward hash regression are covered
on Princess-Luna WSL. NVIDIA physical mask and paired package API changes are not
applicable to x86's split-reduced kernel. Persistent ReplaySSM execution is not
added; native constructor retirement and dedicated owning-host performance proof
remain follow-up required.


### Deleted functionality reassessment — 2026-09-05

Synchronization key: `IR-NATIVE-FOUNDATION-1`. The
[central reassessment](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-05--deleted-functionality-reassessment)
routes pipeline ownership to W2.4a/CAKE/SO-2, verifier coverage to W2.4,
native residual policy to W5.1, and sharding/halo composition to W5.4 and
COMP-SCHED-OVERLAP-1. StableHLO interoperability is deferred pending a named
consumer. This is planning only: no dialect restoration, capability promotion,
or new hardware evidence. Existing F2 implementation ordering is unchanged.

Assess CPU ownership/effects and native adjoint/sharding consumption; retain explicit no-async behavior where appropriate and require CPU-specific performance evidence.


### Scheduled unary replay review fix — 2026-09-05

Owner: E2E-REAL-5; synchronization key `IR-NATIVE-FOUNDATION-1`.
Not applicable to x86 physical lowering: this change is confined to the
NVIDIA scheduled unary package consumer. Shared IR and runtime ABIs are unchanged.
Existing x86 package validation and owning-host evidence remain separate;
no sibling replay completeness or performance claim follows from this fix.


### Native checkpoint, packed/state boundaries and ownership audit — 2026-09-05

Owner: E2E-REAL-5 / W2.4 / W2.4a; sync `IR-NATIVE-FOUNDATION-1`.
The integrated plan's five-action loop records native saved-LSE, signed-INT4 and
bounded paged-read package migrations, the recovered prefetch-space check, and
the nonblocking-poll reuse-verifier fix. Shared legality is assessed on every
backend; allocation-scoped release and control-flow lifetime proof remain open.
Not applicable to x86 physical package generation: SM120 pointer launchers and
packed views are not CPU schedules. Shared native verification applies where
used. Follow-up required for CPU-specific packed/state consumers and lifetime
proof; retain explicit no-async behavior and separate CPU performance evidence.

### Physical paged-read mnemonic isolation — PR #728 review

Owner E2E-REAL-5 / F2-S1; sync `IR-NATIVE-FOUNDATION-1`.
The bounded native tensor producer is `tessera.paged_kv_read`, distinct from the
public `tessera.kv_cache.read(cache, start, end) -> (K, V)` contract. The public
handle form remains unchanged and its Graph ODS declaration remains open.
This shared-contract correction prevents the NVIDIA physical form from claiming
Apple, ROCm or x86 public cache semantics; no sibling runtime or ABI changes.

### Allocation lifetime analysis and device regression comparison — 2026-09-05

Owner W2.4a / CAKE / SO-2; sync `IR-NATIVE-FOUNDATION-1`.
Shared analysis now retains all pending allocation accesses, scopes direct-token
and keyed completion, joins branch/CFG paths, checks loop backedges and rejects
premature frees and use-after-free. Thread rendezvous cannot retire DMA.
Unknown origins/regions and loop-token generation remain conservatively gated;
see the integrated plan's matching section for the exact admission boundary.
Follow-up required: CPU ownership/alias contracts and the memref reuse-group consumer; no GPU timing is CPU evidence.


### Dynamic completion generations and memref arena proof — 2026-09-05

Owner W2.4a / CAKE / SO-2; sync `IR-NATIVE-FOUNDATION-1`.
The integrated plan's matching section supersedes the direct-token-only and
memref-planner limitations above. SSA edge renaming distinguishes dynamic
completion generations; structured/CFG allocation identity is shared by operation
and lifetime verifiers. Memref cast/view lifetimes now feed both reuse assignment
and arena preflight; forged groups fail before physical materialization, and
supported alias descriptors retain the arena address space. No runtime ABI,
selector or architecture schedule changes.

Shared static alias and SSA lifetime rules apply. GPU workgroup arenas and asynchronous ring schedules are not applicable to the CPU route; CPU ownership/escape summaries and CPU-specific reuse consumers remain follow-up required.


### Structured-path reuse, private borrowing and device ring experiment — 2026-09-05

Owner W2.4a / CAKE / SO-2; sync `IR-NATIVE-FOUNDATION-1`.
The integrated plan's matching section supersedes the blanket structured-region
and direct-call exclusions above. Coalescing requires all-path completion,
derived uniform branch exclusivity and release before loop backedges. Private
callee bodies establish borrowing; the arena preserves the existing helper ABI.
External/recursive ownership and general CFGs remain conservatively excluded.

Body-derived private-call borrowing is shared analysis; workgroup address-space
arenas and GPU ring timing are not applicable to CPU execution. Follow-up
required: CPU ownership/ABI consumers, general CFG coalescing and CPU-specific
reuse measurements. GPU occupancy and barrier results are not CPU evidence.

**Async experiment assessment (2026-09-05), W2.4a / `IR-NATIVE-FOUNDATION-1`:**
The [native asynchronous GEMM benchmark](../../../../benchmarks/nvidia/ASYNC_PRODUCER_CONSUMER.md)
is a CUDA-specific matched wait ablation. Physical schedule parity is not
applicable here: this backend does not consume the SM120 `cp.async`/MMA kernel.
No runtime, selector or shared ownership contract changes in this experiment;
existing backend-specific lifetime follow-ups remain open.

**PR #729 review correction — IR-NATIVE-FOUNDATION-1:** forwarded TMA
descriptors now contribute all derivable source allocations to lifetime checks;
unknown descriptor origins fail closed. Arena diagnostics register both emitting
passes. NVIDIA's two core-compiler comparison packets are withdrawn; the runner
now explicitly selects the consumed NVIDIA lowerer and restores its environment.
Shared verifier/registry validation applies to this backend; no new device or
physical schedule proof is claimed by this correction.

**Symbolic kernel reuse — W2.4a / IR-NATIVE-FOUNDATION-1:** registered GPU
kernel scalar launch arguments and induction values can prove uniform control
for memref reuse; real GPU barriers release synchronous accesses. Static arenas
materialize in GPU modules; the dynamic extension is assessed below.
Ordinary func.func arguments remain unknown; a gpu.kernel marker cannot confer uniformity. GPU launch semantics and shared address-space-3 materialization are not CPU execution evidence. CPU-specific ownership/uniformity work remains open.


**Dynamic GPU storage — W2.4a / IR-NATIVE-FOUNDATION-1:** entry-block GPU
arenas now use native dynamic shared memory plus a checked native host sizing
companion; local gpu.launch_func byte counts are wired to that companion.
GPU shared-memory materialization is not applicable to the x86 execution backend. The native host sizing companion executes on the WSL x86 hosts, while ordinary func.func region-local allocation remains intact. Follow-up required for production GPU package consumption; no x86 kernel performance claim.
See the [shared experiment](../../../../benchmarks/DYNAMIC_GPU_STORAGE.md).


**Native package / nested lifetime / async producer — W2.4a / IR-NATIVE-FOUNDATION-1:**
GPU raw-pointer dispatch and NVGPU production are not applicable to x86 kernels. The native sizing companion executes on the two WSL x86 hosts and now returns recoverable failure. Existing func.func host allocation remains intact; no CPU kernel performance claim.
See the [package proof](../../../../benchmarks/NATIVE_GPU_STORAGE_PACKAGE.md) and integrated plan for the bounded ABI and remaining work.


**Tensor/JIT and producer integration — W2.4a / IR-NATIVE-FOUNDATION-1:**
Parity validated for native host sizing companions used by the CUDA/HIP tensor adapter. GPU token lowering and LDS producer are not applicable to x86 device execution. Follow-up required: automatic descriptor/arbiter integration remains shared; GPU device results do not establish x86 performance.
See the [integration report](../../../../benchmarks/NATIVE_TENSOR_PRODUCERS.md).


**ABI manifests / paired programs / streams — W2.4a / IR-NATIVE-FOUNDATION-1:**
Native host sizing remains validated by the GPU package experiments on the WSL x86 hosts. Descriptor/paired-program/stream contracts have host-free regression coverage; GPU event timing and LDS/register scheduling are not applicable to x86 kernel performance. Follow-up required for CPU-native operation/AD producers; no transferred GPU compute evidence.
See the [integration matrix and measurement](../../../../benchmarks/NATIVE_STORAGE_INTEGRATION.md).


**Generated children / rotating ownership / Apple materialization — W2.4a / IR-NATIVE-FOUNDATION-1:**
Host-companion parity validated on WSL x86; the same LLVM sizing logic also compiles natively to arm64 for Apple. GPU ownership and AD child kernels do not establish x86 compute support. Follow-up required for CPU-native AD producers and CPU-specific ownership/compute evidence; GPU wait timing is not applicable.
See the [shared follow-up and evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**Expanded AD / dynamic aliases / resident Apple binding — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared-contract assessment: ordered forward tangents and released two-slot alias analysis are compiler changes; Apple packaging is a separate arm64/Metal companion and is not an x86 GPU ABI. x86 retains checked LLVM host sizing evidence only. Native CPU execution for expanded AD/slot families requires its own lowering and tests; CUDA/HIP/Metal correctness and ROCm counter limitations do not establish x86 execution or performance.
See [expanded implementation and device evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**Nonlinear AD / pending swaps / typed Apple JIT — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared compiler and ABI assessment: nonlinear GPU children and coupled NVGPU slot/token recurrences do not establish CPU-native execution. Manifest validation is backend-neutral, but Apple uses a separate Metal resident adapter. Host LLVM sizing remains the x86 companion role; native CPU AD/compute and CPU-specific lifetime performance require follow-up. GPU exponential accuracy and stream evidence do not transfer to x86.
See [implementation and owning-host evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**N-slot / reduction and reverse pairs / Metal queues — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared scalar tensor rank, reduce-kind, AD lineage and package contracts assessed. Not applicable to GPU compute/event execution: x86 supplies the checked host sizing companion, not CUDA/HIP/Metal device proof. Follow-up required for CPU reduction/attention AD execution, residual ABI parity and native host conformance.
See [shared scope and device evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md) and the integrated plan’s next ordered contracts.


**Pending N-slot / reduction VJP / attention products / queue intervals — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared compiler/ABI assessment: mixed primal/cotangent shapes, attention interfaces and fused saved-residual forwarding are implemented. Host LLVM sizing remains validated through device packages. Native CPU attention/AD compute and persistent tape execution require follow-up. GPU ring and queue interval performance are not applicable evidence for x86.
See [shared implementation and evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**Outstanding cohorts / saved LSE / queue attribution — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared compiler ownership and saved-LSE ABI assessed; x86 remains the host sizing/ownership companion. CUDA/HIP copy protocols and GPU counters are not applicable to CPU execution proof. Follow-up required for host tape allocation/reclamation and split-product ABI support; no x86 attention/device performance claim.
See the [shared evidence and next boundaries](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**Persistent snapshots / attention export / MSW-9 — IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared AD export and MSW-9 contracts assessed. Persistent CUDA/HIP snapshots and GPU profiling APIs are not applicable to x86 execution. Follow-up required for CPU tape storage and native ANN fusion integration. The incoming Ryzen9800X3D can supply a separate host lane after commissioning; no CPU performance evidence is inferred from its GPU.
See [implementation and evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**Resident LSE / native ANN constants — W2.4a / MSW-9 / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared native ANN constant-composition policy assessed. CUDA resident allocations and GPU device proof are not applicable to host execution. Follow-up required for host-owned split tapes and native ANN equivalence/performance; the host sizing companion remains separate from attention compute proof.
See the integrated plan’s native ANN composition and resident attention generation section.


**Typed nested exports / resident score tangents / promotion admission — W2.4a / MSW-9 / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Follow-up required: native typed AD exports and cache admission are shared contracts, but host tensor tape execution and ANN original/fused execution need native x86 consumers. CUDA shared-memory JVP and resident ownership are not applicable to the host ABI; no x86 execution or performance parity is inferred.
See the integrated plan’s typed nested exports and resident score tangents section.


**Automatic score JVP / control-flow inventory — W4 / W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared native Q/K product verification is implemented. Attention JVP host product execution and full typed persistent tensor tapes remain follow-ups. Existing W4 bounded state-machine forward/backward execution through ORC JIT is retained as recorded native proof; sizing and portable SCF lowering alone do not establish broader execution.


**Split tensor tapes / JIT-owned Q/K — W4 / W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared native product readonly inputs and dense attention metadata apply. The CUDA/HIP tape consumer uses x86 only for its checked host sizing companion; this does not establish x86 tensor-tape execution. Follow-up required for an independently validated CPU product consumer and attention integration.
See [loop11 implementation and device evidence](../../../../benchmarks/NATIVE_STORAGE_FOLLOWUP.md).


**PR #732 scratch retirement — W2.4a / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Not applicable to this fix: the recomputed-tape consumer binds CUDA/HIP allocations. Host sizing companions do not execute this device tape.


**F0 census correction — IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared inventory now distinguishes Graph, typed artifact and unknown/raw inputs; missing modules fail closed. Apple GPU packaging is included, with computed Apple family returns explicitly unresolved. No support or device-proof state changes. Follow-up required for target/envelope-aware producer-to-consumer lineage before retiring remaining Graph constructors.


**Apple domains / unary parent replay — F0 / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Shared census now requires a scheduled consumer in the owning target module before reporting its declared family route. Apple replay/target checks do not establish x86 execution or performance. No runtime or support state changes; full target/envelope call-path joins remain follow-up required.


**Descriptor projection / ancestry — F0 / IR-NATIVE-FOUNDATION-1 (2026-09-06):**
Not applicable to this implementation: the changed package consumers are Apple-specific. Follow-up required for independent target descriptor/ancestry review; Apple native replay transfers no execution or performance evidence.


**Attention projection / static softmax — F0/F2 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Not applicable to this implementation: Apple library package consumers changed; no x86 runtime or promotion state changes. Follow-up required for independent target descriptor projection and owning-device evidence.


**Low-precision native slice — F0/F2 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Shared Graph-to-Schedule admission changes are Apple-conditional. No x86 ABI or scheduling changes; Apple device proof is not applicable to this target. Independent exact-device evidence remains required for promotion.


**Broader coverage / route promotion — APPLE-ATTN-BWD-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Not applicable to this target: Apple-only package guard, route-policy default and M1 Max evidence. No x86 schedule or performance promotion; independent exact-device promotion remains required.


**Mixed bias / math ownership — F2 / APPLE-ATTN-BWD-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Apple-specific mixed-bias ABI has no x86 ABI or execution change. Shared audit sequencing and truthful instability wording updated; no sibling performance evidence transferred. Follow-up required: existing native AD/numeric-policy/math consumer work under the integrated plan.


**PR #733 status/paired-companion correction — F2 / APPLE-ATTN-BWD-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Shared backward Graph emission carries reciprocal primal/VJP symbol references; the new admission restriction and status ABI are Apple-only. No x86 ABI, physical schedule or performance claim changes. Existing native compiler consumers are checked where available; exact-device x86 evidence is not inferred from Metal tests.


**Capability-document reconciliation — IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Documentation-only ownership/lifecycle cleanup: Block AttnRes, EGGROLL and game
theory remain scoped landing plans; AD residuals use the active AD plan and
shared substrate demands use existing F0–F4/NUMPOL/layout/transport owners.
Existing bounded AVX-512 ES, solver and coalition consumers remain scoped; Block AttnRes and broader solver/workload packages need their own execution and measurement.
No runtime, ABI or support status changes. Follow-up requirements are mapped in
[the integrated reconciliation](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-07--capability-plan-reconciliation).


**Native status / artifact identity / recipe instances — F0/F2/F3 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Shared recipe specialization and descriptor identity changes apply. No x86 runtime ABI or solver/AD support expansion is claimed. Host tape allocation, ANN execution and numerical-budget consumers remain explicit follow-ups.
All three fleet LLVM builds currently report assertions OFF. No assertions-enabled
validation or broader route/envelope closure is claimed. See the integrated
plan’s status, native GELU and recipe instantiation section.


**Dynamic native package projection — F2 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
The new CUDA/ROCm matmul projection checks and Metal GELU runtime lowering do not change x86 packaging or its ABI. Not applicable to x86 execution; shared compiler and registry checks run in WSL, without borrowing GPU physical proof.
ANN executable admission, mixed/while tapes and analytic error-budget consumers
remain follow-ups under F3, AD-RESIDUAL-EVAL-1 and FA-1 respectively.


**ANN admission / mixed checkpoint products — F3 / FA-1 / AD-RESIDUAL-EVAL-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Native frozen-affine original/rewrite programs execute through the existing MLIR/LLVM JIT and enter the existing arbiter under an artifact/domain/budget-bound internal family. Rational error bounds and an independent exact oracle gate eligibility; equal-tier default retains the original. No timing-based promotion or CPU persistent-tape proof is inferred.
General data-dependent while, integer/predicate and dynamic slots, asynchronous
retirement and automatic policy selection remain open. See the integrated plan
and benchmarks/baselines/tape_checkpoint_20260907/.


**Data-dependent tape / nonlinear native ANN — F3 / FA-1 / AD-RESIDUAL-EVAL-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**
Shared native scalar boxing, discrete cotangent exclusion and nonexpansive ReLU error analysis have WSL compiler/JIT tests. CUDA/HIP physical tape and ANN proof is not CPU tape execution. Existing x86 ANN arbiter eligibility remains separate from GPU measurements.
Shape-varying residuals, reader-complete asynchronous reclamation, broader
nonlinear/error-budget consumers and measured production promotion remain open.
See the integrated plan and benchmarks/baselines/native_tape_ann_20260907/.


**Shape tapes / scoped GPU ANN — F3 / FA-1 / AD-RESIDUAL-EVAL-1 / IR-NATIVE-FOUNDATION-1 (2026-09-07):**

Parity validated for native host shape-varying tapes on Princess-Luna x86: widths 4/8/16, two saved logical extents and repeated backward calls. Dynamic binary extent guards and dynamic adjoint zeros lower to native LLVM; signature-checked i64/i8 residual buffers execute through the JIT. CUDA/HIP GPU arbitration and timing are not x86 promotion evidence. General CFG recovery remains open.

Shared source, physical artifact replay, numerical-domain guards and evidence are
recorded in [the integrated plan](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-07--shape-varying-host-tapes-and-gpu-ann-arbitration). All fleet LLVM builds still lack assertions.

The shared host JIT now retires compiler-owned temporaries through upstream
ownership-based buffer deallocation after DPS copies. Validation is x86 on
Princess-Luna; this does not replace the GPU exported-reader completion barrier
or establish asynchronous device freeing. Native extent guards currently abort
on mismatch; recoverable JIT status propagation remains a follow-up.

**PR #734 lifecycle review — F3 / IR-NATIVE-FOUNDATION-1:** CPU ANN
registration now returns a scoped owner. Explicit/context close unregisters
only its own candidates, disables retained candidate handles and releases
probe references; failed registration rolls back. x86 native selection and lifecycle regressions validate this owner.
CUDA/HIP registration continues to use its separate device binding owner.


### 2026-09-07 — W2.4a / F3 / FA-1: while and row ANN integration

Sync key: **AD-RESIDUAL-EVAL-1 / IR-NATIVE-FOUNDATION-1**.
The native LLVM JIT validates shape-varying while residuals at widths 3/4/5/8/16, zero through three iterations, and repeated reverse evaluation. A terminal row-sum ANN consumer is numerically checked. Host descriptor execution does not establish dynamic GPU storage.

Shared changes: proved constant-stride while capacity, terminal row-sum error
propagation and rank-changing ABI projection, and opt-in row independence with
serialized launch/pipeline replay. See the integrated compiler plan's bounded
while recovery increment and `benchmarks/baselines/row_ann_while_20260907/`.
Follow-up required: general CFG recovery, GPU shape-capacity materialization,
reader-complete stream-ordered reclamation, and measured schedule selection.
The raw-view context barrier is retained; producer-event completion is not a
proof that external readers have finished. Assertions-enabled MLIR remains open.


### 2026-09-07 — W2.4a / AD-RESIDUAL-EVAL-1: dynamic capacity and reader ownership

Sync key: **IR-NATIVE-FOUNDATION-1**. Parity validated for native multiway CFG forward/reverse execution (two cases and default). CUDA/HIP reader retirement and private dynamic GPU allocations are not x86 device evidence.

Shared contracts: SSA-proved temporary capacity separate from logical shape,
matching dynamic-copy dimension SSA, typed bounded `cf.switch` edges, and scoped
reader completion before stream-ordered frees. Partial-free/event failures retain
ownership; legacy unrestricted exports retain the context barrier. See the
integrated compiler plan's dynamic temporary capacity increment and
`benchmarks/baselines/dynamic_readers_20260907/`.
Follow-up required: exported dynamic tape descriptors/status, loaded residual
shape validation, broader source CFG recovery and adoption by composed consumers.
Assertions-enabled MLIR and measured overlap/throughput remain open.

Free API failures quarantine the frame for device teardown and forbid normal
close/retry; event-record failures retain an explicit completion-wait recovery.

Native CFG cross-block SSA definitions now receive distinct state slots, with
host forward/reverse proof. GPU multiway products still refuse the retained
bound-exhaustion assertion pending a device status/termination consumer.


### 2026-09-07 — checked products and composed readers

Owner: **W2.4a / AD-RESIDUAL-EVAL-1**; sync key **IR-NATIVE-FOUNDATION-1**.
Shared native function-body recovery reuses the bounded typed state machine. CUDA/HIP status/results and reader completion do not establish x86 execution or asynchronous host retirement; existing host product contracts remain unchanged.

See the integrated plan for the exported shape-varying ABI design: returned
logical extents, validated loaded bounds, capacity ownership and status before
view exposure. Arbitrary Python CFG/effects, assertions-enabled MLIR and measured
reclamation/overlap remain open.


### 2026-09-08 — F0 / F2 / F4: native unary ancestry and checked tickets

Owner: **E2E-REAL-6F / E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / W2.4a**; sync key **IR-NATIVE-FOUNDATION-1**.

Direct AVX-512 softmax and rank-reducing sum/mean/max now consume replayed Schedule/Tile with native descriptor projection; direct runtime execution passes on Princess-Luna. Baseline and keepdims fallback constructors remain. CUDA/HIP checked tickets do not establish x86 asynchronous retirement.

Current sequencing: [live compiler plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
LLVM assertions remain OFF on the two probed Linux fleet builds. Correctness
and injected-status evidence are separate from performance promotion.


### 2026-09-08 — Native result and measured-admission increment

Sync key: `DEEP-NATIVE-2026-09-08`; owners: AD-RESIDUAL-EVAL-1, W2.4a, E2E-REAL-6, MSW-9 and COMPILER-DEVEX-1 in the [live compiler plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated for AVX-512 keepdims sum/mean/max native package execution on Princess-Luna. Baseline Graph-owned packaging remains open. CUDA/HIP result and reader execution is not applicable to this host ABI.

Shared contracts: compiler-projected capacity/shape ABI, nested status propagation, incoming product status and exact-artifact scoped measurement admission. Evidence: `benchmarks/baselines/deep_native_20260908/`, `benchmarks/baselines/deep_ann_20260908/` and focused native contract tests. General dynamic tensor/AD production, broader reader adoption and tuned ANN families remain open.

COMPILER-DEVEX-1: Super-Bear now hosts an isolated assertions-ON LLVM/Tessera
compiler lane (257 focused checks). It found and fixed a missing Tile dialect
dependency in NativeTapeToGPUPass. Other hosts retain release builds; compiler
validation is shared contract evidence, not sibling device execution proof.


### 2026-09-08 — Automatic AD, checked pools and independent ANN tuning

Owners: AD-RESIDUAL-EVAL-1 / W2.4a / E2E-REAL-6 / MSW-9; sync key `AUTO-AD-POOL-ANN-2026-09-08`. See the [live compiler plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Baseline softmax/reduction now consume native Schedule/Tile and their own scalar ABI, with direct runtime proof on Princess-Luna. GPU dynamic-result and pool-retirement execution is not applicable to this host ABI.

Shared changes: native result-capacity projection, monotonic completion proof during event cleanup, scoped checked readers and independent physical ANN schedules. Whole-frame asynchronous ownership, dynamic GPU backward inputs and wider tuned families remain open. Evidence: `benchmarks/baselines/automatic_ad_retirement_20260908/` and `benchmarks/baselines/tuned_ann_20260908/`.


### 2026-09-08 — Runtime shapes and scoped frame retirement

Owners: AD-RESIDUAL-EVAL-1 / W2.4a / E2E-REAL-6 / MSW-9 / W4-PRODUCT-1;
sync key `RUNTIME-SHAPES-FRAMES-2026-09-08`. Sequencing:
[live integrated plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Direct f32 matmul joins the native Schedule/Tile route with descriptor projection and replay. CUDA/HIP frame retirement is not applicable to this host ABI; non-f32 matmul/attention/cohort/breadth migration remains open.

Shared contracts: checked per-axis/volume bounds, contiguous dynamic input
views, independent output sidecars, post-completion checked exposure and scoped
frame reader retirement. Capture and exceptional cleanup remain synchronous;
module-unload latency, arbitrary Python CFG, general saved products and wider
nonlinear consumers remain open. Evidence:
`benchmarks/baselines/runtime_shape_frames_20260908/` and
`benchmarks/baselines/broad_ann_20260908/`.

### Source CFG and asynchronous ownership (2026-09-08)

Owners: `W4-PRODUCT-1`, `AD-RESIDUAL-EVAL-1`, `W2.4a`, `E2E-REAL-6`, `MSW-9`;
sync key `SOURCE-ASYNC-FOUNDATION-2026-09-08`. Sequencing and remaining gates:
[live integrated plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated for native LLVM execution of recovered nested branches/early returns and single-carry bounded while, and scheduled forward attention including extended modifiers. Descriptor projection fixes the extended runtime window field. GPU pool ownership/module unloading is not applicable to the x86 host ABI. Non-f32 matmul, backward attention/cohorts and generic Graph-owned routes remain follow-ups.

Shared contracts: explicit source-comparison predicates, tracer-owned SSA,
exact dominating product guards, immutable checked shape/status exposure,
reader-aware event ordering and bounded off-thread unload admission. Arbitrary
CFG and exceptional cleanup remain open; worker admission does not guarantee
driver latency. Evidence: `benchmarks/baselines/source_async_foundation_20260908/`.

### Effect-aware CFG and status composition (2026-09-08)

Owners: `W4-PRODUCT-1` / `W2.4a`; sync key
`CFG-STATUS-COMPOSITION-2026-09-08`. Sequencing:
[live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated: native LLVM execution of mixed local-state break/continue and ordered assertions. Failure-effect tests invoke compiled code in a subprocess and require SIGABRT; no richer runtime error ABI is claimed. GPU two-status pool ownership is not applicable to the host ABI.

Shared contracts: typed multi-result conditional SSA, registered assertion effects,
explicit bounded loop expansion and serialized incoming-status count. Unknown
Python effects refuse before capture. Loop returns, external aliases, exceptions,
wider status joins and heterogeneous dynamic capture remain open. Evidence:
`benchmarks/baselines/cfg_status_composition_20260908/`.

### Completion state and status fan-in (2026-09-08)

Owners: `W4-PRODUCT-1` / `W2.4a`; sync key
`COMPLETION-STATE-FANIN-2026-09-08`. Sequencing:
[live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated: native LLVM differential execution covers nested/tuple loop returns, handled exception/finally edges and declared exact full-tensor input aliases. Exclusive host ownership and synchronous copyback are required. GPU status storage and pool retirement are not applicable to this host ABI.

Shared contracts: typed completion payloads, explicit serialized source state,
bounded incoming-status count and reader leases for every prerequisite.
Arbitrary object/view mutation, uncaught exception transport, heterogeneous
dynamic capture and unbounded effect joins remain open. Evidence:
`benchmarks/baselines/completion_state_fanin_20260908/`.

### Source JIT and device state (2026-09-08)

Owners: `W4-PRODUCT-1` / `W2.4a`; sync key `SOURCE-JIT-STATE-2026-09-08`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated on native LLVM CPU: strided/reversed state views, explicit builtin exception transport and bounded public source-JIT ownership. GPU ownership does not apply to this host ABI.

Shared contracts: serialized state/error results, capacity/shape projection,
exact alias checks and bounded JIT module ownership. Arbitrary objects, partial
overlap, dynamic exception objects/messages and in-place GPU mutation remain open.
Evidence: `benchmarks/baselines/source_jit_state_20260908/`.

### Declared object state and owned GPU mutation (2026-09-09)

Owners: `W4-PRODUCT-1` / `W2.4a` / `AD-RESIDUAL-EVAL-1`.
Sync key: `SOURCE-OBJECT-OWNERSHIP-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

Parity validated for native CPU declared object fields, static exception payloads and explicit pure-tensor paired VJP. GPU ownership proof is not applicable to the host copyback ABI.

Shared contracts: field projection, read-only overlapping snapshots, static
exception args and scoped exclusive GPU writes. Custom accessors, overlapping
writes, general exception semantics and automatic effectful AD remain open.
Evidence: `benchmarks/baselines/source_object_ownership_20260909/`.

### Mixed aliases and asynchronous state (2026-09-09)

Owners: `W4-PRODUCT-1` / `W2.4a` / `AD-RESIDUAL-EVAL-1`.
Sync key: `MIXED-ALIAS-ASYNC-STATE-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Parity validated: native mixed read-only aliases, plain instance fields and explicit functional state VJP. GPU stream ownership is not applicable to host copyback.
Shared contracts: per-pair alias admission, plain instance projection, explicit
next-state VJP and event-ordered checked copyback. Custom hooks, writable overlap,
dynamic exception transport, effectful replay and multi-writer mutation remain
open. Failure teardown can synchronize; no performance promotion.
Evidence: `benchmarks/baselines/mixed_alias_async_state_20260909/`.

### Writable source views and exception values (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a`.
Sync key: `SOURCE-VIEW-EXCEPTION-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Parity validated: native overlapping view writes, typed exception values and declared-object state VJP.
Shared contracts: containing-input view maps, typed completion payload outputs,
field-projected VJP and invocation/cache ancestry checks. General write maps,
exception identity/chains, exception AD and GPU view/exception lowering remain
open. No performance promotion.
Evidence: `benchmarks/baselines/source_views_exception_20260909/`.

### Strided source roots (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a`.
Sync key: `STRIDED-SOURCE-GPU-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Parity validated: positive-stride source views, exact-alias state VJP and explicit static exception causes execute through native CPU products.
Shared contracts: stride-aware view maps, exact-alias adjoint roots, static
exception cause metadata, copy-before-write and bounded native write ancestry.
Negative/multidimensional views, slice adjoints, exception identity/context and
GPU exception transport remain open. No performance promotion.
Evidence: `benchmarks/baselines/strided_source_gpu_20260909/`.

### Mapped views and GPU exception completion (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a`.
Sync key: `SOURCE-MAPPED-EXCEPTION-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Native CPU validation covers mapped/overlapping view adjoints, static exception identity/cause/context and refusal of unrepresented loop contexts. GPU stream proof is not applicable.
Shared contracts: bounded root-coordinate maps, native slice adjoints, static
exception graph identity and checked completion before public result exposure.
Mapped expansion is bounded to 256 elements; runtime-sized/general maps,
dynamic context slots, full tracebacks and multi-state device bindings remain
open. No performance promotion; private copies and teardown synchronization
remain possible. [Block AttnRes](../../compiler/BLOCK_ATTNRES_ROCM_PLAN.md)
uses these as foundation oracles, not a workload kernel/promotion claim.
Evidence: `benchmarks/baselines/source_exception_gpu_20260909/`.

### Runtime maps and context payload slots (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a` / `BLOCK-ATTNRES-1`.
Sync key: `RUNTIME-SOURCE-MAPS-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Native CPU large rectangular views and exception-aware VJP validated; GPU slot limits no longer constrain host products. CPython traceback/frame compatibility remains open.
Shared changes: compact rectangular maps, dynamic slice seed guards, exact
logical-shape equality proofs, bounded unsigned division and per-site exception
payload outputs. General runtime Python slicing, large negative maps, loop
exception generations, CPython frame semantics and GPU exception AD remain
open. Full tracebacks are not equivalent to source notes. No performance
promotion; see [Block AttnRes](../../compiler/BLOCK_ATTNRES_ROCM_PLAN.md).
Evidence: `benchmarks/baselines/runtime_source_maps_20260909/`.


### Source generations and checked VJP (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a`.
Sync key: `SOURCE-GENERATION-AD-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Native CPU validates runtime index clipping and bounded loop cause/context slots. Dynamic CPU JIT output allocation and full CPython frame reconstruction remain follow-ups.
Shared contracts: int64 source slice bounds, bounded per-generation exception
slots, scalar integer residuals, forward-gated VJP over snapshots and bounded
host traceback retention. Negative runtime strides, arbitrary loop exception
objects, full CPython frames and asynchronous exception AD remain open.
Block AttnRes cooperative kernel/promotion work is unchanged; no performance
promotion follows from these correctness packets.
Evidence: `benchmarks/baselines/source_generation_ad_20260909/`.


### Signed nested source maps and asynchronous VJP (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1` / `W2.4a`.
Sync key: `SOURCE-NESTED-ASYNC-2026-09-09`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).
Native CPU validates automatic dynamic output allocation, signed/nested maps and retained exception references. The C JIT validates identity memref extents before dispatch. GPU proofs do not transfer to x86.
Shared contracts: signed int64 view composition, compiler-projected CPU result
capacities, bounded loop-carried exception identities and forward-gated async
VJP over retained snapshots. Runtime gather adjoints, arbitrary exception heaps,
full CPython frames, runtime-shaped source roots and fully asynchronous teardown
remain open. Block AttnRes kernel/promotion obligations are unchanged.
Evidence: `benchmarks/baselines/source_nested_async_20260909/`.


### Gather transpose and scoped source retirement (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1`.
Sync: `SOURCE-GATHER-SCOPED-2026-09-09`.
Native CPU validates signed/nested and repeated-index gather transposes and explicitly bound host exception constructors; GPU retirement proof does not transfer.
Shared contract: index-only accumulating gather adjoints, explicit CPU exception
class ownership, scoped source VJP readers and ordered asynchronous retirement.
Arbitrary exception heaps, full CPython frames and fully asynchronous unload or
failure recovery remain open. Evidence: `benchmarks/baselines/source_scoped_ad_20260909/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).


### Exception bindings and unload recovery (2026-09-09)

Owners: `W4-PRODUCT-1` / `AD-RESIDUAL-EVAL-1`.
Sync: `SOURCE-EXCEPTION-BINDINGS-2026-09-09`.
CPU tests validate per-generation literal exception identity and failure-phase retry. Driver failure injection is an ownership test, not GPU physical proof.
Shared contracts: raise occurrence identity, explicit host class bindings, cached
completion exceptions, and retry only after confirmed unload/context exit.
Arbitrary exception heaps, handled custom-constructor effects, CPython frames
and uncertain driver recovery remain open. No performance promotion.
Evidence: `benchmarks/baselines/source_exception_bindings_20260909/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Architecture sweep and failure boundaries (2026-09-09)

Owners: `FRONTEND-IR-MEDIUM-1`, `DIST-NATIVE-1`, `W4-PRODUCT-1`, `W2.4a`.
Sync: `ARCH-SWEEP-FAILURE-2026-09-09`.
Host WSL regression coverage exercises shared shape, plan and exception contracts; no hardware promotion.
Shared changes: structural dimension equality, contiguous pipeline-stage
validation, constructor-free exception graph preflight and preservation of both
unload/context-exit failures. Unknown driver outcomes retain owners and refuse
retry. Arbitrary exception heaps and native CPython frame reconstruction remain
open; no device reset/recovery or performance claim.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Indexed exception completion and one-shot unload (2026-09-09)

Owners: `W4-PRODUCT-1`, `W2.4a`. Sync: `SOURCE-HEAP-RETIRE-2026-09-09`.
Host WSL tests cover indexed chains/cycles and one-shot uncertain unload retention; GPU proof does not transfer.
Shared contract: indexed source exception objects, pre-constructor graph/payload
snapshot, explicit bindings, and retention of synchronous uncertain driver
outcomes. Arbitrary native heap allocation, full CPython frames and confirmed
isolation teardown/replacement remain open. No performance promotion.
Evidence: `benchmarks/baselines/source_exception_heap_20260909/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Completion roots and broader assertions corpus (2026-09-09)

Owners: `COMPILER-DEVEX-1`, `E2E-REAL-6F`, `W4-PRODUCT-1`, `W2.4a`.
Sync: `COMPLETION-CORPUS-2026-09-09`.
The x86 Target IR now participates in Super-Bear's assertions-enabled
all-target compiler lane; all 21 x86-owned fixtures pass and the 474-fixture
union is complete. The Python-driven composed-layout input now lives under
`tests/fixtures/`, outside lit discovery.
Shared changes: forward AD declares Tile dependency, completed frames release
cached host exception roots, uncertain synchronous frees retain owners and
refuse retry. General native heap allocation/reclamation, full CPython frames
and isolation-based driver recovery remain open.
Evidence: `benchmarks/baselines/source_completion_retirement_20260909/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Four canonicalization legality improvements (2026-09-09)

Owners: `W5.5`, `W4-PRODUCT-1`. Sync: `CANONICAL-LEGALITY-2026-09-09`.
Native CPU tests validate square identity-permutation matmul through three lowering paths; the assertions build still lacks the optional x86 Target dialect.
Shared contracts: actual permutation composition, matrix-swap-only matmul flags,
preserved epilogue operands, policy/metadata cast guards and conservative fusion
admission. Failed exception reconstruction releases private unpublished roots.
General native allocation/collection, full CPython frames and isolated driver
recovery remain open. Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Native exception arena and isolation boundary (2026-09-09)

Owners: `W4-PRODUCT-1`, `W2.4a`, `E2E-REAL-6`, `W5.2f`. Sync: `NATIVE-HEAP-ISOLATION-2026-09-09`.
Host contract is applicable; exact CPython traceback frames still require an
interpreter deoptimization path. x86 remains the host companion and does not
inherit CUDA/HIP isolation or device-heap proof. No performance promotion.

### Backward-attention package caller migration (2026-09-09)

Owner: `E2E-REAL-6`. Sync: `F2-X86-ATTN-BWD-2026-09-09`.
Parity validated: the production selector recognizes the bounded x86 backward
attention Graph contract and lowers it immediately to the existing scheduled
artifact/package consumer, retaining saved-LSE and artifact ancestry checks.
Non-f32 matmul, cohort and breadth package roots remain; no performance promotion.


### Installed drivers and device measurements (2026-09-10)

Owners: `COMPILER-DEVEX-1`, `EVIDENCE-PACKET-1`. Sync: `INSTALLED-DEVICE-GATES-2026-09-10`.
Installed driver and LLVM translation parity validated on Super-Bear. The compiler-tools component survives prefix relocation without loader overrides. CUDA/HIP and Metal measurements do not establish x86 kernel performance.
Shared tooling: both compiler drivers and the layout library install through the compiler-tools component; CI consumes relocated-prefix smoke and the lit union. Evidence: `benchmarks/baselines/installed_device_gates_20260910/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).


### Arena readers, BF16 migration and isolated ANN (2026-09-10)

Owners: `W4-PRODUCT-1`, `W2.4a`, `E2E-REAL-6/F`, `MSW-9`, `TPROF-NATIVE-1`.
Sync: `OWNERSHIP-CENSUS-PROFILE-2026-09-10`.
BF16-to-f32 matmul now uses the shared Schedule/Tile producer and replay-verified descriptor projection. Princess-Luna is the owning Zen 5 CPU validation host. Mixed integer/fp64 matmul and cohort/breadth callers remain.
Shared contracts: exported arena leases pin storage and block mutation; partial collection reuses payload holes. Isolated ANN returns copied checked host results, retains uncertain workers and requires confirmed process death before replacement. General device heaps/readers and driver-fault recovery remain open.
Evidence: `benchmarks/baselines/ownership_census_profile_20260910/`.
Sequencing: [live plan](../../compiler/INTEGRATED_COMPILER_PLAN.md).

### Asynchronous isolation teardown (2026-09-10)

Owner: W2.4a. Sync: `ASYNC-ISOLATION-2026-09-10`.

Host WSL lifecycle tests cover retention, bounded admission and module finalization. No GPU recovery proof transfers to x86.

Shared recovery tickets retain owners on uncertain termination; ANN and declared isolated module owners can poll process teardown. General driver-hang recovery, device-health admission and broader external-reader integration remain follow-ups. Evidence: `benchmarks/baselines/async_isolation_20260910/`.

### Health admission and external reader scopes (2026-09-10)

Owner: W2.4a. Sync: `HEALTH-READERS-2026-09-10`.

Host WSL ownership/failure tests cover this shared contract. There is no CUDA/HIP execution claim for the x86 companion.

Fresh ANN workers execute numerical probes before admission. External readers may borrow on multiple declared streams; eventless dependency insertion refuses implicit host synchronization. Unkillable processes, driver reset/recovery and arbitrary external pointer lifetimes remain open. Evidence: `benchmarks/baselines/health_reader_admission_20260910/`.

PR #740 review follow-up (`HEALTH-READERS-2026-09-10`): eventless retirement remains retryable; parent ANN input checks preserve healthy workers; pending context exit retains or reclaims ownership without masking caller errors. Shared host lifecycle fixes; existing exact-device evidence remains scoped to its recorded revision.

### FP64 artifact ownership and route callers (2026-09-10)

Owners: E2E-REAL-6 / E2E-REAL-6F. Sync: `F64-ROUTE-OWNERSHIP-2026-09-10`.

FP64 matmul now consumes replay-verified Schedule/Tile artifacts. Mixed uint8/int8 still needs its Graph constructor; cohort, elementwise and breadth remain. Caller candidates and helper-to-emitter paths are recorded in `benchmarks/baselines/f64_route_ownership_20260910/`; they are not device certificates.

### Dynamic readers and row-private ANN (2026-09-10)

Owners: W2.4a / MSW-9. Sync: `DYNAMIC-READERS-ROW-ANN-2026-09-10`.

WSL host tests cover heterogeneous checked-reader failure unwinding. GPU private allocation proof does not change x86 execution. Checked public/paired frames now support declared multi-stream reads; general heterogeneous capture and external-pointer escape remain open. Evidence: `benchmarks/baselines/ann_row_private_20260910/`.

### Shared SSD and retryable completion (2026-09-10)

Historical increment: its remaining-work statements are superseded by **Heap IR, raised attention and cooperative SSD** below. Retained measurements keep their original scope.

Owners: W5.2f / W2.4a / W4-PRODUCT-1 / AD-RESIDUAL-EVAL-1.
Sync: `SSD-RETRY-COMPLETION-2026-09-10`.

Native CPU JIT validates the scalar SSD recurrence and partial checkpoints on Super-Bear; this is host execution, not a tuned x86 package or promotion. Late-death reconciliation and paired AD retirement are host-tested ownership changes; they do not establish driver health. Arena cycle/root operations remain host-produced, and exception source frames remain diagnostic metadata. At that increment, native heap producers, full CPython deoptimization and attention raising remained open; see the superseding entry below and [the owning queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### Native heap, attention recipes and SSD device proof (2026-09-10)

Historical increment: its remaining-work statements are superseded by **Heap IR, raised attention and cooperative SSD** below. Retained measurements keep their original scope.

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f.
Sync: `NATIVE-HEAP-ATTENTION-SSD-2026-09-10`.

The native C++ host exception allocator passes cycle, exhaustion, stale-handle and partial payload-reuse tests in WSL; the shared runtime and ABI smoke build and execute. This does not supply general CPython deoptimization or a tuned x86 SSD package. Exact dense f32 attention recognition and native bucket instantiation are shared artifact contracts, not sibling-device certificates. Automatic heap IR producers, full CPython frames and broader attention remain follow-ups. Evidence: `benchmarks/baselines/native_heap_attention_ssd_20260910/`; [current owner](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

PR #741 review follow-up (`NATIVE-HEAP-ATTENTION-SSD-2026-09-10`): the GPU pass now declares `tessera.ssd.source` in both metadata inventories. Expanded copies already narrow their outer loops to the owning thread row; new NVIDIA/ROCm lowering regressions pin global/private/output indexing. Shared contract validation only; no new device performance evidence. Apple and x86 execution claims remain unchanged.

### Heap IR, raised attention and cooperative SSD (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `HEAP-IR-ATTENTION-COOPERATIVE-SSD-2026-09-10`.

Native host source-state exceptions can opt into automatically compiled allocation/root/edge calls from their serialized static table. Repeated exception and cleanup tests exercise the native heap and decoder. Dynamic payload allocation, GPU heaps and full CPython frames remain open. Evidence: `benchmarks/baselines/heap_attention_cooperative_ssd_20260910/`. The SSD candidate remains opt-in; single-session measurements do not promote it. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### Dynamic heap payloads, checkpoint AD and paired measurements (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `DYNAMIC-HEAP-SSD-CHECKPOINT-PAIRS-2026-09-10`.

Native CPU heap payload allocation now accepts runtime numeric tensor bytes with owned snapshots and bounded exhaustion recovery. Native CPU SSD forward/VJP privately binds chunk checkpoints and validates all five gradients. Raised attention executes on Princess-Luna Zen 5 without Graph reconstruction. Automatic mixer AD, persistent checkpoint tapes and in-kernel heap producers remain follow-ups. Evidence: `benchmarks/baselines/ssd_paired_process_20260910/` and focused native tests. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### GPU payload frames, mixer AD and artifact selection (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `GPU-HEAP-SSD-AD-ADMISSION-2026-09-10`.

Native CPU SSD Y now composes with automatic host-tape grad using private forward/checkpoint snapshots; explicit VJP still supports all three result cotangents. GPU allocation/backward proofs do not apply to x86. Higher-order AD, broader mixer/public registry integration and persistent checkpoint ownership remain follow-ups. Evidence: `benchmarks/baselines/gpu_heap_ssd_ad_20260910/`. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### Reusable GPU pools, resident AD and window calibration (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `GPU-POOL-RESIDENT-AD-CALIBRATION-2026-09-10`.

Shared attention instantiation and host-free evidence contracts apply; new GPU pool/resident SSD execution is not applicable to x86 host allocations. Existing CPU SSD AD remains separate. Follow-up required for broader attention execution and exact-host performance evidence; CUDA/HIP proofs do not transfer. Evidence: `benchmarks/baselines/pool_resident_gqa_calibration_20260910/`. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f). General concurrent/object collection and public asynchronous resident AD remain open.

### Stream-owned object graphs and asynchronous AD (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `STREAM-OBJECTS-ASYNC-AD-WINDOWS-2026-09-10`.

Shared Presburger window guards apply; scoped CUDA/HIP stream ownership is not applicable to the host runtime. Existing native CPU SSD AD remains separate. Follow-up required for windowed attention execution and host-specific performance evidence. The larger GPU storage envelope is not a CPU execution certificate. Evidence: `benchmarks/baselines/async_objects_windows_20260910/`. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### Snapshot marking and public asynchronous VJP (2026-09-10)

Owners: W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1 / W5.2f / TPROF-NATIVE-1.
Sync: `SNAPSHOT-PUBLIC-AD-BIAS-2026-09-10`.

Hook-free discovery and public dispatch contracts apply on the host; CUDA/HIP stream allocation and retirement do not. Follow-up required for native CPU attention bias differential proof. Existing synchronous SSD host-tape integration is unchanged; no GPU evidence transfers. Final sweep is exclusive; arbitrary heaps, general public traced AD and general masks remain open. Evidence: `benchmarks/baselines/snapshot_public_ad_20260910/`. [Current queue](../../compiler/INTEGRATED_COMPILER_PLAN.md#w52f).

### Benchmark/compiler alignment (2026-09-10)

Owner: EVIDENCE-PACKET-1 / TPROF-NATIVE-1. Sync: `BENCHMARK-COMPILER-ALIGNMENT-2026-09-10`.

New math, implicit-solver and JVP diagnostics no longer infer performance eligibility from the x86 target or absence of WSL alone. Host reference linalg enforces residual correctness. Follow-up required: exact-artifact matched comparison and CPU route attribution. [Shared review](../../../../benchmarks/COMPILER_ALIGNMENT.md); [sequencing](../../compiler/INTEGRATED_COMPILER_PLAN.md#evidence-packet-1). No cross-backend performance transfer or promotion.

### Extended benchmark alignment (2026-09-10)

Owner: EVIDENCE-PACKET-1 / TPROF-NATIVE-1. Sync: `BENCHMARK-ALIGNMENT-EXTENDED-2026-09-10`.

Host library/reference compositions and validation overhead remain separate from native ISA proof. Mock collectives and base-x86 E2E packets do not establish AVX-512 or distributed throughput. No native promotion. [Review and follow-ups](../../../../benchmarks/COMPILER_ALIGNMENT.md#additional-suite-review--2026-09-10).

### Native benchmark adapters (2026-09-10)

Owner: EVIDENCE-PACKET-1 / TPROF-NATIVE-1 / W5.2f. Sync: `NATIVE-BENCHMARK-ADAPTERS-2026-09-10`.

Not applicable to CUDA/HIP launch receipts: x86 does not inherit their device execution proof. Follow-up required: native CPU package adapters and broader public-AD comparisons; existing portable SuperBench CPU lane is retained. [Evidence](../../../../benchmarks/baselines/native_benchmark_adapters_20260910/README.md). Instrumented host-wall timing is diagnostic only.

### Broader adapters and kernel attribution (2026-09-10)

Owner: EVIDENCE-PACKET-1 / TPROF-NATIVE-1 / W5.2f. Sync: `BROADER-ADAPTERS-PROFILING-2026-09-10`.

Not applicable to GPU kernel/API correlation. Follow-up required: CPU-native workload expansion with its own timing and instruction evidence; no GPU proof transfers. [Evidence](../../../../benchmarks/baselines/broader_adapters_20260910/README.md). WSL diagnostics do not qualify for performance promotion.

### Matrix adapters and mixed attribution (2026-09-10)

Owner: EVIDENCE-PACKET-1 / TPROF-NATIVE-1. Sync: `MATRIX-MIXED-ATTRIBUTION-2026-09-10`.

Not applicable to NVTX/CUDA kernel attribution. Native CPU matrix evidence and CPU profiler integration require their own adapters; no GPU performance transfers. [Evidence](../../../../benchmarks/baselines/matrix_mixed_20260910/README.md). No promotion.

### SSD numerical admission repair (2026-09-11)

Owner: EVIDENCE-PACKET-1 / W5.2f. Sync: `SSD-NUMERICAL-ADMISSION-2026-09-11`.

Not applicable to an active SSD promotion route on this backend. Shared admission now requires all three maximum absolute errors <=1e-6; CUDA/HIP correctness or performance evidence does not transfer.

### Program retirement and slot discovery (2026-09-11)

Owner: W4-PRODUCT-1 / W5.2f. Sync: `PROGRAM-RETIREMENT-SLOTS-2026-09-11`.

Follow-up required: this backend needs its own resident-program retirement integration and exact-device proof. Shared hook-free slot discovery is host logic; CUDA/HIP lifetime evidence does not establish this backend's native retirement. Concurrent sweep, arbitrary extension heaps and general traced GPU AD remain open. [Evidence](../../../../benchmarks/baselines/program_retirement_20260911/README.md).

### 2026-09-11 — Slotted snapshot type identity

Owner: W4-PRODUCT-1. Sync: `SLOTTED-MODULE-IDENTITY-2026-09-11`.
Slotted records now validate and include the class module, matching ordinary
instances; inherited slot owners also include their module. The shared host snapshot format is corrected; native binding remains a follow-up.

### 2026-09-11 — Incremental heap and traced SSD

Owners: W4-PRODUCT-1 / W5.2f / FRONTEND-IR-MEDIUM-1.
Sync: `INCREMENTAL-HEAP-TRACE-2026-09-11`.

Follow-up required: host extraction contracts apply, but CUDA/HIP stream ownership and traced SSD execution are not x86 proofs. Negative-infinity raised attention admission stays disabled here pending native proof.
Sweep batches still run exclusively; lifecycle 2 means logically retired, not
reusable. Arbitrary extension discovery, simultaneous sweeping, general GPU AD
and Boolean/broadcast/empty-row masks remain open. No performance promotion.
[Evidence](../../../../benchmarks/baselines/incremental_heap_trace_20260911/README.md).

### 2026-09-11 — DAG accumulation and snapshot readers

Owners: W5.2f / W4-PRODUCT-1 / FRONTEND-IR-MEDIUM-1.
Sync: `DAG-SNAPSHOT-2026-09-11`.

Follow-up required: native CPU AD composition needs its own canonical graph/accumulation integration. Host discovery improvements apply; CUDA/HIP stream and snapshot evidence does not transfer.
Snapshot readers access immutable copied epochs; unrestricted same-storage
concurrent sweeping still requires barriers. General-key maps/sets/bytearrays
are discovered; undeclared builtin-subclass native payloads refuse. Canonical
composition IR, broader AD families and Boolean/broadcast masks remain open.
[Evidence](../../../../benchmarks/baselines/dag_snapshot_20260911/README.md). No performance promotion.

### 2026-09-11 — Heap barrier architecture exploration

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-BARRIERS-2026-09-11`.

Follow-up required: threaded native allocator/epoch and LLVM atomic proof; host models do not establish GPU execution.
[Architecture review](../../compiler/HEAP_BARRIER_ARCHITECTURE_REVIEW.md)
selects a nonmoving model, reader-protected reuse and barrier-aware updates,
retaining exclusive final remark. Design only; no new execution or promotion.

### 2026-09-11 — Bounded heap protocol implementation

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-BARRIERS-2026-09-11`.

Follow-up required: the model is host logic, not a threaded native CPU heap integration. CPU allocation/reader epochs need their own native producer and validation; CUDA/HIP events do not transfer.
[Evidence](../../../../benchmarks/baselines/heap_barriers_20260911/README.md).
The serialized protocol requires exclusive stream epochs and kernel-completion
publication. Per-object admission, dirty-work marking, concurrent final
retirement and atomic scope lowering remain follow-ups; this is not concurrent
sweeping or calibrated kernel timing.

### 2026-09-11 — Per-object readers and incremental marking

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-INCREMENTAL-2026-09-11`.

Follow-up required: threaded native host heap binding and owning-host synchronization proof. The finite model is host analysis, not a CPU collector implementation; CUDA/HIP events do not establish x86 reader retirement.
[Evidence](../../../../benchmarks/baselines/incremental_object_heap_20260911/README.md).
Metadata remains single-writer; final retirement can coexist with admitted
immutable-payload readers. Admission/unpin and close still have synchronous
boundaries. This is not unrestricted concurrent sweeping or measured overlap.


### 2026-09-11 — Asynchronous heap receipts and marking allocation

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-ASYNC-2026-09-11`.

Not applicable to CUDA/HIP execution: the host supplies model, replay and fault-injection checks. Native host multi-writer atomics and collection need their own implementation/proof.
[Evidence](../../../../benchmarks/baselines/async_heap_20260911/README.md).
Private statuses remain owned until completion; uncertain unpin cannot retry.
Metadata writers remain serialized; the split-reservation model has a race.
Finalization/teardown remain synchronous. No measured overlap or promotion.


### 2026-09-11 — Native heap handshake and deferred destruction

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-HANDSHAKE-2026-09-11`.

Not applicable to GPU execution: finite race models and lifecycle fault tests run on the host; a native CPU collector needs its own atomic integration and execution proof.
[Evidence](../../../../benchmarks/baselines/heap_handshake_20260911/README.md).
Native graph/retirement transactions share a try-lock; busy status requires
explicit retry. Resident-pool metadata remains epoch serialized until every
user participates. Teardown is asynchronous to the caller, with bounded worker
admission and retained uncertain failures; driver latency is unbounded.
No measured overlap or performance promotion.


### 2026-09-11 — Gated metadata owner and isolated recovery

Owners: W4-PRODUCT-1 / W2.4a / DISPATCH-BREAKER.
Sync: `HEAP-GATED-ISOLATION-2026-09-11`.

Not applicable to GPU execution: host replay/ownership tests cover the shared contract. A native host heap owner needs its own execution proof; process death does not prove CPU/GPU performance.
[Evidence](../../../../benchmarks/baselines/gated_heap_20260911/README.md).
The opt-in gated owner admits no live metadata or legacy snapshot/import bypass.
Epochs remain for ordering/lifetimes. Eight process slots cap isolated heap owners;
timeout and unconfirmed death retain resources. No measured overlap or promotion.


### 2026-09-11 — Snapshot recovery-close repair after #744

Owners: W2.4a / DISPATCH-BREAKER. Sync: `SNAPSHOT-RECOVERY-2026-09-11`.

Host validation covers published/partial snapshots, active readers and completion failure. No CPU/GPU execution equivalence is inferred.
Cleanup now propagates recovery readiness through snapshot and parent epoch
waits without bypassing completion or active-reader checks. Ordinary poisoned
reads still refuse. [Evidence](../../../../benchmarks/baselines/snapshot_recovery_20260911/README.md).
No performance promotion or actual driver-hang recovery claim.

## Dtype and ownership reconciliation — 2026-09-11

Owners: E2E-REAL-6F / E2E-REAL-6 / NUMPOL-CARRIER-1 / LAYOUT-ALG-1.
Sync: `DTYPE-CODEGEN-2026-09-11`.

The route census now separates lexical scopes; the dtype inventory projects existing
contracts across all canonical and planned storage names without adding support states.
Follow-up required: retain mixed u8/s8 Graph packaging until Schedule carries operand signedness and replay projects it; Zen 5 vector/VNNI evidence does not establish AMX.
No new execution or performance promotion is claimed.

### Dtype arithmetic execution follow-through — 2026-09-11

Sync: `DTYPE-CODEGEN-2026-09-11`; owners E2E-REAL-6 / NUMPOL-CARRIER-1 / LAYOUT-ALG-1.

Parity validated on Ryzen AI Max+ 395: mixed u8/s8 Schedule replay, ragged products and modulo-i32 overflow; nine BF16/mixed/FP64 matrix comparisons pass. The scalar reference passes UBSan. AMX is not validated by Zen 5 VNNI evidence.
Evidence: [independent packets](../../../../benchmarks/baselines/dtype_arithmetic_20260911/README.md).
No performance promotion; remaining packing, policy and layout consumers stay open.

### FP8 conversion and numerical boundaries — 2026-09-11

Sync: `DTYPE-CODEGEN-2026-09-11`; owners NUMPOL-CARRIER-1 / LAYOUT-ALG-1.

Shared pass and numerical-oracle assessment: host contract validation only; no new x86 dtype execution or performance evidence. The earlier mixed u8/s8 matmul proof is unchanged. GPU FP8/packed evidence does not transfer.
Evidence: [follow-through packets](../../../../benchmarks/baselines/dtype_followthrough_20260911/README.md). No performance promotion.

## Reconciliation and wave start — 2026-09-12

Sync `NUMPOL-CARRIER-1` / `E2E-REAL-6` / `FRONTEND-IR-MEDIUM-1` / `W2.4a`.

The census selects static f32 absolute in package_elementwise for the next Graph-constructor migration. Serialized opcode/ABI/policy projection and owning-CPU exceptional/ragged differential proof must precede deletion. GPU toolkit and snapshot execution are not applicable to x86; shared host contract tests do not establish CPU migration closure.

See the [integrated wave record](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-12--reconciliation-and-wave-start).

## Native numerical and packaging slices — 2026-09-12

Sync `NUMPOL-CARRIER-1` / `E2E-REAL-6` / `FRONTEND-IR-MEDIUM-1`.

Parity validated on Princess-Luna Ryzen AI Max+ 395: three f32 absolute shapes compare bitwise, including signed zero, subnormals, infinities and NaNs. Native Graph-to-Schedule records and Schedule-to-Tile emission replace the selected Python constructor; packaging replays serialized ancestry and projects its descriptor. Follow-up required: other elementwise and cohort/breadth routes. Apple FTZ/gradual and GPU attention evidence are not CPU support claims.

Evidence: [native slice packets](../../../../benchmarks/baselines/native_slices_20260912/README.md). No performance promotion.

PR #746 review follow-through (E2E-REAL-6): native absolute admission accepts explicit `tessera.layout = "row_major"` alongside dimension names; incompatible or malformed layouts still fail closed. The serialized row-major contract is unchanged. This x86-only admission correction does not change Apple, NVIDIA or ROCm consumers or transfer device evidence.

## Sparse runtime and isolated attention — 2026-09-14

Owner E2E-REAL-6; sync `SPARSE-RESIDENT-2026-09-14`.

Static f32 ceil now enters registered Graph/Schedule/Tile and projects native descriptor policy without the legacy constructor. Three owning Zen 5 shapes match signed-zero/subnormal/fractional/infinity behavior and NaN classification. Cohort, breadth and other elementwise migrations remain open. HIP/SWMMAC and isolated resident attention device evidence is not applicable to x86.

Evidence: [bounded validation](../../../../benchmarks/baselines/sparse_runtime_20260914/README.md). No performance promotion; general Graph sparse capture, additional packing formats and actual driver-hang recovery remain open.

## Sparse capture, byte formats and scan — 2026-09-14

Owner E2E-REAL-6; sync `SPARSE-CAPTURE-2026-09-14`.

Trailing-axis static f32 cumsum now uses a native durable Schedule record and Tile scan producer, with descriptor fields projected from replayed IR. Three Zen 5 shapes pass finite/exceptional numerical comparisons. Remaining scan kinds, cohort and breadth routes retain their constructors.

[Evidence](../../../../benchmarks/baselines/sparse_capture_20260914/README.md). Actual driver-hang recovery and calibrated promotion remain open.

### 2026-09-14 — Mixed sparse operands

Sync key: `SPARSE-MIXED-2026-09-14`; owner: [E2E-REAL-6](../../compiler/INTEGRATED_COMPILER_PLAN.md#e2e-real-6).

Sparse package identity now includes B storage. Schedule/Tile/Target preserve independent integer signs and mixed FP8 types through native lowering. Not applicable to x86 physical lowering: these SWMMAC contracts are gfx1201-only. No sibling device or performance evidence transfers. Automatic selection/native Graph lowering, INT4, general AD and actual driver-hang recovery remain separate work.

### 2026-09-14 — INT4 logical packing

Sync `SPARSE-INT4-2026-09-14`, owner E2E-REAL-6. Shared sparse IR carries a verified 4/8-bit integer interpretation; byte storage is range-checked and native lowering packs nibbles. Not applicable to x86 execution: this physical lowering targets gfx1201 only. No sibling support or device proof is inferred. Logical AD must precede packing; automatic sparse selection/native Graph lowering and general AD remain open.

### 2026-09-14 — Native sparse Graph and logical AD

Sync `SPARSE-GRAPH-AD-2026-09-14`; owner E2E-REAL-6. C++ now owns declared checked-2:4 half Graph lowering and the emitted ABI. AD remains on logical matrices, with operand-order/repeated-edge correctness fixes. Not applicable to x86 physical execution: no sparse consumer changes on this backend. Shared AD/IR contracts confer no sibling device proof.

### 2026-09-14 — Automatic native sparse selection

Sync `SPARSE-AUTO-2026-09-14`; owner E2E-REAL-6. The explicit auto_2to4 Graph policy selects per K tile using wave-uniform agreement, with a native dense branch. Not applicable to x86 execution: only gfx1201 emits this policy; no sibling schedule is transferred. Default promotion, broader regions and arbitrary AD remain open; no measured speedup claimed.


### Native composed HVP execution — 2026-09-14

Sync: `AD-HVP-2026-09-14`; owner: AD-HIGHER-1 / W4-PRODUCT-1.
Shared changes: tracer-to-SCF counted regions, scalar extraction tangents, passive
comparison predicates, signature-owned CPU outputs and ownership-clone lowering.
Native CPU JIT validation on Princess-Luna covers the shared scalar/loop product path; this does not promote an AVX-512-specific package or performance candidate.


### Saved-product HVP and GPU export — 2026-09-14

Sync: `AD-HVP-SAVE-2026-09-14`; owner AD-HIGHER-1 / W4-PRODUCT-1.
Shared compiler captures continuous residual tangents; typed export reuses GPU
tape lowering without rebuilding derivative formulas in Python.
Princess-Luna native CPU validates nested SAVE gradients and HVPs. This does not promote an AVX-512 package. Dynamic/effectful public products remain open.

Shared follow-through: native GPU tape copies require bounded extents even when
source and destination use identical shape SSA. Constant-bounded views remain
admitted; unbounded loaded sizes refuse. This changes CUDA/HIP admission; Apple
and x86 do not consume that GPU pass.


### HVP product identity and device breadth — 2026-09-14

Sync `AD-HVP-DEVICE-2026-09-14`; owner AD-HIGHER-1 / W4-PRODUCT-1.
Export selects only products generated by the current pass, not symbol suffixes.
Shared export-identity rejection is covered by compiler tests. Prior CPU HVP evidence remains bounded; no dynamic-result or higher-order closure is inferred.
No performance promotion. Effectful CFG, dynamic outputs and higher derivative
orders remain with the scoped AD execution plan.


### Apple OS/toolchain validation — 2026-09-14

Sync `APPLE-METAL41-20260914`; owner IR-NATIVE-FOUNDATION-1.
Not applicable to x86 execution: Apple-only language probes and fresh
fp16/bf16 validation do not change shared dtype registration, runtime ABI or
this target's admission. No sibling correctness or performance proof transfers.
See [Apple follow-through](../apple/todo.md#macos-27--metal-41-low-precision-validation--2026-09-14).

SDK27 bridge follow-through (`APPLE-METAL41-20260914`): Apple enum/extent/scale-plane fixes and execution admission assessed. Not applicable to x86 code generation or runtime ABI; no sibling dtype, schedule or execution proof changes.

Packed numeric binding (`APPLE-METAL41-20260914`): explicit Apple-only status ABI and Python numerical entry added. Not applicable to x86 execution; shared ABI inventory updated, no dtype or operation promotion. Owning-device numerical evidence does not transfer.

### Fleet-portable LLVM tools and ROCm toolkit detection — 2026-09-15

Sync `HOST-SWEEP-2026-09-15`; owner COMPILER-DEVEX-1. Shared change: the native
lanes resolved `mlir-opt` / `mlir-translate` / `llc` / `llvm-link` from a
hard-coded `/usr/lib/llvm-23/bin`, so every native package test was a false
failure on the Mac. `python/tessera/compiler/llvm_tools.py` now resolves the
matched LLVM 23 companion (`TESSERA_LLVM_BIN`, canonical apt/Homebrew prefixes
verified by `llvm-config`, then `PATH`), and the shared subprocess choke point
in `native_gpu_storage._run` maps a caller-supplied non-existent companion path
to it. Separately, `runtime._rocm_toolkit_root` accepted any `ld.lld` on `PATH`
as a ROCm root (Homebrew's `lld` keg on the Mac); it now requires a ROCm marker
(device-library bitcode, `.info/version`, `rocminfo`/`hipcc`/`amdgpu-arch`), and
`tests/_support/rocm_build.require_rocm_hsaco_toolkit` gates `backend='rocm'`
package tests on it. ROCm-lowering tests gate on the registered passes through
`compiler_tool.require_tessera_opt(...)` rather than on driver presence.
Owning outcome for x86: **not applicable** beyond marking `test_x86_integer_wraparound` with `hardware_avx512` (it compiles the VNNI kernel and cannot run on arm64); the x86 native lanes already resolved their toolchain independently. Verify it still runs on Princess-Luna.


Matched-value comparison (`APPLE-METAL41-20260914`, 2026-09-15): benchmark methodology now checks exact quantized operands against float64 before timing. No x86 compiler/runtime changes or device evidence; Apple timing and layout results are not transferable.

### Shared TilingPass matmul epilogue — 2026-09-15

Sync `TILING-MATMUL-EPILOGUE-2026-09-15`; owner E2E-REAL-6.
Not applicable to x86 execution: the tiled inner K step is unchanged, so `TileToX86Pass` sees the same nest; a biased matmul now carries an explicit `tessera.broadcast` + `tessera.add` after the nest instead of failing inside tiling. No AVX-512 ABI or dtype change; no sibling proof transfers.
See [Apple follow-through](../apple/todo.md#shared-tilingpass-matmul-epilogue-preserved--2026-09-15).

### @jit low-precision front door — 2026-09-15

Sync `LOWP-FRONT-DOOR-2026-09-15`; owner E2E-REAL-6.
Shared-frontend change assessed: `to_graph_ir_module` now verifies legality against the compiling target (`x86` keeps its table), and Graph IR spells fp8/fp4 as the MLIR builtins. Not applicable to x86 execution; no dtype admission or ABI change.
See [Apple follow-through](../apple/todo.md#jit-front-door-for-84-bit-storage-tensors--2026-09-15).

### Matmul epilogue markers and activation order — 2026-09-15

Sync `MATMUL-EPILOGUE-MARKERS-2026-09-15`; owner E2E-REAL-6.
Shared frontend + tiling change assessed: the tiled inner K step is unchanged (markers and `activation` no longer ride on it); a traced biased/activated matmul now carries explicit broadcast + add + activation ops after the nest instead of failing the Graph IR verifier. Not applicable to x86 execution; no ABI or dtype change.
See [Apple follow-through](../apple/todo.md#matmul-epilogue-markers-and-activation-order--2026-09-15).

## Attention broadcast masks on every axis — 2026-09-15

Sync `ATTN-QK-BROADCAST-2026-09-15`; owner FRONTEND-IR-MEDIUM-1.

Not applicable with a reason: the x86 raised-attention package takes the full-shape bias path only; no broadcast form reaches it and none is claimed. The shared recognizer/verifier changes are host-free and covered by the Tile lowering fixture; no Zen 5 device evidence is inferred.

Evidence: [attention broadcast packets](../../../../benchmarks/baselines/attention_broadcast_20260915/README.md). No performance promotion.
## Probed admission and health-checked heap replacement — 2026-09-15

Sync `HEAP-REPLACEMENT-HEALTH-2026-09-15`; owner W4-PRODUCT-1.

Not applicable with a reason: no x86 process-isolated heap worker exists and none is claimed; host-free tests only.

Evidence: [CUDA/HIP replacement packets](../../../../benchmarks/baselines/gated_heap_replacement_20260915/README.md). No performance promotion.

## Fleet reds follow-through — 2026-09-15

Sync `FLEET-REDS-2026-09-15`.

Owner-directed fleet-red follow-through (PR #761), x86 outcome: not applicable with a reason for the packaging selector — `native_storage_target()` chooses a *GPU* storage lane (CUDA or ROCm toolchain); on an x86-only host it returns `None` and the heap replay tests skip honestly, as before. Host CPU JIT build contract: the `tessera-jit` configure guard now skips `libtessera_jit` only when libffi headers or `MLIRExecutionEngine` are missing; on the AVX-512 host (Princess-Luna) both are present and the lane still builds (`ninja -C build` clean, 2026-09-15). `TESSERA_REQUIRE_JIT=ON` makes a missing prerequisite fatal where the CPU JIT lane is claimed. No x86 device evidence is inferred from the Apple or ROCm fixes.

## Batched native geometric products — 2026-09-16

Sync `GA-NATIVE-BATCHED-2026-09-16`; owner W6.4.

Parity validated on Princess-Luna (Zen 5, AVX-512) and Super-Bear (Zen 2): batched Cl(3,0) geometric products execute through the MLIR/LLVM CPU lane (`libtessera_jit` with the Clifford backend ON) and match the standalone GA reference for rank 1/2/3 and grade-restricted products; Clifford lit 17/17 on both. Both `build/` trees now configure `TESSERA_BUILD_CLIFFORD_BACKEND=ON`. The Python-emitted `x86_clifford_compiled` AVX-512 kernel is unchanged and remains the x86 device lane until the native lowering is measured against it (dispatch/allocation/kernel time separately) — no performance claim.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--batched-geometric-products-execute-through-the-mlirllvm-backbone).

## Clifford product family behind the JIT — 2026-09-16

Sync `GA-NATIVE-FAMILY-2026-09-16`; owner W6.4.

Parity validated on Princess-Luna (Zen 5) and Super-Bear (Zen 2): nine Clifford ops (wedge, left contraction, inner, norm, reverse, grade involution, conjugate, Hodge star, rotor sandwich) plus grade projection match the GA reference through the MLIR/LLVM CPU lane for single, batched and rank-3 inputs; Clifford lit 19/19. The Python-emitted `x86_clifford_compiled` kernel is unchanged; no performance claim.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-clifford-product-family-executes-behind-the-mlirllvm-jit).

## Clifford family through the native GPU route — 2026-09-16

Sync `GA-NATIVE-GPU-2026-09-16`; owner W6.4.

Not applicable with a reason: the GPU storage route has no CPU package; x86's native GA lane is the MLIR/LLVM JIT recorded under `GA-NATIVE-FAMILY-2026-09-16`. Host-free halves of the new tests (skeleton expansion, pruning counts) run on any host with the tools.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-clifford-family-reaches-rocm-and-sm120-through-the-arena-pipeline) and the [device packets](../../../../benchmarks/baselines/clifford_native_gpu_20260916/README.md).

## Princess-Luna red zone: the x86 JIT lane is where three of them live — 2026-09-17

Sync `ROCM-HOST-RED-ZONE-2026-09-17`; owner COMPILER-DEVEX-1 with W4-PRODUCT-1.

**Follow-up required, and it is an x86-lane item despite being found on a ROCm
box.** Four of the 26 were the reverse-mode gate refusing ops that carry no
gradient or have a perfectly good transpose: `arith.select` is linear in its two
value operands (the branch taken receives the cotangent, the other receives zero),
and `arith.index_cast` is index arithmetic, which is not a differentiable variable
at all. Both now behave, and the rule for the second is a property of the *types*
rather than a list of op names.

Those tests run on a host with the **native x86 JIT** — they skip on the Mac as
"native x86 JIT required" — so they were red on both Zen 5 boxes and invisible to
CI, whose unit lane has no such lane. That is worth noting for this queue: the x86
JIT AD path currently has **no host in any automated check**, so a defect in it is
only ever found by a manual sweep on Princess-Luna or Tajasarus.

The owed item is on that same lane: with the gate fixed, three shape-varying
`scf.while` tests now compile and **crash inside JIT-compiled code** on the forward
invoke (`AUTODIFF-SHAPE-WHILE-FORWARD-2026-09-17`). Pre-existing and independent —
main's own `tessera-opt` emits a byte-identical forward and it faults identically —
and the declared product ABI matches the emitted signature, so it is neither an ABI
nor a harness mismatch. The ROCm queue carries the repro.

## Row-program math admission, rotor sampling, ragged batches, annealing — 2026-09-16

Sync `EBM-GA-GAPCLOSE-2026-09-16`; owner W4-PRODUCT-1 / AD-SOLVER-IFT-1.

**Not applicable to the x86 backend, with a reason.** Everything in this slice is either CPU-lane work that runs through `libtessera_jit` (Clifford `exp`/`log`/`rotor_from_axis`, ragged batches, the annealed Langevin chain) or a device-route guard (the emitter's math admission table, the packager's refusal of an image whose kernel stores nothing) that applies to the `nvidia`/`rocm` serialization paths only. No x86 Target IR op, no AVX-512 kernel and no x86 lowering is touched.

The CPU-lane half was validated on both Zen 5 hosts as part of the broader unit sweeps (302 unit on Princess-Luna), which is the x86-relevant evidence: these are `libtessera_jit` results on an AVX-512 host, not a claim about the x86 Target backend. One transferable lesson rather than an action: the `math.tanh` defect was a *vendor-library call whose body the binary serialization dropped*, and the emitter's answer was to close the admitted set rather than widen it. Any future x86 lane that reaches libm through a serialized artifact inherits the same question.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-math-a-kernel-is-allowed-to-contain-and-four-closed-domain-gaps) and the [device packets](../../../../benchmarks/baselines/row_program_math_precision_20260916/README.md).

## EBM bivector integrator and the overhead measurement — 2026-09-16

Sync `EBM-BIVECTOR-OVERHEAD-2026-09-16`; owner W4-PRODUCT-1 / AD-SOLVER-IFT-1.

Parity validated on Princess-Luna and Super-Bear: the CPU JIT lane carries the bivector integrator (44/44 each) and is the oracle the device lanes are checked against. `x86_ebm_langevin_compiled` is untouched and is deliberately NOT used as the comparison baseline for the GPU routes — pairing a CPU lane with a GPU one would compare two devices and call it a route comparison.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-bivector-integrator-and-the-overhead-measurement-close-the-ebm-stream).

## EBM nonlinear energies and the sphere integrator — 2026-09-16

Sync `EBM-NONLINEAR-MANIFOLD-2026-09-16`; owner W4-PRODUCT-1 / AD-SOLVER-IFT-1.

Parity validated on Princess-Luna (Zen 5) and Super-Bear (Zen 2): the CPU JIT lane carries all three energies and the sphere integrator, 35/35 on each, and it is the oracle the device lanes are checked against. The `softplus` adjoint and its stable lowering (`max(x,0) + log1p(exp(-|x|))`) are shared compiler work and reach the x86 lane through the same `tessera-to-linalg` path.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--nonlinear-energies-and-the-sphere-integrator-reach-the-same-kernel).

## EBM Langevin loop as one cooperative kernel — 2026-09-16

Sync `EBM-NATIVE-GPU-2026-09-16`; owner W4-PRODUCT-1 / AD-SOLVER-IFT-1.

Not applicable: a GPU-only slice. The CPU JIT lane (`cpu_ebm_langevin_llvm_jit`, `EBM-NATIVE-QUADRATIC-2026-09-16`) is unchanged and its numpy policy is the oracle the device packets are bit-exact against. The x86-hosted drivers on Princess-Luna and Tajasarus ran the host-free chain and fixtures (the Zen 5 hosts), Super-Bear's Zen 2 driver too.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-ebm-langevin-loop-runs-as-one-cooperative-kernel-on-gfx1151-gfx1201-and-sm120).

## EBM quadratic energy loop through the backbone — 2026-09-16

Sync `EBM-NATIVE-QUADRATIC-2026-09-16`; owner W4-PRODUCT-1 / AD-SOLVER-IFT-1.

Parity validated on Princess-Luna (Zen 5): the quadratic-energy Langevin loop compiles as one function through libtessera_jit with the compiler-derived gradient and on-device Philox noise; forward/gradient match the independent formulas and fixed-key samples are bit-exact with the declared policy for 1/5/12 steps; JIT + autodiff suites 174 passed; EBM lit 14/14; autodiff fixtures 21/21. Super-Bear (Zen 2) passes the same EBM and autodiff suites; its bf16 JIT tests fail independent of this branch (bisected against main's JIT sources; Zen 2 has no AVX512-BF16). The Python-emitted `x86_ebm_langevin_compiled` AVX-512 kernel is unchanged; no performance claim.

See the [plan log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-16--the-ebm-quadratic-energy-loop-executes-through-the-mlirllvm-backbone).

### Evidence governance gates (2026-09-27)

Owners: X86-EVIDENCE-VOCAB-1 / GOV-ODS-CONSUMER-1 / EVIDENCE-PACKET-1. Sync: `EVIDENCE-GOVERNANCE-GATES-2026-09-27`.

Parity validated host-free (Mac). The x86 packet's ineligibility tags and the PMU event map's are declared through `evidence_reasons.ReasonVocabulary`; the event-map validator now re-derives its reasons from the stored cpu/environment/perf inputs instead of only type-checking them. The committed 2026-08-06/2026-09-26 packets and the 2026-08-07 event map still validate. The ODS gate waives `tessera_x86.amx_*` (retired ISA) and three fixture-only directives (`avx512_gemm_microkernel`, `pack_b_panel`, `elementwise`): no producer exists. No measurement or promotion changed. [Log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-27--evidence-governance-gates-reason-vocabularies-ods-consumers-corpus-eligibility).

### EVIDENCE-PACKET-1: shared envelope and GA/EBM route receipts (2026-09-27)

Owner: EVIDENCE-PACKET-1. Sync: `EVIDENCE-PACKET-1-2026-09-27`.

Parity validated. The envelope part was checked host-free on the Mac, and the route receipts were recorded on both Zen 5 hosts. The x86 v1/v2 profiler packets read through `evidence_envelope.read_evidence_packet`. The 2026-09-26 packet stays promotable. The 2026-08-06 packet stays retained, and its benchmark verdict is now an explicit refusal cause (`benchmark_verdict=retain`). Fixed fail-open: the derivation read `virtualized`, `wsl` and `worktree_dirty` by truthiness, so an omitted field derived none of `VIRTUALIZED_HOST`, `WSL_CLOCK_DOMAIN` or `SOURCE_WORKTREE_DIRTY`. All three must now be bools. Route receipts on Princess-Luna and Tajasarus (clean `eed48b9b`): EBM `energy_quadratic` and `partition_exact_from_energies` ran on the x86 AVX-512 kernels (`_try_x86_energy_quadratic_f32`, `_try_x86_partition_exact_f32`). The Apple-only jit_bridge trace would have reported these calls as no native dispatch. Follow-up required: a future bare-metal x86 profiler-route packet needs per-row timing witnesses naming its images before the envelope admits it as eligible. None exists yet. No measurement or promotion changed. [Log entry](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-09-27--evidence-packet-1-shared-evidence-envelope-ga-and-ebm-route-receipts).

### E2E-REAL-6 exact Graph package reuse — 2026-09-28

Owner E2E-REAL-6; sync `E2E-REAL-6-NATIVE-FOLLOWUPS-2026-09-28`.
Princess-Luna WSL measured static f32 `trunc` native package construction at
96.85–104.18 ms on four cold shapes and 0.313–0.336 ms for exact repeats. The
bounded cache returns a copy of the replay-verified Graph→Schedule→Tile→Target
package; compiler and image identities are part of its key. New shapes still
incur compilation, and `trunc` still executes a prepackaged AVX-512 kernel
body. The remaining `cohort2`, `breadth` and elementwise constructors require
native migrations. The shared MoE direct-gather Graph subtype does not change
x86 execution; parity requires its own physical consumer and proof. See the
[timing packet](../../../../benchmarks/baselines/e2e_real6_x86_trunc_cache_20260928/README.md).


## NVIDIA resident tensor-edge sibling assessment -- 2026-09-29

Sync: SM120-RMSNORM-MATMUL-EDGE-2026-09-29. Not applicable to x86: the change adds an SM120-only CUDA-device-buffer launch path for NVIDIA RMSNorm and scheduled matmul. No sibling compiler, runtime ABI, physical schedule, or execution claim changed; this does not transfer NVIDIA evidence to x86.

## Matmul output conversion and resident edge review -- 2026-09-30

Owner: E2E-REAL-6; sync `MATMUL-EPILOGUE-RESIDENT-EDGE-2026-09-30`.

The shared eager `ops.matmul(output_dtype="fp16")` reference now keeps fp32 accumulation through explicit or mapping epilogues and converts only the final result. X86 lowering/runtime are unchanged. Follow-up required: run the rounding-sensitive epilogue parity case through the native x86 package; no x86 device result is inferred from the shared reference test.

## Bounded dynamic-K resident RMSNorm → matmul — 2026-09-30

Owner: E2E-REAL-6; cross-backend sync `E2E-REAL-6-RESIDENT-DYNAMIC-K-2026-09-30`.

Not applicable to x86: this slice extends the architecture-specific CUDA and HIP resident RMSNorm/matmul launch descriptors and per-backend packages. It changes no shared Graph/Schedule operation or x86 ABI and includes no Zen 5 execution claim.


## `E2E-REAL-6-RESIDENT-STRIDED-INGRESS-2026-09-30`: padded host-view ingress on the resident edge

Owner E2E-REAL-6; sync `E2E-REAL-6-RESIDENT-STRIDED-INGRESS-2026-09-30`.
Not applicable to x86 code generation or runtime: the change covers CUDA
resident-session staging and the existing gfx1201 resident ingress path. No
AVX-512 package or host-input ABI changed; no x86 parity or timing claim follows.


## `E2E-REAL-6-RESIDENT-DYNAMIC-MK-2026-09-30`: paired bounded dynamic M+K resident edge

Owner E2E-REAL-6 / W1.1; sync `E2E-REAL-6-RESIDENT-DYNAMIC-MK-2026-09-30`.
Follow-up required: the shared Graph projection can express bounded M and K,
but this slice adds only gfx1201 HIP and sm_120 CUDA resident package consumers.
No AVX-512 lowering, runtime ABI, or x86 numerical parity is included; any x86
resident consumer needs its own package and exact-CPU proof.

## E2E-REAL-6-RESIDENT-DYNAMIC-MNK-2026-09-30: paired bounded dynamic M/N/K resident edge — follow-up required

Owner E2E-REAL-6 / W1.1; sync E2E-REAL-6-RESIDENT-DYNAMIC-MNK-2026-09-30.
The shared Graph projection is exercised for all three bounded axes, but this
slice adds only gfx1201 HIP and sm_120 CUDA resident package consumers. x86 has
no resident package/runtime consumer for this edge. Any such consumer needs its
own ABI, native Schedule/Tile route, numerical proof, and exact-CPU evidence.


## W11-SM120-SOFTMAX-MATMUL-EDGE-2026-10-01 sibling assessment

Not applicable to x86 code generation/runtime: the change is scoped to the NVIDIA resident CUDA session and PTX launch bridge. No shared Graph/Schedule contract or AVX ABI changed; an x86 tensor-producer edge needs its own package and exact-CPU proof.

## NVIDIA-ATTENTION-LSE-BACKWARD-2026-10-01 sibling assessment

Not applicable to x86 runtime/codegen: this extends only the NVIDIA CUDA
resident descriptor dispatch. No Graph attention contract or x86 ABI changed;
AVX-512 attention backward remains an independent route and proof obligation.



## W1.1-SM120-GRAPH-SCHEDULE-TILE-PIPELINE-2026-10-01 sibling assessment

Not applicable to x86 code generation/runtime: this named route is selected
only for NVIDIA sm_120 and ends in NVIDIA typed-fragment carriers. The shared
metadata verifier correction adds no x86 lowering, package ABI, or CPU
execution proof.

## `E2E-REAL-6-GFX1201-SCHEDULED-MATMUL-IMAGE-CACHE-2026-10-01` sibling assessment

Not applicable to x86 code generation/runtime: this is a gfx1201-only ROCm
matmul generator selection and HIP package test. It changes no shared
Schedule or CPU ABI, and no x86 evidence is inferred.


## ROCM-NVFP4-INGEST-1 gfx1201 joint requantization sibling assessment

This is a ROCm-only checkpoint-format converter and HIP package. It changes no shared Graph, Schedule, CPU ABI, or x86 lowering; no x86 execution evidence is inferred.


## NVIDIA-ATTENTION-LSE-ORACLE-PACKET-2026-10-02 sibling assessment

Not applicable to x86 execution: this change adds NVIDIA-specific
float64 oracle checks and exact-device metadata to the saved-LSE benchmark
recorder. It changes no shared Graph/Schedule/ABI contract or x86
physical schedule; no x86 execution evidence is inferred.

## ROCM-SCHEDULED-ATTENTION-CACHE-RECHECK-2026-10-01 sibling assessment

Not applicable to x86 execution: the recheck exercises ROCm scheduled
attention image reuse on gfx1201 and changes no shared Graph/Schedule/ABI
contract or x86 physical schedule. No x86 execution evidence is
inferred.

## NVIDIA-W1.1-TYPED-MATMUL-EDGE-2026-10-02 sibling assessment

Not applicable to x86 execution: the change adds provenance fields to
the NVIDIA scheduled-matmul descriptor and collects an existing SM120 test.
It changes no shared Graph/Schedule operation, ABI, or x86 physical
schedule; no x86 execution evidence is inferred.


## NVIDIA-ATTENTION-LSE-SAVED-OUTPUT-DELTA-2026-10-02 sibling assessment

Follow-up required for x86 before claiming parity: the internal attention
checkpoint_backward role list now includes saved O and row LSE for the NVIDIA
SM120 route. This work changes no AVX-512 physical ABI or x86 attention
materializer. Any x86 consumer must define its own checkpoint ownership and
ABI, then prove it on the owning Zen host; CUDA results do not establish CPU
behavior.


## W1.1-SM120-FOUR-PANEL-BENCHMARK-2026-10-02 sibling assessment

Not applicable to x86 physical execution: this changes only the NVIDIA SM120 typed-matmul benchmark schema and adds no shared compiler, IR, ABI, numeric, or runtime contract. No x86 support or performance claim follows.
<!-- entry-fields:end -->

## NVIDIA-W1.1-STATIC-MNK-TAILS-2026-10-02 sibling assessment

Owner W1.1; shared contract changed: checked launch binding equivalence for
contiguous row/column layouts with at most one varying axis. x86 retains its independent CPU/AVX-512 consumer and storage ABI. Host-free shared binding tests cover contiguous singleton address equivalence; native CPU singleton package proof remains follow-up required. CUDA-owned buffer normalization and SM120 fragment predicates change no x86 code generation.
No RTX 5070 execution or performance evidence transfers to this backend.
<!-- entry-fields:end -->

## ROCM-NATIVE-IDENTITY-2026-10-02 sibling assessment

Owner E2E-REAL-6-ROCM-MATMUL-CACHE / E2E-REAL-6-ROCM-CACHE-KEYS.
ROCm-only Target image projection moves from Python to a registered MLIR pass;
ROCm Target portable bias ordering and output storage are now explicit. The
shared native image and launch descriptor schemas, public operations, dtype
catalog and x86 canonical pipeline are unchanged.
Sibling physical parity is not applicable: x86 has its own Target
generation and native launch ABI. No RX 9070 XT cache, numerical or timing
evidence transfers to this backend. Its existing open obligations remain open.
<!-- entry-fields:end -->

## ROCM-NATIVE-MODULE-CACHE-2026-10-02 sibling assessment

Owner E2E-REAL-6-ROCM-MATMUL-CACHE / E2E-REAL-6-ROCM-CACHE-KEYS.
The ROCm-only native HIP module/function service adds bounded leases and explicit
context invalidation. The shared runtime edit is confined to ROCm checked
descriptor submission; x86 target lowering, private module ownership,
kernel ABI IDs and image schema are unchanged. Physical parity is not
applicable: x86 uses a different native loader/context contract. Shared
checked-ABI host gates ran; no gfx1151/gfx1201 hardware timings or cache
lifecycle proof transfers. Existing x86 obligations remain open.
<!-- entry-fields:end -->


## NVIDIA-BIAS-SAVED-CHECKPOINT-2026-10-02 sibling assessment

Owner E2E-REAL-6 / NVIDIA attention forward and backward. Shared internal Graph
checkpoint operations now accept an optional exact f32 [B,Hq,Sq,Sk] bias operand.
Their verifiers preserve Q/K/V, saved output, and row-LSE shapes. The native
Schedule/Tile checkpoint projection remains restricted to nvidia_sm120; no
sibling physical schedule or checked kernel ABI changes. Follow-up required for
a sibling checkpoint bias consumer and its own exact-device proof; RTX 5070
numerics and timings do not establish that parity. Automatic AD bias derivatives
and the bias checkpoint JVP remain open.
<!-- entry-fields:end -->


## W1.1-SM120-LEGACY-SCHEDULE-2026-10-02 sibling assessment

Owner W1.1; sync W1.1-SM120-LEGACY-SCHEDULE-2026-10-02. The shared legacy Tile pass
delegates standalone SM120 matmul to native Graph-to-Schedule/Schedule-to-Tile
and normalizes its original frontend symbol with MLIR SymbolTable. This branch
requires explicit nvidia_sm120/sm_120 and does not run for x86 targets.
Sibling physical parity is not applicable: no x86 Schedule, Target, kernel
ABI or native loader changed. Pass registry and shared dtype/op gates run;
RTX 5070 evidence does not transfer. The older SM80/SM90 fixture recheck is
compiler artifact evidence only.
<!-- entry-fields:end -->


## W1.1-SM120-NATIVE-K-SCHEDULE-2026-10-02 sibling assessment

Owner W1.1; sync W1.1-SM120-NATIVE-K-SCHEDULE-2026-10-02. The shared tiling pass selects native
Schedule only for explicit nvidia_sm120 Graph matmul and leaves x86
value/generic routes unchanged. Physical parity is not applicable: no x86
Schedule profile, Target lowering or kernel ABI changed. Shared tiling and
registry regressions are assessed; RTX 5070 execution does not transfer to
this backend. A corresponding producer migration requires its own plan and
exact-device evidence.
<!-- entry-fields:end -->


## W1.1-SM120-RESIDENT-EPILOGUE-2026-10-02 sibling assessment

Owner W1.1; sync W1.1-SM120-RESIDENT-EPILOGUE-2026-10-02. Shared Python bounded-axis Graph
projection now preserves named fp32 bias/residual operands. The resident kernel
ABI extension is SM120-specific; no x86 physical schedule, Target or
loader changed. Follow-up required to assess any x86 caller of the shared
projection on its native route. Residual fusion remains NVIDIA-owned; this
does not admit it on ROCm. RTX 5070 numerics/timing do not establish sibling
parity. No new operation, dtype or pass registration is introduced.

<!-- entry-fields:end -->


## W1.1-SM120-TYPED-EPILOGUE-2026-10-02 sibling assessment

Owner W1.1; sync W1.1-SM120-TYPED-EPILOGUE-2026-10-02. The shared tile.store contract
adds a trailing fp32 residual after optional bias with explicit epilogue order.
The native producer and physical implementation are restricted to SM120
f16/bf16 typed fragments. Follow-up required for a x86 physical consumer.
No x86 typed pointer-backed fragment-store consumer exists, so no
physical schedule or kernel ABI was changed on this backend.
RTX 5070 numerics and timings do not establish sibling parity.

<!-- entry-fields:end -->

## ROCM-K-UNROLL-IMAGE-CACHE-2026-10-02

Owner E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-K-UNROLL-IMAGE-CACHE-2026-10-02.
Not applicable to x86: this change preserves the ROCm register-matmul
K-unroll configuration in native image cache keys. No x86 image-key,
physical schedule or runtime ABI changed. AMD exact-device evidence does not
establish sibling execution. Shared Schedule/package host tests passed on
Super-Bear; no new x86 exact-device claim is made.

## ROCM-LDS-IMAGE-CACHE-2026-10-02

Owner E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-LDS-IMAGE-CACHE-2026-10-02.
Not applicable to x86: the ROCm projected Target directive selects
its existing typed LDS generator and retains wave geometry in its native image
key. No x86 schedule, ABI, operation, or capability changes. The shared
package/registry gates were run on Super-Bear; no new x86 exact-device
claim is made. AMD physical schedules and timing do not transfer.

## ROCM-SPLIT-PARTITION-IMAGE-2026-10-02

Owner ROCM-SPLIT-K-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-SPLIT-PARTITION-IMAGE-2026-10-02.
Not applicable to x86: the added k_blocks/problem_k fields belong
to the ROCm Target dialect and its native WMMA generator. No x86 ABI,
Schedule producer or capability changes. Shared diagnostic and package gates
passed on Super-Bear. AMD split-K physical scheduling and exact-device evidence
do not establish x86 parity; existing architecture obligations remain open.

## ROCM-W8A8-TARGET-CONSUMER-2026-10-02

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-W8A8-TARGET-CONSUMER-2026-10-02.
Not applicable to x86: this slice connects the ROCm gfx1201 W8A8
Target directive to its native typed WMMA image consumer. No x86
physical schedule, capability or runtime ABI changes. Host package/registry
gates passed; AMD FP8 numerical evidence does not establish sibling parity.
Existing architecture obligations remain open.

[Packet](../../../../benchmarks/baselines/rocm_w8a8_target_consumer_20261002/README.md).

## ROCM-W8A8-REGISTER-IMAGE-CACHE-2026-10-02

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-W8A8-REGISTER-IMAGE-CACHE-2026-10-02.
Not applicable to x86: runtime_shape and raster fields belong to the
ROCm scaled Target directive and its gfx1201 typed WMMA consumer. No x86
physical schedule, Target admission or runtime ABI changes. Host package and
registry gates passed; AMD numerical and timing evidence does not establish
sibling device parity. Existing architecture obligations remain open.

[Packet](../../../../benchmarks/baselines/rocm_w8a8_register_cache_20261002/README.md).

## ROCM-W8A8-LDS-MN-IMAGE-CACHE-2026-10-02

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-W8A8-LDS-MN-IMAGE-CACHE-2026-10-02.
Not applicable to x86: runtime_mn and edge-class fields belong to the
ROCm scaled Target directive and its gfx1201 LDS typed consumer. Shared
runtime.py changes validate only ROCm W8A8 descriptors; no x86 physical
schedule, Target admission or launch ABI changes. Host registry/cache/lifetime
checks passed. AMD machine-code/numerical/timing evidence does not establish
sibling exact-device parity; existing architecture obligations remain open.

[Packet](../../../../benchmarks/baselines/rocm_w8a8_lds_mn_cache_20261002/README.md).

## ROCM-W8A8-LDS-RUNTIME-K-2026-10-02

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-W8A8-LDS-RUNTIME-K-2026-10-02.
Not applicable to x86: runtime_k is a ROCm scaled Target field and
its gfx1201 LDS consumer owns these loop/staging changes. Shared runtime.py
validation is restricted to ROCm W8A8. No sibling physical schedule, launch ABI
or exact-device parity is claimed; existing architecture obligations remain open.

[Packet](../../../../benchmarks/baselines/rocm_w8a8_lds_runtime_k_cache_20261002/README.md).

## ROCM-FOLDED-NATIVE-EPILOGUE-2026-10-02

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-NATIVE-EPILOGUE-2026-10-02.
Follow-up required if x86 admits the new internal
tile.fragment_folded_scale operation: it shares a verified full-K f32/token
f32/E8M0-byte numerical contract, but no x86 physical consumer,
frontend route or execution capability is added. Existing x86 routes
are unchanged. Host registry gates passed; gfx1201 proof is not sibling parity.

[Native epilogue proof](../../../../benchmarks/baselines/rocm_folded_native_epilogue_20261002/README.md).


## ROCM-FOLDED-NATIVE-PACKAGE-2026-10-02

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-NATIVE-PACKAGE-2026-10-02.
Follow-up required only if x86 admits the internal folded-scale
operation: this slice adds its gfx1201 LDS producer and explicit physical ABI
presentation. Runtime and benchmark changes are guarded to the ROCm folded
package; no x86 physical schedule or execution capability is added.
No sibling exact-device parity follows from the gfx1201 packet.

[Native package proof and paired timing](../../../../benchmarks/baselines/rocm_folded_native_package_20261002/README.md).


## ROCM-FOLDED-NATIVE-OPT-2026-10-02

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-NATIVE-OPT-2026-10-02.
Not applicable to x86 physical schedules: the experiments and
stronger package tests concern only the gfx1201 folded producer. No shared
Tile numerical contract or sibling execution capability changed. Follow-up
required only if x86 admits the internal folded-scale operation;
gfx1201 timing and fallback proof are not sibling parity.

[Attribution experiments](../../../../benchmarks/baselines/rocm_folded_native_fragment_retirement_20261002/README.md).


## ROCM-FOLDED-RUNTIME-MN-2026-10-02

Owner ROCM-MXFP4-W4A8-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-FOLDED-RUNTIME-MN-2026-10-02.
Not applicable to x86 physical schedules: folded runtime M/N
projection and image edge classes belong to the gfx1201 Target consumer.
Shared runtime changes are guarded by that native folded ABI. Native pass and
diagnostic registries were updated together; no x86 Target, dtype,
operation capability or execution parity is added. Existing sibling work
remains open. Follow-up required only if the internal folded op is admitted.

[Native image reuse and paired timing](../../../../benchmarks/baselines/rocm_folded_native_runtime_mn_20261002/README.md).


## ROCM-FOLDED-RUNTIME-K-2026-10-02

Owner ROCM-MXFP4-W4A8-1 / E2E-REAL-6-ROCM-MATMUL-CACHE; sync ROCM-FOLDED-RUNTIME-K-2026-10-02.
Not applicable to x86 physical schedules: the runtime full-K64 folded
contract is admitted only by the gfx1201 Target producer. Shared launcher
validation now checks buffer capacities before device probing, guarded to the
ROCm MXFP4 ABI. Native pass metadata was updated with the extended identity
option. No x86 Target, dtype, operation or execution capability is added.
Existing sibling obligations remain open; gfx1201 proof is not sibling parity.

[Native runtime-K image reuse and paired timing](../../../../benchmarks/baselines/rocm_folded_native_runtime_k_20261002/README.md).


## ROCM-FOLDED-LIVENESS-2026-10-02

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-LIVENESS-2026-10-02.
Not applicable to x86 physical schedules: the new recorder observes
gfx1201 native LLVM/ROCDL liveness and compares the selected HSACO instructions.
The measured-negative folded terminal-prefetch peel was removed from active
code. No shared Tile numerical, runtime ABI, dtype/op or sibling execution
contract changed. Existing x86 obligations remain open; no sibling
parity follows from the ROCm packet.

[Instruction-bound liveness and rejected candidate](../../../../benchmarks/baselines/rocm_folded_terminal_prefetch_20261002/README.md).


## ROCM-FOLDED-COLD-BRANCH-2026-10-02

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-COLD-BRANCH-2026-10-02.
Not applicable to x86 physical schedules: this slice changes the
internal ROCm folded consumer's LLVM branch likelihood, preserving its numeric
and ABI contract, and adds an independently compiled native benchmark reference
arm. No x86 operation/dtype/Target or execution capability is added.
Follow-up required only if the internal folded operation gains a sibling
consumer; existing x86 obligations remain open. Gfx1201 timing and
instruction-bound pressure evidence do not establish sibling parity.

[Retained native branch hint](../../../../benchmarks/baselines/rocm_folded_cold_branch_20261002/README.md), [removed K16 group candidate](../../../../benchmarks/baselines/rocm_folded_panel_group_20261002/README.md).


## ROCM-FOLDED-GRAPH-WINDOWS-2026-10-02: checked package timing

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-GRAPH-WINDOWS-2026-10-02.
Not applicable: this is a benchmark-only gfx1201 HIP graph adapter using
existing package descriptors. x86 runtime/IR/ABI are unchanged and have
no exact-device parity claim from RX 9070 XT timings.
Evidence: benchmarks/baselines/rocm_folded_graph_windows_20261002/README.md.


## ROCM-FOLDED-READ-BARRIER-2026-10-02: measured rejection

Owner ROCM-MXFP4-W4A8-1; sync ROCM-FOLDED-READ-BARRIER-2026-10-02.
Not applicable: the candidate changed only the gfx1201 folded native producer
and was removed. No x86 IR/ABI/runtime change or execution proof follows.
Evidence: benchmarks/baselines/rocm_folded_read_barrier_20261002/README.md.


## NVIDIA-W1.1-CANONICAL-TENSOR-REPLAY-2026-10-02: producer migration

Owner W1.1; sync NVIDIA-W1.1-CANONICAL-TENSOR-REPLAY-2026-10-02.
Not applicable: recovery is guarded by explicit SM120 target/architecture
and runs only in the NVIDIA Tile entry. No x86 op/dtype/Schedule/ABI or
runtime implementation changes. Its architecture-owned pipelines and device
obligations remain open; RTX 5070 evidence does not establish sibling parity.
Evidence: benchmarks/baselines/nvidia_sm120_canonical_tensor_replay_20261002/README.md.


## NVIDIA-W1.1-REGISTERED-TENSOR-2026-10-02: complete contraction boundary

Owner W1.1; sync NVIDIA-W1.1-REGISTERED-TENSOR-2026-10-02.
Follow-up required: shared Graph-to-Schedule now refuses isolated canonical K-step scheduling rather than discarding its enclosing accumulator/epilogue. x86 needs an architecture-owned whole-function recovery or scheduled producer before admitting such generic tensor loops. No sibling pipeline, physical schedule or device parity is inferred from RTX 5070 evidence.
Evidence: benchmarks/baselines/nvidia_sm120_registered_tensor_pipeline_20261002/README.md.


## NVIDIA-JIT-ATTENTION-VJP-2026-10-02: frontend reverse integration

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1; sync NVIDIA-JIT-ATTENTION-VJP-2026-10-02.
Follow-up required: shared flash_attn Graph inference now preserves query axes with V's independent value width, and eager grouped-query/dtype semantics agree with that contract. Native AD checkpoint export also retains selected/reordered cotangent lineage. No x86 native compiler/runtime parity follows; verify independent Dv and grouped-query envelopes on its own device before admitting them. The new JIT VJP package API is SM120-only.
Evidence: benchmarks/baselines/nvidia_jit_attention_vjp_20261002/README.md.


## NVIDIA-ATTENTION-BIAS-GRADIENT-2026-10-02: optional checkpoint bias gradient foundation

Owner E2E-REAL-6 / AD-HIGHER-1; sync NVIDIA-ATTENTION-BIAS-GRADIENT-2026-10-02.
Follow-up required: the shared internal checkpoint dialect permits an optional
exact-shaped f32 bias-gradient result. Native Schedule admission remains
nvidia_sm120-only; x86 has no corresponding native checkpoint lowering,
runtime ABI or exact-device bias-gradient proof. No NVIDIA schedule or
device evidence transfers to this backend.

The NVIDIA follow-up proves its checked eleven-buffer ABI on RTX 5070 only;
x86 has no corresponding runtime admission or exact-device proof.

Evidence: [checked bias-gradient packet](../../../../benchmarks/baselines/nvidia_checkpoint_bias_gradient_20261002/README.md).

The shared native reverse rule now admits exact-shaped static f32 score bias
and retains its fourth gradient. x86 requires its own native checkpoint
consumer and exact-device AD parity; RTX 5070 ownership/numerics do not
establish those consumers. Broadcast bias and bias JVP remain separate.

Evidence: [public JIT bias VJP packet](../../../../benchmarks/baselines/nvidia_jit_attention_bias_vjp_20261002/README.md).


## NVIDIA-ATTENTION-ARGUMENT-ORDER-2026-10-02: native frontend role mapping

Owner E2E-REAL-6 / AD-HIGHER-1; sync NVIDIA-ATTENTION-ARGUMENT-ORDER-2026-10-02.
Follow-up required: native AD export and shared Schedule contracts now retain
a checked frontend argument permutation. x86 needs an architecture-owned
checkpoint consumer and exact-device frontend/gradient-order parity; no
NVIDIA image, physical schedule or numerical proof transfers. This does not
admit a x86 native attention checkpoint route.

Evidence: [argument-order packet](../../../../benchmarks/baselines/nvidia_attention_argument_order_20261002/README.md).


## ROCM-MXFP8-K64-2026-10-06: native staging candidate

Owner ROCM-FP8-BLOCKSCALE-1; sync ROCM-MXFP8-K64-2026-10-06.
Not applicable to x86 physical lowering: this gfx1201 bounded selector uses RDNA4 FP8 WMMA and ROCm LDS. Shared semantic scale/ABI interfaces are unchanged; no sibling physical proof is claimed.

Evidence: [K64 candidate packet](../../../../benchmarks/baselines/rocm_mxfp8_k64_20261006/README.md).


## NVIDIA-W11-OPERAND-LINEAGE-2026-10-06

Owner W1.1; sibling FRONTEND-IR-MEDIUM-1.
Not applicable to x86 physical lowering: recovery is gated to SM120 and package role projection to nvidia_sm120. Existing sibling input validation and physical routes are retained; no NVIDIA proof transfers.

[Evidence](../../../../benchmarks/baselines/nvidia_operand_lineage_20261006/README.md).


## NVIDIA-W11-PUBLIC-PACKAGE-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-W11-PUBLIC-PACKAGE-2026-10-06.
Not applicable to physical execution: x86 does not enter the SM120 static matmul branch or row-major RHS Schedule envelope. Existing native CPU routing is unchanged; no CPU execution or performance proof is claimed.

[Evidence](../../../../benchmarks/baselines/nvidia_operand_lineage_20261006/README.md).


## NVIDIA-PREPARED-MATMUL-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-PREPARED-MATMUL-2026-10-06.
Not applicable to physical execution: native CPU image/function lifetime and SIMD storage are separate. Shared JIT cache hooks are explicitly SM120-only and retain call-time constraint/stochastic checks; sibling target routing is unchanged. Native/ABI/registry host regressions pass, with no x86 exact-device or performance claim. A corresponding backend-specific owner remains follow-up required if repeat host binding is measured there.

[Evidence](../../../../benchmarks/baselines/nvidia_prepared_matmul_20261006/README.md).

## NVIDIA-LHS-RHS-LAYOUT-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-LHS-RHS-LAYOUT-2026-10-06.
The frontend records compact RHS storage facts on a copied semantic Graph.
Native Schedule/Tile remains the physical recipe authority. The named static
RMSNorm/LayerNorm/softmax producer edge now preserves row/column RHS bindings,
ABI identity, epilogue and portable replay rather than forcing column storage.
Follow-up required for backend-owned producer/layout consumers and exact-device parity on x86. This SM120 native row-RHS recipe and CUDA lifetime evidence do not prove sibling physical execution.
General producer graphs, dynamic row-RHS, A layouts, composed AD and
resident/asynchronous native ownership remain open. No new dtype/op/pass or
physical strategy promotion is claimed.
Evidence: benchmarks/baselines/nvidia_lhs_rhs_layout_20261006/README.md

## NVIDIA-PREPARED-LHS-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-PREPARED-LHS-2026-10-06.
Shared contracts: native two-package ownership, one-time producer attachment,
context-shared pinned/device staging, failure retirement, public close/rebind,
and truthful ordered-product CompileReport fingerprints.
Native Graph/Schedule/Tile/Target/LLVM component images remain authoritative.
Follow-up required for x86-owned native product lifetimes and exact-device parity. Shared close_native_storage and CompileReport product fingerprints are assessed; existing routes are retained. CUDA pinned staging, modules and stream order do not prove sibling physical execution.
General composition/AD, dynamic layouts, asynchronous/resident ownership,
wider formats and common portable native ownership remain open.
No physical kernel/dtype strategy is promoted.
Evidence: benchmarks/baselines/nvidia_prepared_lhs_20261006/README.md

## NVIDIA-PORTABLE-LHS-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-PORTABLE-LHS-2026-10-06.
Shared contracts: type-strict portable admission witnesses, parent Graph/ABI
guards, bounded per-context native replay ownership, serialized invocation/
retirement and pre-lock fork refusal. Native component images remain authoritative.
Follow-up required for x86-owned product lifetimes and exact-device parity. CUDA context identities, pinned staging and module ownership provide no sibling physical proof; existing target routes remain gated.
General composition/AD, dynamic layouts, asynchronous/resident ownership and
wider formats remain open. No kernel or dtype strategy is promoted.
Evidence: benchmarks/baselines/nvidia_portable_lhs_owner_20261006/README.md

## NVIDIA-DYNAMIC-LHS-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-DYNAMIC-LHS-2026-10-06.
Shared contracts: copied full dynamic Graph certificates, explicit traced
capacities, frontend epilogue role mapping, portable identity admission and
pre-allocation bound guards. Native Graph/Schedule/Tile/Target/LLVM packages
remain execution authority. Producer images are capacity specializations;
the consumer retains its existing checked dynamic strided ABI.
Follow-up required for x86-owned bounded producer/consumer certificates and exact-device parity. The shared projection uses existing semantic Graph types; the changed physical Schedule storage gate is explicitly SM120-only. No CUDA image, dynamic stride ABI or timing proof transfers.
Ordinary JIT bounded-shape selection, dynamic row-RHS/native prepared owners,
general composed AD, asynchronous ownership and wider formats remain open.
Evidence: benchmarks/baselines/nvidia_dynamic_lhs_frontend_20261006/README.md

## NVIDIA-DYNAMIC-LHS-OWNER-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1; sync NVIDIA-DYNAMIC-LHS-OWNER-2026-10-06.
Shared contracts: immutable bounded/exact axes, dynamic native frame projection,
private C-ABI parameter validation, synchronous grow-only scratch leasing and
portable typed/context ownership. Existing native component images and runtime
launch descriptor ABIs remain authoritative.
Follow-up required for x86-owned native bounded-frame lifetime and exact-device parity. Shared host binding/certificate projections are assessed; physical CUDA parameter reflection, stream/pinned staging and per-frame leading dimensions do not prove sibling execution.
Ordinary JIT bounded selection, dynamic row-RHS, general composition/AD,
asynchronous/resident owners and wider formats remain open.
Evidence: benchmarks/baselines/nvidia_dynamic_lhs_owner_20261006/README.md

## ROCM-MXFP8-LONG-K-2026-10-06 — native selector trial

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6. Native Schedule selection carries existing K32 scale semantics into an LDS K64 recipe within the measured occupancy envelope.

Not applicable to x86 physical execution: the recipe gate is gfx1201 E4M3/E8M0-only. No sibling schedule or exact-device evidence is transferred. Shared Graph, ABI, dtype and operation contracts are unchanged.

Evidence: benchmarks/baselines/rocm_mxfp8_long_k_20261006/README.md. WSL contract gates: 115 passed; registry/audit gates: 333 passed.

## NVIDIA-NVFP4-SHARED-TRANSPOSE-2026-10-06

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6. Native batch-aware shared-RHS transposed-A integration retains the existing ten-argument NVFP4 ABI, seals policy/dimensions in Schedule, and independently offsets A/scales/output while preserving shared B/scales.

Not applicable to x86 physical execution: batching is gated to the named SM120 NVFP4 profile. Shared frontend shape inference and Graph verification are assessed; no CUDA layout, batch schedule, ABI execution or device timing transfers.

Evidence: benchmarks/baselines/compiler_contract_revalidation_20261006/README.md. Registry/audit gates: 333 passed.

## Public independent-prefix primal/JVP integration

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1;
sync INDEPENDENT-SCALE-BATCH-2026-10-07. Public leading maps preserve independent
matrix/scale prefixes. The primal descriptor binds its actual native member
image and geometry. 487 focused WSL host checks pass.
Follow-up required for x86-owned independent-prefix scale primal/JVP execution and exact-device parity. The gfx1201 WMMA, HIP owner and event evidence do not prove sibling physical execution.
Transposed A, partial groups, general/dynamic/composed/storage AD, generic closure and publication remain open.
Evidence: benchmarks/baselines/rocm_public_independent_scaled_primal_20261007/README.md.

## Independent-prefix transposed-A — named profile proved

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1;
sync INDEPENDENT-SCALE-BATCH-2026-10-07. Native Schedule/Tile/Target orientation,
column-major A tile.view and serialized orientation now execute through public
leading maps. 855 focused host checks and 80 final native package/corruption
checks pass. The initial owning-device lane-address error was repaired and
the final compiler rerun; failed-build timings are not evidence.
Follow-up required for x86 independent scale primal/JVP execution and exact-device parity; the gfx1201 WMMA gather and HIP program provide no CPU proof.
Partial groups, dynamic/nonleading/composed/storage AD, optimized LDS A storage, generic closure, full-suite and publication remain open.
Evidence: benchmarks/baselines/rocm_independent_transposed_a_20261007/README.md.

## Independent-prefix partial K32 groups — named profile proved

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1;
sync INDEPENDENT-SCALE-BATCH-2026-10-07. Native Schedule/Tile/Target derives
ceiling scale counts and bounds the last WMMA group, preserving isolated
partial accumulation and static plane/image identities. Direct Tile JVP
admission was repaired and the final compiler rerun. 120 projection, 76 native
partial/corruption and 308 final registry/event/audit checks pass.
Follow-up required for x86 independent partial-group execution and exact-device parity; no gfx1201 WMMA gather, HIP image or timing proof transfers.
Scalar JIT, other group widths, LDS tails, general/dynamic/nonleading/composed/storage AD, generic closure, full-suite and publication remain open.
Evidence: benchmarks/baselines/rocm_independent_partial_groups_20261007/README.md.


## Typed primal single-image — named profiles proved
Owner FRONTEND-IR-MEDIUM-1 / ROCM-FP8-BLOCKSCALE-1;
sync TYPED-PRIMAL-SINGLE-IMAGE-2026-10-07. The descriptor and native owner now
bind the same actual Graph-derived image for scalar and coupled FP8/MXFP8.
388 focused host checks, 365 artifact/registry/audit checks and 309 exact
gfx1201 device regressions pass. Empty-cache packaging uses 7 rather than
11 subprocesses, median control/candidate ratio 1.759. Reused-cache median
ratio 0.901 retains remaining fingerprint/metadata overhead; no universal
performance or execution speedup is claimed. Scalar transposed-A/partial
groups, general AD/batching, full-suite and publication remain open.
Evidence: benchmarks/baselines/rocm_typed_primal_single_image_20261007/README.md.
Not applicable to this backend's image construction; independent-scale physical parity remains follow-up required.


## Scalar typed bounded planes — named profile proved
Owner FRONTEND-IR-MEDIUM-1 / ROCM-FP8-BLOCKSCALE-1;
sync SCALAR-SCALED-PLANE-2026-10-07. Native Schedule/export derives empty-prefix
physical planes while the rank-two semantic Graph remains unmodified.
95 matching native checks and 40 exact gfx1201 primal/JVP cases pass.
All 48 benchmark rows pass independent numerics, compiler-free changed-input
replay and stale-generation refusal; maximum error is 7.2621e-8.
Scalar transposed-A and partial K32 groups are now proved. Other widths/layouts,
dynamic/nonleading/composed/storage AD, generic closure and delivery remain open.
Evidence: benchmarks/baselines/rocm_scalar_scaled_plane_20261007/README.md.
Follow-up required for this backend's independent-scale execution; no gfx1201 physical evidence transfers.


## Scalar scale reverse — named profile proved
Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1;
sync SCALAR-SCALED-PLANE-2026-10-07. Scalar transposed A/B and ragged K4
scale reverse now have 12 exact gfx1201 role-order/changed-input checks and
four separate public/native timing profiles; maximum error is 3.43592e-8.
Matching existing SM120 NVFP4 regression passes 83 cases with two unsupported
skips. General composed/dynamic/nonleading/storage AD, sibling scale execution,
generic closure, fresh full-suite and publication remain open.
Evidence: benchmarks/baselines/rocm_scalar_scaled_plane_20261007/README.md.
Follow-up required for this backend's scalar scale reverse physical execution; SM120 NVFP4 regression is separate evidence.


## ROCm version-query metadata reuse — gfx1201 measured
Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6;
sync ROCM-VERSION-METADATA-2026-10-07. 49 host checks and 40 owning gfx1201
scalar regressions pass. 16 actual package A/B profiles preserve compiler/
toolchain fingerprints, reduce subprocesses from 7 to 5 and measure median
uncached/cached ratio 1.1205. This is package metadata work, not kernel speed.
gfx1151/other-family proof, broader integration, full-suite and delivery remain open.
Evidence: benchmarks/baselines/rocm_version_query_cache_20261007/README.md.
Not applicable to this backend's compiler/driver querying; only ROCm metadata reuse changes.


## Current five-slice native snapshot revalidation
Owner ROCM-NVFP4-INGEST-1 / W1.1 / E2E-REAL-6;
sync FIVE-SLICE-CURRENT-SNAPSHOT-2026-10-07. Matching compiler revalidation
passes 171 combined NVIDIA host/device tensor and saved-LSE attention tests.
gfx1201 ingest/public resident gates pass 47 cases; the missing native-image
library binding is repaired and the fresh-process compiler-free replay passes.
Original failure and repair receipts remain separate. Wider integration,
performance closure, full-suite and reviewable publication remain open.
Evidence: benchmarks/baselines/five_slice_current_snapshot_20261007/README.md.
No new owning Apple/x86 execution evidence; follow-up required.


## SM120 actual-Graph native partition — owning execution proof

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SM120-NATIVE-TENSOR-PROGRAM-2026-10-08.
Native outlining preserves the actual producer-to-matmul SSA edge, reordered
external roles and compiler-authored buffer capacities/read-write lifetimes.
The raw Schedule adapter does not reconstruct Python Graph operations.
32 host/device checks pass on RTX 5070 SM120, including 12 resident numerical
cases with Python Graph constructors forbidden after frontend serialization.
24 benchmark profiles cover RMSNorm/LayerNorm/last-axis softmax, FP16/BF16,
row/column-major RHS and small/larger static shapes. Independent float64
oracles round the producer result to its storage type before matmul.
Separate producer/consumer CUDA-event dispatch windows and end-to-end timings
are recorded; maximum output error is 0.00107674. No speedup or kernel-only claim.
Compiler SHA256: 08165455e4bf6a5babce1680cabf0fdabe006a767ace49ebce6ef12a6b9f620d.
Public JIT wiring, portable native witness validation, dynamic capacities,
broader composition/asynchronous lifetimes and focused PR delivery remain open.
Evidence: benchmarks/baselines/nvidia_native_tensor_partition_20261008/README.md.

Follow-up required: native producer partition and execution need CPU-owned evidence; SM120 schedules are architecture-specific.


## SM120 native whole-Graph public integration — owning proof

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SM120-NATIVE-TENSOR-PROGRAM-2026-10-08.
Static public JIT now packages the actual frontend Graph through native member
outlining and raw native Schedule/Tile artifacts. Prepared C++ execution reads
checked descriptor bindings without reconstructing a consumer Graph.
Portable v2 replay binds both member Graph digests and the native program digest
to its packages, validates buffer byte capacities/ownership/read-write lifetimes,
and uses no compiler subprocess or Python Graph constructor in the proved route.
The existing public/device/resident compatibility lane passes 155 checks;
the independent native/portable/audit/registry lane passes 358 checks, including
seven portable Graph/lifetime corruption cases refused before compiler/CUDA.
48 public JIT/replay benchmark profiles cover RMSNorm/LayerNorm/softmax,
FP16/BF16, both RHS storage orders, fused epilogues and two static shapes.
Each profile checks independent numerical results before and after timing;
producer/consumer event-dispatch and cold/warm/portable wall time are separate.
No performance promotion or kernel-only claim is made.
Bounded dynamic projection still uses the prior Python path. Native dynamic
integration, wider composition/asynchronous lifetimes and focused delivery
remain open. The raw-adapter snapshot remains historical evidence.
Evidence: benchmarks/baselines/nvidia_native_tensor_partition_20261008/README.md.

Follow-up required for CPU public producer parity; no x86 physical schedule transfer.


## SM120 native bounded whole-Graph projection — owning checks

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SM120-NATIVE-BOUNDED-TENSOR-PROGRAM-2026-10-08.
C++ MLIR outlining now projects bounded M/N/K from the actual frontend Graph;
the public bounded path no longer constructs replacement Python Graphs.
Original caller IR is preserved. Native v2 witnesses bind active shapes,
capacities, member Graphs and private buffer read/write lifetimes.
All seven nonempty dynamic-axis subsets are covered for RMSNorm/LayerNorm/
softmax and FP16/BF16, including compiler-free portable replay and stable
scratch ownership: 130 focused native/host checks pass on Super-Bear.
The wider device lane reports 291 passes and one legacy-name fixture failure.
After replacing that fixture's reconstructed Graph with actual descriptor
bindings, the entire prepared-owner file passes 100 checks. The static-kernel
dynamic-ABI refusal and numerical checks are retained.
Both RHS layouts complete 48 correctness-gated profiles each (96 total).
Maximum absolute output error is 0.015625. Warm public-call medians span
0.420867–0.837734 ms for column RHS and 0.411667–0.838203 ms for row RHS. Producer/consumer CUDA-event dispatch and
public wall timing are separate; no speedup or kernel-only claim is made.
Compiler SHA256:
65126f8c651e5ecc0473239e311e9e1e81a812b5a59b348b0b75d1c9d982e4b2.
Evidence: benchmarks/baselines/nvidia_native_bounded_tensor_partition_20261008/README.md.
Broader composition/asynchronous ownership, sibling owning-device proof,
broader performance evaluation and focused native publication remain open.

Follow-up required for CPU native producer capacity contracts; no NVIDIA physical schedule is transferred.


## Shared native compiler gfx1201 parity — 2026-10-08

Owner ROCM-NVFP4-INGEST-1 / W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SHARED-NATIVE-PROGRAM-PARITY-2026-10-08.
The latest Super-Bear-built LLVM/MLIR 23.1.1 compiler and matching layout
library were transferred with current source into a new Tajasaurus scratch
checkout, preserving the prior proof. Live hardware is RX 9070 XT/gfx1201,
UUID GPU-28d9e7efbf2ef716. Compiler SHA256:
65126f8c651e5ecc0473239e311e9e1e81a812b5a59b348b0b75d1c9d982e4b2.
Native whole-Graph partition plus public NVFP4 resident JIT checks pass:
27 passed, one timeout-plugin configuration warning. The first collection
attempt lacked a shared benchmark helper; the unchanged selection passes
after transferring that source dependency. No test was weakened or skipped.
Six JIT/portable profiles pass independent conversion/storage/folded float64
numerics before and after timing; maximum absolute output error 0.0.
Converter/storage/consumer event windows, graph-dispatch and cold/warm/portable
wall times are separate. No kernel speedup or selector promotion is claimed.
This checks gfx1201 NVFP4 parity after the shared native SM120 dynamic changes;
it does not establish ROCm dynamic producer capacity, wider layouts,
model-quality acceptance, general AD or complete five-slice closure.
Evidence: benchmarks/baselines/gfx1201_shared_native_revalidation_20261008/README.md.

Not applicable to CPU execution proof; native public CPU producer parity still requires its owning-device follow-up.


## Independent matrix/scale broadcast foundation — evidence reference

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync INDEPENDENT-SCALE-BATCH-2026-10-07.
benchmarks/baselines/scaled_independent_broadcast_foundation_20261007/README.md
records independent matrix/scale prefix and transpose oracle checks.
This is reference semantic conformance only. Production Graph verification,
four independent Schedule/Tile address maps, scale-gradient reductions and
owning-device ABI/numerical/timing proof remain required; generic batching
and transpose closure states remain unchanged.

Follow-up required: native CPU independent scale maps and scale-AD execution.


## Direct broadcast scaled frontend — owning gfx1201 integration

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1.
Sync DIRECT-SCALED-BROADCAST-2026-10-08.
Ordinary traced scaled_matmul with batching="broadcast" now infers its result
from all four right-aligned matrix/scale prefixes. Known incompatible or zero
extents are rejected; named packed physical contracts cannot be reinterpreted.
No replacement Python Graph, Tile constructor or numerical backend is added.
Native existing independent address maps consume the actual frontend Graph.
The named source prefixes (2,1), (3), (), (1,3) join to output (2,3).
FP8/MXFP8 primal plus FP32-scale JVP/VJP cover all four matrix transpose flags
at M=3,N=5,K=35 (ragged K32 groups). Scale adjoints reduce to each scale's own
prefix, including singleton and absent axes. Warm compiler-free calls pass.
Owning RX 9070 XT/gfx1201 lane: 16 passed; focused frontend/dtype/op/diagnostic/
pass gates: 988 passed. Sixteen benchmark profiles check independent float64
primal/JVP and finite-difference VJP before/after timing; maximum output error
1.01959069e-07. Public cold/warm wall and prepared HIP program-event windows
are separate. No isolated kernel speedup or default-selector promotion.
Compiler SHA256: 65126f8c651e5ecc0473239e311e9e1e81a812b5a59b348b0b75d1c9d982e4b2.
All recorder source hashes match the sealed source. Encoded scale byte
annotations retain their existing explicit planned/gated token.
Generic dynamic/composed batching, other group widths/storage types,
matrix derivatives and sibling owning-device proof remain open.
Evidence: benchmarks/baselines/gfx1201_direct_broadcast_scaled_20261008/README.md.
Recorder: benchmarks/rocm/benchmark_direct_broadcast_scaled.py.

Follow-up required: native CPU scaled-product independent maps and scale AD. Shape inference is shared; no CPU execution is claimed.


## Attention owner producer-stream ordering — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync ATTENTION-OWNED-STREAM-2026-10-08.
Saved-O/LSE capture and reverse now use a private CUDA stream with declared
producer event dependencies and private copies; synchronous returns remain.
114 unit/public VJP checks, 2 pending-producer device checks and 28 native JVP
checks pass on RTX 5070. Matched identical-package counterbalanced A/B reports
capture/backward/pair control-over-candidate medians 0.968099/0.938151/0.966780.
This is a wall-time regression, not a performance promotion; allocator/driver
attribution and tuning remain open. Synchronous allocation/free may still
introduce implicit synchronization. Generic dynamic/composed AD and
asynchronous ownership remain open.
Evidence: benchmarks/baselines/nvidia_attention_owned_stream_20261008/README.md.
Recorder: benchmarks/nvidia/benchmark_attention_owned_stream_ab.py.

Not applicable to CPU execution: this changes only the CUDA owner and does not alter CPU scheduling or ABI.


## Grouped attention producer dependencies — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync ATTENTION-GROUPED-STREAM-2026-10-08.
Capture, reverse seed and JVP direction groups now validate every tensor
and order each distinct CUDA producer stream once per call. No wait is
reused across calls. RTX 5070 affected lane: 146 passed, four existing fork
warnings. A biased copy-loop arity issue was repaired before the green rerun.
Matched per-buffer versus grouped-wait A/B is running; no speedup claim.
Evidence: benchmarks/baselines/nvidia_attention_grouped_stream_20261008/README.md.
Recorder: benchmarks/nvidia/benchmark_attention_owned_stream_ab.py.
Historical control: benchmarks/baselines/nvidia_attention_grouped_stream_20261008/per_buffer_control.py.

Not applicable to this backend's execution: CUDA-only dependency grouping. Its native dependency/lifetime contract requires independent owning-host proof.


### Grouped-wait matched A/B completion

ATTENTION-GROUPED-STREAM-2026-10-08 completed 96 correctness-gated profile
executions and 48 identical-package comparisons on RTX 5070.
Median per-buffer/grouped capture/backward/pair wall ratios:
1.011891 / 1.043463 / 1.026943. Grouping reduces host/runtime dependency work;
no isolated kernel gain or general performance promotion is established.
146 affected tests and 12 audit/recorder checks pass.
The earlier context-wide A/B remains a separate comparison; ratios across
the two runs are not multiplied or treated as proof of baseline recovery.
Evidence: benchmarks/baselines/nvidia_attention_grouped_stream_20261008/README.md.


## Independent matrix/scale batch-axis ownership — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / ROCM-FP8-BLOCKSCALE-1.
Sync SCALE-ONLY-BATCH-2026-10-08.
The ordinary traced native gfx1201 scaled product now has owning-device
proof when any one of A/B/lhs-scale/rhs-scale alone supplies prefix (2,3).
13 frontend/device checks and 12 correctness-gated primal/JVP/VJP benchmark
profiles pass; maximum absolute error 1.15684470559e-07. Shared scale adjoints
reduce unmapped axes and retain their own scale shapes. Warm calls forbid
compiler subprocesses. Public wall and native HIP program-event timings
are separate. Generic batching/transpose statuses remain incomplete.
Evidence: benchmarks/baselines/gfx1201_scale_only_batch_20261008/README.md.
Recorder: benchmarks/rocm/benchmark_scale_only_batch.py.

Follow-up required: native CPU independent scale batch maps and scale AD numerical execution.


## Immutable checked scaled-owner metadata — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync SCALED-OWNER-METADATA-2026-10-08.
Prepared HIP execution now reads immutable checked storage metadata rather
than mutable diagnostic program JSON. Diagnostic snapshots remain per-owner
and are parsed lazily; forged shapes/counts/outputs cannot alter execution.
25 host unit checks and 80 exact gfx1201 device checks pass.
Counterbalanced identical-native-package A/B completes 24 matched pairs:
control/candidate warm public wall ratio 0.979850675, approximately 2.1%
slower candidate. No performance promotion or isolated kernel gain.
Evidence: benchmarks/baselines/gfx1201_scaled_owner_metadata_20261008/README.md.
Recorder: benchmarks/rocm/benchmark_scaled_owner_metadata_ab.py.
Historical control: benchmarks/baselines/gfx1201_scaled_owner_metadata_20261008/owner_control.py.

Not applicable to this backend's execution: only the gfx1201 HIP scaled-owner adapter changed. Its own checked owner metadata/lifetime requires separate implementation and proof.


## Cached checked scaled storage dtype — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync SCALED-OWNER-DTYPE-2026-10-08.
Canonical NumPy binding dtypes are resolved once in the immutable checked
ABI; each call still checks dtype, shape, layout and byte capacity.
168 host and 80 owning gfx1201 checks pass. Nine-sample counterbalanced
A/B completes 24 matched pairs with identical native program/image/Graph:
control/candidate warm-wall median 1.031385388. This is about 3.1% lower
host-adapter wall time versus the prior metadata version, not kernel gain
or closure of general batching/AD or ROCm performance programs.
Evidence: benchmarks/baselines/gfx1201_scaled_owner_dtype_20261008/README.md.
Recorder: benchmarks/rocm/benchmark_scaled_owner_metadata_ab.py.
Historical control: benchmarks/baselines/gfx1201_scaled_owner_dtype_20261008/dtype_control.py.

Not applicable to physical execution: only the gfx1201 HIP adapter changed; no sibling ABI or schedule promotion.

## Native short-K dispatch experiment — 2026-10-08

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync GFX1201-NATIVE-SHORT-K-2026-10-08.
Evidence: benchmarks/baselines/gfx1201_native_short_k_dispatch_20261008/README.md.
New device coverage: tests/device/rocm/test_fp8_blockscale_w8a8.py.
Recorder: benchmarks/rocm/record_gfx1201_interleaved_compiler_formats.py.

Not applicable to x86 physical lowering: this transformation is restricted to the ROCm K128/fp32-scale projected register generator. Shared package ABI is unchanged. No sibling device or performance closure is claimed.

## Mixed nested scaled map integration — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync GFX1201-MIXED-NESTED-SCALED-2026-10-08.
Evidence: benchmarks/baselines/gfx1201_mixed_nested_scaled_20261008/README.md.
Fixtures: tests/unit/test_native_mixed_scaled_maps.py and
tests/device/rocm/test_mixed_nested_scaled_execution.py.
Recorder: benchmarks/rocm/benchmark_mixed_nested_scaled.py.

Follow-up required on x86: no mixed scaled-map physical execution proof exists. Shared frontend/dtype/op gates pass in WSL, but this does not establish x86 exact-device parity. Target admission remains unchanged.


## Static NVIDIA producer-chain integration — 2026-10-08

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SM120-NATIVE-PRODUCER-CHAIN-2026-10-08.

Shared program-schema changes require follow-up assessment. This SM120 physical chain does not establish x86 execution parity; existing target admission is unchanged.


### Static chain public entry and benchmark evidence

Sync SM120-NATIVE-PRODUCER-CHAIN-2026-10-08.
Evidence: benchmarks/baselines/nvidia_native_producer_chain_20261008/README.md.
Shared JIT evidence covers the exact NVIDIA chain; x86 physical execution parity remains follow-up required. No sibling target admission or schedule promotion.


### Dynamic-chain capacity investigation

Sync SM120-NATIVE-PRODUCER-CHAIN-2026-10-08.
Fourteen owning SM120 runtime capacity cases pass; compiler dynamic-chain admission remains gated pending compiler-generated manifest and ABI proof. This is NVIDIA runtime evidence only; x86 target support is unchanged.


### Static three-producer and epilogue proof

Sync SM120-NATIVE-PRODUCER-CHAIN-2026-10-08.
Evidence: benchmarks/baselines/nvidia_native_producer_chain_20261008/README.md.
Static three-producer and epilogue proof is SM120-specific; x86 physical parity is follow-up required. Shared certificate admission now rejects chain metadata lacking native member/lifetime proof.


## Prepared native attention staging — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync PREPARED-ATTENTION-STAGING-2026-10-08.
Evidence: benchmarks/baselines/nvidia_prepared_attention_staging_20261008/README.md.

Not applicable to x86 physical lowering: only CUDA prepared JVP/backward staging and stream retirement changed. No sibling ABI or numerical policy change, and no sibling execution/performance promotion.


## Widened gfx1201 short-K evaluation — 2026-10-08

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync GFX1201-SHORT-K-WIDE-2026-10-08.
Evidence: benchmarks/baselines/gfx1201_short_k_wide_four_format_20261008/README.md.

Not applicable to x86 physical lowering: this packet evaluates the earlier gfx1201 short-K compiler pair only. No shared ABI or selector change; no sibling performance claim.


## Isolated LDS short-K candidate — 2026-10-08

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync GFX1201-LDS-SHORT-K-2026-10-08.
Evidence: benchmarks/baselines/gfx1201_lds_short_k_candidate_20261008/README.md.

Not applicable to x86 physical lowering: this isolated gfx1201-only generator experiment changes no shared ABI, selector or primary source. No sibling performance claim.

Recorder schema adds actual loaded-HIP resource and compiler-source identities. This additive diagnostic evidence does not change this backend's execution ABI or establish physical parity.

K2048-only follow-on remains a gfx1201-only isolated generator experiment; no shared execution ABI or sibling admission changed. Its numerical/timing proof does not establish sibling parity.


## Public NVIDIA softmax alias integration — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Sync NVIDIA-PUBLIC-SOFTMAX-ALIAS-2026-10-08.
Evidence: benchmarks/baselines/nvidia_public_softmax_alias_20261008/README.md.

Not applicable to x86 physical admission: only SM120 alias Schedule/JIT binding and CUDA resident FP32 dispatch changed. Shared JIT allocation/signature branches are target-scoped; host regression is required, and no sibling exact-device parity or support expansion is claimed.

Public alias shared integration regression: 224 WSL checks pass, ten skips; final matching-runtime RTX 5070 lane passes 32 cases. Generated docs are regenerated. This host lane does not establish sibling physical parity.

## Aggregate validation and isolated native follow-up — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6 / W1.1.
Sync NVIDIA-NATIVE-OWNER-FOLLOWUP-2026-10-08.

Fresh aggregate WSL unit sweep completed: 23,208 passes, 7,532 skips,
874 deselections and four failures. Two failures are genuine scaled_matmul
batching/transpose closure obligations. The stale SM120 softmax-safe target
fixture is reconciled with its owning native/public proof; the standalone
dashboard is regenerated with its owning generator. Focused repair validation
passes 234 tests with 179 skips; no aggregate green claim.

An isolated RTX 5070 native staging candidate completes five alternating
fresh-process A/B windows over 18 identical-package profiles. Per-profile
control/candidate public-wall ratios range 2.169–2.353, median 2.270.
Resident event median ratio 0.997 is separate; no arithmetic kernel gain.
An isolated prepared macro-CTA owner candidate passes the original long BF16
norm/matmul numerical gates. Twelve producer/dtype/epilogue cases prove six
plain macro and six fused typed routes with changed-input and retained-output
checks. Broader owner regression: 171 passes and one control-reproduced
diagnostic drift; the diagnostic repair plus norm lane passes 11 tests.
Both native candidates remain outside authoritative source pending integration.
Scratch evidence: /home/angstorms/scratch/nvidia-softmax-staging-evidence-20261008/
and /home/angstorms/scratch/nvidia-macro-producer-candidate-20261008/.

Not applicable to CPU native allocation/launch geometry; shared frontend and AD parity remains follow-up required.

### Native owner follow-up integrated into authoritative source

NVIDIA-NATIVE-OWNER-FOLLOWUP-2026-10-08 now integrates the independently
proved native retained staging and static macro-CTA producer owner into the
working branch. A matching CMake runtime build succeeds; runtime SHA256:
ca860af9503bbb4733c64d3a1c51634de7f7f1e09a7e3ad7720c8c6f67c58d60.
A durable twelve-case owning producer test is added. Fresh combined device
and shared contract validation is running. The prior A/B is component-bound
pre-integration evidence, not a new combined-build speedup claim.
Evidence: benchmarks/baselines/nvidia_native_owner_integration_20261008/README.md.
Generic scaled_matmul batching/transpose closure and focused PR delivery remain
open. Dynamic multi-producer and asynchronous ownership admission are unchanged.

### Matching native-owner proof and long-chain characterization

NVIDIA-NATIVE-OWNER-FOLLOWUP-2026-10-08: the combined authoritative runtime
passes 448 owning RTX 5070 device checks and 397 shared contract/registry gates.
The extended producer recorder completes twelve numerical/timing profiles;
four K4096 column-major profiles select native macro consumers for two/three
producers in FP16/BF16. Maximum absolute error across all twelve: 1.48945e-5.
Separate stage CUDA events and prepared host wall are recorded; no A/B kernel
gain or general asynchronous/dynamic composition closure is claimed.
The initial benchmark upload layout mismatch is repaired by consuming the
descriptor layout, with its terminal failure log retained. Evidence:
benchmarks/baselines/nvidia_native_owner_integration_20261008/README.md.
Full generic scaled_matmul batching/transpose closure and PR delivery remain open.

## Isolated cooperative softmax compiler proof — 2026-10-08

Owner W1.1 / E2E-REAL-6.
Sync NVIDIA-COOPERATIVE-SOFTMAX-2026-10-08.

Long-chain stage measurements motivate an opt-in cooperative_128 native
softmax lowering. The isolated matching LLVM/MLIR compiler builds. Three
f16/bf16/f32 Tile fixtures pass verify-each and lower to shared-memory native
reductions; 54 barriers cover the two reductions and protected broadcasts.
Serial target output is byte-identical to the unchanged compiler. Invalid
schedule spelling is refused. This is compiler-only evidence: native launch,
Graph/Schedule policy hashing, Tile verifier/checked geometry registration,
public admission, nonfinite/ragged numerical proof and A/B timing are pending.
No public route or authoritative compiler is replaced by this experiment.
Evidence: benchmarks/baselines/nvidia_native_owner_integration_20261008/cooperative-softmax/README.md.

Not applicable to CPU physical schedules; no sibling execution or performance claim.

### Cooperative softmax native Schedule contract proof

NVIDIA-COOPERATIVE-SOFTMAX-2026-10-08 now has an isolated matching compiler
for explicit Graph policy, native Schedule hashing, checked Tile projection
and cooperative native lowering. FP16/BF16/FP32 policies have distinct serial
and cooperative hashes. Native Schedule replay is byte-identical; forged
Schedule policy and workgroup geometry are rejected. Default serial Graph,
Schedule and Tile boundaries are byte-identical to the unchanged primary.
Six actual ordinary/safe frontend traces yield identical cooperative Tile
without caller-owned Graph mutation. Forty isolated regression tests pass
with the project pytest configuration. The old blanket refusal fixture is
replaced in the candidate by positive hashed-policy and invalid/sibling
refusal checks; primary admission/tests remain unchanged.
Native runtime ABI/geometry, PTX packaging, owning numerical and timing proof,
automatic schedule selection and authoritative integration remain pending.
Evidence: benchmarks/baselines/nvidia_native_owner_integration_20261008/cooperative-softmax/README.md.

### NVIDIA cooperative softmax package proof sibling assessment

NVIDIA-COOPERATIVE-SOFTMAX-2026-10-08: not applicable to this backend's
physical launch policy; CPU physical schedules require separate owning-host evidence.
The explicit NVIDIA candidate has host/resident numerical and matched
timing proof. No sibling execution or performance claim is made.
Shared generic batching/transpose closure remains open.

### Integrated shared softmax contract sibling assessment

NVIDIA-COOPERATIVE-SOFTMAX-2026-10-08: follow-up required for matching
shared IR regression validation; explicit cooperative softmax is rejected on x86 targets.
Serial defaults remain unchanged. The NVIDIA-only physical policy is not
sibling device evidence. No sibling execution closure is claimed.

## Mapped composed scaled-product native integration — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Sync GFX1201-COMPOSED-SCALED-MAPS-2026-10-08.

72 owning gfx1201 numerical/lifetime cases pass ordinary compiled primal,
JVP and reverse AD with mixed inputs, two leading map axes, shared scales
and K256/K37. Nine complete native-program profiles preserve separate HIP
event and public host timing samples; no speedup claim or default change.
Ordinary primal now selects the registered ROCm family with exact gfx1201
metadata. Generic batching/transpose, nonleading/dynamic/storage derivatives
and arbitrary product-output broadcasting remain open.
Evidence: benchmarks/baselines/gfx1201_composed_scaled_maps_20261008/README.md.

Sibling assessment: Follow-up required: CPU native scaled product/sum maps and derivatives need owning CPU proof.

## LDS loop-only specialization and timing admission — 2026-10-08

Owner ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Sync GFX1201-LDS-LOOP-ONLY-2026-10-08.

An isolated uniform K2048 group-loop specialization shares prologue/epilogue
but raises M200 registers from 192 to 223. Eight owning gfx1201 tests and
sixteen four-format numerical profiles pass. Duration-admitted paired gains
of 1.6–1.8% are comparable to unchanged-image controls; no promotion.
The recorder now retains/retries entire paired series below its minimum
duration; three new and 21 affected host tests pass. Two final unchanged-image
rows exceed the 5% clock/event agreement band and remain diagnostic.
Evidence: benchmarks/baselines/gfx1201_lds_loop_only_20261008/README.md.

Sibling assessment: Native LDS recipe not applicable to x86. Follow-up required for minimum-duration and timer-agreement admission in CPU recorders; no physical parity claim.

## Explicit static asynchronous saved-LSE ownership — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-ATTENTION-ASYNC-OWNER-2026-10-08.

Compiler-owned VJP capture accepts explicit asynchronous execution on an owned
CUDA stream. Snapshot dependencies, retained sources, stream-ordered seed
release and registered-consumer completion protect saved O/LSE and gradients.
156 affected owning/host tests and eight strengthened serialized replay cases
pass on RTX 5070. Eight numerical timing arms preserve separate submission,
completed host and complete-owner CUDA event costs with identical kernel images.
No counterbalanced speedup claim or default change. Dynamic/composed attention,
automatic external-consumer lifetime tracking and broader AD remain open.
Evidence: benchmarks/baselines/nvidia_attention_async_owner_20261008/README.md.

Sibling assessment: Follow-up required: a CPU task/completion contract needs owning runtime proof. CUDA event/allocation APIs are not applicable.

## Bounded saved-LSE sequences — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-ATTENTION-BOUNDED-SEQUENCES-2026-10-08.

Not applicable to x86 physical lowering: the native checkpoint admission requires nvidia_sm120/sm_120. No sibling dynamic-attention execution or parity claim.
Native bounds are retained in verified Schedule identity. Raw owning-device image evidence does not establish checked public ABI closure.
Evidence: ../../compiler/FIVE_SLICE_STATUS_20261007.md.

## Checked bounded attention packages — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-ATTENTION-BOUNDED-PACKAGES-2026-10-08.

Not applicable to x86 physical execution: the new package admission is SM120-only, and the shared runtime check is restricted to saved-LSE NVIDIA ABI IDs. No sibling execution or timing parity is claimed.
See ../../compiler/FIVE_SLICE_STATUS_20261007.md and the owning evidence packet.

## Bounded public JIT native attention AD — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-ATTENTION-BOUNDED-JIT-2026-10-08.

Native paired AD now projects a frontend sequence-capacity request into
symbolic Graph/Schedule/Tile products, preserving fixed dimensions, named
argument roles, saved O/LSE and requested adjoints. The matching build,
70 focused host tests and eight owning RTX 5070 compiler-forbidden serialized
replay cases pass; six runtime shapes reuse each image pair. Eight numerical
timing arms record separate completed capture, backward host and whole-owner
CUDA event costs. Dynamic physical broadcast bias, dynamic JVP, arbitrary
composition, aggregate validation and focused publication remain open.
Evidence: benchmarks/baselines/nvidia_bounded_attention_jit_20261008/README.md.

Sibling assessment: Follow-up required: CPU-owned bounded checkpoint AD/package execution and physical-bias carriers need x86 numerical evidence. The SM120 projection does not imply CPU parity.

NVIDIA-ATTENTION-BOUNDED-JIT-2026-10-08 affected regression follow-up:
652 host WSL attention/ABI/native-AD/registry/lifecycle tests pass.
Six static test doubles now declare empty capacity bounds; saved generation
mismatch assertions remain intact. Initial failures are preserved in the
evidence packet. Aggregate/full-suite and publication gates remain open.

## Bounded physical broadcast-bias execution — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-ATTENTION-DYNAMIC-BIAS-2026-10-08.

Four actual physical bias extents now pass through native Tile/NVIDIA lowering
for symbolic query/key storage and physical bias-gradient reduction. Package
guards, residual allocations and checked launch scalars preserve the sealed
symbolic policy while resolving actual storage; malformed pitches fail before
CUDA loading. Matching native builds, 668 host WSL gates, sixteen native/
guard cases and twenty owning RTX 5070 public replay cases pass. Six runtime
shapes reuse each image pair with compiler recovery forbidden. Twenty
correctness-gated timing arms preserve separate host and whole-owner event
costs; no isolated kernel speedup or aggregate closure.
Dynamic JVP, arbitrary composition, wider dynamic axes, automatic external
consumer tracking and focused publication remain open.
Evidence: benchmarks/baselines/nvidia_dynamic_attention_bias_20261008/README.md.

Sibling assessment: Follow-up required: native CPU checkpoint consumers need physical-extent execution and x86 numerical parity. No CPU execution is inferred from SM120 proof.

NVIDIA-ATTENTION-DYNAMIC-BIAS-2026-10-08 final owning regression follow-up:
92 static tuple-AD/asynchronous/bounded-package RTX 5070 cases and eleven
final audit-document tests pass. Packet source/compiler/runtime fingerprints
match authoritative bytes. Full-suite generic closure and delivery remain open.


## Nested SM120 NVFP4 leading maps — 2026-10-08

Owner E2E-REAL-6. Sync NVIDIA-NVFP4-NESTED-MAPS-2026-10-08.

Follow-up required: CPU has no equivalent named logical NVFP4 leading-prefix package. The shared host wrapper preserves nested logical storage metadata; x86 capability remains gated and requires CPU-owned lowering/numerical proof.

## PR895 CI route repair — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1 / W1.1.
Sync PR895-CI-ROUTE-REPAIR-2026-10-08.
Not applicable to AVX-512 code generation or admission; shared CPU test routing is repaired.
Evidence: benchmarks/baselines/pr895_ci_route_repairs_20261008/README.md.
Generic scaled_matmul batching/transpose closure remains open; no coverage flag is promoted.

Matching-source x86-enabled full validation passes: 20,419 passed, 7,387 skipped, 874 deselected. Final drift gates pass 287 checks; generated-document checks pass. Historical build/fixture failures and repairs are recorded in benchmarks/baselines/rocm_linked_tool_identity_pr_20261007/README.md. Owning-device evidence remains architecture-specific.

## Frontend certificate numerical policy — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Sync FRONTEND-PARITY-NUMERIC-POLICY-2026-10-08.
Frontend differential reuse binds rtol and atol in addition to tensor
signature and permitted effects. Stricter requests must establish their own
structural/numerical certificate. This shared frontend guard changes no
x86 physical lowering, native image, ABI or execution capability.
Host numerical certificate tests are applicable; device performance is not
applicable to this certification-only correction. Generic scaled-matmul
batching/transpose and wider architecture-owned AD envelopes remain open.
Evidence: benchmarks/baselines/frontend_parity_numeric_policy_20261008/README.md.

## W1.1 current-head proof refresh — 2026-10-08

Owner W1.1 / E2E-REAL-6. Sync NVIDIA-W11-CURRENT-HEAD-2026-10-08.
Shared contracts changed: none; this refresh binds current source and tools.
147 RTX 5070 cases and 24 correctness-gated timing profiles pass.
Not applicable to CPU physical schedules or native CPU ABI; CUDA timing does not establish AVX-512 performance.
Evidence: benchmarks/baselines/nvidia_w11_current_head_20261008/README.md.

## ROCm image SDK CI provisioning — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. Sync ROCM-IMAGE-SDK-CI-2026-10-08.
Shared test infrastructure changed: required compiler-route installs verified
ROCm compiler/bitcode tools. No admission, ABI or physical selector changes.
345 host WSL tests pass without skips; the unchanged execution gate passes.
Not applicable to CPU physical schedules/runtime ABI: upstream LLVM/MLIR remains pinned to 23.1.1 and the ROCm SDK is isolated.
Evidence: benchmarks/baselines/rocm_image_sdk_ci_20261008/README.md.

## Shared attention sequence-capacity foundation — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1. Sync NVIDIA-BOUNDED-JVP-2026-10-08.
Semantic checkpoint verification and native Schedule projection now use one
IR-owned sequence-capacity resolver; the JVP contract uses the same policy.
Matching LLVM/MLIR 23.1.1 core/target builds and 574 host WSL regressions pass without skips.
Not applicable to CPU physical execution: the shared attention semantic verifier uses this resolver, while x86 packages do not consume the SM120 checkpoint/JVP ABI.
Foundation verification alone does not establish execution; the native evidence is recorded below. Generic scaled-matmul closure remains open.

## Bounded saved-LSE JVP native integration — 2026-10-08

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Sync NVIDIA-BOUNDED-JVP-2026-10-08.
Shared contracts: symbolic sequence AD, exact source-shaped inactive zeros,
schema-2 native tensor manifests and checked actual-size product launch grids.
574 host WSL regressions pass, zero skipped.
Not applicable to AVX-512 physical execution: the x86 backend does not consume this CUDA/HIP native-storage manifest or SM120 resident JVP image. Shared IR verification is covered; no CPU native execution or performance claim.
Kernel CUDA-event timing and capture/JVP/close host-wall timing are separate.
No generic scaled-matmul closure or default-route promotion.
Evidence: benchmarks/baselines/nvidia_bounded_jvp_graph_20261008/README.md.

## Native unary replay reuse — 2026-10-08

Owner E2E-REAL-6. Sync ROCM-NATIVE-REPLAY-CACHE-2026-10-08.
Not applicable: x86 retains its existing native pass cache.
Only successful native MLIR pass output is cached; artifact and descriptor
validation still run per call. Compiler, loaded-library, environment and full
IR and working-directory identity participate, with bounded entry/byte retention.
Evidence: benchmarks/baselines/gfx1151_native_replay_cache_20261008/README.md
and benchmarks/baselines/gfx1201_native_replay_cache_20261008/README.md.

## Matmul native replay reuse — 2026-10-08

Owner E2E-REAL-6. Sync ROCM-MATMUL-REPLAY-CACHE-2026-10-08.
Not applicable: this backend retains its existing native matmul replay path.
Only artifact.target == rocm enters the bounded ROCm cache; sibling physical
schedules and execution capabilities are unchanged.
Evidence: benchmarks/baselines/rocm_matmul_replay_cache_20261008/README.md.

ROCM-MATMUL-REPLAY-CACHE-2026-10-08 synchronized rerun: both gfx1151 and
gfx1201 retain numerical parity, equal images/fingerprints and three-to-one
replay subprocess counts after PR894 and explicit cwd identity. Owning tests
pass 23 gfx1151 / 22 gfx1201 (one unavailable NVIDIA-dialect skip).
Not applicable to x86 physical execution; no sibling performance claim.
Evidence: benchmarks/baselines/rocm_matmul_replay_cache_20261008/README.md.

## Native math Graph replay reuse — 2026-10-08

Owner E2E-REAL-6 / FRONTEND-IR-MEDIUM-1. Sync ROCM-MATH-REPLAY-2026-10-08.
Shared contract: bounded pure replay additionally admits Graph-to-Schedule;
MathRecipe retains per-call Graph/Schedule/Tile and descriptor validation.
68 host regressions and 19 owning cache tests per architecture pass.
Not applicable: CPU packaging retains its separate native compile cache. No AVX-512 ABI, selector or execution state is changed.
Evidence: benchmarks/baselines/rocm_math_replay_cache_20261008/README.md.

## Named scaled-batch frontend orientation — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Sync SCALED-BATCH-ORIENTATION-20261008.
Shared eager numerical contract accepts transposed LHS for shared-RHS,
shared-LHS and independent batches; 24 independent-oracle cases pass.
385 host WSL frontend/native Graph/registry checks pass without skips.
x86 physical lowering, admission and runtime ABI: not applicable to
this reference-only correction. Existing architecture-owned execution
envelopes remain unchanged; no new exact-device or timing evidence.
Generic batching and transpose AD closure remain follow-up required.
Evidence: benchmarks/baselines/scaled_batch_orientation_20261008/README.md.


## Native-owned movement graph replay — 2026-10-08

Owner E2E-REAL-6; sync ROCM-NATIVE-GRAPH-MOVEMENT-20261008.
The checked ROCm resident owner captures one/two actual compiler kernels and
retains graph/image/buffer/stream lifetimes through synchronous completion.
Python owns binding only. 325 host checks pass with seven hardware skips;
gfx1151 passes 25 owning/guard checks and gfx1201 passes 23, with no owning skips.
Seven paired timing windows per executed profile use identical images/allocations.
Paired paged-KV/softmax completed-call ratios are 0.864–0.954 on gfx1151 and
0.772–0.957 on gfx1201; single movement graphs regress. Direct remains default.
Graph whole-sequence and direct member event scopes remain distinct.
Not applicable: CPU movement execution has no HIP graph/module dependency. Existing CPU ABI and caching are unchanged; no new x86 execution claim.
Evidence: benchmarks/baselines/rocm_native_graph_movement_20261008/README.md.
Generic scaled-product closure and broader five-slice obligations remain open.

## Checked strided paged-KV execution — 2026-10-08

Owner E2E-REAL-6; synchronization key ROCM-STRIDED-PAGED-KV-20261008.
Static rank-4 f32 pages now execute with four positive whole-element strides
through public JIT, serialized Graph/Schedule/Tile/ROCm/LLVM packages and
checked prepared/resident native ownership. Page-table/output storage stays
compact. Backing-span/overflow, sealed pitch and writable/disjoint output
checks precede GPU access. Read-only self-aliasing input is numerically proved.
Native HIP graph replay captures the gather alone or its compact softmax
consumer. Shape/pitch values reuse the named strided image per architecture.

Matching LLVM/MLIR 23.1.1 tools were built on Super-Bear and installed unchanged
on the GPU hosts; native movement runtimes were freshly built on each device.
Final owning regressions: gfx1151 52 pass / 4 other-architecture skips;
gfx1201 48 pass / 6 other-architecture/family skips. Earlier focused host gate:
140 pass / 32 hardware skips; six-file mypy zero errors. These scopes are
separate. Seventeen packet source hashes match delivered bytes.
Seven rotating timing rounds per profile separate resident kernel events from
completed public JIT calls. Host calls remain approximately 2–3 ms; no physical
selector promotion or broad performance closure is claimed.
Evidence: benchmarks/baselines/rocm_strided_paged_kv_20261008/README.md.
Not applicable to the ROCm Target kernel/runtime. Follow-up required for
the shared compact gather-output shape/layout rule and any future x86
strided paged consumer. No new x86 physical execution parity is claimed.


## Native pinned movement staging — 2026-10-08

Owner E2E-REAL-6; synchronization ROCM-PINNED-MOVEMENT-STAGING-20261008.
Native private pinned scratch now accelerates completed host movement calls;
all borrowed source/index data is recopied, and completed output remains a
separate caller array. Default is best-effort pinned with native pageable
fallback after allocation failure. Explicit 0/1 controls select pageable/strict
pinned behavior. The 128 MiB retained budget counts host and device scratch;
shared math ownership and process/context cleanup remain checked.
Graph/Schedule/Tile/Target/LLVM images, descriptor ABI and physical schedules
are unchanged. Twenty source hashes and sixteen unchanged image digests are
verified. Seven rotating paired rounds per profile have compiler recovery
forbidden; public calls and resident kernel events remain separate scopes.
Native failure/binding gates pass seven host tests, including partial pinned
allocation fallback and free/completion quarantine. The controlled HIP graph
fixture now declares the required API surface and refuses graph execution;
physical graph proof remains architecture-specific.
Evidence: benchmarks/baselines/rocm_pinned_movement_staging_20261008/README.md.
Not applicable: this changes HIP-owned host scratch only. Native x86 codegen,
package/runtime ABI and host math are unchanged. The compiled HIP fault fixture
is host validation, not x86 backend execution or performance parity.

## Non-leading typed scaled maps — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1; synchronization
SCALED-MAP-AXIS-INTEGRATION-20261008.
Static gfx1201 typed FP8/MXFP8 maps now admit positive/negative input-axis
indices at each nested level, including mixed Cartesian policies. Frontend
projection preserves alias storage and scalar source bounds; original owners
remain independent. Native MLIR continues to own batched arithmetic and
scale differentiation. Reverse results undo singleton unbroadcast axes and
the original permutation instead of reshaping an adjoint into the wrong order.
Checked native host byte packing materializes positive-stride inputs before
the unchanged compact descriptor/program ABI. Backing ownership, overflow,
source/destination disjointness and capacity are checked before reads/writes.
Encoded E8M0 scale gradients and NVIDIA non-leading packed maps are not admitted.
Evidence: benchmarks/baselines/scaled_map_axes_20261008/README.md.
Generic batching/transpose closure remains open; registry states and zero-open
CI assertions are unchanged. Dynamic maps, nonzero output axes, wider storage
derivatives and sibling physical execution remain follow-up required.

Follow-up required for native CPU scaled-map execution/AD. Shared frontend axis bounds and NumPy backing facts are assessed, but the host C++ byte-packer fixture is not x86 compiler execution proof.

### Native scaled JVP frame follow-up (2026-10-08)

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1; synchronization
SCALED-MAP-AXIS-INTEGRATION-20261008; PR902.
Typed gfx1201 JVP binding retains checked positive-stride primal/seed views;
native C++ owns byte packing. Cold backing validation precedes numerical
certification. Row-block copies remove most of the measured 42% large-case
packing gap, but matched public calls remain 2.3–4.5% slower than the frozen
Python preparation control. Arithmetic stays in the same MLIR/native program.
Evidence: benchmarks/baselines/native_scaled_jvp_frame_20261008/README.md.
Generic scaled_matmul batching/transpose closure remains open.

Follow-up required for native CPU scaled-product execution/AD. WSL host packer fixtures validate byte movement and backing checks, not a CPU compiler route.

### Mapped result-axis foundation (2026-10-08)

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1;
synchronization MAP-RESULT-AXES-FOUNDATION-20261008, PR903 dependent on PR902.
Exact Graph permutation verification, ordinary-source axis normalization,
axis-ordered symbolic constraints/SSA propagation, inverse native AD and
static general-rank Linalg materialization are integrated.
Evidence: benchmarks/baselines/mapped_result_axes_foundation_20261008/README.md.

Native CPU JIT numerical primal, inverse adjoint and ordinary-source replay are validated on Threadripper3970X. This diagnostic Linalg/LLVM materialization gate does not prove a new Zen5 AVX512 package route or GPU parity.

## Native result permutation — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Sync MAP-RESULT-PERMUTATION-20261008.

Native scaled SSA export now admits a computed compact static f32 transpose.
Graph-to-Schedule seals shapes, permutation and source bindings;
Schedule-to-Tile verifies replay; Tile-to-ROCm emits native GPU load/store
arithmetic with the existing checked member ABI. Private producer and returned
permutation storage have distinct lifetime intervals. No Python numerical
backend or Python Tile constructor is introduced.

Owning gfx1201 RX 9070 XT: five ragged/partial-K shapes pass numerical checks,
serialized replay, changed-scale warm reuse, stale-generation rejection and
retained output checks. Captured native member profiling preserves results.
Three packets separate producer/movement device windows from ordinary program
events and upload/execute/readback time. Captured windows include device graph
dispatch, not instruction-counter time.
Evidence: benchmarks/baselines/native_result_permutation_20261008/README.md.

Public nonleading mapped-output JIT, inverse-cotangent program integration,
dynamic/strided results and generic batching closure remain open.

Follow-up required: scaled-program result-permutation member packaging. Existing CPU Graph/linalg transpose does not prove this GPU program contract.

## Public mapped result execution — 2026-10-08

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Sync MAPPED-RESULT-EXECUTION-20261008; dependent on PR904.

Public typed gfx1201 maps carry nonleading out_axes as a semantic Graph
transpose, including composition of nested output placements. Native verified
Graph/Schedule/Tile/GPU lowering and checked HIP ownership execute the result
movement. Independent FP8/MXFP8 primal and floating-scale JVP calls reuse the
same packages with changed values/seeds; frontend certificates are numerical
oracles, not execution backends.

605 focused map/registry gates pass. gfx1201 RX9070XT: 20 public numerical
cases pass, including shared/independent operands, negative output axes,
nested primal/JVP placement, native receipts and warm compiler exclusion.
Six correctness-gated profiles separate captured member device windows from
ordinary public-call latency. Existing SM120 attention JVP passes four cases.
Evidence: benchmarks/baselines/public_mapped_result_axes_20261008/README.md.

Nonleading reverse AD still needs native inverse-cotangent program integration.
Dynamic/strided result layouts, encoded-scale derivatives, storage derivatives,
wider NVFP4 maps and generic primitive closure remain open. No speedup or
default-route promotion is claimed.

Follow-up required: public scaled mapped-result packages and owning numerical proof. Existing CPU Graph/linalg transpose is a separate route.

## Native batched program readback — 2026-10-09

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Sync ROCM-BATCHED-PROGRAM-READBACK-20261009; dependent on PR909.

Additive checked HIP read_many validates all returned spans before enqueue,
stages copies privately, completes once and publishes outputs only on success.
Aggregate returned-output staging and input/output cache budget are counted in
native ownership. Python marshals arrays; numerical execution and lifetime
checks stay native. Existing single-read providers remain compatible.

gfx1201 RX9070XT: 598 public map/reverse, 16 forced-pinned mixed-map and 28
NVFP4/MXFP4 regression checks pass. 18 native-body host tests and 149 focused
ABI/binding/artifact gates pass. Nine rotating same-image A/B rounds improve
automatic multioutput read latency 22–30% and public latency 3–14%; these are
host transport gains. First pinned single-output control has 25% variance; a retained repeat
restores the primal ratio to 0.997 and reproduces multioutput gains, while
an unchanged single-gradient read control still varies by 10.5%. No kernel or default pinned-policy promotion.
Evidence: benchmarks/baselines/native_batched_read_20261009/README.md.
Generic scaled_matmul batching/transpose closure remains open.

Not applicable to this HIP transport ABI: CPU output ownership is unchanged. Native CPU scaled-program parity remains follow-up required.

## Native FP8 scale-adjoint recipe selection — 2026-10-09

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Sync ROCM-SCALE-ADJOINT-AUTO-20261009; dependent on PR910.

Exact gfx1201 profiling attributes the 7x19x256 two-gradient cost to the
RHS-scale member (~1.63 ms), not return ordering. Twelve seven-round
alternating serial/wave comparisons pass independent scale-gradient numerics
over short/ragged and longer static envelopes. The existing wave recipe
reduces ordinary two-gradient native events from ~1.94 to ~0.062 ms at
7x19x256 and ~0.159 to ~0.0195 ms at 3x5x37. These are program event windows,
separate from captured member graph windows and host transfer/public latency.

A new explicit auto request moves recipe choice into native Graph-to-Schedule.
It derives contribution span from actual scalar SSA, selects existing wave
geometry only for byte-coefficient scale gradients with at most 128 output
elements and outer contribution span >=4, and keeps serial for continuous f32
adjoints, narrow scale groups and larger output frames. Schedule/Tile hash
replay and checked member geometry remain authoritative. Serial remains the
default; no blanket format or architecture promotion is made.

Fresh matching compiler build succeeds. 25 native selector tests, 401
existing native export/lowering/map regressions, and 298 metadata/admission
checks pass. gfx1201: 76 public auto-policy and 48 FP8/MXFP8/NVFP4/MXFP4
regression checks pass. Twelve rotating three-arm profiles prove that auto
emits the explicit-wave images in the named cases, with ~0.062 ms versus
~1.94 ms serial at 7x19x256. These are native events, not public-call speedups.
Evidence: benchmarks/baselines/scaled_adjoint_auto_20261009/README.md.
Generic batching/transpose closure and the original five-slice goal remain open.

Not applicable to CPU physical recipes: the selector requires isolated gfx1201 scale-adjoint members. x86 vector reduction and output ABI are unchanged.

## Continuous native scaled-product integration — 2026-10-09

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Sync CONTINUOUS-SCALED-PRODUCT-20261009; dependent on PR911.

Native export retains the original semantic scaled product as its Graph witness
and expands only the isolated continuous f32 member into tensor/scf reductions.
Each original K group starts a fresh dot; its two scales apply before joining
the outer accumulator. Both logical matrix orientations and independently
broadcast operand prefixes remain compiler-owned. The product member uses an
explicit generated-product launch contract, without adjoint role annotations.
Existing native multilinear JVP terms share this product consumer.

Matching full LLVM/MLIR 23.1.1 compiler build passes. 44 native image/ABI
cases, 426 native adjoint/map/auto regressions and 307 drift gates pass.
gfx1201 proves 40 numerical/lifetime cases, including all four operand JVP
terms. Sixteen correctness-gated profiles separate compilation, ordinary
native program events and warm prepared update/invoke/read timings:
primal 0.00221–0.00448 ms native versus 0.336–0.589 ms warm;
paired JVP 0.02019–0.03096 ms native versus 0.513–0.741 ms warm.
These are characterization baselines, without a performance promotion.
Evidence: benchmarks/baselines/continuous_scaled_product_20261009/README.md.
Public frontend primal/JVP admission and generic primitive closure remain open.

Not applicable to this gfx1201 product expansion: CPU lowering does not consume the new isolated member. x86 physical primal/JVP proof remains separate.

## Public continuous scaled-product frontend integration — 2026-10-09

Owner E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.
Sync CONTINUOUS-SCALED-PRODUCT-20261009; dependent on PR911.

The textual frontend now admits ordinary continuous f32 scaled-product calls
and paired JVP through compiler-owned Graph/Schedule/Tile programs on gfx1201.
Ordinary calls on an AD-enabled owner project a separate primal Graph while
retaining the original AD request as provenance; the caller-owned Graph and
its numerical policies remain unchanged. Native MLIR owns the product and
derivative arithmetic. Python handles frontend intent, certificates and checked
host spans only.

Owning gfx1201: 504 public device cases pass, covering four logical matrix
orientations, all fifteen sharing masks, nested maps, mixed positive/negative
input axes, nonleading outputs and four continuous JVP roles. Warm changed
operands/seeds run with compiler subprocesses forbidden; retained outputs
remain unchanged. Sixteen source-bound public profiles pass before/after-round
numerical checks: primal 1.27–1.71 ms and paired JVP 1.79–2.53 ms warm public
latency. These include host preparation/upload/readback and are separate from
the native event packet; no speedup or default promotion is claimed.
Evidence: benchmarks/baselines/public_continuous_scaled_product_20261009/README.md.
Generic primitive batching/transpose closure, dynamic shapes and wider physical
routes remain follow-up required.

Not applicable to this exact gfx1201 admission. CPU product lowering remains unchanged; x86 primal/JVP physical proof remains separate.

## SM120-BOUNDED-PRODUCER-CHAIN-20261009

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Shared native export/replay and pass metadata are assessed. Not applicable to CPU physical schedules or ABI: the new native projection selects only nvidia_sm120/sm_120 roots. Native CPU producer-chain proof remains separate.
See ../nvidia/todo.md, bounded native producer chains, and
benchmarks/baselines/sm120_bounded_producer_chain_20261009/README.md.

## GFX1201-BOUNDED-NVFP4-ROWS-20261009

Owner ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1.
Shared native export, portable replay and JIT admission assessment: not applicable to x86 execution.
CPU lowering and ownership do not use HIP packed-consumer capacities.
The new active-row C ABI is HIP-specific; existing static v1 replay remains compatible.
No sibling physical schedule or exact-device evidence is transferred.
See ../rocm/todo.md, native bounded NVFP4 row capacity.


Bounded-ingest dispatch attribution update (GFX1201-BOUNDED-NVFP4-ROWS-20261009):
the packet schema adds optional captured-stage event windows alongside existing
direct fields. Not applicable to this backend's physical scheduling: these are
gfx1201 HIP image/node-count measurements, with no sibling execution claim.

Native leaf-readiness update (GFX1201-BOUNDED-NVFP4-ROWS-20261009):
not applicable to this backend's ownership. Separate converter/storage
readiness and intermediate receipts belong to the private HIP program;
no sibling numeric, dtype, scheduling or ABI support is inferred.

## CONTINUOUS-SCALED-MAPPED-SSA-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / LAYOUT-ALG-1.
Shared frontend projection preserves each computed SSA semantic shape, including
fully shared producers before late-mapped consumers. Native MLIR retains AD,
buffer lifetime, Schedule/Tile and numerical lowering ownership.
Sibling outcome: follow-up required for equivalent native mapped chains.
CPU scaled-program lowering does not consume this HIP allocation/lifetime ABI.
No physical schedule or exact-device evidence is transferred.
Evidence: benchmarks/baselines/gfx1201_continuous_mapped_ssa_20261009/README.md.

## NATIVE-SCALED-BROADCAST-SSA-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1 / E2E-REAL-6.
Active integration: explicit Broadcast Graph nodes preserve strict Add semantics
for shared/mapped intermediate sums. Native outlining materializes the carrier;
native reverse AD reduces the output seed over broadcast dimensions. A named
one-input serial_tensor_carrier Schedule/Tile/Target ABI is checked explicitly.
The existing four-input scaled-reduction algorithm retains its original checks.
Sibling outcome: follow-up required for owning native broadcast consumers.
The named carrier selects gfx1201 HIP structured kernels, so this backend has
no new physical schedule or execution evidence from this change.
Evidence: benchmarks/baselines/gfx1201_scaled_broadcast_ssa_20261009/README.md.

## SM120-TWO-SIDED-PRODUCER-DAG-20261009

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Native export follows both operand roots and actual topological producer order,
projects M/K and K/N capacities independently, and retains private scratch
first-write/last-read ownership. v5/v6 manifests explicitly distinguish this
DAG from existing v1-v4 linear LHS envelopes.
94 compiler/package checks passed, covering static/bounded fp16/bf16 frames,
both orders, all M/N/K bound combinations and forged SSA/lifetime records.
Named native runtime integration passes 146 exact RTX 5070 numerical/lifetime and legacy route checks.
Recorder: benchmarks/nvidia/record_two_sided_tensor_dag.py; evidence: benchmarks/baselines/sm120_two_sided_tensor_dag_20261009/README.md and sm120.json.
C++ owns both chains' intermediates; public JIT/portable replay preserve native members and bounded capacities.
Not applicable to x86 lowering: the exporter selects nvidia_sm120 exclusively. No CPU producer-DAG execution claim is made.

## SCALED-RESHAPE-CARRIER-20261009

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Native f32 reshape carriers preserve flat element order, byte equality and
actual SSA through continuous product primal/JVP/reverse packaging. Frontend
value-less computed reshape inference now uses its authored shape contract;
checked vector roots and native C++ packing retain allocation-span guards.
Shared frontend result-shape contract updated. Follow-up required for x86 compiled scaled-product reshape/AD carriers; native HIP byte packing is not an x86 execution route.
Evidence: benchmarks/baselines/gfx1201_scaled_reshape_20261009/README.md
and gfx1201.json; recorder benchmarks/rocm/record_scaled_reshape_carrier.py.
Generic scaled batching/transpose and dynamic shape closure remain open.

## NVFP4-MAGNITUDE-SEARCH-20261009

Owner ROCM-NVFP4-INGEST-1 / E2E-REAL-6.
Native candidate SSE scoring now uses magnitude units, preserving signed
output codes, strict midpoint ties, candidate tie order and sum32 reduction.
The attempted winner-code rematerialization was measured and rejected.
36 exact gfx1201 leaf/bounded-program cases pass, including every finite
positive E4M3 K16 scale pair; 351 native compiler/registry checks pass with
three owning-image skips. Paired packets retain all producer statistics
bitwise and compare final output against an independent oracle.
Not applicable to x86 physical lowering: this emitter selects
gfx1201 exclusively. CPU packing/conversion routes have independent vector
and numerical contracts; no sibling timing or capability claim.
Evidence: benchmarks/baselines/gfx1201_nvfp4_winner_code_ab_20261009/README.md.

## SM120-ORDERED-RESIDENT-ROOTS-20261009

Owner W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Two native CUDA ABI entry points accept borrowed resident roots and explicit
producer streams. C++ validates allocation ownership, capacity, shapes and
aliasing before inserting producer event/waits; private intermediates remain
native-owned through synchronous completion. Primitive CUDA array-interface
dtype metadata is authoritative. Graph/Schedule/Tile member semantics and
numerical policies are unchanged.
Evidence: benchmarks/baselines/sm120_ordered_resident_dag_20261009/README.md
and sm120.json; recorder benchmarks/nvidia/record_ordered_resident_tensor_dag.py.
Not applicable to x86 physical execution: the new ABI is CUDA-specific and
has no CPU launch path. Existing CPU roots and schedules are unchanged. Follow-up
required if shared frontend resident-root metadata is generalized to CPU buffers;
no x86 execution or performance claim is inferred from NVIDIA measurements.

## SM120-SOFTMAX-ROW-POLICY-20261009

Owner W1.1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Native Graph-to-Schedule selects cooperative_128 for SM120 softmax rows with
a compiled column extent of at least 256; shorter static rows remain serial.
Explicit Schedule requests remain authoritative. Python reads the resulting
Schedule policy and entry symbol; it makes no shape-dependent backend choice.
No operation, dtype, numerical policy, public ABI or pass registration is added.
Evidence: benchmarks/baselines/sm120_native_softmax_row_policy_20261009/README.md;
recorder benchmarks/nvidia/record_native_softmax_row_policy_ab.py.
Not applicable to CPU physical scheduling: the native selector is
explicitly SM120-only. Host compiler parity keeps x86 softmax policy serial.
No x86 numerical or performance result is transferred. Shared Schedule metadata
projection remains restricted to NVIDIA; CPU package/cache obligations are unchanged.

## ATTENTION-JVP-SCHEMA-RECONCILE-20261011

Owner FRONTEND-IR-MEDIUM-1 / AD-RESIDUAL-EVAL-1.
Not applicable to x86 execution: these schema IDs describe the SM120 attention JVP contract. Existing x86 target and runtime ABIs are unchanged; no device parity is inferred.

## HOST-AWARE-SKIPS-2026-10-11

Owner: none. No work item covers host-aware test skips, so this records the shared change under its own sync key (nearest family: the evidence-governance gates, GOV-ODS-CONSUMER-1). Shared change: `tests/conftest.py` now converts a failure to a skip when `tests/_support/backend_absence.py` matches a known backend-absent message **and** a probe of the running host confirms the dialect, pass or tool is missing; fixture setup is covered too. Two lit fixtures that mixed backends were split. A host that has the backend never skips: the message there stays a failure.

Not applicable to x86 execution: no x86 lane matches the hook's NVIDIA/ROCm patterns, and no x86 test changed. The x86 fixtures touched indirectly are unchanged: `layout_target_materializers.mlir` keeps its x86 materializer RUN, passing on the Mac and on The-Super-Bear (x86 RUN by hand). No AVX-512 execution evidence is claimed or affected.


## JIT-UNLOWERED-OP-2026-10-11

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Shared change: `@jit(target=<native>)` now raises `JIT_UNLOWERED_OP_NATIVE_TARGET` at decoration when the body calls a `tessera.ops` callable the AST Graph IR front end dropped (no `op_catalog` OpSpec, or a spelling it does not resolve). Before, the call left an empty `func.func` body, the effect joined to `top` so no tracer captured it, and `JitFn.__call__` returned eager numpy with `last_fallback_reason` None and no artifact. The dropped spellings ride on `GraphIRModule.frontend_unlowered_calls` so the refusal survives Graph IR cache hits; resolution is by object identity, so aliases count. No target and `target="cpu"` keep the eager reference path. Non-`tessera.ops` calls (numpy, user helpers) are out of scope and still fall back eagerly: recorded follow-up, not closed. Test: `tests/unit/test_jit_unlowered_op_native_target.py`.

x86: `target="x86"` refuses like every native target; `target="cpu"` (the reference lane) is unchanged. No AVX-512 execution evidence is claimed or affected.


## NVFP4-NATIVE-EXPAND-20261015

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1.

Not applicable to native x86 execution in this slice: shared frontend result inference and the eager oracle do not supply a compiled CPU producer. Capability remains unsupported; no CPU execution or timing evidence is transferred.


## NVFP4-PUBLIC-EXPAND-20261015

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1.

Not applicable to native x86 execution: no CPU package or byte-storage promotion is added. The shared JIT allocation change is guarded by the gfx1201 expansion ABI; x86 expansion remains unsupported and no CPU proof is inferred.

Evidence: benchmarks/baselines/gfx1201_nvfp4_public_expand_20261015/README.md.


## SM120-NATIVE-ROW-GRAPH-20261016

Owner: E2E-REAL-6 / AD-RESIDUAL-EVAL-1 / FRONTEND-IR-MEDIUM-1.

Not applicable to CPU execution: no CPU source, ABI or physical policy changes. CUDA experiment and SM120 public dispatch profiles transfer no CPU evidence.


## ROCM-NATIVE-SWIGLU-ACTIVATION-20261016

Owner: ROCM-NVFP4-INGEST-1 / E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.

Existing f32 binary_math SiLU semantics and ABI remain unchanged. The new narrow-storage exception requires a ROCm owner and cannot admit x86 half storage. Existing x86 lowering and sibling refusal tests require validation; no new AVX-512 device proof is claimed.

Shared frontend follow-through: same-shape/same-storage SiLU shape-only capture uses its existing catalog result contract instead of evaluating eager input arithmetic. Explicit numerical tracing remains available. This is frontend metadata parity only; owning physical proof is unchanged.

Native-owner follow-through: the existing FP32 C staging ABI is preserved; an additive explicit-output-width export supports the two checked matching-half SiLU descriptors. Shape-only frontend capture and JIT output allocation follow the descriptor. Not applicable to this backend's physical execution: output-width C staging is HIP-only and native math admission remains ROCm-owned. Shared registry/compiler gates pass; no sibling device proof or performance claim is added.

Review follow-through (PR962): SiLU shape-only capture is restricted to matching canonical FP16/BF16/FP32 storage, including concrete dtype metadata. Other concrete inputs retain the registered eager result promotion; abstract integer/mixed promotion requires concrete values. The new gfx1201 public selector, support predicate and portable package validator agree on ranks 1–3. No sibling dtype or execution promotion follows. Existing shared integer-ingress spelling gaps remain a separate frontend foundation follow-up.


## ROCM-NATIVE-GATE-UP-VIEWS-20261016

Owner: ROCM-NVFP4-INGEST-1 / FRONTEND-IR-MEDIUM-1 / LAYOUT-ALG-1 / E2E-REAL-6.
Synchronization key: ROCM-NATIVE-GATE-UP-VIEWS-20261016.

Shared contract: public `slice`/`dynamic_slice` preserve unit-stride Python
clipping, including negative coordinates and end offsets. Abstract tracing
uses canonical Graph shape inference; positional attributes use the existing
canonical binding table. Native Graph declarations verify rank, element type
and normalized extents with overflow-safe end arithmetic. Linear tangents
preserve the slice; the initial native transpose scatters into a static zero
source. Dynamic transpose remains follow-up required.

Follow-up required for native LLVM consumer admission of Graph slice SSA; no new AVX-512 package, physical schedule or exact-device evidence is claimed.

Concrete frontend follow-through: basic-index values retain the original
parent pitch without compaction for downstream non-native dtype inference.
This is frontend alias metadata, not a device buffer, schedule or new
physical execution claim. Native forward admission and authored derivative
proof contracts now register both existing slice spellings.

PR963 review follow-through: the AST emission and copied first-call
specialization boundaries persist eager-int-coerced slice coordinates before
serialization. Pure result inference and caller-owned Graph attributes remain
unchanged. This is shared frontend correctness; physical admission is unchanged.


## NATIVE-BINARY-PRODUCERS-20261020

Owner: W1.1 / FRONTEND-IR-MEDIUM-1 / E2E-REAL-6.
Synchronization key: NATIVE-BINARY-PRODUCERS-20261020.

Shared contract: a typed content-addressed `schedule.binary_kernel` and an
SM120-qualified stored-add Tile recipe preserve both producer operands,
including duplicate SSA references. Static compact rank-two FP16/BF16/FP32
buffers retain fresh allocation and checked lifetime. Native-frame v1 ABI and
public Graph add registration are unchanged. Explicit conflicting matmul layout
or FP64 accumulation requests cannot be silently normalized. See
`docs/spec/NATIVE_TENSOR_PROGRAM_PIPELINE.md` for the admitted envelope.

Not applicable to the new SM120 physical recipe: existing x86 elementwise storage and Target lowering retain their ownership. Shared internal Schedule registration does not admit an x86 package. Native x86 producer integration and exact-device proof remain follow-up required.


Review follow-through (NATIVE-BINARY-PRODUCERS-20261020): the existing native
frame v1 i64 scalar fields now preserve positive signed-64-bit values. Shape
axes, capacity and launch bounds remain independent. Production prepare and a
test-only observer share one pure C++ metadata planner; the shipped provider's
102 public exports and ABI layout remain unchanged. The observer TU lives in
tests, with a pinned absence from the public ABI inventory. The recorder gates
K <2^24 before hardware so its FP32 gamma-K oracle remains mathematically valid.
Not applicable to x86 physical ABI: the frame schema and native provider are NVIDIA-owned. LLVM CPU/AVX-512 ownership and ABI remain unchanged; the recorder oracle constraint adds no x86 support claim.

## JIT-DROPPED-CALL-EAGER-2026-10-23

> **Corrected 2026-10-24 (`JIT-DROPPED-CALL-GUARD-PLACEMENT-2026-10-24`):** the guard below ran *before* every native route, so a body whose only dropped call fed an attribute (`numeric_policy=nvfp4_expansion_policy()`) was sent to eager Python instead of its native route, which re-traces the live function. Device baselines caught it: 7 gfx1201 NVFP4 tests on Tajasarus and 36 sm_120 tests on The-Super-Bear. The guard now applies only to the lanes that execute the AST graph (CPU plan, Apple fast paths), after native routes decline.

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Closes the follow-up recorded under JIT-UNLOWERED-OP-2026-10-11, which turned out to be a wrong answer rather than an eager fallback: a body like `y = tessera.ops.relu(x); return np.exp(y)` emitted `relu` and a bare `return`, and the default lane (`jit_cpu_numpy`) and `apple_cpu` executed that graph, returning `relu(x)` with `last_fallback_reason` None. Shared change: `JitFn.__call__` now runs the original Python function whenever `GraphIRModule.frontend_unlowered_calls` is non-empty, records `FallbackReason.FRONTEND_UNLOWERED_CALL`, raises `TesseraNativeRequiredError` under `native_required=True`, and raises for a differentiation request (its derivative would omit the dropped calls). A control-flow `apple_gpu` body routed to the Phase-F tracer is exempt, since the tracer runs the body itself. The `tessera.ops` decoration refusal (`JIT_UNLOWERED_OP_NATIVE_TARGET`) is unchanged. Test: `tests/unit/test_jit_dropped_body_call_eager.py`.

x86: `target="x86"` bodies with a dropped non-`tessera.ops` call now run eagerly with the reason recorded instead of executing a truncated graph. No AVX-512 execution evidence is claimed or affected.

## GRAPH-IR-STRICT-VALIDATION-2026-10-24

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority / COMPILER-DEVEX-1). Shared change: `compile_graph_module` / `canonical_compile` `enable_tool_validation` now defaults **off**. The old default-on check ran the target's lowering pipeline over the non-canonical render (which `tessera-opt` cannot parse) with `--allow-unregistered-dialect`, recorded `status="failed"`, and nothing read the record (156 call sites already opted out). When set, it now parse-and-verifies the recorded Graph IR artifact with no pipeline and no unregistered escape, refuses an unspecialized module by `GRAPH_IR_UNRESOLVED_ELEMENT_TYPE` before the parser, and raises `GraphIRToolValidationError` on any failure, including no runnable `tessera-opt`. A scheduled route's own artifact text is validated as recorded. Gate: `tests/unit/test_graph_ir_parse_contract.py` (typed elementwise ops + foundation examples through the real `@jit` front end; ratcheted exemptions, currently undeclared catalog ops). Mac M1 Max measurement over the unit suite: 2,014 of 3,127 distinct modules parsed and verified, most of the rest symbolic by design.

x86: decoration no longer shells out to `tessera-opt`; no AVX-512 execution evidence is claimed or affected.

## CANONICAL-RENDER-FAILS-CLOSED-2026-10-24

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Shared change (gstoner/tessera#1007): `GraphIRModule.to_mlir(canonical=True)` -- the parser-bound Graph IR render every backend's native route feeds to `tessera-opt` -- now raises `GraphIRVerificationError` with `GRAPH_IR_UNRESOLVED_ELEMENT_TYPE` (Decision #21a) when any element type is unresolved (`tensor<*x?>`). Previously only the Apple value lane, strict driver validation and parametric recipes checked; every other parser-bound site would have surfaced the parser's "expected non-function type". The inspection render and function-level renders are unchanged. Renders that only hash or record a symbolic module opt out with `allow_unresolved=True` and a stated reason (gated by `tests/unit/test_graph_ir_unresolved_element_type.py`). Assessment method: every canonical render in `python/tessera` was traced to its module's origin; renders of modules traced from concrete call values are always resolved, and a parser-bound site that saw a symbolic module already failed in the parser, so for those only the error text changes. Evidence: Mac M1 Max full `tests/unit -m "not slow"`, no new failures versus main.

x86: assessed compatible by code read. The x86 MSA physical package opts out (lineage only); `native_x86_kernel.py` renders a parser-bound package module, unchanged for resolved modules. Exact-device evidence: none -- the Mac is arm64 and runs no x86 lane. Follow-up required: run the x86 native lanes on a Zen 5 host (Princess-Luna or Tajasarus).

## JIT-DROPPED-CALL-GUARD-PLACEMENT-2026-10-24

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Corrects JIT-DROPPED-CALL-EAGER-2026-10-23. `JitFn.__call__` now checks `frontend_unlowered_calls` immediately before the CPU-plan and Apple fast-path lanes, the only lanes that execute the AST-emitted graph, instead of at entry. Every native route ahead of them executes a module traced from the live function (or a program prepared from one) and reads the AST graph only for admission; a real numpy dataflow call fails tracing and the route declines, so it cannot be truncated. `native_required=True` and differentiation refusals moved with the guard. Regression test: `tests/unit/test_jit_dropped_body_call_eager.py::test_native_route_runs_before_the_dropped_call_guard` (fails on the earlier placement).

x86: the guard still covers the CPU plan; x86 native lanes were not re-run for this change (the Mac is arm64).

## JIT-STATEMENT-CALL-2026-11-23

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Extends JIT-DROPPED-CALL-EAGER-2026-10-23 to call statements. The AST front end (`_OpExtractor`) had no handler for an expression statement, so a call whose result is unused -- `log.append(x)`, `print(y)`, a user helper run for its effect -- vanished without being recorded in `frontend_unlowered_calls`. Every AST-executing lane then ran the body with the call silently skipped on every call; reproduced on the Mac on `target=None`, `cpu`, `apple_cpu` and `apple_gpu` (0 of 2 side effects ran). `_OpExtractor.visit_Expr` now records such a call as dropped, so the existing guard runs the original function with `FallbackReason.FRONTEND_UNLOWERED_CALL` (and `native_required=True` raises). Unchanged: a registered Graph op used as a statement, a docstring, and a constraint declaration (`tessera.require`, `tessera.constraint.*`, resolved by object identity in the function's scope, as the effect scan does). Tests: `tests/unit/test_jit_dropped_body_call_eager.py` (statement-call section). Evidence: Mac full `tests/unit/` sweep, 32,983 passed / 8,255 skipped / 3 failed; the 3 are the energy/Clifford/visual-complex round-trips, which need the EBM and Clifford dialects that sweep's build left off, and pass on a build with them on.

x86: the CPU-plan lane executes the AST graph and now runs the original function for such a body; no Zen 5 box was run (the change is frontend-only and host-independent).

## JIT-NATIVE-STATEMENT-EFFECT-2026-11-24

Owner: none (frontend; nearest family: E2E-REAL-6 frontend authority). Closes the follow-up JIT-STATEMENT-CALL-2026-11-23 left open on NVIDIA and ROCm. Native routes ran before the dropped-call guard and traced the live function, so a body with a call statement -- `log.append(x)`, a helper run for its effect -- had the statement run once while tracing, and the cached native program then skipped it on every warm call. Measured before the fix, 3 calls each: gfx1201 and gfx1151 ran the side effect 1 time, sm_120 ran it 4 times (once in the trace, then 3 times eagerly after the route declined). `effect_scan.CallScan` now reports `statement_calls`: unresolved calls the body (or a helper it scans through) runs as an expression statement. `JitFn._call_concrete` checks it before any native route; a non-empty list declines every route before tracing, and the existing guard runs the original function with `FallbackReason.FRONTEND_UNLOWERED_CALL` (`native_required=True` raises). Value calls (`np.float32(2.0)`, raw numpy whose result feeds the graph), registered Graph ops, constraint declarations and an uncalled nested def do not count, so the gate is not keyed on the effect lattice (raw numpy reads `top`, and gating on it would refuse native bodies that use numpy scalars -- the JIT-DROPPED-CALL-GUARD-PLACEMENT-2026-10-24 trap). Tests: `tests/unit/test_jit_dropped_body_call_eager.py` (JIT-NATIVE-STATEMENT-EFFECT section), `tests/device/{nvidia,rocm}/test_statement_effect_native_route.py`. Census (a plugin recording every gate fire): Mac full `tests/unit/` sweep, fires only in this change's own tests (551 passed / 361 skipped / 0 failed on the rerun of the files that first failed for want of a `tessera-opt` build in the fresh worktree); a static scan finds no `@jit` body in `tests/device/` with a call statement.

x86: the CPU-plan lane was fixed by JIT-STATEMENT-CALL-2026-11-23; this change only adds a decline ahead of native GPU routes. No Zen 5 box was run (frontend-only, host-independent).


## GFX1201-W8A8-SMALLGRID-64X32-20261025 — under-filled small-grid tiles split to 64x32

Owner: ROCM-FP8-BLOCKSCALE-1 / E2E-REAL-6.
Synchronization key: GFX1201-W8A8-SMALLGRID-64X32-20261025.

Not applicable to x86: gfx1201-only physical selector in the shared PM pass; no x86 selector, op or ABI changes and no result transfers.

Evidence: benchmarks/baselines/gfx1201_w8a8_smallgrid_64x32_20261025/README.md.

## SM120-SAVED-LSE-MIXED-STORAGE-20261025 — saved-LSE forward with K/V storage distinct from Q

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Synchronization key: SM120-SAVED-LSE-MIXED-STORAGE-20261025.

Not applicable to x86: the shared checkpoint resolver still refuses half or mixed storage outside the SM120 native contract (lit and unit tests cover the refusal); no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_saved_lse_mixed_storage_20261025/README.md; contract docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md.

## SM120-SAVED-LSE-FP8-KV-20261025 — saved-LSE forward with unscaled FP8 K/V

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Synchronization key: SM120-SAVED-LSE-FP8-KV-20261025.

Not applicable to x86: FP8 K/V is admitted only under the SM120 native contract; the shared `flash_attn` Graph render change is frontend-only, and no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_saved_lse_fp8_kv_20261025/README.md; contract docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md.

## SM120-SAVED-LSE-SCALED-FP8-KV-20261025 — scaled FP8 K/V via dequantize_scaled + fusion

Owner: E2E-REAL-6 / FRONTEND-IR-MEDIUM-1.
Synchronization key: SM120-SAVED-LSE-SCALED-FP8-KV-20261025.

Not applicable to x86: `tessera.dequantize_scaled` executes the eager reference off SM120 and its x86 capability is `unsupported`; shared registration only, no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_saved_lse_scaled_fp8_kv_20261025/README.md; contract docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md.

## SM120-SAVED-LSE-MIXED-BACKWARD-20261026 — mixed Q vs K/V saved-LSE reverse

Owner: E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Synchronization key: SM120-SAVED-LSE-MIXED-BACKWARD-20261026.

Not applicable to x86: shared AD-contract change only (opt-in, SM120-gated for non-f32 roles); no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_saved_lse_mixed_backward_20261026/README.md; contract docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md §"Mixed Q vs K/V storage (backward)".

## SM120-TYPED-REVERSE-ROW-PREPASS-20261026 — once-per-row correction for the typed reverse

Owner: E2E-REAL-6 / AD-RESIDUAL-EVAL-1.
Synchronization key: SM120-TYPED-REVERSE-ROW-PREPASS-20261026.

Not applicable to x86: shared verifier/AD-export relaxation is SM120-gated; no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_typed_reverse_row_prepass_20261026/README.md; contract docs/spec/SM120_SAVED_LSE_STORAGE_CONTRACT.md §"Typed reverse row correction".

## SM120-W11-FP8-RHS-20261026 — scaled FP8 RHS edge (W1.1)

Owner: E2E-REAL-6 / W1.1.
Synchronization key: SM120-W11-FP8-RHS-20261026.

Not applicable to x86: Graph op registration only (`quantize_scaled` unsupported on x86); no x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/sm120_fp8_rhs_edge_20261026/README.md; contract docs/spec/SM120_FP8_RHS_EDGE_CONTRACT.md.

## GFX1201-NVFP4-BOUNDED-MLP-20261027 — bounded-row seven-member quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-NVFP4-BOUNDED-MLP-20261027.

Not applicable to x86: the quantized MLP is admitted only for `rocm_gfx1201`, and the row frame is a HIP owner ABI. No x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/gfx1201_bounded_quantized_mlp_20261027/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-row v5 MLP".

## GFX1201-PUBLIC-QUANTIZED-ROW-BOUND-20261027 — public row-bound compile for the quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-PUBLIC-QUANTIZED-ROW-BOUND-20261027.

Not applicable to x86: the public row-bound compile admits only the `rocm_gfx1201` quantized MLP. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_public_quantized_mlp_row_bound_device.py; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Public row-bound compile".

## GFX1201-NVFP4-BOUND-TRACE-COPY-20261028 — NVFP4 row-bound request kept off the cached trace

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-NVFP4-BOUND-TRACE-COPY-20261028.

Not applicable to x86: `compile_native_nvfp4_program` admits only `rocm_gfx1201`.

Evidence: tests/unit/test_nvfp4_bound_trace_copy.py; tests/device/rocm/test_nvfp4_bounded_rows.py.

## GFX1201-PUBLIC-BOUNDED-CALL-TIMING-20261028 — public bounded quantized MLP call timing

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-PUBLIC-BOUNDED-CALL-TIMING-20261028.

Not applicable to x86: the measured call is the `rocm_gfx1201` quantized MLP only. No x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/gfx1201_public_bounded_call_20261028/README.md.

## GFX1201-PUBLIC-QUANTIZED-CALL-OVERHEAD-20261028 — retained bounded owner and memoized loc paths

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-PUBLIC-QUANTIZED-CALL-OVERHEAD-20261028.

Not applicable to x86: the retained owner serves only the `rocm_gfx1201` bounded quantized MLP. `graph_ir._loc_path` now memoizes path resolution, which changes no rendered `loc` text, so canonical Graph IR and its content hashes are unchanged for every target.

Evidence: benchmarks/baselines/gfx1201_public_quantized_call_overhead_20261028/README.md.

## GFX1201-PORTABLE-BOUNDED-QUANTIZED-RECORD-20261028 — portable record for the bounded quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-PORTABLE-BOUNDED-QUANTIZED-RECORD-20261028.

Not applicable to x86: the record admits only the `rocm_gfx1201` bounded quantized MLP. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_public_quantized_mlp_row_bound_device.py; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Portable bounded record".

## GFX1201-BOUNDED-QUANTIZED-K-20261028 — bounded K for the gfx1201 quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-BOUNDED-QUANTIZED-K-20261028.

Not applicable to x86: the v6 program, the runtime-K NVFP4 expansion image and the HIP shape frame are `rocm_gfx1201` only. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_public_quantized_mlp_k_bound_device.py; benchmarks/baselines/gfx1201_k_bounded_quantized_mlp_20261028/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-contraction v6 MLP".

## GFX1201-BOUNDED-QUANTIZED-N-20261029 — bounded N for the gfx1201 quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-BOUNDED-QUANTIZED-N-20261029.

Not applicable to x86: the v7 program, the runtime-N NVFP4 expansion image and the HIP axis frame are `rocm_gfx1201` only. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_public_quantized_mlp_n_bound_device.py; benchmarks/baselines/gfx1201_n_bounded_quantized_mlp_20261029/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-column v7 MLP".

## GFX1201-BOUNDED-QUANTIZED-H-20261029 — bounded H for the gfx1201 quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-BOUNDED-QUANTIZED-H-20261029.

Not applicable to x86: the v8 program, the multi-projection runtime-N NVFP4 expansion image, the runtime-width parent view and the four-variable HIP axis frame are `rocm_gfx1201` only. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_public_quantized_mlp_h_bound_device.py; benchmarks/baselines/gfx1201_h_bounded_quantized_mlp_20261029/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-hidden v8 MLP".

## GFX1201-BOUNDED-GLOBAL-PANEL-20261030 — global gate panel for large-capacity bounded quantized MLPs

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-BOUNDED-GLOBAL-PANEL-20261030.

Not applicable to x86: the staging request is read only by the gfx1201 W8A8 panel selector, for `rocm_gfx1201` bounded programs. No x86 selector, ABI or result changes.

Evidence: benchmarks/baselines/gfx1201_bounded_global_panel_20261030/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-hidden v8 MLP".

## GFX1201-BOUNDED-PER-M-PANEL-20261030 — per-extent product images for bounded quantized MLPs

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1201-BOUNDED-PER-M-PANEL-20261030.

Not applicable to x86: the per-extent product images, the `arbitrary-n` identity option and the variant owner ABI are `rocm_gfx1201` only. No x86 selector, ABI or result changes.

Evidence: tests/device/rocm/test_quantized_mlp_per_m_panels_device.py; benchmarks/baselines/gfx1201_bounded_per_m_panel_20261030/README.md; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"Bounded-hidden v8 MLP".

## GFX1151-QUANTIZED-MLP-20261030 — gfx1151 and the native quantized MLP

Owner: [ROCM-NVFP4-INGEST-1](../../compiler/INTEGRATED_COMPILER_PLAN.md#rocm-nvfp4-ingest-1).
Synchronization key: GFX1151-QUANTIZED-MLP-20261030.

Not applicable to x86: the software E4M3 encode is selected only for `gfx1151` (or forced on `gfx1201`) in the ROCm Target-to-ROCDL lowering, and the admitted members are ROCm gfx1151/gfx1201 kernels. No x86 selector, ABI or result changes.


Slice 3 (#1028) is not applicable to x86 either. The new `typed-directive` executable-pipeline option, the architecture-threaded quantized packagers and the composed-tail NVFP4 admission are ROCm-only. The frontend admission is a Graph-verifier exemption scoped to the quantized program on the exact `rocm_gfx1151` target; no capability row or dashboard changes. No x86 selector, ABI or result changes.
Slice 4 (gfx1151 promotion) is not applicable to x86: the promotion mirrors, the HIP owner's architecture argument and the new `rocm_gfx1151` execution-matrix rows are ROCm-only. No x86 selector, ABI or result changes.

Model-quality stage 1 (QWEN3-MLP-LAYER-QUALITY-20261101) is not applicable to x86: it scores the ROCm native quantized MLP on gfx1201 against FP64 references. The capture and reference scripts are host-free, but no x86 route consumes them, and no x86 selector, ABI or result changes.

Model-quality stage 2 (QWEN3-NATIVE-MLP-PERPLEXITY-20261101) is not applicable to x86: it substitutes the ROCm native quantized MLP into Qwen3-8B on gfx1201 and measures perplexity. The Torch driver and worker are not a x86 route, and no x86 selector, ABI or result changes.

Attention-backward NaN fix (ROCM-MATH-OCML-20261101) is not applicable to x86: it changes the ROCm executable pipeline's math lowering and ROCm native packaging only. No x86 selector, ABI or result changes.

Model-quality stage 2 gfx1151 and MXFP4 arms (QWEN3-NATIVE-MLP-PERPLEXITY-GFX1151-20261102, QWEN3-MXFP4-PERPLEXITY-20261102) are not applicable to x86: they run the ROCm native quantized MLP on gfx1151 and weight-only MXFP4 host references through the Qwen3-8B perplexity harness. No x86 selector, ABI or result changes.

Native MXFP4 MLP (ROCM-MXFP4-NATIVE-MLP-20261102) is not applicable to x86: it adds an MXFP4 source to the ROCm native FP4 weight expansion, static gfx1201 images only. No x86 selector, ABI or result changes.

Native MXFP4 MLP on gfx1151 (ROCM-MXFP4-NATIVE-MLP-GFX1151-20261102) is not applicable to x86: it runs the ROCm MXFP4 expansion on gfx1151 and makes the shared ROCm FP4 storage launcher check the image's own architecture. No x86 selector, ABI or result changes.
Evidence: tests/unit/test_gfx1151_quantized_scalar_members.py; tests/unit/test_gfx1151_quantized_program_packaging.py; contract docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md §"gfx1151".

sm_120 FP4 weight expansion (SM120-FP4-EXPAND-NATIVE-20261103) is not applicable to x86: it adds an `nvidia_sm120` lowering of `nvfp4_expand` (Tile contract, `LowerTileToNVIDIA`, PTX launcher). No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-gelu-2026-11-03`: sibling outcome — not applicable

Apple GPU static GELU moved onto the shared semantic `activation` family (Apple queue, same key). x86 GELU keeps its own `native_x86_kernel` elementwise contract; the semantic activation contract refuses `tessera.gelu` on x86 (tested). No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-cpu-2026-11-03`: sibling outcome — not applicable

Apple CPU static f32 matmul/gemm/softmax moved onto the shared scheduled matmul and semantic-kernel contracts (Apple queue, same key). Shared code touched: `PMPasses.cpp` (`getInferredMatmulSchedule`, `getSemanticKernelSchedule`), `scheduled_matmul._graph_contract` and `scheduled_kernel._graph_contract`. Each new branch is reached only by `tessera.target = "apple_cpu"` with `tessera.arch = "apple_silicon_cpu"`; the `tessera.gemm` alias is admitted on `apple_cpu` alone (tested refused on x86). The x86 Schedule digests and descriptors are unchanged. No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-cpu-factorizations-2026-11-04`: sibling outcome — not applicable

Apple CPU `batched_gemm`, `tri_solve`, `cholesky`, `cholesky_solve`, `lu`, `qr` and `svd` moved onto a new native Graph→Schedule→Tile contract, `NativeAppleCPUKernel.h` (Apple queue, same key). Shared code touched: `PMPasses.cpp` calls `scheduleNativeAppleCPUKernel` / `lowerNativeAppleCPUKernel`, which claim a module only when `tessera.target = "apple_cpu"` and `tessera.launch_bindings` are both present and return early only after claiming it; every other module reaches the existing Schedule/Tile code unchanged. The x86 claim (`NativeX86Kernel.h`, also keyed on launch bindings) requires `tessera.target = "x86"`, so the two never claim the same module; the new Python module reuses `native_x86_kernel.parse_contract` read-only. x86 `cholesky`/`tri_solve` keep their own contract. No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-gpu-domain-2026-11-04`: sibling outcome — not applicable

Apple GPU `ppo_policy_loss`, the four EBM value kernels and the Clifford geometric product moved onto a new native Graph→Schedule→Tile contract, `NativeAppleGPUDomain.h` (Apple queue, same key). Shared code touched: `PMPasses.cpp` calls `scheduleNativeAppleGPUDomain` / `lowerNativeAppleGPUDomain`, which claim a module only when `tessera.target = "apple_gpu"` and `tessera.launch_bindings` are both present and return early only after claiming it; every other module reaches the existing Schedule/Tile code unchanged. `TileToApple.cpp` (Apple backend only) gained a GPU `value` pass option; the `driver.py` change is in the `apple_gpu` option-resolution branch only. The x86 claim (`NativeX86Kernel.h`) requires `tessera.target = "x86"`, so the two never claim the same module; the new Python module reuses `native_x86_kernel._AttrParser` read-only. No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-gpu-linalg-2026-11-04`: sibling outcome — not applicable

Apple GPU `svd`, `cholesky`, `tri_solve` and `cholesky_solve` moved onto a new native Graph→Schedule→Tile contract, `NativeAppleGPUKernel.h` (Apple queue, same key). Shared code touched: `PMPasses.cpp` calls `scheduleNativeAppleGPUKernel` / `lowerNativeAppleGPUKernel`, which claim a module only when `tessera.target = "apple_gpu"` and `tessera.launch_bindings` are both present; every other module reaches the existing Schedule/Tile code unchanged. `TesseraOps.cpp` widens the `tessera.svd` and `tessera.cholesky_solve` Graph verifiers to admit a rank-3 batch (rank-2 behaviour unchanged; a backend that does not implement the batch must refuse it in its own contract, as the Apple CPU contract already does). The x86 claim (`NativeX86Kernel.h`) requires `tessera.target = "x86"`, so the two never claim the same module. No x86 selector, ABI or result changes.

## `E2E-REAL-6-apple-gpu-descriptors-2026-11-04`: sibling outcome — not applicable

Apple GPU `batched_gemm`, `transpose` and the dynamic `softmax`, `gelu`, `popcount`, `count_nonzero` and `top_k` moved onto a new native Graph→Schedule→Tile contract, `NativeAppleGPUDescriptor.h` (Apple queue, same key). Shared code touched: `PMPasses.cpp` calls `scheduleNativeAppleGPUDescriptor` / `lowerNativeAppleGPUDescriptor`, which claim a module only when `tessera.target = "apple_gpu"` and `tessera.launch_bindings` are both present; every other module reaches the existing Schedule/Tile code unchanged. `TesseraOps.td` now registers `tessera.count_nonzero` and `tessera.top_k` with verifiers; no x86 package route emits either op, so the change can only turn a former unregistered-op parse failure into verified IR. Device lanes on this backend were not re-run; no claim for it.

## `E2E-REAL-6F-apple-gpu-norm-packet-2026-11-05`: sibling outcome — not applicable

The Apple GPU normalization VJP gained an exact-device packet, and the `apple_gpu` branch of `runtime._physical_execution_attestation` now reads the live Metal GPU family instead of `sys.platform` (Apple queue, same key). No other target's attestation branch, certificate model or packet changed; device lanes on this backend were not re-run.

## `E2E-REAL-6F-effect-scan-2026-11-07`: sibling outcome — not applicable

`EffectLattice.infer` now scans call sites resolved by identity (`compiler/effect_scan.py`) instead of lowering the function through `_OpExtractor`. `@jit(deterministic=True)` refuses unresolved calls and host I/O at decoration, even with a `seed`. `_establish_tracer_authority` keeps an unresolved call at `top` instead of reading the AST body's effect. `copy` is registered `memory`. No target code changed. What changes for this backend is which programs reach the tracer-authored Graph IR, and so which native route they take. No x86 lowering, runtime or packet reads the changed paths beyond the shared frontend. The x86 unit lanes run inside the Mac A/B only as host-portable checks, and AVX-512 execution was not re-run. (PR #1055.)

## `E2E-REAL-6F-executed-plan-2026-11-08`: sibling outcome — parity validated on Princess-Luna (Zen 5, AVX-512)

When a `@jit` call establishes tracer authority, the CPU plan, the tessera_jit lane and the Apple CPU/GPU fast paths now execute the plan compiled from the traced module (`JitFn._traced_plan_for`, one compile per specialization) instead of the plan compiled at decoration from the AST module. Inputs bind positionally to the traced parameter names. Every other call restores the decoration plan, and `executed_plan_frontend` / `executed_plan_fallback_reason` record which ran. The `cpu` target's `native_cpu`, tessera_jit and numpy-plan lanes changed. Princess-Luna `tests/unit -m "not slow"` A/B, `main` cee6df023 against the branch at 7fc63d8b5, in the same worktree over the shared `build/`: 327 failed + 327 errors on both, with identical failing node IDs. The branch has +5 passes, all from the new test file. The Mac sweep is the host-portability check (no AVX-512).

## `E2E-REAL-6F-dropped-call-scan-2026-11-09`: sibling outcome — parity validated on Princess-Luna (Zen 5, AVX-512)

The native-target unlowered-op refusal reads the effect scan's resolved `tessera.ops` calls (invocation-aware) instead of the AST front end's dropped-call list, and the dropped-call guard applies only when the AST plan executes. The `cpu` target's lanes now run the traced plan for a tracer-authority body whose helper call the AST dropped, instead of the original function. Princess-Luna `tests/unit -m "not slow" -n 16` A/B against `main` b516894ed: identical failing IDs apart from the inventory test fixed in the follow-up commit and a timing-scaling test that passes alone on the fixed head. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-09--e2e-real-6f-the-unlowered-op-refusal-reads-the-effect-scan-and-the-dropped-call-guard-protects-only-the-ast-plan))


## `E2E-REAL-6F-lazy-ast-module-2026-11-10`: sibling outcome — not applicable (x86 keeps eager emission)

On the `cpu` reference target, `@jit` now defers the decoration-time AST Graph IR emission until something reads it, so a tracer-authority call never builds the module. The `x86` target keeps decoration-time emission, because target legality runs on the module. No x86 lane changed, so nothing was re-run on Princess-Luna or Tajasarus. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-10--e2e-real-6f-the-cpu-target-builds-the-ast-module-only-when-something-reads-it))

## `E2E-REAL-6F-native-lazy-legality-2026-11-10`: sibling outcome — parity validated on Princess-Luna

`@jit(target="x86")` defers the decoration-time AST Graph IR module when the op-level capability check over the effect scan admits the body; x86 has no NVFP4/scaled-quantization ops, so a body calling one still builds the module and is refused at decoration. A call still builds the module, because the x86 lane executes the AST plan. Princess-Luna's `tests/unit` failing node IDs match the merge base b3f55fc71. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-10--e2e-real-6f-native-targets-defer-the-ast-module-when-capability-admits-the-body))

## `E2E-REAL-6F-native-call-ast-free-2026-11-11`: sibling outcome — parity validated on Princess-Luna

An `@jit(target="x86")` call under tracer authority no longer builds the deferred AST Graph IR module. Correction to the 2026-11-10 note: the x86 lane does not execute the AST plan. The x86 decoration plan is `artifact_only`, so a call that no native route takes runs the original function, on main as well. `native_required=True` keeps the dropped-call refusal. Princess-Luna's `tests/unit` failing node IDs match main 58e85d43e. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-11--e2e-real-6f-a-native-target-tracer-authority-call-no-longer-builds-the-ast-module))

## `E2E-REAL-6F-apple-ast-deferral-2026-11-12`: sibling outcome — not applicable

Apple-target decorations only; no x86 path changed. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-12--e2e-real-6f-the-apple-targets-defer-the-ast-module-when-nothing-reads-it-at-decoration))

## `E2E-REAL-6F-ast-build-census-2026-11-18`: sibling outcome — not applicable

A measurement tool for what still builds the AST Graph IR module; no x86 path changed. It ran on the Mac only, so x86-device-gated tests that skip there are not in its counts. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-18--e2e-real-6f-a-committed-census-ranks-what-still-builds-the-ast-module))

## `E2E-REAL-6F-decoration-trace-legality-2026-11-18`: sibling outcome — not applicable

The decoration trace now verifies against `x86` legality; no x86 lowering or kernel path changed, and no x86 device lane was run. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-18--e2e-real-6f-the-decoration-trace-is-verified-against-its-own-target))

## `E2E-REAL-6F-decoration-cache-call-abi-2026-11-20`: sibling outcome — not applicable

A host-independent cache-key fix; no x86 lowering or kernel path changed, and no x86 device lane was run. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-20--e2e-real-6f-the-decoration-time-graph-ir-cache-keys-on-the-call-abi))

## `E2E-REAL-6F-conformance-traced-proof-2026-11-21`: sibling outcome — not applicable

The conformance dashboard now proves its IR rungs on the traced module; the dashboard output is unchanged and no x86 lowering or runtime path changed. Evidence is the Mac unit suite only. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-21--e2e-real-6f-the-conformance-matrix-proves-its-ir-rungs-on-the-traced-module))

## `E2E-REAL-6F-differentiation-deferral-2026-11-21`: sibling outcome — not applicable

Differentiation-request decorations now defer the AST module; no x86 lowering or kernel path changed, and no x86 device lane was run. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-21--e2e-real-6f-differentiation-requests-defer-the-ast-module))

## `E2E-REAL-6F-specialize-at-call-2026-11-22`: sibling outcome — not applicable

A read of an unannotated program's compiled form before a call now refuses (`JIT_UNSPECIALIZED_SIGNATURE`); no x86 lowering or kernel path changed. The Tajasarus unit lane, which includes the x86 tests, matches ba4d8b575. ([log](../../compiler/INTEGRATED_COMPILER_LOG.md#2026-11-22--e2e-real-6f-an-unannotated-program-compiles-for-a-concrete-call-and-reading-it-before-one-is-refused))

## `AR-DECODE-PROGRAM-1-S1a-2026-11-22`: sibling outcome — not applicable — no x86 lowering exists; the Schedule contract admits sm_120 only and refuses every other target by name. x86 belongs to slice S7. ([plan](../../compiler/AR_DECODE_PROGRAM_PLAN.md#4b-s1a--in-place-paged-kv-write-on-sm_120-2026-11-22))

## `MAC-HOST-HYGIENE-2026-11-22`: sibling outcome — not applicable (test infrastructure)

`tests/_support/backend_absence.py` now recognizes more "backend not built here" failures and converts them to skips:
- an unregistered NVIDIA/ROCm pass, whether passed as an option, named in a textual pipeline, or present in a failed command's argv;
- an unloaded `tessera_nvidia`/`tessera_rocm` dialect;
- a missing AMD clang or hipcc.

Each conversion requires a probe of the host to confirm the capability is absent. On a host that has the backend, the same message is still a failure, so this box's evidence is unchanged.

The `TESSERA_LLVM_BIN` reads in the device and unit tests now go through `tests._support.environment.require_llvm_bin()`, which skips with a reason instead of raising `KeyError`. Apple gaps found by the same audit are APPLE-NTBI-1..4 in the Apple todo.


## `APPLE-NTBI-1-attention-vjp-2026-11-22`: sibling outcome — parity validated on Zen 5 (Tajasarus)

The plugin's x86 branch was refactored with the Apple consumer; the identity values are unchanged. The x86 attention-VJP routing and plugin-binding suites ran on Tajasarus's AVX-512 build with identical failing node IDs at a213fa18e and 284765cf5. (Apple owner: `docs/audit/backend/apple/todo.md` APPLE-NTBI-1.)

## `AR-DECODE-PROGRAM-1-S1b-2026-11-22`: sibling outcome — not applicable — the x86 `tile.argreduce_kernel` producer (`NativeX86Kernel.h`) and its AVX-512 consumer are unchanged; the sm_120 producer adds `nan_mode`/`schedule` attributes only on its own Tile kernels. Note (code read, not run): `avx512_argreduce_f32.cpp`'s strict `v > best` never selects a NaN, so it does not implement NumPy's first-NaN rule that the sm_120 contract declares — record it if x86 joins the decode program in S7. ([plan](../../compiler/AR_DECODE_PROGRAM_PLAN.md#4c-s1b--row-argmaxargmin-on-sm_120-2026-11-22))

## `AR-DECODE-PROGRAM-1-S1c-2026-11-23`: sibling outcome — not applicable — the x86 `gather_f32` ABI contract (`NativeX86Kernel.h`, rank-1 source only) is unchanged; `schedule.embedding_gather` claims only `nvidia_sm120` modules, and a `cpu` module's gather passes through (lit `embedding_gather_schedule_tile.mlir`). A rank-2 embedding gather on x86 belongs to slice S7. ([plan](../../compiler/AR_DECODE_PROGRAM_PLAN.md#4d-s1c--embedding-row-gather-on-sm_120-2026-11-23))

## `APPLE-NTBI-2-relu-2026-11-24`: sibling outcome — not applicable — the apple7 f16 ReLU admission is target-gated; x86 ReLU lowering is unchanged. No x86 ABI or result changes.

## `APPLE-NTBI-2-add-2026-11-24`: sibling outcome — not applicable — the apple7 f16 add admission is target-gated; x86 add lowering is unchanged.

## `APPLE-NTBI-2-bf16-2026-11-25`: sibling outcome — not applicable — apple7-gated bf16 admission; the x86 bf16 matmul contract is unchanged.

## `APPLE-NTBI-2-norms-2026-11-25`: sibling outcome — not applicable — apple7-gated norm admission; the Zen 5 f32 unweighted norm contract is unchanged.

## `APPLE-NTBI-2-affine-norms-2026-11-25`: sibling outcome — not applicable — apple7-gated weighted-norm admission; the Zen 5 f32 unweighted norm contract is unchanged (its Tile consumer requires f32 storage, which no weighted apple7 norm carries).

## `APPLE-NTBI-2-cooperative-norms-2026-11-26`: sibling outcome — not applicable — apple7-only row-norm schedule; the Zen 5 f32 serial norm contract is unchanged (the simdgroup schedule is refused at f32).

## `AR-DECODE-PROGRAM-1-S2a-2026-12-16`: sibling outcome — not applicable — no x86 lowering exists for paged KV; the effectful program and frame v4 claim only `nvidia_sm120` modules. x86 belongs to slice S7. ([plan](../../compiler/AR_DECODE_PROGRAM_PLAN.md#4f-s2a--paged-kv-write--read-as-one-sm_120-native-program-2026-12-16))
