---
status: Normative
classification: Normative
last_updated: 2026-10-15
---

# Tessera Python API Specification
**Status:** Normative — grounded in `python/tessera/` Phase 1–3 implementation plus S-series standalone compiler updates
**Last updated:** July 23, 2026
**Authority:** This document specifies every public Python symbol in Tessera Phases 1–3. For naming disputes, `docs/CANONICAL_API.md` is the final arbiter. For compiler internals (pass pipeline, IR layers), see `docs/spec/COMPILER_REFERENCE.md`.

---

## Documentation refresh (2026-06-16)

Freshness pass aligned with the front-to-back optimizing-compiler closure:

- **CPU execution is now real codegen.** `@tessera.jit(target="cpu")` (and
  `target=None`) executes through the `tessera_jit` MLIR→LLVM JIT lane for the
  covered op set, with a numpy reference fallback otherwise. The `target`
  parameter row in §2.1 and the "Current CPU end-to-end path" subsection are
  updated; full lane contract in `docs/spec/COMPILER_REFERENCE.md` §2.3.
- **Namespace additions** (§1.1): `tessera.from_text` (textual-DSL compile),
  `tessera.compiler.support`, the `tessera.ga` / `tessera.ebm` math-IR surfaces,
  and the `JitFn.explain()` compiler-tour entry point.
- **`tessera.train`** (new §20) — the agent-native MoE training stack, now
  lazily bound at the top level (`import tessera; tessera.train.X`) and
  documented with its agent-native firewall and Phase-1 single-node status.

## Documentation refresh (2026-05-22)

The 2026-05-06 spec gap audit (`docs/audit/compiler/COMPILER_AUDIT.md`)
flagged the developer-tool surface as ahead of the prose in this spec.
Resolution as of 2026-05-22:

- **Debug surface** — Beyond §16 (Error Types), the public `tessera.debug`
  module now exports `DebugTrace`, `GraphTrace`, `summarize_tensor`,
  `debug_trace`, `trace_graph`, `export_graphviz`, `debug_value`,
  `debug_artifact`, `debug_barrier`, `replay_capture`, `replay_manifest`,
  `save_replay_manifest`, `check_grad`, and `check_determinism`. These
  are the canonical developer contracts; their normative source is
  `python/tessera/debug.py` (526 LOC) and the documented user-facing
  surface is `docs/guides/Tessera_Debugging_Tools_Guide.md`.
- **Profiling and autotuning** — `tessera.profiler` (wraps
  `tools/profiler/`) and `tessera.autotune` (wraps
  `compiler/autotune_v2.py`) are public; CLIs are `tessera-prof` and
  `tessera-autotune`. Their normative behaviour is locked by
  `tests/unit/test_cli_debug_profile_commands.py` and
  `tests/unit/test_profiling_autotuning_foundation.py`.
- **MLIR CLI** — `tessera-mlir` (entry: `python/tessera/cli/mlir.py`, 425
  LOC) emits metadata, diagnostics, Chrome trace JSON, GraphViz, and
  supports `--mode=compile_artifact --symbol=name` to inspect real JIT
  artifacts without launching tensors.
- **Translate CLI** — `tessera-translate` (entry:
  `python/tessera/cli/translate.py`) routes through `tessera.aot` (S14)
  for GGUF / SafeTensors export plus an `mlir` subcommand
  that pass-throughs to the C++ `tessera-translate-mlir` binary.
- **S-series surfaces (S2–S15)** — `tessera.rng`, `tessera.state`,
  `tessera.control`, `tessera.sharding`, `tessera.losses`,
  `tessera.optim`, `tessera.quantization`, `tessera.data`,
  `tessera.aot`, `tessera.custom`, `tessera.memory`, and `tessera.rl`
  (PPO/GRPO/CISPO) are all public, with normative contracts in their
  respective modules and primitive coverage tracked by the auto-generated
  `docs/audit/generated/support_table.md`. Do not duplicate counts here;
  treat the generated dashboard as the source of truth.

This refresh keeps the spec body authoritative for Phases 1–3 surfaces
and cross-links the additional Python surfaces above to their
implementation source rather than restating them in normative prose.
The 2026-05-22 sharding mock-mesh proofs (Sprints #17–#20) live in
`tests/unit/test_*_sharding_mock_mesh.py` and are the source of truth
for sharding-rule contract claims; they do not introduce new public
Python symbols beyond what is already specified here.

---

## Table of Contents

1. [Module Hierarchy](#1-module-hierarchy)
2. [Decorators](#2-decorators)
3. [Region Privileges](#3-region-privileges)
4. [Domain API](#4-domain-api)
5. [Distribution API](#5-distribution-api)
6. [Array API](#6-array-api)
7. [ShardSpec](#7-shardspec)
8. [Index Launch](#8-index-launch)
9. [Constraint API](#9-constraint-api)
10. [Effect System](#10-effect-system)
11. [GPU Target API](#11-gpu-target-api)
12. [FlashAttention Lowering Config](#12-flashattention-lowering-config)
13. [Operations Namespace](#13-operations-namespace)
14. [Tensor Annotations](#14-tensor-annotations)
15. [Dtype Annotations](#15-dtype-annotations)
16. [Error Types](#16-error-types)
17. [Testing Utilities](#17-testing-utilities)
18. [Speculative Decoding (DFlash)](#18-speculative-decoding-dflash)
19. [Production Model Graphs (DiffusionGemma)](#19-production-model-graphs-diffusiongemma)

---

## 1. Module Hierarchy

```
tessera/
├── __init__.py                   # top-level namespace (see §1.1)
├── core/
│   └── __init__.py               # Tensor (+ __class_getitem__), NumericalPolicy, Module
├── distributed/
│   ├── __init__.py               # re-exports all distributed symbols
│   ├── region.py                 # Region, RegionType, RegionMeta
│   ├── domain.py                 # domain.Rect
│   ├── shard.py                  # ShardSpec, MeshSpec
│   ├── array.py                  # DistributedArray
│   └── launch.py                 # index_launch, @kernel
├── compiler/
│   ├── __init__.py               # re-exports compiler symbols
│   ├── jit.py                    # @jit, JitFn
│   ├── constraints.py            # ConstraintSolver, Divisible, Range, Equal
│   ├── effects.py                # Effect, EffectLattice
│   ├── graph_ir.py               # GraphIRBuilder
│   ├── gpu_target.py             # GPUTargetProfile, ISA
│   └── attn_lower.py             # FlashAttnLoweringConfig
├── shape.py                      # Dim, Shape, layout/shard checks, runtime witnesses
├── debug.py                      # graph tracing, tensor summaries, grad/determinism checks
├── profiler.py                   # profiling sessions, reports, Chrome trace export
├── autotune.py                   # public autotune facade and roofline cost model
├── fault.py                      # fault policies, preemption hooks, failure injection
├── elastic.py                    # elastic rendezvous and reshard planning
├── checkpoint.py                 # runtime checkpoint manifests and load/save helpers
├── optim.py                      # functional optimizers, schedules, grad transforms
├── losses.py                     # standalone loss / criterion helpers
├── rl.py                         # PPO/GRPO/CISPO reasoning post-training helpers
├── server.py                     # inference package, scheduler, KV cache, app registry
├── dtype.py                      # canonical dtype names, aliases, Dtype wrapper, promotion helpers
├── ops.pyi                       # tessera.ops.* type stub (namespace is generated, not a package)
└── testing/
    └── mock_collective.py        # MockRankGroup, MockRank, MockCollectiveError
```

### 1.1 Top-Level Namespace

All of the following are importable directly from `tessera`:

```python
import tessera

# Decorators
tessera.jit          # @tessera.jit
tessera.kernel       # @tessera.kernel

# Textual frontend + compiler inspection
tessera.from_text    # compile a JIT function from a source string (textual DSL)
tessera.compiler.support  # tessera.compiler.support(op_name) -> OpSupport (per-op/per-target support)

# Region
tessera.Region       # Region["read"], Region["write"], etc.

# Domain & Distribution namespaces
tessera.domain       # tessera.domain.Rect(dims)
tessera.dist         # tessera.dist.Block / Cyclic / Replicated
tessera.array        # tessera.array.from_domain(...)

# Index launch
tessera.index_launch # tessera.index_launch(axis=...)

# Constraints namespace
tessera.constraint   # tessera.constraint.Divisible / Range / Equal
tessera.require      # tessera.require(constraint) inside @jit body

# Shape system
tessera.sym          # symbolic dimensions: B, N, D = tessera.sym("B N D")
tessera.check_shapes # marks functions for shape-system validation
tessera.shape        # tessera.shape.ShapeConstraintGraph / RuntimeShapeWitness / helpers

# Debugging
tessera.debug        # tessera.debug.trace_graph / check_grad / check_determinism
tessera.graph        # trace / debug_trace / debug_value / export_graphviz / replay_capture

# Profiling and autotuning
tessera.profiler     # tessera.profiler.session / record / timeline
tessera.autotune     # callable autotune facade; also .load / .cache_key

# Developer commands
tessera-mlir         # static/debug IR dumps and opt-in compile-artifact inspection
tessera-prof         # profiling report, telemetry JSON, Chrome trace, autotune submode
tessera-autotune     # GEMM/matmul tuning and schedule artifact writer

# Fault tolerance and elasticity
tessera.fault        # on_failure / on_preempt / inject
tessera.elastic      # configure / elastic / reshard
tessera.checkpoint   # runtime checkpoint save/load/manifest helpers
tessera.optim        # Adam/AdamW/Adafactor/Momentum/Lion and training utilities
tessera.optimizers   # compatibility namespace: Adam / AdamW stateful wrappers
tessera.losses       # regression/classification/contrastive/diffusion losses
tessera.rl           # PPO/GRPO/CISPO post-training helpers

# Inference serving
tessera.server       # App / load_package / scheduler / KVCacheManager

# Speculative decoding (DFlash) — see §18
tessera.dflash            # block-diffusion draft, caches, samplers, verify, generate, loss, DFlashDraft
tessera.dflash_reference  # ReferenceDecoderLM — stateful KV-cached target (+ rollback) and tap
tessera.dflash_io         # safetensors I/O + HF state-dict <-> DFlashWeights mapping
tessera.dflash_serve      # dflash_generate_text + DFlashScheduler

# Production model graphs (experimental) — see §19
tessera.models            # DiffusionGemma config/graph/verifier + MoE routing, sampler, decode, staging

# Mathematical IR surfaces (compiler-native)
tessera.ga                # Clifford / geometric-algebra surface (multivectors, GA ops, geometric autodiff)
tessera.ebm               # Energy-based model surface (energy primitives, samplers, partition estimators, EBM losses)

# Agent-native MoE training stack (lazily bound; see §20) — also `from tessera import train`
tessera.train             # MoERouter/MoEFeedForward, Qwen3MoE*, sparse_moe_dispatch, GRPO loop, adamw_step

# Canonical dtype helpers
tessera.dtype        # Dtype, canonicalize_dtype, result_type, planned-gated checks

# Ops namespace
tessera.ops          # tessera.ops.gemm / layer_norm / dropout / etc.
tessera.arange       # compatibility alias for tessera.ops.arange
tessera.gather       # compatibility alias for tessera.ops.gather
tessera.clip         # compatibility alias for tessera.ops.clip
tessera.einsum       # compatibility alias for tessera.ops.einsum
tessera.masked_fill  # compatibility alias for tessera.ops.masked_fill

# Tensor type annotations
tessera.Tensor       # tessera.Tensor["M", "K"]
tessera.f16          # tessera.f16[..., ...]
tessera.bf16         # tessera.bf16[..., ...]
tessera.f32          # tessera.f32[..., ...]
tessera.mut_f32      # tessera.mut_f32[..., ...]
tessera.fp8_e4m3     # low-precision annotation shorthand
tessera.fp8_e5m2     # low-precision annotation shorthand
tessera.fp6          # alias for fp6_e3m2 annotation shorthand
tessera.fp4          # alias for fp4_e2m1 annotation shorthand
tessera.nvfp4        # block-scaled fp4 annotation shorthand
```

---

## 2. Decorators

### 2.1 `@tessera.jit`

**Module:** `tessera.compiler.jit`  
**Import:** `from tessera import jit` or `import tessera; @tessera.jit`

Compiles a Python function into Tessera Graph IR. At decoration time:
1. Inspects type annotations for `Region[...]` and `Tensor[...]` parameters.
2. Extracts `tessera.require(...)` calls via AST parsing (`_ConstraintExtractor`).
3. Runs the `ConstraintSolver` against any concrete `bindings`.
4. Infers `Effect` via `EffectLattice` analysis.
5. Emits Graph IR via `GraphIRBuilder`.

**Signature (no-argument form):**
```python
@tessera.jit
def fn(...): ...
```

**Signature (keyword-argument form):**
```python
@tessera.jit(
    deterministic: bool = False,
    seed: int | None = None,
    bindings: dict[str, int] | None = None,
    target: GPUTargetProfile | None = None,
    attn_config: FlashAttnLoweringConfig | None = None,
    cpu_tile: tuple[int, int, int] = (128, 128, 64),
    source: str | None = None,
    source_path: str | None = None,
)
def fn(...): ...
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `deterministic` | `bool` | `False` | If `True`, raises `TesseraEffectError` if the function body contains any unseeded `random` effect op (e.g. `dropout` without `seed`). |
| `seed` | `int \| None` | `None` | RNG seed. Required when `deterministic=True` and the body calls a `random` effect op. |
| `bindings` | `dict[str, int] \| None` | `None` | Optional concrete dimension bindings for early constraint checking at decoration time. Example: `{"K": 128, "M": 512}`. When omitted, symbolic tensor annotations are resolved from call-time argument shapes and constraints are checked before execution. |
| `target` | `GPUTargetProfile \| str \| None` | `None` | Target lowering profile. `None` / `"cpu"` routes to the CPU path, which executes through the `tessera_jit` MLIR→LLVM JIT lane for the covered op set (numpy reference fallback otherwise — see "Current CPU end-to-end path" below). `GPUTargetProfile(ISA.SM_90)` selects NVIDIA Hopper artifacts; `ISA.SM_100` and `ISA.SM_120` select Blackwell artifacts. String aliases include `cuda`, `nvidia`, `gpu`, `sm90`, `sm100`, `sm120`, `rocm`, `apple_cpu`, and `apple_gpu` (normalized by `python/tessera/compiler/matmul_pipeline.py`; full table in `docs/CANONICAL_API.md`). |
| `attn_config` | `FlashAttnLoweringConfig \| None` | `None` | Flash attention tile sizes and pipeline configuration. If `None` and `target.isa >= ISA.SM_90`, `SM90_DEFAULT` is used automatically. |
| `cpu_tile` | `tuple[int, int, int]` | `(128, 128, 64)` | CPU matmul/GEMM Schedule IR tile `(tile_m, tile_n, tile_k)` for the narrow end-to-end CPU compiler path. |
| `source` | `str \| None` | `None` | Optional Python source text for functions created from `stdin`, notebooks, or `exec(...)` where `inspect.getsource()` cannot recover the body. |
| `source_path` | `str \| None` | `None` | Optional file path containing Python source text for AST lowering. Mutually exclusive with `source`. |

**Returns:** `JitFn` — a callable wrapper with the following additional attributes:

| Attribute | Type | Description |
|-----------|------|-------------|
| `.graph_ir` | `GraphIRBuilder` | The emitted Graph IR. Call `.to_mlir()` to get MLIR text. |
| `.effect` | `Effect` | Inferred effect of the compiled function. |
| `.constraints` | `ConstraintSolver` | Solver containing all constraints extracted from the function body. |
| `.target` | `GPUTargetProfile \| None` | The target profile passed at decoration time. |
| `.cpu_plan` | `MatmulCPUPlan \| None` | Lowered CPU/reference plan for supported straight-line ops. |
| `.source_origin` | `str` | Source origin used by AST lowering: `inspect`, `explicit`, `file:<path>`, or `unavailable`. |
| `.schedule_ir` | `str \| None` | Schedule IR text for supported lowered functions. |
| `.tile_ir` | `str \| None` | Tile IR text for supported lowered functions. |
| `.target_ir` | `str \| None` | Target IR text for supported lowered functions. |
| `.lowering_artifacts()` | `tuple[LoweringArtifact, ...]` | Graph/Schedule/Tile/Target artifacts for supported lowered functions. |
| `.execution_kind` | `str` | One of `reference_cpu`, `native_cpu`, `native_gpu`, `artifact_only`, or `fallback_eager`. |
| `.is_executable` | `bool` | `True` for launchable reference or native execution. |
| `.is_reference_execution` | `bool` | `True` for NumPy/reference CPU execution. |
| `.is_native_execution` | `bool` | `True` for native CPU/GPU runtime execution. |
| `.lowering_diagnostics` | `tuple[JitDiagnostic, ...]` | Compile/fallback decision diagnostics. |
| `.explain_lowering()` | `str` | Human-readable compile/fallback explanation. |
| `.explain()` | `Explain` | A single opinionated diagnostic object for the function (the compiler-tour entry point used by `examples/getting_started/compile_and_explain.py`). |

**Exceptions raised at decoration time:**

| Exception | Condition |
|-----------|-----------|
| `TesseraConstraintError` | A constraint is violated (only when concrete `bindings` are provided). |
| `TesseraEffectError` | `deterministic=True` and the body contains an unseeded `random` op. |
| `TesseraJitError` | Graph IR emission pipeline failure. |
| `TesseraTargetError` | `target` parameter is an invalid `GPUTargetProfile`. |
| `TesseraAttnConfigError` | `attn_config` has invalid tile sizes or pipeline parameters. |

**Example:**
```python
import tessera

@tessera.jit(deterministic=True, seed=42, bindings={"K": 128})
def stable_gemm(
    A: tessera.Tensor["M", "K"],
    B: tessera.Tensor["K", "N"],
) -> tessera.Tensor["M", "N"]:
    tessera.require(tessera.constraint.Divisible("K", 64))
    return tessera.ops.gemm(A, B)
```

**Current CPU end-to-end path:**

```python
import numpy as np
import tessera as ts

@ts.jit
def mm(A, B):
    return ts.ops.matmul(A, B)

Y = mm(np.ones((2, 3), dtype=np.float32), np.ones((3, 4), dtype=np.float32))
print(mm.schedule_ir)
print(mm.tile_ir)
print(mm.target_ir)
```

256x128 GEMM schedule:

```python
@ts.jit(cpu_tile=(256, 128, 64))
def gemm_256x128(A, B):
    return ts.ops.gemm(A, B)

print(gemm_256x128.schedule_ir)
```

This path exposes Graph IR, Schedule IR, Tile IR, and Target IR artifacts and
executes on CPU. As of the 2026-06-15/16 front-to-back closure, the executed CPU
path is the **`tessera_jit` MLIR→LLVM JIT lane** (genuine codegen-and-run, not a
numpy reference): `@tessera.jit(target="cpu")` translates the whole-graph op-list
into one `GraphFn` and runs it through `tessera-to-linalg → bufferize →
linalg-to-loops → LLVM` *before* the numpy interpreter. The covered op set
(`_JIT_GRAPH_OPS`) includes `matmul`/`gemm`,
`add/sub/mul/div`, `relu/sigmoid/tanh/silu/gelu`, `softmax`, `rmsnorm`,
`layer_norm`, `transpose`, `select`, and `masked_fill`,
over f32/f16/bf16/f64. Anything outside the covered set / dtype / rank falls back
to the numpy reference (a fallback handles "couldn't run", never "ran wrong");
`.execution_kind` reports `native_cpu` vs `reference_cpu`, and the decision is
explained through `.lowering_diagnostics` and `.explain_lowering()`. See
`docs/spec/COMPILER_REFERENCE.md` §2.3 and the front-to-back closure plan in
`docs/audit/compiler/COMPILER_AUDIT.md` for the full lane contract.

**S-series sprint S2 — additional CPU-backed ops (landed 2026-05-10).** The
following primitives now have numpy reference implementations and are
addressable via `ops.<name>`:

- *Reductions:* `mean`, `prod`, `amax`, `amin`, `var`, `std`, `argmax`,
  `argmin`, `cumsum`, `cumprod`, `cummax`, `cummin`. All accept `axis=` and
  `keepdims=`. `cummax`/`cummin` (Graph IR ops `tessera.cummax`/`tessera.cummin`)
  route to the Apple GPU MPSGraph scan lane (`cumulativeMaximum`/`Minimum`).
- *Numerical-stability primitives:* `logsumexp`, `log_softmax`, `log1p`,
  `expm1`, `softplus`, `sigmoid_safe`. Each lowers to `tessera.<name>` and
  registers a VJP for reverse-mode autodiff.
- *Numeric helpers:* `clamp`, `where`, `absolute`, `sign`, `minimum`,
  `maximum`, `isnan`, `isinf`, `isfinite`.
- *Comparisons:* `eq`, `ne`, `lt`, `le`, `gt`, `ge` — return a boolean
  tensor; not differentiable.

Each appears in `python/tessera/compiler/op_catalog.py` (graph names
`tessera.mean`, `tessera.logsumexp`, etc.) and `tessera.compiler.primitive_coverage`
imports them automatically as partial coverage entries. VJPs are
registered in `python/tessera/autodiff/vjp.py` for the differentiable
ones; comparisons and `isnan`/`isinf`/`isfinite` deliberately skip VJP
registration.

For functions created dynamically from `stdin` or `exec(...)`, pass explicit
source so the AST frontend can compile them:

```python
src = """
def mm(A: ts.Tensor["M", "K"], B: ts.Tensor["K", "N"]):
    return ts.ops.gemm(A, B)
"""

ns = {}
exec(src, {"ts": ts}, ns)
mm = ts.jit(ns["mm"], source=src, cpu_tile=(256, 128, 64))

assert mm.is_executable
assert mm.source_origin == "explicit"
```

If no source can be inspected or supplied, `.explain_lowering()` includes
`JIT_SOURCE_UNAVAILABLE` and the wrapper uses the eager fallback. That
applies to the reference lane only; see §2.1.1 for a native target.

#### 2.1.1 Native targets refuse instead of falling back eagerly

With no `target`, or `target="cpu"`, a body the frontend cannot lower runs as
eager Python, and that is the reference lane. When `target=` names a native
backend, decoration raises `TesseraJitError` instead, because an eager result
there would look like a compiled run. Two refusals implement this:

| Code | Raised when |
|------|-------------|
| *(message names `source could not be inspected`)* | No source can be inspected or supplied, so no Graph IR can be emitted. |
| `JIT_UNLOWERED_OP_NATIVE_TARGET` | The body calls a `tessera.ops` callable that the Graph IR frontend drops: it has no `op_catalog` OpSpec, or its spelling is not one the frontend resolves. The call is matched by object identity, so aliases count. The message names the op, how it was called, and the target. A verifier failure that the dropped call causes is reported as this code. |

Calls inside a nested `def` or `lambda` are not candidates, because the
frontend does not lower nested scopes and an uninvoked helper never runs. An
`apple_gpu` body routed to the Phase-F tracer (control flow, or AST emission
deferred) is left to the tracer; it fails as `JIT_APPLE_GPU_TRACE_FAILED`
rather than falling back. Calls outside `tessera.ops` (numpy, user helpers)
are not yet covered by this refusal.

#### 2.1.2 An undeclared signature compiles per call

A parameter with no annotation has no type until a call supplies one, and so
has a parameter whose tensor annotation gives no rank or no dtype
(`ts.Tensor["B", "D"]`, a bare `ts.Tensor`, a bare `ts.f32`, or a
`"tensor<*xf32>"` string): the trace needs both. Reading
the compiled form of such a program outside a call raises `TesseraJitError`
with `JIT_UNSPECIALIZED_SIGNATURE`. This covers `graph_ir`, `compile_bundle`,
`cpu_plan`, `compile_result`, `lowering_diagnostics`, `runtime_artifact()`,
`target_ir`, `ir_text()`, `explain()` and the other fields derived from them.
The only module such a read could return is an AST lowering that types every
unannotated argument as an opaque tensor, and no call executes that module once
the tracer specializes the program (E2E-REAL-6F). The message names the
parameters. There are three ways to get a compiled form:

* Annotate every parameter. A tensor annotation declares it when it gives a
  rank and a dtype (`ts.f32["M", "K"]`, `ts.bf16[16, 32]`,
  `"tensor<4x?xf32>"`); a layout on a fully typed tensor does not undeclare
  it. Any non-tensor annotation declares it too, such as `KVCacheHandle` or
  `int`. A declared signature compiles at decoration as before.
* Call the function. A read after a call that the tracer specialized returns
  that specialization.
* Ask for one signature: `fn.specialize(*example_args, **kwargs)` traces the
  body on the arguments' shapes and dtypes, compiles that module through the
  decoration's own compile path, and returns a callable `JitFn` that describes
  it. The specialization is cached per signature. `fn.for_signature(...)`
  returns `fn` itself when the signature is declared, and the specialization
  otherwise. `dry_run(fn, example_args=(...))` explains one.

```python
@ts.jit
def mm_relu(x, y):
    return ts.ops.relu(ts.ops.matmul(x, y))

mm_relu.graph_ir                       # TesseraJitError: JIT_UNSPECIALIZED_SIGNATURE
spec = mm_relu.specialize(a, b)        # a: (4, 8) f32, b: (8, 3) f32
spec.graph_ir.functions[0].args        # x: tensor<4x8xf32>, y: tensor<8x3xf32>
```

Calls are unchanged. Inside a call, the decoration's AST candidate still runs
for a body the trace declines (an effectful body, an unsupported construct),
and so does inside `native_backward`, `native_jvp`, `native_hvp` and the
frontend certificates, which receive the call's arguments. `specialize` does
not yet compile a differentiation request; call the function instead.
`tessera.vmap` routes on op structure when it is applied, and for an undeclared
program it reads that structure from the declared AST oracle. Decorations that
emit eagerly (several `apple_gpu` routes) are not affected.

---

### 2.2 `@tessera.kernel`

**Module:** `tessera.distributed.launch`  
**Import:** `from tessera import kernel` or `import tessera; @tessera.kernel`

Marks a function as a tile-level kernel dispatched by `index_launch`. The decorated function receives per-rank tensor shards and executes one tile operation per launch invocation.

**Signature:**
```python
@tessera.kernel
def fn(
    arg1: tessera.f16[..., ...],
    arg2: tessera.f16[..., ...],
    out: tessera.mut_f32[..., ...],
):
    ...
```

**Returns:** `KernelFn` — a callable wrapper. Kernel functions are not called directly; they are passed to `index_launch(axis)(fn)(shard_lists...)`.

**Constraints:**
- Kernel function parameters must use dtype annotations (`f16`, `bf16`, `f32`, `mut_f32`) or `Region[...]` annotations. Plain Python type hints are accepted but not validated.
- Kernel bodies should not contain `tessera.require(...)` calls (constraints belong in `@jit` functions).

**Example:**
```python
@tessera.kernel
def tp_gemm(
    A: tessera.f16[..., ...],
    B: tessera.f16[..., ...],
    C: tessera.mut_f32[..., ...],
):
    C[:] = tessera.ops.gemm(A, B)
```

---

## 3. Region Privileges

**Module:** `tessera.distributed.region`  
**Import:** `from tessera import Region` or `tessera.Region`

`Region[mode]` is a **type annotation only** — it does not wrap tensors at runtime. It lowers to a `tessera.effect` attribute on Graph IR function arguments. The `@jit` decorator inspects these annotations to enforce privilege contracts.

**Syntax:**
```python
tessera.Region["read"]        # → RegionType(mode="read")
tessera.Region["write"]       # → RegionType(mode="write")
tessera.Region["reduce_sum"]  # → RegionType(mode="reduce_sum", op="sum")
tessera.Region["reduce_max"]  # → RegionType(mode="reduce_max", op="max")
tessera.Region["reduce_min"]  # → RegionType(mode="reduce_min", op="min")
```

**Mode table:**

| Mode string | `RegionType.exclusive` | `RegionType.reduces` | Reduction op |
|-------------|----------------------|---------------------|--------------|
| `"read"` | `False` | `False` | — |
| `"write"` | `True` | `False` | — |
| `"reduce_sum"` | `False` | `True` | `"sum"` |
| `"reduce_max"` | `False` | `True` | `"max"` |
| `"reduce_min"` | `False` | `True` | `"min"` |

**`RegionType` attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.mode` | `str` | One of the five mode strings above. |
| `.exclusive` | `bool` | `True` for `"write"` — no other region may overlap. |
| `.reduces` | `bool` | `True` for all `"reduce_*"` modes. |
| `.op` | `str \| None` | Reduction op string (`"sum"`, `"max"`, `"min"`) or `None`. |

**Privilege invariants enforced by `@jit`** (diagnostic `REGION_PRIVILEGE_CONFLICT`):

Two `Region`-annotated parameters **conflict** when they are bound to
overlapping storage and either

- one of them is `Region["write"]` (`exclusive`: `write` + `write`, `write` +
  `read`, `write` + `reduce_*`), or
- both are reductions with **different** ops (`reduce_sum` + `reduce_max`; the
  result would depend on the order the reductions apply).

`read` + `read`, `read` + `reduce_*`, and two reductions with the **same** op
never conflict. A parameter with no `Region` annotation declares no privilege
and does not participate. Elements of a `Region`-annotated `*args` / `**kwargs`
parameter are checked against each other and against the other parameters.

**When it is checked.** Two parameters are two symbols, so whether they alias is
a property of the values bound to them (Decision #2: `Region` is an annotation,
not a wrapper). `@jit` checks at the earliest point each binding is known:

- **Decoration time** — parameter defaults, which are already bound: two
  conflicting parameters whose defaults overlap raise `TesseraPrivilegeError`
  from the decorator.
- **Call time** — each call's arguments (defaults applied), before shape
  checks, tracing, lowering or any launch. Overlap means the same object, or
  storage that shares memory: numpy views of one buffer (decided exactly by
  `np.shares_memory`, so interleaved views such as `x[0::2]` / `x[1::2]` do
  not overlap), `DistributedArray` local storage, `__array_interface__`
  exporters, and `__cuda_array_interface__` exporters by address range.
  Overlap that cannot be decided within a bounded amount of work counts as
  overlap (fail closed). Immutable Python scalars are never storage; any other
  object is compared by identity only.

**Exceptions:**

| Exception | Module | Raised when |
|-----------|--------|-------------|
| `ValueError` | `tessera.distributed.region` | Invalid mode string passed to `Region[...]`. |
| `TesseraPrivilegeError` | `tessera.distributed.region` | Conflicting `Region` privileges on overlapping storage: aliasing defaults at `@jit` decoration time, aliasing arguments at call time. Subclass of `TesseraConstraintError`; `.code == "REGION_PRIVILEGE_CONFLICT"`, `.params`, `.modes`, `.phase`. |

**Example:**
```python
@tessera.jit
def grad_accumulate(
    X: tessera.Region["read"],
    G: tessera.Region["reduce_sum"],
):
    G += tessera.ops.gemm(X, X.T)
```

---

## 4. Domain API

**Module:** `tessera.distributed.domain`  
**Import:** `tessera.domain.Rect`

Domains describe the **logical shape** of a tensor. They are always separate from distributions (placement). See §5 for distributions.

### 4.1 `tessera.domain.Rect`

Represents a dense rectangular (N-dimensional box) domain.

**Signature:**
```python
tessera.domain.Rect(dims: tuple[int, ...]) -> Rect
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `dims` | `tuple[int, ...]` | Shape of the domain. All values must be positive integers. |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.shape` | `tuple[int, ...]` | The `dims` tuple passed at construction. |
| `.rank` | `int` | Number of dimensions (`len(dims)`). |
| `.volume` | `int` | Total element count (product of all dims). |

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `ValueError` | Any dimension ≤ 0. |
| `ValueError` | `dims` is empty. |

**Example:**
```python
D = tessera.domain.Rect((4, 128, 256))
assert D.shape == (4, 128, 256)
assert D.rank == 3
assert D.volume == 4 * 128 * 256
```

---

## 5. Distribution API

**Module:** `tessera.distributed.domain`  
**Import:** `tessera.dist.Block`, `tessera.dist.Cyclic`, `tessera.dist.Replicated`

Distributions describe the **placement strategy** — how a domain is partitioned across mesh ranks.

### 5.1 `tessera.dist.Block`

Contiguous block partition. Assigns contiguous chunks of each partitioned dimension to successive ranks.

**Signature:**
```python
tessera.dist.Block(mesh_axes: tuple[str, ...]) -> Block
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `mesh_axes` | `tuple[str, ...]` | Non-empty tuple of mesh axis names. The first N dims of the domain are partitioned — one dim per axis name. |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.mesh_axes` | `tuple[str, ...]` | The mesh axis names passed at construction. |

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `ValueError` | `mesh_axes` is empty. |

**Phase:** 1–3 (fully implemented).

---

### 5.2 `tessera.dist.Cyclic`

Round-robin (cyclic/interleaved) partition. Element `i` goes to rank `i % rank_count`. Required for load-balanced Mixture-of-Experts.

**Signature:**
```python
tessera.dist.Cyclic(mesh_axes: tuple[str, ...]) -> Cyclic
```

**Attributes:** Same as `Block`.

**Phase:** Stub in Phase 1–3. `make_shard_spec()` raises `NotImplementedError` until Phase 4.

---

### 5.3 `tessera.dist.Replicated`

No partition — tensor is replicated identically on all ranks.

**Signature:**
```python
tessera.dist.Replicated() -> Replicated
```

**Attributes:** None. `make_shard_spec()` returns `ShardSpec.replicate()`.

**Phase:** 1–3 (fully implemented).

---

## 6. Array API

**Module:** `tessera.distributed.array`  
**Import:** `tessera.array.from_domain`

### 6.1 `tessera.array.from_domain`

Creates a `DistributedArray` from a domain and a distribution.

**Signature:**
```python
tessera.array.from_domain(
    domain: Rect,
    dtype: str,
    distribution: Block | Cyclic | Replicated,
    fill: str = "zeros",
    mesh: MeshSpec | None = None,
) -> DistributedArray
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `domain` | `Rect` | — | The logical domain (shape). |
| `dtype` | `str` | — | Storage dtype string. Accepted values: `"f16"`, `"bf16"`, `"f32"`, `"f64"`, `"i32"`, `"i64"`. |
| `distribution` | `Block \| Cyclic \| Replicated` | — | Placement strategy. |
| `fill` | `str` | `"zeros"` | Initial fill strategy. Accepted: `"zeros"`, `"ones"`, `"random"`. |
| `mesh` | `MeshSpec \| None` | `None` | Explicit mesh specification. If `None`, a default single-device mesh is used. |

**Returns:** `DistributedArray`

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `ValueError` | Unsupported `dtype` string. |
| `ValueError` | Unsupported `fill` strategy. |
| `NotImplementedError` | `distribution` is `Cyclic` (Phase 4 only). |

---

### 6.2 `DistributedArray`

The primary distributed tensor type. In Phase 1, backed by an eagerly-evaluated numpy array on CPU. Not a `numpy.ndarray` — it carries a `ShardSpec` and a logical shape.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.shape` | `tuple[int, ...]` | Logical (global) shape — independent of how data is sharded. |
| `.dtype` | `str` | Storage dtype string (e.g. `"bf16"`). |
| `.shard_spec` | `ShardSpec` | Partition metadata describing how the tensor is distributed. |
| `.ndim` | `int` | Number of dimensions (`len(shape)`). |
| `.numel` | `int` | Total element count (product of all shape dims). |

**Methods:**

#### `.parts(axis: str) -> list[DistributedArray]`

Returns per-rank slices along the named mesh axis.

| Parameter | Type | Description |
|-----------|------|-------------|
| `axis` | `str` | Mesh axis name (must be present in `shard_spec.mesh_axes`). |

Returns a list of `DistributedArray` objects, one per rank along the given axis. The list length equals the axis size from the mesh.

Raises `KeyError` if `axis` is not a partitioned axis in `shard_spec`.

#### `.numpy() -> np.ndarray`

Returns the backing numpy array. Phase 1 CPU only. Raises `RuntimeError` if the array is on a GPU device (Phase 3+).

**Example:**
```python
D    = tessera.domain.Rect((4, 128, 256))
dist = tessera.dist.Block(mesh_axes=("dp", "tp"))
X    = tessera.array.from_domain(D, dtype="bf16", distribution=dist)

assert X.shape == (4, 128, 256)
assert X.dtype == "bf16"
assert X.shard_spec.mesh_axes == ("dp", "tp")
assert X.ndim == 3
assert X.numel == 4 * 128 * 256

shards = X.parts("tp")   # list of per-rank slices along tp axis
```

---

## 7. ShardSpec

**Module:** `tessera.distributed.shard`

Describes how a tensor is partitioned across a device mesh.

### 7.1 Construction

```python
ShardSpec(
    partition: tuple[int, ...],
    mesh_axes: tuple[str, ...],
)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `partition` | `tuple[int, ...]` | Logical dimension indices that are partitioned. |
| `mesh_axes` | `tuple[str, ...]` | Mesh axis names, one per element of `partition`. Must have the same length as `partition`. |

**Class method:**
```python
ShardSpec.replicate() -> ShardSpec
```
Returns a `ShardSpec` with no partition (fully replicated).

### 7.2 Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `.partition` | `tuple[int, ...]` | Logical dimension indices that are partitioned. |
| `.mesh_axes` | `tuple[str, ...]` | Mesh axis names, one per partitioned dim. |
| `.replicated` | `bool` | `True` if the tensor is fully replicated (no partition). |

**Example:**
```python
spec = ShardSpec(partition=(0, 1), mesh_axes=("dp", "tp"))
assert spec.partition == (0, 1)
assert spec.mesh_axes == ("dp", "tp")
assert not spec.replicated

rep = ShardSpec.replicate()
assert rep.replicated
```

---

## 8. Index Launch

**Module:** `tessera.distributed.launch`

`index_launch` dispatches a `@tessera.kernel` function once per rank along a named mesh axis. In Phase 1, ranks execute sequentially. In Phase 3+, they execute in parallel on separate GPU streams.

### 8.1 `tessera.index_launch`

**Signature:**
```python
tessera.index_launch(axis: str) -> IndexLauncher
```

Returns an `IndexLauncher` configured for the given mesh axis.

### 8.2 `IndexLauncher.__call__`

```python
launcher(kernel_fn: KernelFn) -> _ShardDispatcher
```

Binds the kernel to the launcher. Returns a `_ShardDispatcher`.

### 8.3 `_ShardDispatcher.__call__`

```python
dispatcher(*shard_lists: list[DistributedArray]) -> None
```

Executes `kernel_fn` once per rank, passing the corresponding element from each shard list. The number of `shard_lists` must match the number of parameters in `kernel_fn`.

**Full usage pattern:**
```python
tessera.index_launch(axis="tp")(my_kernel)(
    A.parts("tp"),   # list of per-rank shards for arg A
    B.parts("tp"),   # list of per-rank shards for arg B
    C.parts("tp"),   # list of per-rank shards for arg C
)
```

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `ValueError` | Number of shard lists does not match kernel parameter count. |
| `ValueError` | Shard list length does not match rank count for the axis. |

---

## 9. Constraint API

**Module:** `tessera.compiler.constraints`  
**Import:** `tessera.constraint.Divisible`, `tessera.constraint.Range`, `tessera.constraint.Equal`

Constraints are checked **at `@jit` decoration time**, not at call time. They are structural assertions about dimension relationships and are extracted from the function body via AST parsing (`_ConstraintExtractor`).

### 9.1 `tessera.require`

```python
tessera.require(constraint: Constraint) -> None
```

Registers a constraint inside a `@jit` function body. The `@jit` decorator extracts these calls via AST parsing before executing the function.

**Note:** `tessera.require(...)` is a no-op at Python runtime — it has no effect when the function is called. Its purpose is purely to communicate constraints to the `@jit` decorator at decoration time.

---

### 9.2 `tessera.constraint.Divisible`

Asserts that a named dimension is divisible by a constant.

```python
tessera.constraint.Divisible(dim: str, divisor: int) -> Divisible
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `dim` | `str` | Symbolic dimension name (e.g. `"K"`). |
| `divisor` | `int` | Positive integer divisor. |

**Checks:** `dim % divisor == 0`

---

### 9.3 `tessera.constraint.Range`

Asserts that a named dimension falls within an inclusive range.

```python
tessera.constraint.Range(dim: str, lo: int, hi: int) -> Range
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `dim` | `str` | Symbolic dimension name. |
| `lo` | `int` | Inclusive lower bound. |
| `hi` | `int` | Inclusive upper bound. |

**Checks:** `lo <= dim <= hi`

---

### 9.4 `tessera.constraint.Equal`

Asserts that two named dimensions are equal.

```python
tessera.constraint.Equal(dim_a: str, dim_b: str) -> Equal
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `dim_a` | `str` | First symbolic dimension name. |
| `dim_b` | `str` | Second symbolic dimension name. |

**Checks:** `dim_a == dim_b`

---

### 9.5 `ConstraintSolver`

Internal class used by `@jit`. Not part of the public API but documented here for reference:

```python
solver = ConstraintSolver()
solver.add(tessera.constraint.Divisible("K", 64))
solver.check({"K": 128})    # → None (passes)
solver.check({"K": 100})    # → raises TesseraConstraintError
solver.check_all({"K": 128, "M": 512})  # checks all added constraints
```

---

### 9.6 Constraint example

```python
@tessera.jit(bindings={"K": 128, "M": 512})
def aligned_gemm(
    A: tessera.Tensor["M", "K"],
    B: tessera.Tensor["K", "N"],
) -> tessera.Tensor["M", "N"]:
    tessera.require(tessera.constraint.Divisible("K", 64))
    tessera.require(tessera.constraint.Range("M", 1, 8192))
    tessera.require(tessera.constraint.Equal("K", "K"))   # identity — always true
    return tessera.ops.gemm(A, B)
# Raises TesseraConstraintError immediately if K % 64 != 0 (given bindings)
```

---

### 9.7 Shape-system helpers

**Module:** `tessera.shape`  
**Imports:** `tessera.sym`, `tessera.dim`, `tessera.check_shapes`, `tessera.shape.*`

The shape-system helpers are the Python mirror of `docs/spec/SHAPE_SYSTEM.md`.
They support symbolic dimensions, derived dimension products, broadcasting,
reshape element-count checks, logical-dimension sharding checks, schedule tile
feasibility, and runtime shape witnesses.

```python
B, N, M, D = tessera.sym("B N M D")

@tessera.check_shapes
def attention(q: tessera.Tensor[B, N, D],
              k: tessera.Tensor[B, M, D]) -> tessera.Tensor[B, N, M]:
    ...
```

Public helpers:

| Symbol | Purpose |
|--------|---------|
| `Dim`, `dim`, `sym` | Symbolic/concrete dimensions |
| `Shape`, `Layout`, `ShapeShard` | Tensor shape metadata |
| `ShapeConstraintGraph` | Equality, derived, divisibility, and range checks |
| `broadcast_shape` | NumPy-style symbolic broadcast rule |
| `matmul_shape` | Matmul result-shape rule with batch broadcasting |
| `reshape_shape` | Reshape element-count validation |
| `check_shard` | Logical dimension divisibility against mesh axes |
| `check_schedule_tile` | Schedule divisibility check with padding suggestion |
| `RuntimeShapeWitness` | Runtime refinement for dynamic dimensions |

These helpers do not replace the MLIR verifier; they make the same contracts
available to the frontend, tests, and IDE-facing tooling.

---

### 9.8 Debugging helpers

**Module:** `tessera.debug`  
**Convenience namespace:** `tessera.graph`

Debugging helpers provide Graph IR inspection, numerical tracing, gradient
checking, and determinism checks. The behavior is described in
`docs/guides/Tessera_Debugging_Tools_Guide.md`.

| Symbol | Purpose |
|--------|---------|
| `trace_graph(value, ir_level="graph")` | Return a printable/exportable graph trace |
| `export_graphviz(value)` | Return GraphViz DOT for a trace |
| `debug_trace(samples=0, stream=None, metadata=None)` | Context manager for numerical summaries |
| `trace_value(name, value)` | Record a tensor-like value in the active trace |
| `summarize_tensor(value)` | Compute shape/dtype/mean/std/min/max/finite summary |
| `TensorSummary.to_dict()` | JSON-native bounded tensor summary |
| `DebugTrace.to_dict()` / `.to_json()` | Structured debug trace export |
| `GraphTrace.to_dict()` / `.to_json()` | Structured graph trace export |
| `debug_value(name, value, metadata=None)` | Named capture point; returns `value` unchanged |
| `debug_artifact(name, artifact=None, metadata=None)` | Schedule-artifact debug descriptor |
| `debug_barrier(name, queue_id=None, scope="block", metadata=None)` | Tile barrier debug descriptor |
| `replay_manifest(value=None, **metadata)` | Bounded replay manifest for artifacts/JIT wrappers |
| `save_replay_manifest(path, value=None, **metadata)` | Write replay manifest JSON |
| `replay_capture(value=None, **metadata)` | Convenience alias for replay manifest capture |
| `check_grad(fn, inputs, analytic_grads=...)` | Finite-difference gradient check |
| `check_determinism(fn, runs=5)` | Repeated-run reproducibility check |

`tessera.graph.trace`, `tessera.graph.debug_trace`, and
`tessera.graph.export_graphviz` are aliases for the graph-oriented debug
helpers. `tessera.graph.debug_value` maps to `tessera.debug.debug_value`, and
`tessera.graph.replay_capture` maps to `tessera.debug.replay_capture`.

Replay manifests and full tensor capture are separate contracts: manifests
include artifact hashes, metadata, and selected environment switches, but do not
include full tensor values unless callers attach bounded summaries explicitly.

---

### 9.9 Profiling and autotuning helpers

**Modules:** `tessera.profiler`, `tessera.autotune`  
**Guide:** `docs/guides/Tessera_Profiling_And_Autotuning_Guide.md`

Profiling helpers:

| Symbol | Purpose |
|--------|---------|
| `profiler.session()` | Context manager that collects profile events |
| `ProfileSession.record(...)` | Record latency, FLOPs, bytes, counters |
| `ProfileSession.measure(...)` | Measure a callable region |
| `profiler.measure_backend(..., backend="cpu" \| "apple_cpu")` | Wall-clock backend measurement with telemetry |
| `ProfileSession.report()` | Render a tabular text report |
| `ProfileSession.timeline(path)` | Write Chrome Trace Event JSON |

Autotuning helpers:

| Symbol | Purpose |
|--------|---------|
| `autotune(op, shapes=(M,N,K), ...)` | Tune a GEMM-like op and persist results |
| `autotune.load(op, shapes, ...)` | Load the best cached result |
| `autotune.cache_key(...)` | Return public cache key tuple |
| `autotune.schedule_artifact(...)` | Build a schedule artifact from a result |
| `autotune.RooflineCostModel` | Analytical FLOPs/bytes cost model |

The public autotune facade currently supports GEMM/matmul shapes and delegates
search and SQLite persistence to `tessera.compiler.autotune_v2`. Synthetic
roofline tuning and schedule artifact generation are implemented. CPU and Apple
CPU `method="on_device"` runs use wall-clock measurement. CUDA/HIP/NVIDIA/ROCm
device timers remain planned and report `unmeasured` or `backend_unavailable`
instead of silently pretending to benchmark hardware.

Developer commands:

| Command | Purpose |
|---------|---------|
| `tessera-mlir my_model.py --emit=graph-ir --debug` | Dump static/debug IR with source locations |
| `tessera-mlir my_model.py --emit=metadata` | Emit source-inspection metadata JSON |
| `tessera-mlir my_model.py --emit=diagnostics` | Emit diagnostics JSON |
| `tessera-mlir my_model.py --emit=trace` | Emit Chrome Trace Event JSON |
| `tessera-mlir my_model.py --emit=graphviz` | Emit GraphViz DOT |
| `tessera-mlir my_model.py --emit=all --artifacts-dir out` | Write all static debug artifacts |
| `tessera-mlir my_model.py --mode=compile_artifact --symbol=step --emit=all` | Opt-in import of a selected JIT symbol and artifact inspection without launching tensors |
| `tessera-prof my_model.py --metrics=flops,bandwidth,occupancy` | Print a profiling report |
| `tessera-prof my_model.py --trace=trace.json` | Write Chrome Trace Event JSON |
| `tessera-prof my_model.py --emit=json --autotune` | Emit profiling JSON and GEMM tuning artifact metadata |
| `tessera-autotune --op=matmul --shapes=128,128,128` | Run public GEMM/matmul tuner and write cache/artifacts |

---

### 9.10 Fault tolerance and elasticity helpers

**Modules:** `tessera.fault`, `tessera.elastic`, `tessera.checkpoint`  
**Guide:** `docs/guides/Tessera_Fault_Tolerance_And_Elasticity_Guide.md`

Fault helpers:

| Symbol | Purpose |
|--------|---------|
| `fault.on_failure(policy=...)` | Attach drain/resume, fail-fast, or manual policy |
| `fault.on_preempt(grace_s=..., action=...)` | Attach scheduler preemption policy |
| `fault.inject(...)` | Controlled failure injection context |

Elastic helpers:

| Symbol | Purpose |
|--------|---------|
| `elastic.configure(...)` | Configure rendezvous backend and rank bounds |
| `elastic.elastic(...)` | Context manager for elastic membership |
| `elastic.reshard(...)` | Build a mesh resharding plan |
| `elastic.on_topology_change(...)` | Kernel/autotune invalidation policy |

Runtime checkpoint helpers:

| Symbol | Purpose |
|--------|---------|
| `checkpoint.save(tag=..., atomic=True)` | Write sharded checkpoint manifest |
| `checkpoint.load(tag, remap_to=...)` | Load committed manifest and remap mesh |
| `checkpoint.enable_async(...)` | Configure async checkpointing policy |
| `checkpoint.last_committed(...)` | Find latest committed checkpoint tag |

`tessera.checkpoint` is for runtime checkpoint/restart. Activation
checkpointing/rematerialization remains under `tessera.compiler.checkpoint`.

---

### 9.11 Inference server helpers

**Module:** `tessera.server`  
**Guide:** `docs/guides/Tessera_Inference_Server_Guide.md`

Inference helpers define the Python foundation for production serving:

| Symbol | Purpose |
|--------|---------|
| `server.load_package(path)` | Load and validate `.tspkg/manifest.yaml` |
| `server.ModelManifest` | Normative package manifest representation |
| `server.KVCacheConfig` | Paged KV cache settings |
| `server.KVCacheManager` | KV page accounting and hit-rate helper |
| `server.scheduler(...)` | Continuous/sequence/priority scheduler metadata |
| `server.App` | In-process model/route registry for future HTTP/gRPC binding |
| `server.capabilities(...)` | Runtime placement capability descriptor |

The server module is not a network transport. It defines validated contracts for
package loading, scheduling, KV cache accounting, health, and metrics.

---

## 10. Effect System

**Module:** `tessera.compiler.effects`

Effects are **inferred, not declared** (except the `deterministic` flag on `@jit`). The `EffectLattice` walks the Graph IR call graph and propagates effects upward.

### 10.1 `Effect` Enum

```python
from tessera.compiler.effects import Effect

Effect.pure    # value 0 — no side effects; recompute-safe
Effect.random  # value 1 — calls RNG; result varies between runs
Effect.movement   # value 2 — explicit data movement / async copy-wait
Effect.state      # value 3 — compiler-visible state, such as KV cache
Effect.collective # value 4 — device/rank communication
Effect.memory     # value 5 — writes mutable tensors or host-visible aliases
Effect.io         # value 6 — host I/O or unknown external work
Effect.top        # value 7 — unknown / unconstrained
```

**Lattice order (least → most permissive):**

```
pure(0) < random(1) < movement(2) < state(3)
  < collective(4) < memory(5) < io(6) < top(7)
```

**Lattice join:**
```python
effect_a.join(effect_b)   # → max(effect_a.value, effect_b.value)
```

The join of two effects is the more permissive one. A function that calls a `random` op has at minimum `Effect.random`, regardless of how pure its other ops are.

### 10.2 Effect Mapping for `tessera.ops`

| Op | Effect |
|----|--------|
| `gemm`, `matmul`, `layer_norm`, `softmax`, `reduce`, `sum`, `gelu`, `tanh`, `relu`, `add`, `mul` | `pure` |
| `transpose`, `cast` | `pure` |
| `dropout` (when `training=True`) | `random` |
| `prefetch`, `async_copy`, `await_movement` | `movement` |
| `kv_cache_create`, `kv_cache_append`, `kv_cache_prune`, `kv_cache_read`, `kv_cache_write`, `flash_attn` | `state` |
| `conv2d` | `pure` |
| `all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all` | `collective` |
| `fused_epilogue` | `pure` |

### 10.3 `deterministic=True` contract

When `@jit(deterministic=True)` is applied:
- If the inferred effect is `Effect.random` and no `seed` is provided → `TesseraEffectError`.
- If `seed` is provided, random ops are considered seeded and deterministic → allowed.
- `Effect.movement`, `Effect.state`, and `Effect.collective` are allowed when represented in Tessera IR, where ordering contracts can be enforced.
- `Effect.io` and `Effect.top` are rejected because host I/O and unknown external work cannot be made deterministic by Tessera.

```python
# OK: pure effect, deterministic is fine
@tessera.jit(deterministic=True)
def norm(x): return tessera.ops.layer_norm(x)

# OK: random but seeded
@tessera.jit(deterministic=True, seed=42)
def drop(x): return tessera.ops.dropout(x, p=0.1)

# ERROR: random without seed
@tessera.jit(deterministic=True)
def bad(x): return tessera.ops.dropout(x, p=0.1)  # TesseraEffectError
```

---

## 11. GPU Target API

**Module:** `tessera.compiler.gpu_target`  
**Import:** `from tessera.compiler.gpu_target import GPUTargetProfile, ISA`

**Phase:** 3+

### 11.1 `ISA` Enum

```python
class ISA(enum.IntEnum):
    SM_80  = 80    # NVIDIA A100
    SM_86  = 86    # NVIDIA RTX 30xx
    SM_89  = 89    # NVIDIA RTX 40xx
    SM_90  = 90    # NVIDIA H100 / GH200
    SM_100 = 100   # NVIDIA B100 / GB200
    SM_120 = 120   # Rubin-family placeholder until final CC numbering is published
```

WGMMA, TMA, and mbarrier transaction-barrier support are available on `SM_90`
and above. `SM_120` is a Tessera planning placeholder for Rubin-family targets,
not a claim about final NVIDIA compute capability numbering.

### 11.2 `GPUTargetProfile`

Controls how the GPU lowering pipeline emits code.

**Signature:**
```python
GPUTargetProfile(
    isa: ISA = ISA.SM_90,
    warps_per_cta: int = 4,
    shared_mem_bytes: int | None = None,
    prefer_ptx: bool = True,
    pipeline_stages: int = 2,
) -> GPUTargetProfile
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `isa` | `ISA` | `ISA.SM_90` | GPU ISA target. Determines which backend lowering path is selected. |
| `warps_per_cta` | `int` | `4` | Warps per Cooperative Thread Array. Must be a power of 2. |
| `shared_mem_bytes` | `int \| None` | `None` | Shared memory budget in bytes. `None` = use SM default maximum. |
| `prefer_ptx` | `bool` | `True` | Emit PTX inline asm for WGMMA/TMA rather than LLVM IR intrinsics. |
| `pipeline_stages` | `int` | `2` | Software pipeline depth for double-buffering in Tile IR. |

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `.supports_wgmma` | `bool` | `True` when `isa >= ISA.SM_90`. |
| `.supports_tma` | `bool` | `True` when `isa >= ISA.SM_90`. |
| `.supports_mbarrier` | `bool` | `True` when `isa >= ISA.SM_90`. |
| `.tensor_core_dtypes` | `frozenset[str]` | Tensor Core dtype names for the target. |
| `.cuda_core_dtypes` | `frozenset[str]` | CUDA-core scalar dtype names for the target. |
| `.runtime_arch` | `str` | CUDA architecture string such as `sm_90a`, `sm_100a`, or `sm_120`. |
| `.supports_tcgen05` | `bool` | True for Blackwell SM100+ TCGEN05 contracts. |
| `.supports_tmem` | `bool` | True for Blackwell SM100+ Tensor Memory contracts. |
| `.supports_cta_pairs` | `bool` | True when CTA-pair metadata is available. |
| `.supports_block_scaled_mma` | `bool` | True for Blackwell block-scaled MMA dtypes. |

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `TesseraTargetError` | `warps_per_cta` is not a power of 2. |
| `TesseraTargetError` | `pipeline_stages < 1`. |
| `TesseraTargetError` | `isa` is not a valid `ISA` enum value. |

**Example:**
```python
from tessera.compiler.gpu_target import GPUTargetProfile, ISA

profile = GPUTargetProfile(isa=ISA.SM_90, warps_per_cta=4)
assert profile.supports_wgmma   # True
assert profile.supports_tma     # True

@tessera.jit(target=GPUTargetProfile(isa=ISA.SM_90, warps_per_cta=4))
def flash_attn_fwd(Q, K, V):
    tessera.require(tessera.constraint.Divisible("D", 64))
    return tessera.ops.flash_attn(Q, K, V, causal=True)
```

---

## 12. FlashAttention Lowering Config

**Module:** `tessera.compiler.attn_lower`  
**Import:** `from tessera.compiler.attn_lower import FlashAttnLoweringConfig`

**Phase:** 3+

Controls how `tessera.ops.flash_attn` is lowered to FA-4 Tile IR. Consumed by `TileIRLoweringPass` (C++) via MLIR attributes.

### 12.1 `FlashAttnLoweringConfig`

**Signature (dataclass):**
```python
FlashAttnLoweringConfig(
    tile_q: int = 64,
    tile_kv: int = 64,
    pipeline_stages: int = 2,
    causal: bool = False,
    dropout_p: float = 0.0,
    seed: int | None = None,
) -> FlashAttnLoweringConfig
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tile_q` | `int` | `64` | Q tile size — rows of Q processed per outer loop step. Must be a positive power of 2. |
| `tile_kv` | `int` | `64` | KV tile size — columns processed per inner loop step. Must be a positive power of 2. |
| `pipeline_stages` | `int` | `2` | Software double-buffer pipeline stages. Must be ≥ 1. |
| `causal` | `bool` | `False` | If `True`, emits `CausalMaskOp` in the inner loop. |
| `dropout_p` | `float` | `0.0` | Dropout probability in `[0, 1)`. If `> 0`, emits `DropoutMaskOp`. |
| `seed` | `int \| None` | `None` | RNG seed for dropout. Required when `dropout_p > 0`. |

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `.has_dropout` | `bool` | `True` when `dropout_p > 0`. |

**Methods:**

#### `.to_mlir_attrs() -> str`

Returns an inline MLIR attribute dictionary string for the `tessera.flash_attn` op. Format:
```
{tessera.tile_q = 64 : i32, tessera.tile_kv = 64 : i32, tessera.pipeline_stages = 2 : i32, causal = false}
```

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `TesseraAttnConfigError` | `tile_q` is not a positive power of 2. |
| `TesseraAttnConfigError` | `tile_kv` is not a positive power of 2. |
| `TesseraAttnConfigError` | `dropout_p` not in `[0.0, 1.0)`. |
| `TesseraAttnConfigError` | `dropout_p > 0` and `seed` is `None`. |
| `TesseraAttnConfigError` | `pipeline_stages < 1`. |

**Pre-built constant:**
```python
from tessera.compiler.attn_lower import SM90_DEFAULT
# FlashAttnLoweringConfig(tile_q=64, tile_kv=64, pipeline_stages=2, causal=False)
```

---

## 13. Operations Namespace

**Module:** `tessera.ops`  
**Import:** `tessera.ops.<name>`  
**Library contract:** `docs/operations/Tessera_Standard_Operations.md`

Phase 1 implementations are numpy-backed references or single-rank mock
helpers. Phase 3 dispatches to compiled MLIR artifacts via the GPU lowering
pipeline where that target path is implemented. Native hardware runtime support
is a separate claim and is recorded in `RUNTIME_ABI_SPEC.md`.
The Tessera Standard Operator Library reserves a broad set of compiler-visible
operator names. This table lists the current Python runtime and registry
surface: implemented entries have NumPy/reference behavior, while artifact-only
entries still have stable names, Graph IR spellings, effects, and lowering
metadata for frontend and compiler tests.

Additional S-series runtime catalog entries are part of the same public
`tessera.ops` namespace and are guarded against spec drift:
`acos`, `argsort`, `asin`, `atan`, `atan2`, `bitwise_and`, `bitwise_not`,
`bitwise_or`, `bitwise_xor`, `ceil`, `cosh`, `digamma`, `dynamic_slice`,
`dynamic_update_slice`, `erf`, `erfc`, `flatten`, `flip`, `floor`,
`floor_div`, `index_select`, `index_update`, `lgamma`, `logical_and`,
`logical_not`, `logical_or`, `logical_xor`, `nonzero`, `permute`,
`reciprocal`, `rsqrt`, `scatter_add`, `scatter_reduce`, `sinh`, `sort`,
`squeeze`, `stack`, `trunc`, and `unsqueeze`.

Optimizer ops share the `tessera.optim` mixed-precision policy:
`compute_dtype="fp32"` and `state_dtype="fp32"` by default, optional
`master_dtype` for fp16/bf16/quantized-adjacent training, and returned
parameter leaves cast back to their original storage dtype unless
`cast_updates_to_param_dtype=False`. The tree API accepts
`compute_dtype`, `state_dtype`, `master_dtype`, and
`cast_updates_to_param_dtype` across Adam, AdamW, Momentum, Adafactor, and
Lion. Hyperparameters, integer steps, dtype policy fields, and casts are
treated as nondifferentiable; parameter/state tensor outputs participate in
VJP/JVP rules.

Attention-family ops support fp32 accumulation for fp16/bf16 inputs. Linear
and recurrent variants (`lightning_attention`, `gated_deltanet`,
`kimi_delta_attention`, `modified_delta_attention`, and hybrid policies) accept
optional recurrent `state`; when `return_state=True`, they return
`(output, new_state)` and default recurrent state storage to fp32.

Reasoning RL helpers are public as both `tessera.rl.<name>` and
`tessera.ops.<name>`. `RolloutBatch` stores `logp_new`, `logp_old`, optional
`ref_logp`, rewards, mask, and free-form metadata for post-training loops.
PPO/GRPO/CISPO losses support masks, reference-policy KL, and
`reduction={"none","sum","mean"}`; CISPO clips importance weights directly and
uses the clipped weight as a detached multiplier on the log-prob objective.

| Operation | Signature | Effect | Current behavior |
|-----------|-----------|--------|------------------|
| `gemm(A, B)` | `(array, array) → array` | `pure` | `np.matmul(A, B)` |
| `matmul(A, B)` | `(array, array) → array` | `pure` | Alias for `gemm` |
| `stop_gradient(x)` | `(array) → array` | `pure` | Identity in primal execution and a canonical compiler/tape gradient barrier: its input is inactive in reverse mode and its VJP is zero. It is consumed before physical backend dispatch and intentionally has no architecture-owned arithmetic lane; Graph IR op `tessera.stop_gradient`. |
| `batched_gemm(A, B)` | `(array, array) → array` | `pure` | Batched `np.matmul` reference |
| `es_low_rank_correction(x, member_ids, key, *, out_dim, rank, sigma, epoch=0, score="gaussian", antithetic=True, numeric_policy=None)` | `(array, array, key) → array` | `pure` | Content-addressed EGGROLL rank-1 correction. With member IDs and key fixed it is linear in `x`, has a compiler JVP and a proven mathematical transpose; member IDs and key are non-differentiable identities, and native reverse lowering remains open. The member-RNG-v1 identity is SplitMix64→Philox4x32→Box–Muller; fp32 packages execute on gfx1151 and Zen 5 AVX-512. Apple/NVIDIA, rank>1, and integer/VNNI numeric-policy lanes remain fail-closed. |
| `bmm(A, B, epilogue=None)` | `(array, array) → array` | `pure` | Batched matmul (rank-3+) with shared-`[1,K,N]`-B broadcasting; Apple GPU `tessera_apple_gpu_bmm_{f32,f16}` (`metal_runtime`) |
| `fake_quantize(x, ...)` | `(array, ...) → array` | `pure` | QAT fake-quantize with straight-through gradient (`tessera.quantization`) |
| `einsum(spec, *tensors)` | `(str, arrays...) → array` | `pure` | `np.einsum` reference |
| `factorized_matmul(A, B, rank)` | `(array, array) → array` | `pure` | Low-rank SVD reference over `A @ B` |
| `grouped_gemm(x, weights, group_sizes, *, kind="contiguous", alignment=None, quant=None)` | `(array, array, array) → array` | `pure` | Ragged grouped matmul (MoE expert-FFN core): each contiguous token group `e` is multiplied by `weights[e]`; Graph IR op `tessera.grouped_gemm`. `kind` selects the grouped-layout family (masked/k_grouped rejected); `quant` runs a dequant-on-host FP8/NVFP4 path. Apple GPU fused MSL / per-group MPS matmul |
| `moe_swiglu_block(x, w_gate, w_up, w_down, group_sizes, *, kind="contiguous", alignment=None, quant=None)` | `(array, array, array, array, array) → array` | `pure` | Local SwiGLU-fused MoE expert FFN: `grouped_gemm(x,W_gate)`/`grouped_gemm(x,W_up)` → `silu_mul` → `grouped_gemm(·,W_down)`; Graph IR op `tessera.moe_swiglu_block`. Honors the grouped-layout contract + `quant`; metal_runtime on Apple GPU. MegaMoE precursor (no dispatch/combine) |
| `dequant_matmul(x, packed_w, *, backend="reference")` | `(array, PackedQuantTensor) → array` | `pure` | Fused dequantize-into-GEMM (model-class roadmap M1): `y = x @ dequant(packed_w)` with an fp32 accumulator, evaluated group-wise over packed INT4/INT8/FP8 codes + a separate per-group scale operand; Graph IR op `tessera.dequant_matmul`. `backend="apple_gpu"` runs the per-group matmuls on the Metal lane (composed; fused dequant MSL kernel pending) |
| `dequant_grouped_gemm(x, packed_experts, group_sizes, *, backend="reference")` | `(array, list[PackedQuantTensor], array) → array` | `pure` | Quantized M-grouped grouped GEMM (M2 MoE expert-FFN core): token block `e` is matmul'd by expert `e`'s packed weight via `dequant_matmul`; Graph IR op `tessera.dequant_grouped_gemm` |
| `quantized_matmul(x, w_packed, scales, biases, *, group_size=64)` | `(array, array, array, array) → array` | `pure` | P3 packed-weight int4 quantized matmul: `y = x @ dequant(w[N,K])^T` where `w` is packed 4-bit codes (uint8, 2 nibbles/byte = 0.5 B/weight, ~8× less weight traffic than `dequant_matmul`'s f32 codes) + per-group affine `scale·code + bias`; Graph IR op `tessera.quantized_matmul`. Apple GPU lane `tessera_apple_gpu_quantized_matmul_i4_{f32,f16,tiled_f32}` (`runtime.apple_gpu_quantized_matmul_i4`); **full `@jit(target="apple_gpu")` artifact dispatch wired** (envelope `quant_matmul` lane + C++ `isAppleGpuRuntimeOp` mirror → `metal_runtime`) |
| `nn.functional.moe_layer(x, W_router, W_gate, W_up, W_down, *, top_k=1, normalize_weights=True, capacity_factor=0.0, kind="contiguous", alignment=None, quant=None)` | `(array, array, array, array, array) → array` | `pure` | Single-device top-k SwiGLU MoE layer: `route_tokens` (top-k gating) → gather tokens into expert order → `moe_swiglu_block` → scatter-add weighted combine. Heavy expert FFN on GPU grouped-GEMM lanes; routing/permute/combine host-side (data-dependent). Last local rung before distributed MegaMoE (no token all-to-all / comm overlap) |
| `tri_solve(A, b, lower=True)` | `(array, array) → array` | `pure` | Triangular `np.linalg.solve` reference |
| `cholesky(A)` | `(array) → array` | `pure` | `np.linalg.cholesky` reference |
| `cholesky_solve(L, b)` | `(array, array) → array` | `pure` | Solve `(L Lᵀ) x = b` from the Cholesky factor (LAPACK `potrs` analogue) |
| `lu(A)` | `(array) → tuple` | `pure` | LAPACK `getrf`-style `(packed_lu, pivots)` via `scipy.linalg.lu_factor` |
| `qr(A)` | `(array) → tuple` | `pure` | `np.linalg.qr` reference |
| `svd(A)` | `(array) → tuple` | `pure` | `np.linalg.svd(..., full_matrices=False)` reference |
| `eigh(S)` | `(array) → tuple` | `pure` | Symmetric eigendecomposition `(w, Q)`; input symmetrized. Eigenvector coupling `1/(w_j - w_i)` fails closed at a crossing under the declared `degeneracy_policy` |
| `det(A)` | `(array) → array` | `pure` | Determinant; `d(det A) = det(A)·tr(A⁻¹ dA)`, so `∇det = det(A)·A⁻ᵀ` |
| `logdet(A)` | `(array) → array` | `pure` | `log det A` for positive determinant; `∇ = A⁻ᵀ`. A negative determinant is an error, not `log|det|` |
| `inv(A)` | `(array) → array` | `pure` | Matrix inverse; the derivative is the operator `-A⁻¹ dA A⁻¹`, never the `n²×n²` Jacobian `-(A⁻ᵀ⊗A⁻¹)` |
| `solve(A, b)` | `(array, array) → array` | `pure` | `A x = b`; the adjoint is one transposed solve plus an outer product |
| `trace(A)` | `(array) → array` | `pure` | Matrix trace over the last two axes; linear, so its VJP is its transpose |
| `kron(A, B)` | `(array, array) → array` | `pure` | Kronecker product, batch-aware. Never materialize it against a `vec`: `(B⊗C)vec(Y) = vec(C Y Bᵀ)` turns `Θ(n⁴)` into two GEMMs |
| `vec(A)` | `(array) → array` | `pure` | **Column-major** vectorization `(..., m, n) → (..., m·n)` — the convention that makes the Kronecker identity hold as written |
| `matrix_power(A, n=1)` | `(array) → array` | `pure` | Integer matrix power, negative `n` via the inverse |
| `norm(A, ord="fro")` | `(array) → array` | `pure` | Matrix norm; `ord` is a semantic key (`fro`, `nuc`) and never defaults to another norm. `∇‖A‖_F = A/‖A‖_F` |
| `layer_norm(x, eps=1e-5)` | `(array) → array` | `pure` | NumPy layer norm |
| `group_norm(x, num_groups, weight=None, bias=None, eps=1e-5)` | `(array) → array` | `pure` | GroupNorm; Graph IR op `tessera.group_norm`; apple_gpu folds the normalized axes to last + runs the layer_norm row-op on GPU |
| `instance_norm(x, weight=None, bias=None, eps=1e-5)` | `(array) → array` | `pure` | InstanceNorm; Graph IR op `tessera.instance_norm`; apple_gpu composes it from the rowop + reduce lanes |
| `weight_norm(weight, axis=0, eps=1e-12)` | `(array) → array` | `pure` | WeightNorm; Graph IR op `tessera.weight_norm`; apple_gpu uses the GPU sum-reduce lane for ‖w‖ |
| `softmax(x, axis=-1)` | `(array) → array` | `pure` | NumPy softmax |
| `softmax_safe(x, axis=-1)` | `(array) → array` | `pure` | Stable NumPy softmax alias |
| `sparsemax(x, axis=-1)` | `(array) → array` | `pure` | Sparse simplex projection with a support-set VJP. Python-reference execution; no physical backend lowering is claimed. |
| `entmax15(x, axis=-1, n_iter=30)` | `(array) → array` | `pure` | 1.5-entmax relaxation with a support-aware VJP. Python-reference execution; no physical backend lowering is claimed. |
| `soft_top_k(x, k, tau=1.0, axis=-1)` | `(array) → array` | `pure` | Exact-mass sigmoid top-k relaxation with an implicit-threshold VJP. Python-reference execution; no physical backend lowering is claimed. |
| `gumbel_softmax(logits, tau=1.0, axis=-1, noise=None)` | `(array) → array` | `pure` | Tempered Gumbel-softmax relaxation; explicit `noise` makes sampling dataflow-visible. Python-reference execution; no physical backend lowering is claimed. |
| `perturbed_argmax(x, sigma=1.0, n_samples=500, seed=0, axis=-1)` | `(array) → array` | `pure` | Seeded Monte-Carlo perturbed-optimizer relaxation and score-function VJP. Python-reference execution; no physical backend lowering is claimed. |
| `reduce(x, op="sum", axis=None, keepdims=False)` | `(array) → array` | `pure` | NumPy sum reduction; non-sum reductions planned |
| `sum(x, axis=None, keepdims=False)` | `(array) → array` | `pure` | Alias for `reduce(..., op="sum")` |
| `count_nonzero(x, axis=None, keepdims=False)` | `(array) → array` | `pure` | LDT candidate-cardinality reduction (`(x != 0).sum`); Graph IR op `tessera.count_nonzero` |
| `popcount(x)` | `(array) → array` | `pure` | LDT per-element set-bit count of an integer/bitmask tensor; Graph IR op `tessera.popcount` |
| `masked_categorical(logits, mask, key=None)` | `(array, array) → array` | `random` | LDT masked categorical decision: greedy `argmax` over the candidate mask (`key=None`) or Gumbel-max sample; Graph IR op `tessera.masked_categorical` |
| `clifford_geometric_product(a, b)` | `(array, array) → array` | `pure` | GA Cl(3,0) geometric product over flat 8-coefficient multivectors; canonical `tessera.ops` projection of `tessera.ga.geometric_product`; apple_gpu routes to the cl30 MSL kernel; Graph IR op `tessera.clifford_geometric_product` |
| `clifford_wedge(a, b)` | `(array, array) → array` | `pure` | GA Cl(3,0) outer (wedge) product; Graph IR op `tessera.clifford_wedge` |
| `clifford_left_contraction(a, b)` | `(array, array) → array` | `pure` | GA Cl(3,0) left contraction; Graph IR op `tessera.clifford_left_contraction` |
| `clifford_inner(a, b)` | `(array, array) → scalar/array` | `pure` | GA Cl(3,0) inner product (scalar-valued); Graph IR op `tessera.clifford_inner` |
| `clifford_rotor_sandwich(rotor, x)` | `(array, array) → array` | `pure` | GA Cl(3,0) rotor conjugation `R x R†` (the GA rotation of `x`); apple_gpu routes to the cl30 kernel; VJP/JVP composed from the geometric-product + reverse rules; Graph IR op `tessera.clifford_rotor_sandwich` |
| `clifford_reverse(a)` | `(array) → array` | `pure` | GA Cl(3,0) reverse involution; Graph IR op `tessera.clifford_reverse` |
| `clifford_grade_involution(a)` | `(array) → array` | `pure` | GA Cl(3,0) grade involution; Graph IR op `tessera.clifford_grade_involution` |
| `clifford_conjugate(a)` | `(array) → array` | `pure` | GA Cl(3,0) Clifford conjugation; Graph IR op `tessera.clifford_conjugate` |
| `clifford_grade_projection(a, grade)` | `(array) → array` | `pure` | GA Cl(3,0) grade-`k` projection (grade passed positionally or `grade=`/`k=`); Graph IR op `tessera.clifford_grade_projection` |
| `clifford_hodge_star(a)` | `(array) → array` | `pure` | GA Cl(3,0) Hodge star `⋆ω = reverse(ω)·I` (pointwise, linear); apple_gpu routes to the cl30 kernel; VJP/JVP via the constant transpose; Graph IR op `tessera.clifford_hodge_star` |
| `clifford_ext_deriv(field, spacing=None)` | `(array) → array` | `pure` | GA Cl(3,0) exterior derivative `dω = Σ_i e_i ∧ ∂_i ω` on a sampled field `(*spatial, 8)`; linear finite-difference stencil; VJP = exact discrete adjoint; Graph IR op `tessera.clifford_ext_deriv` |
| `clifford_vec_deriv(field, spacing=None)` | `(array) → array` | `pure` | GA Cl(3,0) geometric gradient `∂F = Σ_i e_i · ∂_i F` on a sampled field; linear stencil; VJP = exact discrete adjoint; Graph IR op `tessera.clifford_vec_deriv` |
| `clifford_codiff(field, spacing=None)` | `(array) → array` | `pure` | GA Cl(3,0) codifferential `δω = (-1)^(n(k+1)+1) ⋆d⋆ω` on a sampled field — the grade-dependent sign is part of the contract (corrected 2026-09-02): without it the operator returns `+div` on a vector field where δ is `-div`, and is not adjoint to `clifford_ext_deriv`. Non-degenerate Euclidean signatures only; `q > 0` and `r > 0` fail closed. Linear; VJP = `hodge*∘ext*∘hodge*` composed with the SAME per-grade sign table (δ = S∘⋆d⋆ with S diagonal and self-adjoint, so δ* = (⋆d⋆)*∘S); Graph IR op `tessera.clifford_codiff` |
| `clifford_exp(a)` | `(array) → array` | `pure` | GA Cl(3,0) multivector exponential (closed-form Euler for pure bivectors, power series otherwise); apple_gpu routes to the cl30 kernel; VJP/JVP via non-commutative series differentiation; Graph IR op `tessera.clifford_exp` |
| `clifford_log(a)` | `(array) → array` | `pure` | GA Cl(3,0) multivector logarithm (closed-form rotor log `(θ/2)·B̂`); VJP/JVP via the analytic rotor-log derivative; Graph IR op `tessera.clifford_log` |
| `clifford_norm(a)` | `(array) → scalar/array` | `pure` | GA Cl(3,0) multivector norm (Euclidean); Graph IR op `tessera.clifford_norm` |
| `clifford_norm_squared(a)` | `(array) → scalar/array` | `pure` | GA Cl(3,0) squared norm; Graph IR op `tessera.clifford_norm_squared` |
| `ebm_self_verify(energies, candidates, beta=None)` | `(array, array) → array` | `pure` | EBM candidate reduction: hard argmin (`beta=None`) or differentiable soft-min (`beta>0`); canonical `tessera.ops` projection of `tessera.ebm.self_verify`; apple_gpu routes to the EBM MSL kernel; Graph IR op `tessera.ebm_self_verify` |
| `ebm_refinement(y0, grad, eta, T)` | `(array, array) → array` | `pure` | EBM fixed-gradient refinement `y0 − T·eta·grad` (T inner steps); Graph IR op `tessera.ebm_refinement` |
| `ebm_inner_step(y, grad, eta, noise_scale=0.0)` | `(array, array) → array` | `pure` | EBM single Langevin/SGD inner step `y − eta·grad` (+ optional noise); Graph IR op `tessera.ebm_inner_step` |
| `ebm_langevin_step_philox(y, grad, seed, counter, *, eta, temperature, noise_scale=None)` | `(array, array, int64[1], int64[4]) → array` | `random` (seed/counter identity) | Langevin step `y − eta·grad + noise_scale·z` with `z` drawn from Philox-4x32-10 over `(seed, counter)` (per-element counter `(c0+i, c1, c2, c3)`, first Box-Muller lobe); `noise_scale` defaults to `sqrt(2·eta·temperature)`. Graph IR op `tessera.ebm.langevin_step_philox`; executes on the x86 / ROCm compiled lanes (`x86_ebm_langevin_compiled`, `rocm_ebm_langevin_compiled`) |
| `gelu(x)` | `(array) → array` | `pure` | NumPy GELU |
| `tanh(x)` | `(array) → array` | `pure` | NumPy tanh |
| `softcap(x, *, cap)` | `(array) → array` | `pure` | Gemma-style logit soft-cap `cap·tanh(x/cap)` (bounds to `(-cap, cap)`); VJP+JVP registered |
| `add(x, y=None, scalar=None)` | `(array, array/scalar) → array` | `pure` | NumPy addition; also used by Python frontend binary `+` lowering |
| `mul(x, y=None, scalar=None)` | `(array, array/scalar) → array` | `pure` | NumPy multiplication; also used by Python frontend binary `*` lowering |
| `relu(x)` | `(array) → array` | `pure` | NumPy ReLU |
| `silu(x)` | `(array) → array` | `pure` | NumPy SiLU |
| `silu_mul(a, b)` | `(array, array) → array` | `pure` | Fused `silu(a) * b` primitive — anchors the SwiGLU `matmul → silu_mul → matmul` 3-op chain that the Schedule IR fusion recognizer collapses into `tessera.swiglu_fused` for backends with a fused MLP-block kernel |
| `sigmoid(x)` | `(array) → array` | `pure` | NumPy sigmoid |
| `sin(x)` | `(array) → array` | `pure` | NumPy sine |
| `adam(param, grad, moment1, moment2, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, step=1)` | `(array,array,array,array) → tuple` | `pure` | Functional NumPy Adam step; math/state default to fp32 and outputs cast back to param dtype |
| `adamw(params, grads, state=None, ...)` | `(tree,tree,dict?) → tuple` | `pure` | Tree-structured AdamW optimizer step from `tessera.optim` |
| `momentum(params, grads, state=None, lr, momentum=0.9, ...)` | `(tree,tree,dict?) → tuple` | `pure` | Tree-structured SGD with momentum |
| `nesterov(params, grads, state=None, lr, momentum=0.9, ...)` | `(tree,tree,dict?) → tuple` | `pure` | Nesterov momentum step with explicit velocity state; Graph IR op `tessera.nesterov` |
| `adafactor(params, grads, state=None, ...)` | `(tree,tree,dict?) → tuple` | `pure` | Memory-efficient Adafactor with factored fp32 accumulator slots for matrix leaves |
| `lion(params, grads, state=None, ...)` | `(tree,tree,dict?) → tuple` | `pure` | Lion optimizer with stop-gradient sign update and fp32 momentum slots |
| `adagrad(params, grads, state=None, lr=1e-2, eps=1e-8, ...)` | `(tree,tree,dict?) → tuple` | `pure` | MSW-3 Adagrad, per `def:determ_adagrad` eq. (1); undecayed running sum of squared gradients, `eps` OUTSIDE the root; Graph IR op `tessera.adagrad` |
| `rmsprop(params, grads, state=None, lr=1e-3, beta=0.9, eps=1e-8, bias_adjusted=False, ...)` | `(tree,tree,dict?) → tuple` | `pure` | MSW-3 RMSprop, per `def:determ_RMSprop` eq. (1)-(2); `bias_adjusted=True` selects `def:determ_RMSprop_bias`, dividing the second moment by `1 - beta**n` before the root; Graph IR op `tessera.rmsprop` |
| `adadelta(params, grads, state=None, beta=0.9, delta=0.9, eps=1e-6, lr=1.0, ...)` | `(tree,tree,dict?) → tuple` | `pure` | MSW-3 Adadelta, per `def:determ_adadelta` eq. (1)-(4); learning-rate free by construction — `lr` is a Tessera extension whose default 1.0 reproduces the definition; Graph IR op `tessera.adadelta` |
| `shampoo(params, grads, state=None, lr=1e-3, eps=1e-4, ...)` | `(tree,tree,dict?) → tuple` | `pure` | MSW-3 Shampoo, per `def:determ_Shampoo` eq. (1)-(4); two-sided full-matrix preconditioning `L^(-1/4) G R^(-1/4)`, rank-1 treated as `d x 1`, rank 0 and rank ≥ 3 refused; state is not param-shaped so `op_catalog` deliberately declares no shape rule; Graph IR op `tessera.shampoo` |
| `midpoint_sgd(params, grad_fn, state=None, lr, ...)` | `(tree,callable,dict?) → tuple` | `pure` | MSW-3 explicit midpoint SGD, per `def:midpointSGD` eq. (1); takes a gradient FUNCTION rather than a gradient, because the method re-evaluates the gradient at a probe point that does not exist until the first is known; stateless; Graph IR op `tessera.midpoint_sgd` |
| `linear_general(x, W, bias=None, axis=-1)` | `(array,array,array?) → array` | `pure` | S7 axis-flexible linear projection; Graph IR op `tessera.linear_general` |
| `sgd(params, grads, lr)` | `(array,array) → array` | `pure` | S10 functional SGD reference; Graph IR op `tessera.sgd` |
| `training.loss_sgd(pred, target, dy, param, *, kind, reduction, lr, ...)` | `(array,array,scalar,array) → tuple` | `pure` | Compiler-internal/publicly registered one-step carrier that fuses loss backward into SGD, returns updated parameters plus `dTarget`, and does not materialize `dPrediction`; Graph IR op `tessera.training.loss_sgd` |
| `training.loss_adamw(pred, target, dy, param, m, v, *, kind, reduction, lr, ...)` | `(array,array,scalar,array,array,array) → tuple` | `pure` | Compiler-internal/publicly registered one-step carrier that fuses loss backward into AdamW, returns parameter/moment state plus `dTarget`, and does not materialize `dPrediction`; Graph IR op `tessera.training.loss_adamw` |
| `mse_loss(pred, target, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 MSE criterion; Graph IR op `tessera.loss.mse` |
| `mae_loss(pred, target, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 MAE criterion; Graph IR op `tessera.loss.mae` |
| `huber_loss(pred, target, delta=1.0, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 Huber criterion; Graph IR op `tessera.loss.huber` |
| `smooth_l1_loss(pred, target, beta=1.0, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 SmoothL1 criterion; Graph IR op `tessera.loss.smooth_l1` |
| `log_cosh_loss(pred, target, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 log-cosh criterion; Graph IR op `tessera.loss.log_cosh` |
| `cross_entropy_loss(logits, targets, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 cross-entropy criterion; Graph IR op `tessera.loss.cross_entropy` |
| `binary_cross_entropy_loss(logits, targets, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 BCE-with-logits criterion; Graph IR op `tessera.loss.binary_cross_entropy` |
| `asymmetric_bce(logits, targets, pos_weight=1.0, neg_weight=1.0, reduction="mean")` | `(array,array) → scalar/array` | `pure` | Asymmetric BCE-with-logits (separate false-negative/false-positive weights); reduces to BCE at weights=1; Graph IR op `tessera.loss.asymmetric_bce` |
| `brier_loss(logits, targets, reduction="mean", *, ignore_index=-100)` | `(array,array) → scalar/array` | `pure` | Multiclass Brier score `Σ_k (softmax(z)_k − y_k)²`, a bounded strictly proper scoring rule; Graph IR op `tessera.loss.brier` |
| `binary_brier_loss(logits, targets, reduction="mean")` | `(array,array) → scalar/array` | `pure` | Binary Brier score `(sigmoid(z) − y)²` from logits; Graph IR op `tessera.loss.binary_brier` |
| `ordinal_logistic_loss(logits, targets, reduction="mean", *, ignore_index=-100)` | `(array,array) → scalar/array` | `pure` | CORAL-style ordinal loss over K−1 threshold logits, summed binary cross-entropy against `1[target > j]`; Graph IR op `tessera.loss.ordinal_logistic` |
| `soft_binned_ece(confidences, correct, *, n_bins=15, temperature=1e-3)` | `(array,array) → scalar` | `pure` | Differentiable soft-binned expected calibration error (dataset-level scalar, no `reduction`); Graph IR op `tessera.loss.soft_binned_ece` |
| `z_loss(router_logits, reduction="mean")` | `(array) → scalar/array` | `pure` | ST-MoE/PaLM router z-loss `reduce(logsumexp(logits,-1)²)`; Graph IR op `tessera.loss.z_loss` |
| `load_balance_loss(router_probs, *, assignment=None, reduction="mean")` | `(array) → scalar/array` | `pure` | Switch-Transformer load-balancing aux loss `E·Σ_e f_e·P_e`; Graph IR op `tessera.loss.load_balance_loss` |
| `ddpm_noise_pred_loss(pred_noise, true_noise, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 diffusion noise-prediction criterion; Graph IR op `tessera.loss.ddpm_noise_pred` |
| `score_matching_loss(score, target_score, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 score-matching criterion (½·MSE); apple_gpu routes reduction="mean" to the EBM-loss MPSGraph kernel; Graph IR op `tessera.loss.score_matching` |
| `contrastive_divergence_loss(energy_pos, energy_neg, reduction="mean")` | `(array,array) → scalar/array` | `pure` | EBM Contrastive-Divergence loss `mean(E⁺ − E⁻)`; apple_gpu reduction="mean" → EBM-loss kernel; Graph IR op `tessera.loss.contrastive_divergence` |
| `persistent_cd_loss(energy_pos, energy_persistent_neg, reduction="mean")` | `(array,array) → scalar/array` | `pure` | Persistent Contrastive Divergence (same energy-difference form as CD; persistent negative chain maintained by the caller); Graph IR op `tessera.loss.persistent_cd` |
| `implicit_score_matching_loss(score, divergence_score, reduction="mean")` | `(array,array) → scalar/array` | `pure` | Hyvärinen implicit score matching `mean(½‖s‖² + ∇·s)`; apple_gpu reduction="mean" → EBM-loss kernel; Graph IR op `tessera.loss.implicit_score_matching` |
| `denoising_score_matching_loss(score_noisy, y_clean, y_noisy, sigma, reduction="mean")` | `(array,array,array) → scalar/array` | `pure` | Vincent denoising score matching `mean(½‖s + (ỹ−y)/σ²‖²)`; apple_gpu reduction="mean" → EBM-loss kernel; Graph IR op `tessera.loss.denoising_score_matching` |
| `vlb_loss(terms, reduction="mean")` | `(array) → scalar/array` | `pure` | S11 diffusion VLB reducer; Graph IR op `tessera.loss.vlb` |
| `kl_divergence(p_log_probs, q_probs, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 KL divergence; Graph IR op `tessera.loss.kl_divergence`; apple_gpu composes it from the exp/log/sub/mul/sum opcode lanes |
| `js_divergence(p_probs, q_probs, reduction="mean")` | `(array,array) → scalar/array` | `pure` | S11 Jensen-Shannon divergence; Graph IR op `tessera.loss.js_divergence`; apple_gpu composes it from the opcode lanes |
| `normalize_group_advantages(rewards, group_axis=1)` | `(array) → array` | `pure` | Reasoning RL helper; normalizes rewards within each prompt/group |
| `ppo_policy_loss(logp_new, logp_old, advantages, ...)` | `(array,array,array) → scalar/array` | `pure` | PPO clipped surrogate loss with optional mask, entropy, and reference-policy KL |
| `grpo_policy_loss(logp_new, logp_old, rewards=None, advantages=None, ...)` | `(array,array,optional array) → scalar/array` | `pure` | GRPO policy loss; derives group-normalized advantages from rewards when needed |
| `cispo_policy_loss(logp_new, logp_old, rewards=None, advantages=None, ...)` | `(array,array,optional array) → scalar/array` | `pure` | CISPO loss; clips importance-sampling weights directly and detaches the clipped weight from the log-prob gradient |
| `rmsnorm(x, eps=1e-5)` | `(array) → array` | `pure` | NumPy RMSNorm reference |
| `rmsnorm_safe(x, eps=1e-6)` | `(array) → array` | `pure` | NumPy RMSNorm reference with safer default epsilon |
| `transpose(x, axes=None)` | `(array) → array` | `pure` | `np.transpose(x, axes)`. Explicit axes, including negative aliases, normalize to a canonical Graph permutation; absent axes reverse all dimensions. |
| `cast(x, dtype)` | `(array, str) → array` | `pure` | `x.astype(dtype)` |
| `arange(start, stop=None, step=1, dtype="fp32")` | `(...) → 1-D array` | `pure` | Theme 9 — `numpy.arange` over `[start, stop)`. Single-arg form starts at 0 |
| `gather(x, indices, axis=0)` | `(array, int-array) → array` | `pure` | Theme 9 — `numpy.take(x, indices, axis=axis)`. VJP scatters via `np.add.at` (correct under repeated indices) |
| `clip(x, min_val=None, max_val=None)` | `(array, float?, float?) → array` | `pure` | Theme 9 — element-wise clamp; either bound may be `None`. Straight-through gradient |
| `masked_fill(x, mask, value)` | `(array, bool-array, scalar) → array` | `pure` | Theme 9 — replace `x` where `mask` is True. Used by attention masks and softmax `-inf` fill |
| `quantize_fp8(x, format="e4m3", scale=None)` | `(array) → (array, float)` | `pure` | Theme 10 — per-tensor symmetric fp8 quantization. `format` is `"e4m3"` (max 448) or `"e5m2"` (max 57344). Returns `(x_q_as_fp32, scale)`. Native cast via `ml_dtypes` when installed; pure-numpy mantissa-snap fallback otherwise |
| `dequantize_fp8(x_q, scale, format="e4m3")` | `(array, float) → array` | `pure` | Theme 10 — inverse of `quantize_fp8`. Pair-wise op so the IR layer can intercept (quantize→dequantize) for fusion |
| `quantize_fp6(x, format="e3m2", scale=None)` | `(array) → (array, float)` | `pure` | Item 2 — fp6 quantization. `format` is `"e2m3"` (max ±7.5; precision-favored) or `"e3m2"` (max ±28; range-favored) |
| `dequantize_fp6(x_q, scale, format="e3m2")` | `(array, float) → array` | `pure` | Item 2 — inverse of `quantize_fp6` |
| `quantize_fp4(x, format="e2m1", scale=None)` | `(array) → (array, float)` | `pure` | Item 2 — fp4 quantization. Only `"e2m1"` supported (Blackwell hardware format) |
| `dequantize_fp4(x_q, scale, format="e2m1")` | `(array, float) → array` | `pure` | Item 2 — inverse of `quantize_fp4` |
| `quantize_nvfp4(x, block_size=16)` | `(array) → (array, scales)` | `pure` | Item 2 — block-scaled fp4 (Blackwell convention). One fp32 scale per `block_size`-element block along the last axis |
| `dequantize_nvfp4(x_q, scales, block_size=16)` | `(array, array) → array` | `pure` | Item 2 — inverse of `quantize_nvfp4` |
| `latent_kv_compress(x, w_dkv)` | `(array, array) → array` | `pure` | Theme 5 — MLA latent compression `c = x @ W_dkv`. Distinct op_name anchors the FlashMLA target-pass match |
| `latent_kv_expand_k(c, w_uk)` / `latent_kv_expand_v(c, w_uv)` | `(array, array) → array` | `pure` | Theme 5 — expand cached latent back to K / V at attention time. Will be absorbed into the score kernel by Phase G FlashMLA pass |
| `rope_split(x, rope_dim)` | `(array) → (array, array)` | `pure` | Theme 5 — split last dim into `(rope_part, no_rope_part)`. Used by MLA's decoupled-RoPE design so positional encoding only touches the small rope_dim slice |
| `rope_merge(rope_part, no_rope_part)` | `(array, array) → array` | `pure` | Theme 5 — inverse of `rope_split`; concatenate along last dim |
| `alibi(num_heads, seq_len, slopes=None)` | `(int,int) → array` | `pure` | S7 ALiBi positional-bias helper |
| `ntk_rope(x, theta, scale=1.0)` | `(array,array) → array` | `pure` | S7 NTK-scaled RoPE wrapper |
| `dropout(x, p=0.1, training=True)` | `(array) → array` | `random` | Bernoulli mask, numpy rng |
| `conv2d(x, weight, bias=None, stride=1, padding=0)` | `(NHWC, HWIO) → NHWC` | `pure` | NumPy NHWC/HWIO reference |
| `conv3d(x, weight, bias=None, stride=1, padding=0)` | `(NDHWC, DHWIO) → NDHWC` | `pure` | NumPy NDHWC/DHWIO reference |
| `qkv_projection(x, W_qkv)` | `(array, array) → tuple` | `pure` | Matmul and split into Q/K/V references |
| `flash_attn(Q, K, V, scale=None, causal=False, dropout_p=0.0, seed=None, attn_bias=None)` | `(array,array,array[,array]) → array` | `pure` / `random` when dropout is active | Naive O(S²) Phase 1; FA-4 Phase 3. Optional additive `attn_bias` (Graph IR operand) — `softmax(scale·Q·Kᵀ + attn_bias)·V`; on Apple GPU routes to `tessera_apple_gpu_flash_attn_bias_*` (`metal_runtime`). |
| `depth_attn(query, sources, eps=1e-6)` | `(array[d], array[m,...,d]) → array[...,d]` | `pure` | Block AttnRes depth-axis attention. The tracer materializes required epsilon and `{storage, softmax, accum}` policy attributes; typed compiler VJP/JVP products are available. Physical backends remain artifact-only pending architecture-owned packages and exact-device proof. |
| `varlen_sdpa(Q, K, V, *, cu_seqlens_q, cu_seqlens_k, causal=False, scale=None)` | `(array,array,array,array,array) → array` | `pure` | Variable-length (packed-sequence) SDPA — the Cosmos-3 "two-way flat attention" contract (`cu_seqlens_q`/`cu_seqlens_k` as first-class operands, independent → rectangular blocks). Graph IR op `tessera.varlen_sdpa` (rank-3 packed streams + rank-1 integer cu_seqlens; verifier pins head axis / head_dim / total_k / per-SM head_dim ceiling). Reference + Apple GPU `metal_runtime` lane in `tessera.nn.varlen` decompose to per-block `flash_attn`; fused FA-3/NATTEN varlen kernels are Phase G/H. |
| `linear_attn(Q, K, V, *, feature_map="elu", state=None, chunk_size=None, decay=None, causal=True)` | `(array,array,array) → array` | `state` | Linear / kernel-feature attention. Recurrent or chunk-parallel forms; optional decay (RetNet/GLA/Mamba2-selective). Returns just `O` — pair with `linear_attn_state` for chained-chunk inference (see attention_variants_plan LA-1) |
| `linear_attn_state(Q, K, V, ...)` | `(array,array,array) → array` | `state` | Companion to `linear_attn` returning the post-update state `(B, H, D_qk, D_v)` |
| `power_attn(Q, K, V, *, state, window=None, deg=2, causal=True)` | `(array,array,array) → array` | `state` | LA-4 — Symmetric power attention (linear-cost). Promoted from the retired `archive/examples/advanced/power_retention/` scaffold |
| `retention(Q, K, V, *, log_g=None, deg=2, chunk=128, causal=True)` | `(array,array,array) → array` | `state` | LA-4 — RetNet-style retention with multiplicative decay |
| `lightning_attention(Q, K, V, ...)` | `(array,array,array) → array/tuple` | `state` | Lightning-style identity-feature linear attention; optional fp32 recurrent state |
| `gated_attention(Q, K, V, gate, ...)` | `(array,array,array,array) → array` | `state` | Softmax attention multiplied by a learned gate |
| `gated_deltanet(Q, K, V, gate=None, beta=None, decay=None, ...)` | `(array,array,array,optional array...) → array/tuple` | `state` | Gated DeltaNet recurrent attention reference |
| `kimi_delta_attention(Q, K, V, ...)` | `(array,array,array,optional array...) → array/tuple` | `state` | Kimi Delta Attention recurrence |
| `modified_delta_attention(Q, K, V, ...)` | `(array,array,array,optional array...) → array/tuple` | `state` | Bounded modified delta-attention recurrence |
| `hybrid_attention(Q, K, V, pattern="...", layer_index=0, ...)` | `(array,array,array) → array/tuple` | `state` | Named Ling/Kimi hybrid attention policy wrapper |
| `multi_head_attention(Q, K, V, num_heads, ...)` | `(array,array,array) → array` | `state` | S7 multi-head attention wrapper over `flash_attn` |
| `gqa_attention(Q, K, V, num_query_heads, num_kv_heads, ...)` | `(array,array,array) → array` | `state` | S7 grouped-query attention wrapper |
| `mqa_attention(Q, K, V, ...)` | `(array,array,array) → array` | `state` | S7 multi-query attention wrapper |
| `mla_decode(Q, K_latent, V_latent, W_k=None, W_v=None, ...)` | `(array,array,array,optional array,optional array) → array` | `state` | S7 MLA decode wrapper over latent expansion and `flash_attn` |
| `mla_decode_fused(x, w_dkv, w_uk, w_uv, q, *, scale=None, causal=False)` | `(array,array,array,array,array) → array` | `state` | MLA-1 — DeepSeek MLA decode block as a single op (result of the Schedule IR `tessera-mla-fusion` pass) |
| `attn_sliding_window(Q, K, V, *, window_size, causal=True)` | `(array,array,array) → array` | `state` | NSA-1 branch — sliding-window dense local attention |
| `attn_local_window_2d(Q, K, V, *, window=(1,1))` | `(array,array,array) → array` | `state` | Gap 4 — 2D local-window attention for spatial grids (weather/climate, ViT-style local bias); Q/K/V rank-5 `(B, H, Hq, Wq, D)` |
| `attn_compressed_blocks(Q, K_c, V_c)` | `(array,array,array) → array` | `state` | NSA-1 branch — attention over per-block compressed K/V summaries |
| `attn_top_k_blocks(Q, K, V, *, scores, top_k, block_size, causal=True)` | `(array,array,array) → array` | `state` | NSA-1 branch — top-k block-selected attention |
| `deepseek_sparse_attention(Q, K, V, gate_logits=None, ...)` | `(array,array,array,optional array) → array` | `state` | DeepSeek/NSA wrapper composing sliding, compressed, and top-k branches |
| `msa_index_scores(Q, K, *, block_size, scale=None)` | `(array,array) → array` | `pure` | MSA Index Branch — exp-free per-GQA-group KV-block scores `(B, Hkv, Sq, num_blocks)`; differentiable (VJP+JVP). See [MSA](../architecture/workloads/msa.md) |
| `msa_select_blocks(scores, *, top_k, block_size, force_local_block=True, causal=True)` | `(array) → int64-array` | `pure` | MSA Top-k block selection per GQA group — deterministic, forced-local, exp-free; returns sorted block ids `(B, Hkv, Sq, top_k)` (non-differentiable) |
| `msa_sparse_attention(Q, K, V, *, block_size, top_k, force_local_block=True, causal=True, scale=None, return_debug=False)` | `(array,array,array) → array \| (array, dict)` | `state` | MiniMax Sparse Attention exact block-sparse Main Branch over the selected blocks; `top_k == num_blocks` ⇒ dense GQA. `return_debug` adds selected-block ids / coverage / local-block-hit. See [MSA](../architecture/workloads/msa.md) |
| `score_combine(base, delta, *, gamma=1.0)` | `(array,array) → array` | `pure` | Diffusion-guidance (CGG) score composition — `base + gamma·delta`. Compiler-executable: Graph IR `tessera.score_combine` (verifier + `tessera-to-linalg` elementwise lowering). |
| `memory_index_select(indexer_keys, query, *, block_size, threshold=0.5, causal=True, ...)` | `(array,array) → bool-array` | `pure` | LSA selector — sigmoid-threshold historical-block selection (union across layers, empty-selection fallback); returns a boolean block mask |
| `memory_index_score(indexer_keys, query, *, scale=None)` | `(array,array) → array` | `pure` | LSA indexer-training scoring head — `sigmoid(query·keysᵀ·scale)` per-block probabilities; differentiable (closed-form VJP+JVP) so indexer keys are trainable |
| `memory_index_select_ste(indexer_keys, query, *, threshold=0.5, scale=None)` | `(array,array) → array` | `pure` | LSA straight-through selector — hard 0/1 mask forward, sigmoid gradient backward (trains the indexer under hard selection) |
| `lookahead_sparse_attention(Q, K, V, *, window_size, block_size, tau=64, threshold=0.5, causal=True, ...)` | `(array,array,array) → array` | `state` | LSA composite policy — attention over the causal local window ∪ threshold-selected historical blocks (experimental, inference-only) |
| `compress_blocks(K, V, *, block_size, w_compress=None)` | `(array,array) → tuple` | `pure` | NSA-2 — chunk K/V into block_size groups; returns `(K_c, V_c)` per-block summaries (mean or learnable projection) |
| `mor_router(x, w_router, *, max_depth)` | `(array, array) → int64-array` | `pure` | Phase F-MoR — token-choice depth router for Mixture of Recursions. Argmax of the router logits + 1; returns ints in [1, max_depth] |
| `mor_partition(x, depth, *, step)` | `(array, int64-array) → bool-array` | `pure` | Phase F-MoR — bool mask of tokens whose target depth ≥ step (1-indexed) |
| `mor_scatter(full, updated, mask)` | `(array, array, bool-array) → array` | `pure` | Phase F-MoR — write `updated` values into `full` at masked positions (frozen-token semantics for the unselected rows) |
| `moe(x, experts)`, `moe_dispatch(x, route)`, `moe_combine(partials, inverse_route)` | `(array, ...) → array` | `collective` | Reference/mock transport helpers; distributed execution planned |
| `all_reduce(x, op="sum")` | `(array) → array` | `collective` | Single-rank/mock no-op unless using explicit mock collective helpers |
| `reduce_scatter(x, op="sum", axis=0)` | `(array) → array` | `collective` | Single-rank/mock no-op unless using explicit mock collective helpers |
| `all_gather(x, axis=0)` | `(array) → array` | `collective` | Single-rank/mock no-op unless using explicit mock collective helpers |
| `all_to_all(x, axis=0)` | `(array) → array` | `collective` | Single-rank/mock no-op; MoE planner tests cover planning behavior |
| `rng_uniform(shape, dtype="fp32", seed=None, lo=0.0, hi=1.0)` | `(shape) → array` | `random` | NumPy generator helper |
| `rng_normal(shape, dtype="fp32", seed=None, mean=0.0, std=1.0)` | `(shape) → array` | `random` | NumPy generator helper |
| `rng_philox_uniform(key, counter, *, shape, dtype="fp32", lo=0.0, hi=1.0)` | `(tensor<2xi64>, tensor<1xi64>) → array` | `pure` | Explicit counter-based Philox Graph op. The key/counter operands make replay identity part of SSA; x86/AVX-512 and gfx1151 execute native distribution transforms. Apple/NVIDIA remain architecture-owned follow-ups. |
| `rng_philox_normal(key, counter, *, shape, dtype="fp32", mean=0.0, std=1.0)` | `(tensor<2xi64>, tensor<1xi64>) → array` | `pure` | Explicit counter-based Philox Graph op with Box–Muller transform. It is constant noise under AD unless an operation explicitly declares a pathwise or score-function estimator; x86/AVX-512 and gfx1151 have native consumers. |
| `fused_epilogue(x, bias=None, activation="linear")` | `(array) → array` | `pure` | Applies bias + activation |
| `game_subset_zeta(v)`, `game_subset_mobius(v)`, `game_superset_zeta(v)`, `game_superset_mobius(v)` | `([..., 2^n]) → [..., 2^n]` | `pure` | Coalition-lattice zeta/Möbius butterflies (GAME_THEORY_PLAN G1; `python/tessera/game/`). Linear, declared transposes (subset ↔ superset), fp64 results by the §6 numerics mandate; trailing axis must be `2^n` (fail closed). |
| `game_coalition_marginal(v)` | `([..., 2^n]) → [..., n, 2^n]` | `pure` | Per-player bit-flip marginals `∂_i v(S) = v(S) − v(S Δ {i})`; linear, self-adjoint per player. |
| `game_semivalue(vhat, weights)` | `([..., 2^n], [n+1]) → [..., n]` | `pure` | Weight-parameterized value in the Möbius basis: `Φ_i = Σ_{T∋i} w(\|T\|)·v̂(T)`. Shapley = `w(t)=1/t`, Banzhaf = `w(t)=2^(1−t)` — one contraction, every probabilistic value a weight vector. |
| `game_boltzmann_value(v, *, temperature)` | `([..., 2^n], scalar) → [..., n]` | `pure` | `E^T_i(v) = Σ_S ∂_i v(S)·softmax(v/T)_S` — softmax-weighted marginals (flash-attention-style online softmax on the kernel tier). `T < 0` is legal (min-seeking); `T == 0` fails closed. Closed-form VJP registered, FD-checked. |
| `game_coalition_excess(v, x)` | `([..., 2^n], [..., n]) → [..., 2^n]` | `pure` | `e(S,x) = v(S) − Σ_{i∈S} x_i` — the core/nucleolus separation quantity; jointly linear, declared transpose. |
| `game_mex(values, segment_ids, *, num_segments)` | `(int[], int[]) → int[num_segments]` | `pure` | Segmented minimum excludant (Grundy numbers); integer-valued, non-differentiable (no VJP — a gradient path through it raises). Nim-sums ride the existing `bitwise_xor`. |
| `tridiagonal_solve(dl, d, du, b)` | `([n], [n], [n], [..., n]) → [..., n]` | `pure` | Thomas-algorithm tridiagonal solve (PDE §III.1, Crank–Nicolson). fp64 accumulation, rhs storage dtype preserved; zero pivots fail closed; VJP is the transpose solve (adjoint system), so reverse-mode AD is O(n) with no unrolling. |
| `fft(x, axis=-1)`, `ifft(xf, axis=-1)`, `rfft(x, axis=-1)`, `irfft(xf, axis=-1, n=None)` | `(array) → array` | `pure` | NumPy FFT helpers |
| `stft(x, win, hop)`, `istft(xf, win, hop)` | `(array, array) → array` | `pure` | NumPy FFT-derived windowed transform references |
| `spectral_filter(Xf, Hf)` | `(array, array) → array` | `pure` | Frequency-domain multiply reference |
| `dct(x, type=2, axis=-1)` | `(array) → array` | `pure` | NumPy FFT-derived DCT helper |
| `spectral_conv(x, w)` | `(array, array) → array` | `pure` | NumPy spectral convolution helper |
| `spmm_coo(A_coo, B)` | `(sparse/dense, array) → array` | `pure` | Dense fallback or simple COO tuple reference |
| `spmm_csr(A_csr, B)` | `(sparse/dense, array) → array` | `pure` | Dense fallback or simple CSR tuple reference |
| `sddmm(A, B, mask)` | `(array, array, array) → array` | `pure` | Dense sampled matmul reference |
| `bsmm(X, W_bsr)` | `(array, array) → array` | `pure` | Dense fallback block-sparse matmul reference |
| `segment_reduce(x, seg_ids, op="sum")` | `(array, array) → array` | `pure` | NumPy segment reduction reference |
| `rearrange(x, layout)`, `pack(x, layout)`, `unpack(x)`, `tile_view(x, BM, BN, BK=None)` | `(array, ...) → array` | `pure` / `movement` for materialized pack/unpack | Reference layout helpers; compiler-visible layout metadata |
| `spec_accept(draft, target)` | `(array[P×D], array[P×(D+1)]) → array[3]` | `pure` | SD1 speculative-decode acceptance (Graph IR op `tessera.spec_accept`). Greedy (argmax-match) longest-prefix path over a draft tree; returns `[accepted_path_idx, accepted_prefix_length, bonus_token]` where the bonus is `target[path, length]`. Mirrors the `tessera.speculative` greedy reference (`_ref_spec_accept` / `dflash_linear_verify`). Native ROCm/gfx1151 kernel ships (`--generate-rocm-spec-accept-kernel`); the distribution-preserving Leviathan / rejection-sampling form is `spec_accept_sample` (SD1-2). |
| `spec_accept_sample(draft, target_probs, draft_probs, accept_u, resid_u)` | `(array[D], array[(D+1)×V], array[D×V], array[D], array[1]) → array[D+2]` | `pure` | SD1-2 distribution-preserving (Leviathan) rejection-sampling acceptance (Graph IR op `tessera.spec_accept_sample`). Per position accept iff `accept_u[i]·p_draft ≤ p_target`; on first reject draw a corrected token from the residual `normalize(relu(target−draft))` by CDF inversion of `resid_u`; on full accept draw a bonus from `target_probs`'s extra row. **RNG is explicit** (the uniforms are inputs → deterministic, device-bit-exact); the categorical draw is CDF inversion, not numpy `rng.choice`. Returns `[accepted, t0, …, t_D]` (`accepted+1` valid tokens). Native ROCm/gfx1151 kernel ships (`--generate-rocm-spec-accept-sample-kernel`). Mirrors `dflash.py:dflash_speculative_verify`. |
| `target_verify(tokens, logits)` | `(array[S], array[S×V]) → array[S×V]` | `pure` | SD1-4 speculative-decode target-verification I/O contract (Graph IR op `tessera.target_verify`). Given the verified-position context `tokens` (current committed token + `D` draft tokens, `S = D+1` positions) and the (composed, external) target model's raw `logits` at those positions, returns the contract-shaped per-position target **probabilities** `S×V` (a `softmax` over the vocab) — exactly the `target_probs` operand `spec_accept_sample` consumes (its accept ratio and residual read probabilities). Callers wanting log-probs (`spec_accept_tree_sample` / `batch_verify`) take `log` of the result. A **composed model call**, not a fused kernel: the op pins the `(S × V)` batching contract so the target scoring is explicit enough to batch/fuse; a fused target-verify kernel is a later DK-track concern. |
| `cache_commit(cache, accepted_length)` | `(cache, int) → cache` | `state` | SD1-3 speculative-decode commit (Graph IR op `tessera.cache.commit`, `MemoryEffects<[MemWrite]>` → `EffectLattice` `state`). Advances the KV/SSM cache cursor to keep `accepted_length` tokens (the accepted prefix); drops the rejected draft tail. The IR-visible typed-effect form of `speculative.advance_kv` — no hidden Python mutation (CF0). No device kernel (cursor op). |
| `cache_rollback(cache, num_rejected)` | `(cache, int) → cache` | `state` | SD1-3 speculative-decode rollback (Graph IR op `tessera.cache.rollback`, `MemoryEffects<[MemWrite]>` → `state`). Rewinds the cursor over the last `num_rejected` drafts — `SSMStateHandle.rollback` (ring-buffer rewind) or `KVCacheHandle.trim`. CF0's "speculative rollback via cursor/state handles, not implicit Python state" as a typed effect. |
| `spec_accept_tree_sample(target_log_probs, draft_log_probs, accept_u)` | `(array[P×D], array[P×D], array[P×D]) → array[2]` | `pure` | SD1 tree (multi-path) Leviathan rejection acceptance (Graph IR op `tessera.spec_accept_tree_sample`) — the device form of `speculative.batch_verify`. Over `P` draft paths each `D` deep, accept the draft token at `(p,i)` iff `accept_u[p,i] ≤ exp(target_log_probs[p,i] − draft_log_probs[p,i])`; each path's accepted prefix is the leading run of accepts; returns `[accepted_path_idx, accepted_prefix_length]` for the longest-prefix path (first wins ties). **RNG is explicit** (`accept_u`) → deterministic, device-bit-exact. Native ROCm/gfx1151 kernel ships (`--generate-rocm-spec-accept-tree-sample-kernel`). Generalizes the linear `spec_accept_sample` to a tree and the greedy `spec_accept` to the stochastic rule. |
| `kv_cache_append(cache, key, value)` | `(cache, array, array) → cache` | `state` | Reference in-process KV cache helper |
| `kv_cache_prune(cache, max_entries=None, max_seq=None)` | `(cache) → cache` | `state` | Reference in-process KV cache helper |
| `selective_ssm(x, A, B, C, D=None, initial_state=None)` | `(array, array, array, array, [array, array]) → array` | `state` | Mamba2-style selective state-space scan; closed-form JVP through the recurrence shipped (see `tessera.selective_ssm` Graph IR op) |
| `complex_mul(z, w)` / `complex_div(z, w, eps=1e-12)` / `complex_exp(z)` / `complex_log(z)` / `complex_sqrt(z, branch=0)` / `complex_pow(z, w)` | `(complex, complex) → complex` | `pure` | M7 Visual Complex Analysis pointwise math (Graph IR ops `tessera.complex_mul` / `complex_div` / `complex_exp` / `complex_log` / `complex_sqrt` / `complex_pow`). Fused Apple GPU MSL kernel ships for `complex_mul`/`complex_exp` (fp32). Long-tail (`complex_div`/`log`/`sqrt`/`pow`) runs via Python reference today (fp32-only); fp16/bf16 are planned target dtypes for the NVIDIA WGMMA / ROCm MFMA / Apple GPU MSL kernels that land in Phase G / H / M7 follow-up. |
| `complex_conjugate(z)` / `complex_abs(z)` / `complex_arg(z)` | `(complex) → complex/real` | `pure` | M7 pointwise complex helpers (Graph IR ops `tessera.complex_conjugate` / `complex_abs` / `complex_arg`). CPU reference today is fp32-only; apple_gpu / nvidia_sm90+ / rocm slots are reserved with fp16/bf16 in the planned dtype matrix — those are target dtypes for the future native kernel, not currently-runnable dtypes. |
| `mobius(z, a, b, c, d)` / `mobius_from_three_points(src, dst)` / `stereographic(x, y, z)` | Möbius / projective | `pure` | M7 Möbius transformation family (Graph IR ops `tessera.mobius` / `mobius_from_three_points` / `stereographic`). Fused Apple GPU MSL kernels ship for `mobius` + `stereographic` (fp32). `mobius_from_three_points` runs via Python reference today; native kernel slots reserved on every GPU target with fp32/fp16/bf16 listed as the planned kernel-target dtype set. |
| `cross_ratio(z1, z2, z3, z4)` / `is_concyclic(z1, z2, z3, z4)` / `check_cauchy_riemann(f)` | `(complex×4) → scalar` / certificate | `pure` | M7 projective invariants + holomorphicity certificate (Graph IR ops `tessera.cross_ratio` / `tessera.is_concyclic` / `tessera.check_cauchy_riemann`). Python reference today is fp32; fp16/bf16 on the planned GPU slots are kernel target dtypes only. |
| `dz(f, z0, h=1e-5)` / `dbar(f, z0, h=1e-5)` / `laplacian_2d(f, ...)` | stencils | `pure` | M7 Wirtinger derivatives + Laplacian (Graph IR ops `tessera.dz` / `tessera.dbar` / `tessera.laplacian_2d`, `lowering="stencil"`). Python reference today is fp32; planned GPU dtype matrix (fp32/fp16/bf16) describes the future stencil kernel, not what runs now. |
| `conformal_jacobian(f, z0)` / `conformal_energy_on_sphere(f, ...)` | conformal | `pure` | M7 conformal Jacobian + spherical conformal energy (Graph IR ops `tessera.conformal_jacobian` / `tessera.conformal_energy_on_sphere`). Same dtype semantics as the rest of the M7 long-tail: fp32 reference today; fp16/bf16 are planned kernel-target dtypes. |
| `ebm_energy_quadratic(x, y)` / `ebm_langevin_step(y, energy_fn, eta, temperature, rng_key, *, grad_fn=None)` | `(array, array) → array` / `(array, fn, float, float, key) → (array, key)` | `pure` / `random` | Energy-based-model primitives (Graph IR ops `tessera.ebm.energy_quadratic` / `tessera.ebm.langevin_step`). Quadratic reconstruction energy `E_b = ½·‖x_b − y_b‖²` and one Langevin step `y' = y − η·∂E/∂y + √(2ηT)·ξ`. See the [GA / EBM status card](../status/ga_ebm.md) and generated dashboards for current target execution evidence. |

> **Reading the dtype matrices.** Across the M7 family — and the rest
> of the backend manifest — a dtype tuple is interpreted **against the
> entry's status**: ``status="reference"`` lists dtypes that run
> today via the Python path; ``status="fused"`` lists dtypes the
> native kernel actually supports today; ``status="planned"`` lists
> the target dtype matrix for the **unbuilt** native kernel. fp16 and
> bf16 in a ``planned`` row are explicit kernel-author contracts for
> Phase G / H / M7 follow-up, never claims about what runs in the
> current runtime. See ``BackendKernelEntry.dtypes`` for the
> normative interpretation.

**Operator registry behavior:** `tessera.ops.registry` tracks reference,
lowering, and runtime-kernel handlers. Current public runtime names are mirrored
by `python/tessera/compiler/op_catalog.py`; tests guard this table against drift.

**`flash_attn` parameter details:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `Q` | array | — | Query tensor, shape `[B, H, S, D]` |
| `K` | array | — | Key tensor, shape `[B, H, S, D]` |
| `V` | array | — | Value tensor, shape `[B, H, S, D]` |
| `scale` | `float \| None` | `None` | Attention scale factor. `None` = `1 / sqrt(D)`. |
| `causal` | `bool` | `False` | Apply causal (lower-triangular) mask. |
| `dropout_p` | `float` | `0.0` | Dropout probability in `[0, 1)`. If `> 0`, applies inverted dropout to attention weights. |
| `seed` | `int \| None` | `None` | Optional NumPy RNG seed for deterministic dropout masks. |
| `attn_bias` | `array \| None` | `None` | Optional additive score bias of shape `(B, Sq, Sk)`, broadcastable from `(1, Sq, Sk)`, applied pre-softmax: `softmax(scale·Q·Kᵀ + attn_bias)·V`. The general substrate for structured attention masks (e.g. DFlash sliding-window blocks). On Apple GPU it lowers to `tessera_apple_gpu_flash_attn_bias_{f32,f16,bf16}` (`metal_runtime`); causal + bias applies both masks; a broadcast `(1,Sq,Sk)` bias falls back to the reference. The VJP returns a `dbias` cotangent only when the bias is passed positionally (a recorded input). |
| `bias` | `array \| None` | `None` | Alias of `attn_bias`, including reference attention, JVP/VJP certificates, and frontend tracing. Supplying both non-null operands is rejected. The alias does not widen an architecture's physical bias envelope. |

**`fused_epilogue` activation values:** `"linear"` (identity), `"relu"`, `"gelu"`.

---

## 14. Tensor Annotations

**Module:** `tessera.core.tensor`  
**Import:** `tessera.Tensor`

`tessera.Tensor[dim_name, ...]` is a type annotation for `@jit` function parameters. Symbolic dimension names are used by the `ConstraintSolver`.

**Syntax:**
```python
tessera.Tensor["M", "K"]      # 2D tensor with symbolic dims M, K
tessera.Tensor["B", "H", "S", "D"]  # 4D tensor
```

The subscript creates a `TensorType` with `.dim_names` set to the provided strings. Dimension names must be strings or `...` (Ellipsis, meaning "any size").

**Interaction with constraints:** The string names in `Tensor["M", "K"]` must match the `dim` strings used in `tessera.constraint.Divisible("K", 64)` etc.

---

## 15. Dtype Annotations

**Module:** `tessera.core.tensor` (exported via `tessera.__init__`)

Dtype annotations are used in `@tessera.kernel` parameter signatures to express both the storage type and the read/write privilege. The canonical tensor-attribute and dtype vocabulary is `docs/reference/tessera_tensor_attributes.md`.

| Annotation | Storage dtype | Privilege | Use in |
|------------|---------------|-----------|--------|
| `tessera.f16[..., ...]` | FP16 | Read-only | `@kernel` params |
| `tessera.bf16[..., ...]` | BF16 | Read-only | `@kernel` params |
| `tessera.f32[..., ...]` | FP32 | Read-only | `@kernel` params |
| `tessera.mut_f32[..., ...]` | FP32 | Write-privileged | `@kernel` output params |

The `[..., ...]` subscript specifies dimensionality via Ellipsis (arbitrary shape). These annotations participate in Python's `__class_getitem__` protocol and are validated at `@kernel` decoration time.

### 15.1 Canonical Dtype Helper Module

**Module:** `tessera.dtype`  
**Import:** `import tessera; tessera.dtype` or `from tessera.dtype import ...`

The dtype helper module is the implementation source for canonical dtype
membership, accepted aliases, planned/gated dtype names, and helper-level
promotion inspection.

| API | Purpose |
|-----|---------|
| `Dtype(value)` | Str-compatible wrapper around a canonical dtype name. Aliases normalize at construction. |
| `canonicalize_dtype(value, allow_planned_gated=False)` | Normalize aliases such as `"f32"` / `"float32"` to canonical spellings such as `"fp32"`. |
| `assert_canonical_dtype(value, context=None)` | Canonicalize or raise `TesseraDtypeError` with caller context. |
| `result_type(*dtypes, mode="standard")` | Compute standard helper-level promotion or reject mixed dtypes in `mode="strict"`. |
| `canonical_dtypes()` | Return the canonical dtype set. |
| `planned_gated_dtypes()` | Return recognized but gated dtype names. |
| `dtype_aliases()` | Return accepted alias spellings. |
| `is_canonical_dtype(value)` / `is_planned_gated_dtype(value)` / `is_known_dtype(value)` | Predicate helpers for validation and audits. |

TF32 is not a storage dtype. Use `numeric_policy.math_mode = "tf32"` on
`fp32` storage instead of `dtype="tf32"`.

---

## 16. Error Types

All Tessera exception types are importable from their respective modules. The table below gives the canonical import path for each.

| Exception | Module | Raised when |
|-----------|--------|-------------|
| `TesseraConstraintError` | `tessera.compiler.constraints` | A structural constraint (Divisible/Range/Equal) is violated at `@jit` decoration time when concrete `bindings` are provided. |
| `TesseraEffectError` | `tessera.compiler.effects` | `@jit(deterministic=True)` is applied to a function with unseeded RNG, host I/O, or unknown external work. |
| `TesseraJitError` | `tessera.compiler.jit` | Graph IR emission pipeline failure — malformed IR, unsupported op, or internal compiler error. |
| `TesseraTargetError` | `tessera.compiler.gpu_target` | Invalid `GPUTargetProfile` parameters (e.g. non-power-of-2 `warps_per_cta`, invalid ISA). |
| `TesseraAttnConfigError` | `tessera.compiler.attn_lower` | Invalid `FlashAttnLoweringConfig` parameters (e.g. non-power-of-2 tile size, missing seed for dropout). |
| `TesseraPrivilegeError` | `tessera.distributed.region` (also `tessera.TesseraPrivilegeError`) | Conflicting `Region` privileges on overlapping storage (`write` with anything, or two reductions with different ops; §3). Raised at `@jit` decoration time for aliasing parameter defaults and at call time, before any lowering, for aliasing arguments. Subclass of `TesseraConstraintError`; diagnostic `REGION_PRIVILEGE_CONFLICT`. |
| `MockCollectiveError` | `tessera.testing.mock_collective` | A mock collective fails (shape mismatch) or a rank thread raises an exception or times out. |

---

## 17. Testing Utilities

**Module:** `tessera.testing.mock_collective`  
**Import:** `from tessera.testing import MockRankGroup`

Provides thread-based fake multi-rank execution for testing distributed programs without NCCL, MPI, or CUDA. Phase 1 CPU (numpy) only.

### 17.1 `MockRankGroup`

Simulates `n` ranks using Python threads sharing in-process numpy buffers.

**Signature:**
```python
MockRankGroup(
    n: int,
    mesh_axes: dict[str, int] | None = None,
) -> MockRankGroup
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n` | `int` | — | Total number of ranks (`world_size`). Must be ≥ 1. |
| `mesh_axes` | `dict[str, int] \| None` | `None` | Logical mesh mapping axis name → count. Product of all values must equal `n`. If `None`, defaults to `{"dp": n}`. |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.world_size` | `int` | Total rank count. |
| `.mesh_axes` | `dict[str, int]` | Mesh axis configuration. |
| `.ranks` | `list[MockRank]` | List of `MockRank` objects, one per rank. |

**Methods:**

#### `.run(fn, *, timeout=30.0) -> list[Any]`

Executes `fn(rank: MockRank)` on each rank in a separate Python thread.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fn` | `Callable[[MockRank], Any]` | — | Worker function. Receives a `MockRank` for this rank's collective operations. |
| `timeout` | `float` | `30.0` | Per-thread timeout in seconds. |

Returns a list of per-rank results in rank order. Raises `MockCollectiveError` if any rank raises an exception or times out.

**Exceptions:**

| Exception | Condition |
|-----------|-----------|
| `ValueError` | `n < 1`. |
| `ValueError` | `mesh_axes` product != `n`. |
| `MockCollectiveError` | Any rank raises an exception. |
| `MockCollectiveError` | Any rank times out. |

---

### 17.2 `MockRank`

Per-rank view returned to each worker function by `MockRankGroup.run()`.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `.rank` | `int` | This rank's 0-based index. |
| `.world_size` | `int` | Total number of ranks. |
| `.mesh_axes` | `dict[str, int]` | Mesh axis configuration (shared from group). |

**Methods:**

#### `.all_reduce(tensor, op="sum") -> np.ndarray`

Reduces `tensor` across all ranks using `op`. All ranks receive the result.

Supported ops: `"sum"`, `"max"`, `"min"`, `"prod"`.

#### `.reduce_scatter(tensor, axis=0, op="sum") -> np.ndarray`

All-reduces `tensor` then returns this rank's `1/world_size` slice along `axis`.

Raises `MockCollectiveError` if `tensor.shape[axis]` is not divisible by `world_size`.

#### `.all_gather(tensor, axis=0) -> np.ndarray`

Gathers `tensor` from all ranks and concatenates along `axis`. Returns the full concatenated tensor.

#### `.barrier() -> None`

Waits until all ranks reach this barrier.

---

### 17.3 Usage example

```python
from tessera.testing import MockRankGroup
import numpy as np

group = MockRankGroup(n=4, mesh_axes={"dp": 4})

def worker(rank):
    local = np.ones((256,), dtype=np.float32) * rank.rank
    result = rank.all_reduce(local, op="sum")
    # result == 256 elements, each = 0+1+2+3 = 6
    assert result[0] == 6.0
    return rank.rank

results = group.run(worker)
assert results == [0, 1, 2, 3]
```

**Multi-axis mesh:**
```python
group = MockRankGroup(n=8, mesh_axes={"dp": 4, "tp": 2})
assert group.world_size == 8
assert group.mesh_axes["dp"] == 4
assert group.mesh_axes["tp"] == 2
```

---

## 18. Speculative Decoding (DFlash)

Block-diffusion speculative-decoding draft ([z-lab/dflash](https://github.com/z-lab/dflash),
arXiv:2602.06036). Python reference; the attention core runs on the Apple GPU
`metal_runtime` lane via the `attn_bias` substrate (§13). Greedy speculative
output equals greedy autoregressive decode (proven vs the MLX reference). See
[`docs/architecture/workloads/dflash.md`](../architecture/workloads/dflash.md) for the architecture overview.

### 18.1 `tessera.nn.functional` — attention primitive

| Function | Signature | Notes |
|----------|-----------|-------|
| `block_diffusion_attention` | `(x, x_ctx, *, q_proj, k_proj, v_proj, o_proj, num_heads, num_kv_heads, head_dim, q_norm=None, k_norm=None, cache_keys=None, cache_values=None, rope_fn=None, cache_offset=0, sliding_window=None, scale=None, eps=1e-6, attention_fn=None, return_ctx_kv=False) → array \| (array, k, v)` | One DFlash attention layer: QK-norm, KV injection `concat([context_KV, proposal_KV])`, GQA, rope offsets, full or sliding-window-via-`attn_bias`. Heads fold into batch → rank-3 `flash_attn`. `attention_fn=` routes the core onto a backend; `return_ctx_kv` exposes this step's context KV for caching. |
| `mask_token_block` | `(prev_token, block_size, mask_token_id) → int64[..., block_size]` | Build the draft input block `[prev_token, MASK, …]`. |

### 18.2 `tessera.dflash` — draft model, caches, sampling, generation, training

| Symbol | Kind | Notes |
|--------|------|-------|
| `DFlashConfig`, `DFlashLayerWeights`, `DFlashWeights` | dataclasses | Draft config + weight containers (`x @ W` convention). |
| `DFlashVerification` | dataclass | `accepted: int`, `new_tokens: list[int]`. |
| `DFlashDraft` | `nn.Module` | Stateful wrapper over `DFlashWeights` (Parameters); `from_weights(w, cfg)` / `to_weights()` / `forward(block, target_hidden, *, logits_start=1, cache=None, attention_fn=None)`. |
| `make_rope(head_dim, theta=10000.0)` | factory | `rope_fn(tensor_BHSD, offset)`. |
| `target_feature_projection(target_hidden, fc, hidden_norm, *, eps=1e-6)` | fn | Multi-layer tap → `x_ctx`. |
| `HiddenStateTap`, `capture_target_hidden(layers, layer_ids)` | class / ctx-mgr | Capture + concat target layer outputs (DFlash conditioning). |
| `dflash_decoder_layer[_cached]`, `dflash_draft_forward[_cached]` | fns | Pre-norm attn + SwiGLU; `_cached` thread a `DraftKVCache`. |
| `DraftKVCache`, `RotatingDraftKVCache(num_layers, max_size)` | classes | Per-layer accumulated context KV; rotating bounds the window. |
| `make_sampler(temperature=0.0, top_k=0, top_p=0.0, rng=None)`, `sampler_probs(...)` | fns | Token sampler / truncated distribution. |
| `dflash_linear_verify(draft_tokens, target_tokens)` | fn | Greedy exact-prefix acceptance + bonus. |
| `dflash_speculative_verify(draft_tokens, draft_probs, target_probs, rng)` | fn | Distribution-preserving rejection acceptance (Leviathan). |
| `dflash_step(...)`, `dflash_generate(...)` | fns | One step / stateless-target loop. |
| `dflash_generate_cached(prompt, draft_w, cfg, target, *, max_new_tokens, block_size=None, rope_fn=None, temperature=0.0, top_k=0, top_p=0.0, rng=None, eos_id=None)` | fn | Efficient loop: cached draft + stateful target + sampling. |
| `dflash_position_weights`, `dflash_block_loss`, `dflash_block_loss_grad` | fns | Position-weighted training loss (+ explicit gradient). |
| `apple_gpu_attention_fn` | fn | `attention_fn` that runs the rank-3 core on Apple GPU `metal_runtime`. |

### 18.3 `tessera.dflash_reference` — reference target model

| Symbol | Kind | Notes |
|--------|------|-------|
| `DecoderLMConfig`, `DecoderLayerWeights` | dataclasses | Target config + per-layer weights. |
| `ReferenceDecoderLM` | class | Causal MHA+SwiGLU target: `forward(tokens) → (logits, hidden)` (stateless ground truth), stateful `step(tokens)` / `rollback(n)` / `reset()` / `cache_len`. |
| `random_decoder_lm(cfg, rng)` | fn | Build one with small random weights. |

### 18.4 `tessera.dflash_io` — checkpoint I/O

| Symbol | Notes |
|--------|-------|
| `load_safetensors(path)`, `save_safetensors(path, tensors)` | Dependency-free safetensors numpy reader/writer. |
| `dflash_weights_from_state_dict(sd, cfg, *, embed_tokens, lm_head=None, prefix="model.")` | HF state dict → `DFlashWeights` (transposes `(out,in)` Linear weights). |
| `dflash_weights_to_state_dict(w, *, prefix="model.")` | Inverse (HF layout). |
| `load_dflash_weights(path, cfg, *, embed_tokens, lm_head=None)` / `save_dflash_weights(path, w)` | Read a `z-lab/*-DFlash` draft / save a trained draft. |

### 18.5 `tessera.dflash_serve` — serving

| Symbol | Notes |
|--------|-------|
| `dflash_generate_text(prompt, tokenizer, draft_w, cfg, target, *, max_new_tokens, ...)` | String-in/out via any `encode`/`decode` tokenizer. |
| `DFlashScheduler(draft_w, cfg, target, *, rope_fn=None, default_max_new_tokens=128)` | `.generate(prompt_ids, ...)` / `.generate_text(prompt, tokenizer, ...)`. |

---

## 19. Production Model Graphs (DiffusionGemma)

`tessera.models` hosts compiler-visible, dimension-checked model graphs built
from Tessera primitives. Today it is **DiffusionGemma** — a Gemma-4-calibrated
block-diffusion MoE text model. It is a **contract layer**: a frozen config, a
*shape-only* graph builder for one full text layer at production dimensions, and
a config-aware verifier that rejects mismatched dimensions before any runtime;
plus numpy-reference MoE routing, an entropy-bound sampler, the block-diffusion
step graph + decode loop, and quantization/vision staging manifests. Runtime /
kernel lowering of the block-diffusion region is a subsequent phase.

### 19.1 Config + graph + verifiers

| Symbol | Notes |
|--------|-------|
| `DiffusionGemmaConfig` | Frozen config; defaults to the Gemma 4 26B A4B card (30 layers, 128 experts/8 active+1 shared, hybrid sliding/global attention, p-RoPE, 262144 vocab). |
| `DiffusionGemmaDimError` | Raised by the verifiers on a dimension/config mismatch. |
| `GraphNode`, `TextBlockGraph` | A graph node (op + input/output shapes + attrs) and the ordered-node graph for one text layer. |
| `build_text_block(config)` / `build_lm_head(config)` | Build the shape-only text-layer graph / LM-head node. |
| `verify_config(config)` / `verify_text_block(graph, config)` / `verify_lm_head(node, config)` | Config-aware verifiers. |
| `estimated_param_counts(config)` / `verify_param_budget(config, ...)` | Param-budget estimate + check against the published total/active budget. |

### 19.2 MoE routing (reference)

| Symbol | Notes |
|--------|-------|
| `RoutingPlan` · `route_top_k(logits, k, ...)` | Top-k expert routing. |
| `plan_packing` / `pack_tokens` / `unpack_combine` | Contiguous expert packing + scatter/combine. |
| `moe_forward(...)` / `moe_forward_naive(...)` | Reference MoE expert-FFN forward (grouped vs naive). |
| `synthetic_moe_weights(config, ...)` | Synthetic BF16 expert weights for tests. |

### 19.3 Sampler · block-diffusion step · decode

| Symbol | Notes |
|--------|-------|
| `SamplerConfig` · `SamplerResult` · `temperature_schedule` · `entropy_bound_sample(...)` | Entropy-bounded block sampler + temperature schedule. |
| `BlockDiffusionStepGraph` · `BlockDiffusionStepResult` · `build_block_diffusion_step` / `verify_block_diffusion_step` / `run_block_diffusion_step` | One block-diffusion denoise/predict step (graph + reference runner + its result). |
| `BlockDiffusionDecoder` · `BlockDecodeResult` | The block-diffusion decode loop. |

### 19.4 Staging (quantization / vision / manifest)

| Symbol | Notes |
|--------|-------|
| `QuantizationPlan` · `plan_quantization(...)` | Quantization staging plan. |
| `VisionMetadata` · `default_vision_metadata` / `validate_vision_metadata` / `vision_execution_supported` | Vision-modality staging metadata (encoder deferred). |
| `ModelManifest` · `import_model_metadata(...)` · `StagingError` | Model manifest import + staging error. |

The Gemma logit soft-cap op `tessera.ops.softcap(x, *, cap)` (= `cap·tanh(x/cap)`,
VJP+JVP registered) lands with this model — see §13.

### 19.5 Native execution (`tessera.models.block_diffusion_runtime`)

The executable lowering of the block-diffusion region (the shape-only graph +
verifier in §19.3 is the contract). The canvas-denoiser layer is multi-head GQA
attention — canvas queries over `[encoder_context_KV ++ canvas_KV]`, bidirectional
(the same KV-injection shape as DFlash `block_diffusion_attention`) — plus the
grouped-SwiGLU MoE FFN, composed through `ops.flash_attn` + `moe_swiglu_block`.
``backend="apple_gpu"`` runs the *whole* step on the Apple GPU `metal_runtime`
lane: per-head attention (`attn_bias`/`flash_attn`), grouped MoE
(`moe_swiglu_block`), and the LM-head matmul (MPS). ``attention_fn`` overrides
just the attention backend.

| Symbol | Notes |
|--------|-------|
| `denoise_layer(h, ctx_k, ctx_v, w, config, *, top_k, attention_fn=None, backend="numpy")` | One native canvas-denoiser layer (pre-norm GQA attn + residual, pre-norm MoE + residual). `backend="apple_gpu"` runs attn + MoE on Metal. |
| `run_denoise(canvas_embed, encoder_kv, layer_weights, config, *, num_layers, top_k, attention_fn=None, backend="numpy")` | Stack `num_layers` denoiser layers over the canvas. |
| `execute_block_diffusion_step(canvas_embed, encoder_kv, layer_weights, w_lm, config, *, step, sampler_config, num_denoise_layers, rng_key, top_k, attention_fn=None, backend="numpy")` | One native step: denoiser → LM head → entropy-bound sampler → `BlockDiffusionStepResult`. `backend="apple_gpu"` runs the whole step on Metal. |
| `NativeBlockDiffusionDecoder(config, weights, *, num_denoise_layers, max_steps, sampler_config, top_k, backend="numpy", max_context_blocks=4)` | End-to-end native decode loop: commit/freeze/re-noise over `execute_block_diffusion_step`, projecting committed blocks into per-head encoder KV promoted into a `num_kv_heads` `KVCacheHandle`. `.decode_block(rng_key, sliding=False) -> BlockDecodeResult`. |
| `synthetic_layer_weights(config, *, seed)` / `synthetic_encoder_kv(config, *, context_len, seed)` / `synthetic_decoder_weights(config, *, num_denoise_layers, seed)` | Faithful synthetic per-layer weights / committed context KV / full decoder weights (tests/benchmarks). |

### 19.6 Graph IR region op (`tessera.diffusion_block_step`)

The compiler sees the block-diffusion canvas-denoise step as **one structured
Graph IR op** (`Tessera_DiffusionBlockStepOp`), not the unrolled per-layer
attention/MoE graph. Operands: canvas hidden + committed encoder K/V. Attributes:
`num_denoise_layers`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `causal`
(default false). The verifier enforces the contract — canvas denoising must be
bidirectional (`causal=false`; a causal step is the encoder prefill), GQA heads a
multiple of KV heads, `head_dim ∈ (0, 256]` (GPU attention-kernel envelope). The
Tile→Apple pass recognizes it and tags the region `status="metal_runtime"` (the
per-head attention rides the `attn_bias`/`flash_attn` lane, the MoE the
`moe_swiglu_block` lane). Lit: `tests/tessera-ir/phase8/diffusion_block_step*.mlir`.

---

## 20. Agent-Native MoE Training Stack (`tessera.train`)

`tessera.train` is a compact, PithTrain-inspired MoE training surface
(arXiv:2605.31463) built entirely on Tessera primitives — pure Python, no
torch/jax/flax at runtime (Architecture Decision #23). It is **lazily bound at
the top level**: `import tessera; tessera.train.X` resolves on first attribute
access via the PEP 562 `__getattr__` in `python/tessera/__init__.py`, and
`from tessera import train` works directly. Lazy binding keeps `import tessera`
cheap and avoids an import cycle (the package imports `tessera.ops` /
`tessera.autodiff`).

**Agent-native firewall (hard rule):** nothing under `tessera.train` may import
the compiler's audit/registry machinery (`primitive_coverage`, `op_catalog`,
`backend_manifest`) or any C++/MLIR — those belong behind `@tessera.jit`, the
invisible operator layer. Enforced by
`tests/unit/test_train_agent_native_firewall.py`; the lazy export is locked by
`tests/unit/test_train_top_level_export.py`.

**Status (Phase 1, honest):** runs today on numpy and
`@jit(target="apple_gpu")` (single node). Multi-node throughput (real EP/PP
collectives, DualPipeV overlap, FP8 weight cache) is hardware-gated behind the
Phase G/H NVIDIA/ROCm frontier (`docs/audit/backend/BACKEND_AUDIT.md`).

| Layer | Symbol | Notes |
|-------|--------|-------|
| engine | `MoERouter`, `MoEFeedForward` | Top-k token routing + expert FFN. |
| engine | `top_k_selection`, `load_balancing_loss`, `router_z_loss` | Routing primitive + the two auxiliary MoE losses. |
| engine | `sparse_moe_dispatch` | Real per-expert routing (O(N·k), numerically identical to the dense soft-combine), tape-traceable. |
| models | `Qwen3MoEConfig`, `Qwen3MoEBlock`, `Qwen3MoEModel` | One self-contained Qwen3-style MoE model file, built directly (no plugin registry). |
| models | `TracedMoEPolicy` | Traceable MoE policy for RL post-training. |
| loop | `adamw_step` | Functional AdamW step over the Tier-2 tape. |
| loop | `GRPOConfig`, `grpo_step`, `grpo_surrogate`, `grpo_train_step` | GRPO post-training objective + loop. |

Each model lives in exactly one file under `python/tessera/train/models/` and is
instantiated directly — no string-keyed `ModuleSpec` resolution in the
construction read-path (PithTrain principle 3). Recurring framework tasks ship as
in-repo agent skills under `python/tessera/train/skills/` (one `SKILL.md`
playbook per task, each with a verifiable PASS/FAIL check).

---

## Appendix A: Public Symbol Index

Quick-lookup table of all public symbols and their canonical module paths.

| Symbol | Canonical import |
|--------|-----------------|
| `@tessera.jit` | `tessera.jit` |
| `@tessera.kernel` | `tessera.kernel` |
| `tessera.Region` | `tessera.distributed.region.Region` |
| `tessera.domain.Rect` | `tessera.distributed.domain.Rect` |
| `tessera.dist.Block` | `tessera.distributed.domain.Block` |
| `tessera.dist.Cyclic` | `tessera.distributed.domain.Cyclic` |
| `tessera.dist.Replicated` | `tessera.distributed.domain.Replicated` |
| `tessera.array.from_domain` | `tessera.distributed.array.from_domain` |
| `tessera.index_launch` | `tessera.distributed.launch.index_launch` |
| `tessera.require` | `tessera.require` (top-level no-op; extracted by AST) |
| `tessera.constraint.Divisible` | `tessera.compiler.constraints.Divisible` |
| `tessera.constraint.Range` | `tessera.compiler.constraints.Range` |
| `tessera.constraint.Equal` | `tessera.compiler.constraints.Equal` |
| `tessera.Tensor` | `tessera.core.tensor.Tensor` |
| `tessera.f16` | `tessera.core.tensor` |
| `tessera.bf16` | `tessera.core.tensor` |
| `tessera.f32` | `tessera.core.tensor` |
| `tessera.mut_f32` | `tessera.core.tensor` |
| `GPUTargetProfile` | `tessera.compiler.gpu_target.GPUTargetProfile` |
| `ISA` | `tessera.compiler.gpu_target.ISA` |
| `FlashAttnLoweringConfig` | `tessera.compiler.attn_lower.FlashAttnLoweringConfig` |
| `TesseraConstraintError` | `tessera.compiler.constraints.TesseraConstraintError` |
| `TesseraEffectError` | `tessera.compiler.effects.TesseraEffectError` |
| `TesseraJitError` | `tessera.compiler.jit.TesseraJitError` |
| `TesseraTargetError` | `tessera.compiler.gpu_target.TesseraTargetError` |
| `TesseraAttnConfigError` | `tessera.compiler.attn_lower.TesseraAttnConfigError` |
| `TesseraPrivilegeError` | `tessera.distributed.region.TesseraPrivilegeError` |
| `MockRankGroup` | `tessera.testing.mock_collective.MockRankGroup` |
| `MockRank` | `tessera.testing.mock_collective.MockRank` |
| `MockCollectiveError` | `tessera.testing.mock_collective.MockCollectiveError` |
| `block_diffusion_attention`, `mask_token_block` | `tessera.nn.functional` |
| `DFlashConfig` / `DFlashWeights` / `DFlashDraft` / `dflash_generate_cached` / `make_sampler` / `dflash_speculative_verify` / `dflash_block_loss` (full surface — §18.2) | `tessera.dflash` |
| `ReferenceDecoderLM` / `DecoderLMConfig` / `random_decoder_lm` | `tessera.dflash_reference` |
| `load_dflash_weights` / `save_dflash_weights` / `load_safetensors` / `dflash_weights_from_state_dict` | `tessera.dflash_io` |
| `dflash_generate_text` / `DFlashScheduler` | `tessera.dflash_serve` |
| `DiffusionGemmaConfig` / `build_text_block` / `verify_text_block` / `route_top_k` / `moe_forward` / `entropy_bound_sample` / `BlockDiffusionDecoder` / `plan_quantization` (full surface — §19) | `tessera.models` |


## Explicit packed storage and scaled matmul contracts

### scaled_matmul

The public scaled_matmul(A, B, scale_a, scale_b, *, scale_layout,
numeric_policy, physical_contract, ...) call binds four tensor operands.
Scale layout, numerical policy and the named physical contract are static
Graph attributes, not tensor operands. The Graph result describes logical
M-by-N dimensions; physical packed K dimensions and scale shapes are checked
against the selected contract. A conflicting authored policy must be rejected,
not normalized to a different execution mode. Native availability is bounded
by the owning architecture, layout and storage envelope; registration alone
does not establish execution or batching/AD support.

The named SM120 NVFP4 Graph profile additionally admits static
`batching="shared_rhs_rows"`: logical A[B,M,K], shared B[K,N], A scales
[B,M,ceil(K/16)], B scales [ceil(K/16),N], result [B,M,N]. Native Schedule
flattens batch and row axes without copying, while Graph and checked ABI
retain their separate dimensions. The numerical policy remains exact per K16
block, FP32 accumulation/output, and UE4M3 scales. This named Graph/package
route also admits `batching="independent_rhs"` with B[B,K,N] and B scales
[B,ceil(K/16),N]. Its separate ten-argument ABI carries five buffers and
M/N/K/BatchRows/BatchCount. Rank-three guards and exact compiled batch scalar
checks precede native allocation; each batch owns whole M16 row tiles,
including ragged tails. Neither named route establishes generic Python vmap,
dynamic batching, transpose, or AD support. The named NVFP4 profile requires
exactly `accum` and `execution_mode` in `numeric_policy`, and exactly
`granularity`, `block`, and `format` in `scale_layout`. Directly authored MLIR
and Python packaging use the same contract; additional policy fields require
an explicit native profile instead of being dropped during scheduling.

### Typed FP8 shared-RHS batches

With physical_contract omitted, the typed E4M3 exact block-scale form admits
static batching="shared_rhs_rows": A[B,M,K], shared RHS B[K,N] (or physical
B[N,K] with transposeB=True), A scales [B,M,G], shared B scales [G,C], and
f32 result [B,M,N]. For fp32 scales, G=K/scale_k and C=ceil(N/scale_n).
E8M0 byte scales require block=[1,32], G=K/32, C=N and explicit gated byte
Tensor annotations. Native gfx1201 admission requires whole positive scale
groups, no transposeA and compact row-major storage for each physical operand.
The scale shapes describe logical group/column axes even with transposeB.

The original Graph retains all three logical dimensions. Native Schedule
flattens B*M rows, and Tile binds the original buffers without A/RHS replication
or a Python batch launch loop. The compiler-owned program manifest carries
the batch policy and checks logical output/scale prefixes against the physical
M/N/K ABI. A single native owner retains allocations and completes before
readback. Public native f32 scale JVP preserves batch ranks and executes actual
product/sum SSA members; encoded scales have no implicit straight-through
derivative. These gfx1201 receipts do not establish general batching, linear
transpose, dynamic/nested composition or sibling-target execution.

### Native NVFP4 operand orientation

The named SM120 `scaled_matmul` profile supports static rank-two
`transposeA`/`transposeB` and independent-RHS batch orientations. Transposition
applies to both the logical matrix and its associated K16 scale matrix.
For A storage `[K,M]`, packed bytes have shape `[ceil(K/2),M]` and scales
`[ceil(K/16),M]`; for B storage `[N,K]`, bytes are `[N,ceil(K/2)]` and scales
`[N,ceil(K/16)]`. Independent batches prepend the batch dimension.
`NVFP4Tensor.packed_axis` identifies the contraction axis in the declared
logical storage orientation. Outputs retain `[M,N]` or `[B,M,N]`.

The native Tile loads orient codes and scales directly. Graph validation,
Schedule hashing and checked descriptor shapes preserve that intent; the
production route performs no Python transpose or numerical unpacking.
Shared-RHS row batching admits both A/B orientations. Transposed batched A
uses the batch-aware ABI, preserving each batch's A/scale offsets while B and
its scales remain shared. These
physical storage profiles do not close general linear-transpose AD products.

### Native NVFP4 batch transformation

`from tessera.autodiff import vmap` can transform a primal SM120 `JitFn`
whose body is a direct, unbatched named NVFP4 `scaled_matmul`. Leading axes
`(0, None, 0, None)` map A and its scales with a shared RHS;
`(0, 0, 0, 0)` maps both matrices and both scales independently. Leading axes
(None, 0, None, 0) map RHS matrices/scales with a shared LHS using
batching="shared_lhs". A/its scales retain rank two, B/its scales
have rank three, and output is [B,M,N]. The checked rows/batches ABI carries
one native launch; A is reused without replication or per-member Python
launches. Both operand orientations and odd/ragged K retain their scale
semantics. out_axes=0 is required. Inputs use explicit `NVFP4Tensor` logical metadata
and compact physical byte storage; all mapped extents must agree.

The transform owns a separate JIT specialization/cache and leaves the scalar
owner intact. Scalar symbolic dimension constraints remain bound to the
original logical axes after adding a fresh leading batch symbol. Unmapped
`in_axes=None` (or all-None axes) retains ordinary no-map semantics. It traces scalar logical types, projects batch intent into Graph,
and executes the existing native Schedule/Tile/Target package with one launch.
It performs no per-member buffer slicing, numerical conversion or Python
launch loop. Native verification and checked descriptors retain scale, ragged
K, capacity and batch geometry validation. Other axis arrangements, composed
producers, dynamic batches and transformed AD still require native integration;
this profile does not close general batching or transpose coverage.

### Nested leading NVFP4 maps on SM120

Repeated public `vmap` with the same coupled leading policy supports static
logical batch prefixes for the named SM120 NVFP4 profile. The three policies
above retain every logical prefix extent in Graph MLIR and scale types;
Schedule MLIR flattens their checked product into the existing rows/batches
geometry. Transpose flags apply only to the final two matrix axes. The output
is `[*batch_prefix, M, N]`; a shared operand remains rank two.

The descriptor records `logical_batch_shape` and guards the full output tuple,
so prefixes `[2,3]` and `[3,2]` cannot be rebound despite equal products.
Packing remains on the final matrix axes. The execution performs one native
launch without per-member Python slicing or replication. Mixed nested
policies, dynamic prefixes, nonleading axes and transformed NVFP4 AD require
further integration. This named route does not close generic scaled-matmul
batching or transpose AD.

### Explicit logical NVFP4 host bindings

Ordinary SM120 JIT calls use
tessera.compiler.nvfp4_tensor.NVFP4Tensor(storage, shape, packed_axis) for A
and B. storage is a caller-owned compact uint8 ndarray, and shape gives
the logical NVFP4 dimensions. Two low-nibble-first E2M1 values occupy each
byte along the declared packing axis. A packs its last axis; B packs its
contracting axis (axis zero for shared/rank-two B, axis one for independent
batched B). Odd K uses ceil(K/2) bytes along that axis. Scale operands remain
ordinary uint8 arrays under the existing UE4M3 K16 Graph contract.

The tracer retains logical types and shapes without decoding the matrices.
The native compiler emits the existing eight- or ten-argument descriptor.
The synchronous JIT call validates logical metadata, packing axes and physical
storage, then launches the compiler image with those physical buffers.
Changing the caller's buffer shape requires revalidation. Implicit ndarray
conversion is unavailable because packed bytes are not logical values.
Named rank-two/shared-RHS/independent-RHS profiles return an f32 ndarray;
general vmap, dynamic batches, transpose, AD and sibling physical bindings
remain separate work.

### dequantize_scaled

tessera.ops.dequantize_scaled(codes, scale) returns float32 values
f32(code) * scale, the product rounded once to float32 with
round-to-nearest, ties-to-even. codes hold fp8_e4m3 (E4M3FN) or fp8_e5m2
storage; scale is float32 with the same rank, and each of its axes is 1
(broadcast) or the codes' extent, which spans per-tensor, per-head, per-token
and per-channel schemes. Unlike dequantize_fp8, whose input is an already
rescaled float32 payload, the input here is storage codes. On SM120, two
dequantize_scaled producers feeding the K and V of one saved-LSE flash_attn
fuse into a single native checkpoint that decodes and scales in registers
(SM120-SAVED-LSE-SCALED-FP8-KV-20261025); other uses execute the reference.

### quantize_scaled

tessera.ops.quantize_scaled(values, scale, *, format) is the inverse storage
map of dequantize_scaled. values are float16, bfloat16 or float32; scale is
float32 with the same rank, each axis 1 (broadcast) or the values' extent.
Each value widens exactly to float32 and is divided by its scale with IEEE
round-to-nearest, ties-to-even. The quotient is then rounded to format,
which is required and is fp8_e4m3 (E4M3FN) or fp8_e5m2, again with ties to
even and finite saturation: out-of-range values and infinities become the
signed largest finite code (448 or 57344), and every NaN becomes the canonical
code 0x7F (positive, all exponent and mantissa bits set). The result is FP8
storage codes. dequantize_scaled(quantize_scaled(dequantize_scaled(c, s), s,
format=...), s) reproduces every finite code c exactly. On SM120, an RMSNorm
whose only use is quantize_scaled, feeding the row-major B of one matmul
through dequantize_scaled with the same scale, fuses into the native FP8 RHS
edge (SM120-W11-FP8-RHS-20261026); other uses execute the reference.

### nvfp4_expand

tessera.ops.nvfp4_expand(codes, scales, projection_globals, *, row_offsets,
numeric_policy) is the source-preserving K16 checkpoint expansion operation.
The three inputs are packed uint8 codes [N,K/2], E4M3 scales [N,K/16], and
float64 projection globals [P]. N and K are positive static dimensions with
K divisible by 16. Each byte stores the low nibble first. row_offsets is a
strictly increasing integer list of P+1 boundaries, beginning at zero and
ending at N; each projection uses its own global.

The two results are E4M3 values [N,K] and a float32 scale plane [K/16,N].
All sixteen E2M1 codes, including signed zero, are represented exactly in the
first result. Scale products are evaluated in float64 and rounded once to
float32 with round-to-nearest, ties-to-even; the whole transformation must not
be described as lossless. Scales must be finite and nonnegative (signed zero
is allowed), and globals must be finite and positive. The checked import
rejects float32 product overflow and a positive product that rounds to zero;
nonzero float32 subnormals remain admitted.

numeric_policy must exactly match the explicit source-preserving expansion
policy returned by tessera.compiler.nvfp4_expansion.nvfp4_expansion_policy().
An authored conflicting policy is rejected, never replaced by normalization.
This operation is distinct from the lossy K16-to-K32 nvfp4_requantize conversion.

On exact gfx1201, ordinary @jit and serialized replay use native Graph,
Schedule, Tile, ROCm Target IR and LLVM lowering plus the checked five-buffer
ABI. Replay can execute without compiler tools. The numerical NumPy reference
is an eager oracle, not a native execution fallback. Other native targets,
dynamic shapes/layouts, differentiation of encoded inputs, and composition
with a resident matmul require their own contracts and proof. This named
packed-byte ingress does not promote general uint8 Graph computation or
establish full-model quality acceptance.

### nvfp4_requantize

nvfp4_requantize(codes, block_scales, global_scales, *, row_offsets,
numeric_policy) is the explicit checkpoint conversion Graph operation.
Three tensor operands carry checkpoint storage; row_offsets and numeric_policy
are static attributes. The operation has three results (converted packed
codes, block exponents, and row-group normalization). The gfx1201 native
ingest package preserves the declared row-group and numerical contract through
Schedule, Tile, Target and a checked six-buffer ABI. Conversion is lossy under
the named policy; it must not be described as a bitwise storage transformation.
Unsupported policies/layouts/targets require their own native admission.

### mxfp4_folded_storage

mxfp4_folded_storage(codes, exponents, *, storage_contract) is a lossless
two-input/two-output storage Graph operation. Packed uint8 codes have shape
[N,K/2], block exponents [K/32,N], and the folded results have shapes [N,K/2]
and [K/32+1,N]. The named gfx1201 envelope requires positive static N aligned
to 16 and K aligned to 64. storage_contract is a static attribute. The native
bridge preserves code and exponent bit patterns, including reserved exponent
bytes; numerical requantization belongs to nvfp4_requantize. Broader shapes,
layouts, targets and differentiation require separate contracts.

### Typed FP8 independent and shared-LHS batches

The named batching="independent_rhs" contract admits E4M3 A[B,M,K],
B[B,K,N] (or B[B,N,K] with transposeB), SA[B,M,G] and SB[B,G,C].
batching="shared_lhs" reuses rank-two A[M,K] and SA[M,G], with the same
batched B/SB. Both return f32 [B,M,N]; no transposeA is admitted here.
Static matching extents, exact fp32 block scaling or explicit E8M0 [1,32]
storage and whole K scale groups retain the scalar contract.

On gfx1201 the native Schedule retains per-batch M, Tile/Target carry the
operand batch policy and count, and GPU grid z selects matrix, scale and
output memref views. No Python batch launch or shared operand replication is
used. The checked native program validates logical capacities and z geometry.
Projected runtime image dimensions do not admit dynamic frontend shapes.
FP32 scale-JVP executes through the same native product/sum owner. Encoded
scale derivatives, dynamic/nested batches and general transpose AD remain open.
Evidence: benchmarks/baselines/rocm_independent_scaled_batch_20261007/README.md.

### Native scaled-program binding reuse

The gfx1201 typed FP8/MXFP8 native program boundary validates complete immutable
packages before reusing readonly host ABI bindings. The checked decode and ABI
caches each admit at most sixteen entries with a 1 MiB per-entry admission
limit. Larger packages retain uncached marshaling. The runtime switch
TESSERA_ROCM_PROGRAM_BINDING_CACHE defaults to 1; 0 bypasses both caches.
Mutable manifests are keyed by their current complete contents. Native C++
capacity, lifetime, context and completion checks still run for every owner.
Host binding reuse changes no Graph/Schedule/Tile arithmetic or native image.
Evidence: benchmarks/baselines/rocm_native_plan_binding_20261007/README.md.

### Public typed scaled vmap

A direct scalar typed E4M3 scaled-matmul JIT on rocm_gfx1201 supports public
vmap with leading output axis zero. Map axes (0,None,0,None),
(0,0,0,0), and (None,0,None,0) project shared-RHS, independent-RHS,
and shared-LHS Graph batch intent respectively. FP32 block scales and
explicit planned-gated E8M0 byte scales are admitted with KN/NK RHS.
The mapped JIT has independent caches and constraints; scalar owners remain
unchanged. Native Schedule/Tile/Target lowering owns batch execution.

This static leading-axis route does not establish dynamic or nested maps,
arbitrary axes, general composed differentiation, or sibling physical consumers.
Evidence: benchmarks/baselines/rocm_public_typed_vmap_20261007/README.md.

### Mapped typed scale JVP

For the static leading typed FP8 map above, an exact rocm_gfx1201 JIT with
autodiff=forward and wrt selecting sa, sb or both retains its native JVP
request through vmap. native_jvp accepts tangent arrays matching each
selected mapped/shared scale operand. The package returns primal and tangent
with the same leading batch shape. Only floating FP32 scale roles are admitted;
encoded E8M0 scales are discrete storage and do not receive implicit gradients.

The frontend certificate may evaluate an eager scalar-map oracle once per
signature. Production differentiation and batch arithmetic are native.
Evidence: benchmarks/baselines/rocm_public_mapped_jvp_20261007/README.md.

Native JVP calls enforce the JIT owner's source shape constraints before capture
or compilation, including the scalar bounds retained by a mapped owner.

### Static two-axis typed scaled batches

On rocm_gfx1201, explicit typed scaled_matmul batching also admits two leading
static dimensions. Independent matrices/scales use [B0,B1,M,K],
[B0,B1,K,N] (or NK), [B0,B1,M,G], [B0,B1,G,C] and produce [B0,B1,M,N].
Shared-RHS/shared-LHS policies keep the corresponding matrices/scales rank two.
Graph retains both leading axes; native Schedule flattens their product for
geometry and Target addresses each contiguous physical plane. Exact dimension
tuples must agree even when their products are equal. FP8/MXFP8 primal and
FP32 scale-JVP execute with native ownership; E8M0 storage derivatives remain
gated. This is explicit batch intent, not nested public vmap transformation.
Generic dynamic/nonleading maps and linear-transpose AD remain open.
Evidence: benchmarks/baselines/rocm_multidimensional_scaled_batch_20261007/README.md.

### Two public leading typed maps

On rocm_gfx1201, vmap(vmap(jit_fn, in_axes=axes), in_axes=axes) executes
two leading dimensions natively for axes (0,None,0,None), (0,0,0,0), or
(None,0,None,0), with out_axes=0 at both levels. Both policies must match.
The scalar Graph capture remains rank two; frontend projection restores the
logical [B0,B1,M,N] output and native Schedule owns physical flattening.
FP8/MXFP8 primal and FP32 scale-JVP retain independent scalar/inner/outer
owners and original scalar source bounds. Reference-only differential
certification compares the scalar-map oracle and projected Graph.
Mixed policies, nonleading/deeper maps, E8M0 storage AD and generic linear
transpose remain open. Evidence:
benchmarks/baselines/rocm_nested_typed_vmap_20261007/README.md.

### Non-leading public typed scaled input maps

On rocm_gfx1201, typed E4M3 FP8 matrices with FP32 block scales or E8M0
MXFP8 scales admit integer in_axes at any input position, including negative
indices. Nested axes are resolved outermost first against each remaining
scalar-call argument. Every map retains out_axes=0; original M/N/K/scale
bounds remain attached to their logical dimensions even after insertion of a
non-leading map dimension. Explicit mixed policies may map matrices and scales
at different levels, including Cartesian batches.

Frontend normalization is an alias-only axis permutation/singleton insertion.
Compiler-owned Graph/Schedule/Tile/Target arithmetic consumes compact physical
inputs after checked native C++ host byte packing. Production packing performs
no tensor arithmetic and does not change kernel images or numerical policy.
Positive whole-element source strides require proven NumPy allocation capacity;
negative/zero storage strides and forged backing extents are refused.

FP32 scale native_jvp seeds follow the primal input axes.
native_backward returns scale adjoints in each caller input's original axis
order, with absent map levels unbroadcast by native reductions. Encoded E8M0
storage has no implicit derivative. FP8 matrix-storage AD, dynamic maps,
nonzero output axes, and packed NVIDIA non-leading maps remain open. This
extension does not establish generic primitive batching/transpose closure.
Evidence: benchmarks/baselines/scaled_map_axes_20261008/README.md.

### Explicit native scale-adjoint schedule policy

TESSERA_ROCM_SCALE_VJP_SCHEDULE accepts serial_per_scale_element (default),
wave_per_scale_element, or auto for native gfx1201 floating-scale reverse
programs. Auto requests compiler-owned selection per actual outlined reduction:
byte-coefficient members with <=128 output elements and scalar outer contribution
span >=4 use the existing 32-lane wave recipe; continuous f32 members, narrow
column groups and larger returned frames retain serial geometry. The span comes
from the scalar column-loop SSA, including the RHS scale block, rather than
logical N alone. Source types/policy and selected Schedule/Tile hashes, member
geometry, image and checked runtime ABI still determine admission/execution.
Encoded scale storage gains no differentiation or implicit straight-through
rule. This experimental explicit request does not change default selection or
establish generic batching/AD, dynamic shapes or sibling backend execution.

### Continuous native scaled-product packages

The compiler package API admits static unencoded f32 matrices and scales for
the exact per-block scaled product on gfx1201. The original Graph product is
retained as the semantic witness; native export expands only its isolated
member into structured tensor/SCF arithmetic. The multilinear native JVP uses
the same product consumer for every active continuous operand.

The native manifest explicitly binds block sizes, A/B orientations,
independent broadcast prefixes, output count and the generated-product launch
ABI. This is distinct from scale-adjoint roles. Checked native ownership
retains returned outputs across changed inputs/seeds.
Evidence: benchmarks/baselines/continuous_scaled_product_20261009/README.md.

This package-level proof does not admit ordinary public f32 @jit primal/JVP
calls yet. Wider/dynamic layouts, sibling backend execution and generic
scaled-product coverage closure remain separate obligations.

### Public continuous scaled-product calls

On `rocm_gfx1201`, textual frontend ordinary calls and explicit forward JVP
admit the isolated static f32 block-scaled product, including independently
shared operand prefixes and nested mixed-axis maps. The scale layout must be
block/fp32 with exact-per-block fp32 accumulation; all four continuous operands
may be active JVP roles. Encoded FP8/FP4 codes remain outside this continuous
derivative contract.

An ordinary call on an AD-enabled owner projects a copied primal Graph and
retains its request under `tessera.primal_call.requested_autodiff`. It leaves
the owner Graph, arithmetic and subsequent differentiation request unchanged.
Native MLIR expands only the isolated product member and builds the paired
derivative program. Python frontend certificates are references, not execution
backends. Warm calls reuse their compiled images through the checked native ABI.

Owning gfx1201 proof covers 504 public cases and sixteen correctness-gated
public profiles. See
`benchmarks/baselines/public_continuous_scaled_product_20261009/README.md`.
The public timing domain includes host checks/map packing, upload, dispatch and
readback. Native events are recorded separately in the continuous native
product packet. Generic batching/transpose, dynamic-shape and sibling-backend
closure remain open.

### Continuous reshape carriers

On gfx1201, static unencoded f32 reshape nodes may supply matrix/scale operands
or reshape the returned continuous scaled product. Native primal/JVP/reverse
programs retain actual Graph SSA and original floating argument roles through
the carriers. Reshape preserves flat element order and equal logical byte
counts; it does not imply a transpose or an alias of private intermediate
storage. Native C++ owns the copy buffers and packs proved positive-stride
vector roots. Authored result shapes remain intact when tracing value-less
computed products.

Exact proof covers flat roots, vector/reshaped-matrix/singleton-prefix returns,
four active continuous derivative roles and compact/pitched vectors on RX 9070
XT. Evidence: benchmarks/baselines/gfx1201_scaled_reshape_20261009/README.md.
Dynamic shapes, encoded derivatives, generic batching/transpose closure and
sibling physical execution remain separate obligations.

### Bounded SM120 producer-chain programs

Ordinary `@jit(target="nvidia_sm120", shape_bounds={...})` admits static
shape-preserving RMSNorm/LayerNorm/softmax chains feeding typed matmul with
positive M/N/K capacities. Each named active axis varies independently.
Original scalar source constraints and requested RHS/epilogue semantics remain
checked. Compiler-owned v4 outlines every actual producer SSA edge and records
maximum buffer capacities plus first-write/last-read lifetimes. The original
Graph and its projected dynamic witness are retained separately.

The portable outer chain schema remains v3, containing the native v4 plan.
Single-producer native v2 and static-chain v3 plans retain their contracts.
Native synchronous ownership reserves bounded staging before the first chain
invocation and alternates private producer storage. Ordinary/portable warm
shape changes reuse images with no tracing, compiler subprocess or eager math.

RTX5070 proof covers two/three producers, FP16/BF16, seven nonempty bound-axis
subsets and fused final stores. See
`benchmarks/baselines/sm120_bounded_producer_chain_20261009/README.md`.
This establishes the bounded named chain envelope; arbitrary producer kinds,
external asynchronous consumers and sibling architectures remain separate.

### Native NVFP4 bounded-row compile and replay

The native export pass accepts an explicit
`tessera.native.nvfp4_m_bound = B : i64` module request for the named gfx1201
conversion/storage/product Graph. It verifies `B >= M > 0` and checked byte
capacities, retains the original Graph under `original_graph_ir`, and derives
the activation `[B,K]`, row-scale `[B]` and returned `[B,N]` capacity types.
Actual conversion/storage operations and numerical policies are preserved.

The native `tessera.native.nvfp4_program.v2` record adds `active_m`, `m_bound`
and `original_graph_ir`. Its `source_graph_ir` and members describe the
verified capacity Graph. The existing static v1 record remains unchanged.
For the admitted five-input gfx1201 conversion/storage/product function,
`function.compile_native_nvfp4_program(*example_inputs, m_bound=B)` requests this
native capacity export. It retains the verified traced frontend contract;
subsequent ordinary calls and serialized portable artifacts accept
`1 <= active_M <= B` with fixed N/K and checked input dtype/shape/policy.
Warm execution uses the compiled capacity images without retracing or recompiling.

The native HIP owner validates actual host spans, allocates at capacity, changes
only checked active-row geometry, retires captured graphs before rebinding, and
returns an independent active-row output. Native sessions expose
`frame_stats()` capacity, active rows and allocation counters without addresses.
Existing static v1 packages and static APIs retain their fixed-M behavior.
Eight exact gfx1201 device cases and twelve source-bound timing rows establish
this named envelope; the oracle uses decoded post-ingest operands, not original
BF16 checkpoint or model quality. See
`benchmarks/baselines/gfx1201_bounded_nvfp4_rows_20261009/README.md`.

### Native quantized MLP bounded-row compile

For the admitted seven-member gfx1201 quantized MLP (two K16 quantizers, two
NVFP4 expansions, BF16 parent store, SiLU-mul and a down projection),
`function.compile_native_quantized_program(*example_inputs, m_bound=B)` requests
the bounded `tessera.native.quantized_product.v5` program. Later ordinary calls
accept `1 <= active_M <= B` with fixed N/K and weight shapes, and run without
retracing or recompiling. The function keeps one prepared device owner for
those calls: byte-identical weight roots replace only the activation rows, and
changed weights take a full validated update. Without `m_bound` it returns the
static v4 program. After a bounded call `runtime_artifact()` returns the
portable v5 record; replaying it re-derives the arbitrary-M product images and
so requires the matching `tessera-opt`. Contract:
`docs/spec/NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md` §"Public row-bound compile",
§"Retained public owner" and §"Portable bounded record".

Adding `k_bound=KB` (a positive multiple of 16) also bounds the gate
contraction: the call returns the v6 program, and later calls accept any
`1 <= M <= m_bound` and any K16-multiple `K <= KB`, with the gate weights
shaped at that K. Without `m_bound`, the traced M is the row capacity. One
retained owner serves every such call; a K change takes the full update.
H stays fixed. Contract: §"Bounded-contraction v6 MLP".

Adding `n_bound=NB` bounds the down projection's output width: the call
returns the v7 program (with or without `k_bound`), and later calls accept
any `1 <= N <= NB` with the down weights and the output shaped at that N.
Without `m_bound`, the traced M is the row capacity. Contract:
§"Bounded-column v7 MLP".

Adding `h_bound=HB` (a positive multiple of 16) bounds the hidden width: the
call returns the v8 program, and later calls accept any H16-multiple
`H <= HB` with the gate/up weights shaped at 2H and the down weights at that
H. It does not combine with `k_bound` or `n_bound` (refused before tracing).
Without `m_bound`, the traced M is the row capacity. Contract:
§"Bounded-hidden v8 MLP".

Native session leaf diagnostics follow the actual converter/storage edges:
convert()/run_conversion_graph() produce packed/exponent/statistic receipts;
store()/run_storage_graph() require conversion and produce fragment/plane
receipts. conversion_diagnostics() and storage_diagnostics() check native
readiness and completion. Re-running a producer invalidates dependent weights
and output. These are native session methods, not frontend arithmetic or
new generic operation support.
