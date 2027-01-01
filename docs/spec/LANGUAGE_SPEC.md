---
status: Normative
classification: Normative
authority: Language surface semantics; defers all symbol names and signatures to docs/spec/PYTHON_API_SPEC.md
last_updated: 2027-01-01
---

# Tessera Language Specification (Normative)

**Version:** 0.3.0  
**Authority:** This document specifies the Python surface language semantics of Tessera. For the authoritative list of every public symbol, signature, and error type, see `docs/spec/PYTHON_API_SPEC.md`. For canonical names, see `docs/CANONICAL_API.md`.

**Verification (2027-01-01).** Every decorator, keyword argument, annotation,
constraint predicate, effect level, op→effect mapping, error type, diagnostic
code, Tile IR op name and emitted Graph IR attribute in this document was
re-read against `python/tessera/__init__.py`, `compiler/jit.py`,
`compiler/effects.py`, `compiler/effect_scan.py`, `compiler/constraints.py`,
`compiler/op_catalog.py`, `compiler/trace.py`, `distributed/{region,launch}.py`,
`testing/mock_collective.py`, `src/compiler/ir/include/Tessera/Dialect/Tile/TileOps.td`
and `src/transforms/lib/VerifyTesseraIR.cpp` at that date, and the effect
examples in §5.3 were executed against the tree (host: Mac M1 Max). Statements
the code no longer matched carry a dated **Corrected 2027-01-01** banner rather
than a silent rewrite. This document carries no per-device execution claims:
which ops, dtypes and shapes execute natively on which device is owned by the
generated [`runtime_execution_matrix.md`](../audit/generated/runtime_execution_matrix.md)
(Decision #26).

---

## 1. Scope

This document specifies:

- The decoration protocol for `@tessera.jit` and `@tessera.kernel`
- The type annotation system (`Region`, `Tensor`, dtype annotations)
- The constraint language (`tessera.require`, `Divisible`, `Range`, `Equal`)
- The effect system and `EffectLattice` semantics
- The kernel dispatch model (`index_launch`)
- The concurrency and synchronization model at the Python surface

It does not specify IR-level semantics (see `GRAPH_IR_SPEC.md`, `TARGET_IR_SPEC.md`) or runtime ABI (see `RUNTIME_ABI_SPEC.md`).

---

## 2. Decoration Protocol

### 2.1 `@tessera.jit`

`@tessera.jit` performs **decoration-time analysis** — constraint solving, effect
inference, the deterministic contract, the native-target dropped-op refusal and the
default-aliasing privilege check run at the moment the decorator executes, before the
function is ever called.

**Corrected 2027-01-01:** this section used to say `@jit` is "not a trace-and-replay
system" and that Graph IR emission always happens at decoration. Neither holds. Since
the Phase-F tracer (`python/tessera/compiler/trace.py`) became the frontend authority
(E2E-REAL-6/6F), a call **traces** the function with abstract `Tracer` values and the
resulting Graph IR module is marked `tessera.frontend.authority = "tracer"`; the AST
Graph IR module is a legacy plan that is built at decoration only when a decoration-time
reader needs it, and otherwise lazily on first read (`JitFn` `_defer_ast` path). Reading
`JitFn.graph_ir` on a function whose parameters carry no rank/dtype raises
`TesseraJitError` `[JIT_UNSPECIALIZED_SIGNATURE]` — call it first, annotate it
(`ts.f32["M", "K"]`), or use `.specialize(*example_args)`.

**Decoration sequence (normative):**

0. If `target=` is set and the function source cannot be inspected, raise `TesseraJitError` (no silent eager fallback)
1. Extract `tessera.require(...)` calls from the function body via AST analysis
2. Instantiate the corresponding `Constraint` objects and register them with `ConstraintSolver`
3. Check all constraints against any concrete `bindings` provided to `@jit`; raise `TesseraConstraintError` on first violation
4. Infer the function's effect level with `EffectLattice`, which scans the body's call sites resolved by object identity (`compiler/effect_scan.py`, §5.2)
5. If `deterministic=True`: validate the contract at decoration (§5.3); raise `TesseraEffectError` on violation — including any call the scan cannot resolve
6. Resolve `attn_config`: if `target` is a `GPUTargetProfile` whose `supports_wgmma` feature flag is set and no config is provided, use `SM90_DEFAULT`
7. Build the AST Graph IR plan now or defer it (see the banner above); a target that cannot lower an op it needs fails closed here (`LEGALITY_TARGET_CAPABILITY`)
8. For a native `target=` (anything but none / `"cpu"`), raise `TesseraJitError` `[JIT_UNLOWERED_OP_NATIVE_TARGET]` if the body calls a `tessera.ops` callable that has no `op_catalog` OpSpec (resolved by identity, so aliases count)
9. Construct the `JitFn` wrapper, which checks `Region` privileges on parameter defaults (`TesseraPrivilegeError`, §3.1), and return it

**Corrected 2027-01-01:** step 6 used to read `target.isa >= ISA.SM_90`; the code gates on
the profile's `supports_wgmma` feature flag (Decision #1: an ISA ordering reads as
including sm_120, which has no `wgmma`). Step 7 used to name `TesseraCompileError`; no such
type exists — emission-pipeline failures raise `TesseraJitError`
(`python/tessera/_jit_boundary.py`).

**Call time (normative).** Each call first checks `Region` privilege conflicts between the
bound arguments, then re-checks the registered constraints against the concrete argument
shapes (`JitFn._enforce_call_time_constraints`), then tries the native routes (which
re-trace the live function). If every native route declines and the emitted graph is
missing body calls that are not catalogued `tessera.ops` (raw numpy, a user helper), the
call runs the original Python function and records
`FallbackReason.FRONTEND_UNLOWERED_CALL` on `last_fallback_reason`; under
`native_required=True` or a differentiation request that case raises instead.

**Decorator forms — both are equivalent:**

```python
# Bare form (no arguments)
@tessera.jit
def step(W: tessera.Region["read"], X: tessera.Region["read"], Y: tessera.Region["write"]):
    Y[:] = tessera.ops.gemm(X, W)

# Keyword-argument form
@tessera.jit(deterministic=True, seed=42)
def stable_forward(x: tessera.Tensor["B", "D"]):
    return tessera.ops.layer_norm(x)
```

**Accepted keyword arguments:**

| Argument | Type | Default | Meaning |
|----------|------|---------|---------|
| `deterministic` | `bool` | `False` | Enforce the deterministic contract (§5.3) |
| `seed` | `int \| None` | `None` | RNG seed; allows random ops under `deterministic=True` |
| `bindings` | `dict[str, int] \| None` | `None` | Concrete dimension sizes for constraint checking at decoration time |
| `target` | `GPUTargetProfile \| str \| None` | `None` | Route to a backend lowering pipeline when set; string aliases per `PYTHON_API_SPEC.md` (Decision #20) |
| `attn_config` | `FlashAttnLoweringConfig \| None` | `None` | Flash attention tile config; auto-set to `SM90_DEFAULT` for a profile with `supports_wgmma` |
| `native_required` | `bool` | `False` | Raise instead of falling back to eager/reference execution |

This table lists the language-level arguments. `jit()` accepts further lowering,
autodiff and packaging keywords (`autodiff`, `wrt`, `cpu_tile`, `source`,
`source_path`, `auto_batch`, `emit_package`, …); their signatures are owned by
`PYTHON_API_SPEC.md` and the `jit()` docstring in `compiler/jit.py`.

### 2.2 `@tessera.kernel`

`@tessera.kernel` marks a function as a tile kernel — a lower-level compute unit
dispatched by `tessera.index_launch`. Unlike `@tessera.jit`, `@kernel` functions use
explicit dtype annotations (`tessera.f16[..., ...]`, `tessera.mut_f32[..., ...]`) rather
than `Region` privilege annotations.

`@tessera.kernel` differs from `@tessera.jit` as follows:

- No `deterministic`, `seed`, or `target` keyword arguments
- Dtype annotations are intended to lower to typed args in Graph IR (not effect attributes)
- The function is intended to be dispatched via `tessera.index_launch`, not called directly

**Corrected 2027-01-01 — the implementation does not yet enforce this subsection.**
`tessera.kernel` (`python/tessera/distributed/launch.py`) returns a `KernelFn` that only
wraps the function: it performs **no** decoration-time analysis (no constraint, effect or
privilege checks, no Graph IR emission), and `KernelFn.__call__` runs the body directly, so
a direct call succeeds. The previous text claimed "the same decoration-time analysis as
`@tessera.jit`" and that a direct call is rejected; both were unimplemented. The rules
above remain the intended language contract; until a kernel frontend lands, treat a
direct call as non-conforming program text rather than as a diagnosed error (see §8).

```python
@tessera.kernel
def tp_gemm(A: tessera.f16[..., ...],
            B: tessera.f16[..., ...],
            C: tessera.mut_f32[..., ...]):
    C[:] = tessera.ops.gemm(A, B)
```

---

## 3. Type Annotation System

### 3.1 `tessera.Region`

`Region` is a **type annotation**, not a runtime wrapper. It participates in Python's
`__class_getitem__` annotation protocol and lowers to a `tessera.effect` attribute on
Graph IR function arguments.

**Syntax:**

```python
tessera.Region["read"]        # read-only privilege
tessera.Region["write"]       # exclusive write
tessera.Region["reduce_sum"]  # commutative accumulation (sum)
tessera.Region["reduce_max"]  # commutative accumulation (max)
tessera.Region["reduce_min"]  # commutative accumulation (min)
```

**Privilege semantics:**

| Mode | Compiler guarantee | Collective inference |
|------|-------------------|---------------------|
| `"read"` | Argument not modified; safe to overlap across ranks | None — reads are local |
| `"write"` | Exclusive write; no other arg may alias this memory | None — writes are local |
| `"reduce_sum"` | Commutative accumulation; safe to insert `all_reduce(sum)` | `collective.all_reduce(op=sum)` at DP boundary (Phase 4+) |
| `"reduce_max"` | Commutative accumulation; safe to insert `all_reduce(max)` | `collective.all_reduce(op=max)` at DP boundary (Phase 4+) |
| `"reduce_min"` | Commutative accumulation; safe to insert `all_reduce(min)` | `collective.all_reduce(op=min)` at DP boundary (Phase 4+) |

**Conflict rule (normative):** Two annotated arguments bound to overlapping storage
**conflict** when either is `"write"` (exclusive), or both are reductions with different
ops. Read and reduce annotations never conflict with each other, and two reductions with
the same op never conflict. A conflict **shall** raise `TesseraPrivilegeError` (a subclass
of `TesseraConstraintError`, diagnostic `REGION_PRIVILEGE_CONFLICT`) at decoration time
when the aliasing is already fixed (overlapping parameter defaults), and otherwise at call
time before any lowering or launch — aliasing between two distinct parameters is a property
of the values bound to them. Full rule: `PYTHON_API_SPEC.md` §3.

**Graph IR lowering:** `Region["read"]` on argument `x` becomes:

```mlir
func.func @step(%x: tensor<*x?> {tessera.effect = "read"}, ...)
```

(Corrected 2027-01-01: Graph IR arguments are `tensor` types, not `memref`; an argument
with no dtype annotation is the unranked `tensor<*x?>`.)

### 3.2 `tessera.Tensor`

`tessera.Tensor` is a symbolic-dimension annotation for use with `@tessera.jit`. Dimension
names are strings; their values are resolved at decoration time (if `bindings` are
provided) or remain symbolic.

```python
def aligned_gemm(A: tessera.Tensor["M", "K"], B: tessera.Tensor["K", "N"]):
    tessera.require(tessera.constraint.Divisible("K", 64))
    return tessera.ops.gemm(A, B)
```

`Tensor["M", "K"]` lowers to a rank-2 `tensor<?x?x…>` Graph IR argument with
`tessera.dim_names = ["M", "K"]` as an attribute for use by the constraint solver. Give the
dtype with a dtype annotation (`tessera.f32["M", "K"]` lowers to `tensor<?x?xf32>`); a
dtype-less signature has a compiled form only for a concrete call (§2.1 banner).

### 3.3 Dtype Annotations

Used in `@tessera.kernel` functions. The annotation encodes element type and mutability.

| Annotation | Meaning | Graph IR type |
|-----------|---------|---------------|
| `tessera.f16[..., ...]` | Read-only fp16 tensor (any rank) | `tensor<?x...xf16>` |
| `tessera.bf16[..., ...]` | Read-only bf16 tensor | `tensor<?x...xbf16>` |
| `tessera.f32[..., ...]` | Read-only fp32 tensor | `tensor<?x...xf32>` |
| `tessera.mut_f32[..., ...]` | Mutable fp32 tensor | `tensor<?x...xf32>` + write effect |
| `tessera.fp8_e4m3`, `tessera.fp8_e5m2`, `tessera.fp6_e2m3`, `tessera.fp6_e3m2`, `tessera.fp4_e2m1`, `tessera.nvfp4` `[...]` | Read-only low-precision storage tensors | element type per `docs/reference/tessera_tensor_attributes.md` |

The `...` ellipsis means "any number of dimensions." Fixed-rank forms like
`tessera.f16[128, 256]` are also accepted and lower to static-shape tensors.

**Corrected 2027-01-01:** the table used to list `tessera.mut_f16` and
`tessera.mut_bf16`. No such annotations exist; the only mutable dtype annotation is
`mut_f32` (the `_DtypeAnnotation` subclasses in `python/tessera/__init__.py`). Use
`Region["write"]` for other writable arguments of a `@jit` function.

---

## 4. Constraint Language

### 4.1 `tessera.require`

`tessera.require(predicate)` registers a structural constraint on the enclosing `@jit`
function. It **shall** appear as a bare expression statement (not in a conditional or
nested scope) in the function body for the AST extractor to detect it.

```python
@tessera.jit
def aligned_gemm(A: tessera.Tensor["M", "K"], B: tessera.Tensor["K", "N"]):
    tessera.require(tessera.constraint.Divisible("K", 64))
    tessera.require(tessera.constraint.Range("M", 1, 65536))
    return tessera.ops.gemm(A, B)
```

At **decoration time**: constraints are extracted and checked against any concrete
`bindings`. At **call time**: the `require()` call itself is a no-op (outside a
`collect_constraints` scope), but `JitFn` re-checks the registered constraints against
the concrete argument shapes before any tracing or launch
(`JitFn._enforce_call_time_constraints`) unless decoration-time `bindings` already
satisfied them. (Corrected 2027-01-01: the earlier text said call-time checking does not
happen because "constraints were already checked", which is false for symbolic dims.)

### 4.2 Predicates

**`Divisible(dim, divisor)`**

Asserts `dim % divisor == 0`. Used to enforce alignment requirements for tensor-core
GEMM (multiples of 64 for BF16 WGMMA), TMA tile sizes, and vectorization.

```python
tessera.constraint.Divisible("K", 64)   # K must be a multiple of 64
```

**`Range(dim, lo, hi)`**

Asserts `lo <= dim <= hi` (both inclusive). Used to bound sequence lengths, batch sizes,
or tile counts.

```python
tessera.constraint.Range("S", 1, 8192)  # 1 <= S <= 8192
```

**`Equal(dim_a, dim_b)`**

Asserts `dim_a == dim_b`. Used to catch inner-dimension mismatches at decoration time
rather than at runtime.

```python
tessera.constraint.Equal("D_in", "D_out")  # D_in must equal D_out
```

### 4.3 ConstraintSolver Semantics

- Constraints are checked in registration order
- `ConstraintSolver.check(bindings)` raises on the **first** violation
- `ConstraintSolver.check_all(bindings)` returns **all** violations (for diagnostic tools)
- A dimension not present in `bindings` is **symbolic** — the predicate is skipped, not failed
- A zero or negative `divisor` in `Divisible` is a programmer error and raises
  `ValueError` at predicate construction time, not at constraint-check time

---

## 5. Effect System

### 5.1 Effect Lattice

Every Tessera function has an **inferred effect level** that is the least upper bound of
the effects of all ops it calls. The lattice is totally ordered:

```
pure (0) < random (1) < movement (2) < state (3) < collective (4) < memory (5) < io (6) < top (7)
```

| Level | Meaning |
|-------|---------|
| `pure` | No side effects; output depends only on inputs; safe to recompute |
| `random` | Calls an RNG op; result varies across otherwise-identical inputs |
| `movement` | Explicit prefetch / async-copy / wait movement |
| `state` | Reads or writes compiler-visible state (KV cache, ring) |
| `collective` | Performs async device/rank communication |
| `memory` | Writes mutable tensors or aliases host-visible memory |
| `io` | Performs host I/O or unknown external calls |
| `top` | Conservative fallback; used when source cannot be inspected |

### 5.2 Effect Inference

`EffectLattice.infer(fn)` scans the function body's call sites and resolves each **by
object identity** (`python/tessera/compiler/effect_scan.py::scan_call_effects`):

- a call that resolves to a `tessera.ops` callable contributes the effect its
  `op_catalog` OpSpec registers (so an alias of a registered op is still seen);
- a pure builtin (`len`, `range`, …) contributes nothing, and a plain Python helper is
  scanned through (bounded depth);
- **every other call — raw numpy, `getattr` or dict dispatch, a method on a value, an
  undefined name — is unresolved and joins to `top`** (fail-closed);
- an in-place tensor write (`a[:] = …`) is recorded as `copy` and is `memory`.

**Corrected 2027-01-01:** this section used to describe an AST walk over a static
op→effect table, intra-procedural in "Phase 1". That visitor was deleted (W2.2, then the
E2E-REAL-6F call-site scan, Decision #5 as amended 2026-11-07). The scan exists because a
trace records only operations that touch traced values, so a host call such as
`np.random.rand(4)` is invisible to a trace; unresolved calls therefore stay `top` even
when a trace of the same function is `pure`.

The **normative op→effect mapping is the `effect` field of each `OpSpec` in
`python/tessera/compiler/op_catalog.py`** (plus the supplementary names in
`compiler/effects.py::_OP_EFFECTS`); an unregistered op name is `top`. Illustrative rows,
checked 2027-01-01:

| Op | Effect |
|----|--------|
| `gemm`, `matmul`, `conv2d`, `layer_norm`, `softmax`, `gelu`, `relu`, `transpose`, `cast`, `fused_epilogue` | `pure` |
| `dropout`, `randn`, `rand`, `bernoulli`, `normal` | `random` |
| `prefetch`, `async_copy`, `await_movement` | `movement` |
| `kv_cache_read`, `kv_cache_write`, `cache_commit`, `cache_rollback`, `flash_attn`, `linear_attn` | `state` |
| `all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`, `send`, `recv`, `barrier` | `collective` |
| `copy` (incl. `a[:] = …`) | `memory` |
| unresolved calls (raw numpy, `print`, dynamic dispatch), unavailable source | `top` |

(`flash_attn` is registered `state`, not conditionally `random` on `dropout_p` as the
earlier table said; `wait_async` is not a registered Python op name.) Functions whose
source cannot be retrieved (C extensions, built-ins) are conservatively assigned `top`.

### 5.3 Deterministic Contract

`@tessera.jit(deterministic=True)` imposes (`EffectLattice.check_deterministic`):

- The function's inferred effect **shall** be below `io`: `movement`, `state`,
  `collective` and `memory` effects are admissible because they are represented in Tessera
  IR, where the runtime can impose stream/order contracts
- If the function calls a registered RNG op, a `seed` **must** be provided; the seed is
  carried in the compile request options (`deterministic`, `seed`) of the compile bundle
- If the effect is `io` or `top` — host I/O, or any call the scan cannot resolve — the
  contract is **unconditionally violated**, even with a `seed` (Tessera's seed does not seed
  numpy)

Violations raise `TesseraEffectError` at decoration time. At call time a concrete trace of
the function is additionally certified (`stochastic_graph.certify_deterministic`); an
unseeded random traced dependency raises `TesseraEffectError` then.

**Corrected 2027-01-01:** the earlier text required the effect to be `pure` or `random`,
called `memory` unconditionally violating, bound the seed to a
`tessera.deterministic = {seed = N}` module attribute, and its last example claimed a
`Region["reduce_sum"]` accumulation infers `io`. None matches the code: region
annotations do not contribute to the inferred function effect, `memory` is admitted, no
`tessera.deterministic` module attribute is emitted, and unknown calls (previously a
silent pass) are what the contract now refuses.

```python
# Allowed: no random effects
@tessera.jit(deterministic=True)
def forward(x: tessera.Tensor["B", "D"]):
    return tessera.ops.layer_norm(x)

# Allowed: random effects with seed
@tessera.jit(deterministic=True, seed=42)
def with_dropout(x: tessera.Tensor["B", "D"]):
    return tessera.ops.dropout(x, p=0.1)

# REJECTED at decoration time: random without seed
@tessera.jit(deterministic=True)
def bad(x: tessera.Tensor["B", "D"]):
    return tessera.ops.dropout(x, p=0.1)   # TesseraEffectError

# REJECTED at decoration time: an unresolved call joins to top, even with a seed
import numpy as np

@tessera.jit(deterministic=True, seed=42)
def also_bad(x: tessera.Tensor["B", "D"]):
    return np.exp(tessera.ops.relu(x))     # TesseraEffectError (np.exp → top)
```

### 5.4 Graph IR Effect Attribute

The inferred effect is attached to `func.func` ops in Graph IR as `tessera.effect`, and
each op carries its registered `tessera.effect_kind` (the §2.1 `step` example, emitted
2027-01-01):

```mlir
module attributes {tessera.ir.version = "1.0"} {
  func.func @step(%W: tensor<*x?> {tessera.effect = "read"},
                  %X: tensor<*x?> {tessera.effect = "read"},
                  %Y: tensor<*x?> {tessera.effect = "write"})
      attributes {tessera.effect = "memory"} {
    %v0 = tessera.matmul(%X, %W) {tessera.effect_kind = "pure"} : ...
    tessera.copy(%v0, %Y) : ...
    return
  }
}
```

**Corrected 2027-01-01:** the earlier example used `memref` arguments, a
`tessera.function_effect` attribute, `"pure"` for a body that writes `Y`, and a
`tessera.version = "0.3"` / `tessera.deterministic = {seed = 42}` module header. The
emitted function attribute is `tessera.effect`, a `Y[:] = …` write makes the function
`memory`, the module carries `tessera.ir.version = "1.0"` (and
`tessera.frontend.authority = "tracer"` when the tracer produced it), and the seed is not
a module attribute (§5.3).

---

## 6. Kernel Dispatch Model

### 6.1 `tessera.index_launch`

`index_launch` dispatches a `@tessera.kernel` function across shards of a distributed
mesh. It is the primary way to express tensor-parallel (TP) or data-parallel (DP) fanout.

**Syntax:**

```python
tessera.index_launch(axis="tp")(kernel_fn)(arg0, arg1, ...)
```

- `axis`: the mesh axis name to iterate over (string; must match a `mesh_axes` key in the `DistributedArray` arguments)
- `kernel_fn`: a `@tessera.kernel`-decorated function
- Arguments: `DistributedArray` instances; `.parts(axis)` is called automatically on each

**Normative dispatch rule:**

For each rank `r` in `range(mesh_size[axis])`:
1. Slice each `DistributedArray` argument using `.parts(axis)[r]`
2. Dispatch `kernel_fn` with those slices
3. In Phase 1 (mock/eager): execute sequentially per rank using `MockRankGroup`
4. In Phase 4+ (NCCL): execute concurrently across real ranks

### 6.2 `MockRankGroup`

`MockRankGroup(n, mesh_axes)` provides a thread-based fake multi-rank environment for
testing without NCCL. Each "rank" is a Python thread sharing the in-process memory space.

```python
from tessera.testing import MockRankGroup
ranks = MockRankGroup(n=4, mesh_axes={"dp": 4})
```

Collective semantics under `MockRankGroup`:

| Collective | Behavior |
|-----------|---------|
| `all_reduce` | Thread barrier + reduction across thread-local buffers |
| `reduce_scatter` | Thread barrier + per-rank slice of reduced result |
| `all_gather` | Thread barrier + concatenation of per-rank buffers |

`MockRankGroup` is the required testing mechanism for Phases 1–5. Phase 6 introduces real
NCCL execution for T2 conformance.

---

## 7. Concurrency and Synchronization

### 7.1 Intra-kernel Synchronization

Within a `@tessera.kernel`, synchronization is expressed through Tile IR ops (see
`TILE_IR.md`). These ops are not directly callable from Python — they are emitted by
the lowering pipeline based on the structure of the kernel:

- `tile.async_copy` / `tile.wait_async` — explicit double-buffering; the production form
  threads a `!tile.async_token` through SSA, the legacy form groups by a `stage` key
- `tile.cta_sync` / `tile.s_barrier` — CTA / workgroup barrier
- `tile.mbarrier.init` / `tile.mbarrier.arrive_expect_tx` / `tile.mbarrier.wait` /
  `tile.mbarrier.try_wait` — transaction barriers (targets with `supports_mbarrier`)
- `tile.pipeline_init` / `tile.pipeline_advance` (`!tile.pipeline_state` +
  `!tile.async_token` SSA) — producer/consumer ordering.

**Corrected 2027-01-01:** the earlier list named a `tile.barrier` op, which the Tile
dialect does not declare (`TileOps.td` declares `cta_sync` and `s_barrier`), and said the
Python Tile IR reference spine renders the pipeline handoff as textual `tessera.queue.*`
ops. It no longer does: the Python Tile IR verifier rejects any `tessera.queue.*` op with
`TILE_IR_LEGACY_QUEUE` (`python/tessera/compiler/tile_ir.py`), and the MLIR dialect was
deleted 2026-08-10 (Decisions #29/#31). Async ordering is SSA token lineage at every layer.

### 7.2 Inter-rank Synchronization

At the `@tessera.jit` level, inter-rank synchronization is implicit in `Region` privilege
annotations. No explicit `barrier()` call is available at the `@jit` level — synchronization
is always derived from data-flow and privilege annotations.

`Region["reduce_sum/max/min"]` signals that a collective may be inserted at the DP
mesh boundary. `GPUCollectiveInsertionPass` now emits a registered asynchronous
`tessera_collective` dispatch, inserts an explicit await, and rewires downstream
SSA consumers through the awaited value. Native multi-rank transport remains a
target-owned runtime capability.

### 7.3 Forward Progress Guarantees

A conformant implementation **shall** guarantee forward progress for:

- All `@tessera.jit` functions that contain only `pure` or `memory`-effect ops
- All `@tessera.kernel` functions that do not call collective ops

Functions with a `collective` effect have forward progress contingent on the collective
runtime (NCCL/RCCL or a backend transport) completing the collective. Deadlock detection is
not in scope. (Corrected 2027-01-01: this used to say `io`; collectives have had their own
lattice level since the 8-level lattice in §5.1.)

---

## 8. Valid Program Structure

A valid Tessera program:

1. Imports `tessera` at the module level
2. Optionally defines domains, distributions, and distributed arrays
3. Decorates one or more functions with `@tessera.jit` or `@tessera.kernel`
4. Calls decorated functions directly or dispatches them via `tessera.index_launch`

A program is **invalid** and **shall** be rejected if:

- A `@tessera.jit` function binds two conflicting `Region`-annotated arguments to
  overlapping storage (`TesseraPrivilegeError`, §3.1)
- A `@tessera.kernel` function is called directly (not via `index_launch`) —
  **not yet diagnosed** by the implementation (§2.2 banner)
- A `@tessera.jit(deterministic=True)` function body infers an `io` or `top` effect, or
  calls an RNG op without a `seed`
- Any `tessera.require()` predicate is violated with a concrete binding, at decoration or
  at call time
- A `@tessera.jit(target=<native>)` function calls a `tessera.ops` callable with no
  `op_catalog` OpSpec (`JIT_UNLOWERED_OP_NATIVE_TARGET`)

---

## 9. Versioning

This document's language surface version is 0.3.0 (header). Emitted Graph IR modules
carry `tessera.ir.version = "1.0"` (`compiler/graph_ir.py`, `compiler/trace.py`), and the
C++ verifier (`tessera-verify`, `src/transforms/lib/VerifyTesseraIR.cpp`) fails a module
that lacks the attribute with `[TESSERA_VFY_MODULE_VERSION]`.

**Corrected 2027-01-01:** this section used to say the surface tracks a
`tessera.version = "0.3"` attribute, that the Python package version and IR version shall
always agree, and that a mismatch raises `TesseraCompileError`. None is implemented: the
attribute is `tessera.ir.version`, the package is `tessera.__version__ = "0.1.0"`, the
verifier checks presence rather than equality, and `TesseraCompileError` does not exist.
The three version numbers are independent today.

---

## Appendix A — Decoration-Time Checklist (Informative)

When `@tessera.jit` decorates a function, the following checks run in order. A failure at
any step aborts decoration with the indicated error type:

| Step | Action | Error on failure |
|------|--------|-----------------|
| 0 | Require inspectable source when `target=` is set | `TesseraJitError` |
| 1 | Extract `tessera.require(...)` calls via AST | — (silent if unparseable) |
| 2 | Check constraints against `bindings` | `TesseraConstraintError` |
| 3 | Infer effect level via `EffectLattice` call-site scan | — (unresolved → `top`) |
| 4 | Validate deterministic contract | `TesseraEffectError` |
| 5 | Resolve `attn_config` for a `supports_wgmma` profile | — (auto-set to `SM90_DEFAULT`) |
| 6 | Build or defer the AST Graph IR plan; target capability check | `TesseraJitError` / `LEGALITY_TARGET_CAPABILITY` |
| 6a | Refuse dropped `tessera.ops` calls on a native target | `TesseraJitError` `[JIT_UNLOWERED_OP_NATIVE_TARGET]` |
| 7 | Construct `JitFn`; check `Region` privileges on defaults | `TesseraPrivilegeError` |
