"""
Tessera: Next-Generation Deep Learning Programming Model

A revolutionary deep learning framework that treats numerical precision,
data movement, parallelism, and correctness as first-class semantic objects.

Phase 1 exports (Python frontend + Graph IR):
    tessera.domain.Rect                  — logical iteration space
    tessera.dist.Block / Cyclic / Replicated — placement strategies
    tessera.array.from_domain(...)       — create a DistributedArray
    tessera.Region["read"/"write"/...]   — region privilege annotations
    tessera.index_launch(axis=...)       — fan kernel over mesh partitions
    tessera.kernel                       — tile kernel decorator
    tessera.jit                          — JIT decorator (constraint + effect + Graph IR)
    tessera.require(constraint)          — register a structural constraint
    tessera.constraint.Divisible/Range/Equal — constraint predicates
    tessera.ops.*                        — op name namespace (for IR emission)
"""

__version__ = "0.1.0"
__author__ = "Tessera Team"

import math
import types
import builtins
from dataclasses import dataclass, field
import typing
from typing import Any, Callable

# ─────────────────────────────────────────────────────────────────────────────
# Legacy core (Tensor, Module, NumericalPolicy)
# ─────────────────────────────────────────────────────────────────────────────
from . import core
from . import arch
from . import shape
from . import debug
from . import dtype  # Canonical dtype + alias normalization — Sprint A0
from . import telemetry
from . import profiler
from . import collectives
from . import autotune as _autotune_module
from . import fault
from . import elastic
from . import checkpoint
from . import server
from . import diffusion_guidance
# Apple-GPU encode-session surface (single-cb decode chain — see
# docs/audit/backend/apple/APPLE_AUDIT.md). Importing
# unconditionally; the module degrades gracefully off-Darwin (the
# session_available() check returns False).
from . import apple_gpu_ops  # noqa: F401
from .core import Tensor, Module
from .shape import (
    AffineDimExpr,
    Dim,
    Layout,
    RuntimeShapeWitness,
    Shape,
    ShapeConstraintGraph,
    ShapeProof,
    ShapeShard,
    ShapeSystemError,
    broadcast_shape,
    check_schedule_tile,
    check_shapes,
    check_shard,
    dim,
    matmul_shape,
    reshape_shape,
    sym,
)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: distributed API
# ─────────────────────────────────────────────────────────────────────────────
from . import distributed

from .distributed.region import Region, TesseraPrivilegeError
from .distributed.domain import Rect, Block, Cyclic, Replicated
from .distributed.array import DistributedArray
from .distributed.launch import index_launch, kernel
from .distributed.shard import ShardSpec, MeshSpec

# Namespace objects for the tessera.domain.X, tessera.dist.X, tessera.array.X API
domain = types.SimpleNamespace(
    Rect=Rect,
)

dist = types.SimpleNamespace(
    Block=Block,
    Cyclic=Cyclic,
    Replicated=Replicated,
    config=lambda **kwargs: kwargs,
    elastic=elastic.elastic,
    reshard=elastic.reshard,
    current_mesh=elastic.current_mesh,
    world_size=elastic.world_size,
)

array = types.SimpleNamespace(
    from_domain=DistributedArray.from_domain,
)

graph = types.SimpleNamespace(
    trace=debug.trace_graph,
    debug_trace=debug.debug_trace,
    debug_value=debug.debug_value,
    export_graphviz=debug.export_graphviz,
    replay_capture=debug.replay_capture,
)

# ``autotune`` is a function used as a namespace for its companion
# helpers (``.load`` / ``.cache_key`` / ``.schedule_artifact`` /
# ``.RooflineCostModel``).  mypy treats assignments to function
# attributes as ``[attr-defined]`` errors; type-ignore the
# deliberately-dynamic namespace pattern.
autotune = _autotune_module.autotune
autotune.load = _autotune_module.load                     # type: ignore[attr-defined]
autotune.cache_key = _autotune_module.cache_key           # type: ignore[attr-defined]
autotune.schedule_artifact = _autotune_module.schedule_artifact  # type: ignore[attr-defined]
autotune.RooflineCostModel = _autotune_module.RooflineCostModel  # type: ignore[attr-defined]

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: compiler API
# ─────────────────────────────────────────────────────────────────────────────
from . import compiler

from .compiler.jit import jit, require, TesseraJitError
from .compiler.from_text import from_text
from .compiler.constraints import (
    ConstraintSolver,
    Divisible,
    Range,
    Equal,
    TesseraConstraintError,
)
from .compiler.effects import Effect, EffectLattice, TesseraEffectError

# tessera.constraint.Divisible etc.
constraint = types.SimpleNamespace(
    Divisible=Divisible,
    Range=Range,
    Equal=Equal,
    ConstraintSolver=ConstraintSolver,
)

# ─────────────────────────────────────────────────────────────────────────────
# tessera.ops — op name namespace
#
# In Phase 1 these are plain functions that call through to numpy or return
# a sentinel. The Graph IR builder recognises calls to these names and emits
# the corresponding tessera.* op.
#
# In Phase 3 these will dispatch to compiled MLIR kernels.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _OperatorEntry:
    name: str
    reference: Callable[..., Any] | None = None
    lowering: Callable[..., Any] | None = None
    runtime_kernel: Callable[..., Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class _OperatorRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, _OperatorEntry] = {}

    def register_reference(self, name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
        entry = self._entries.setdefault(name, _OperatorEntry(name=name))
        entry.reference = fn
        entry.metadata.update(metadata)
        return entry

    def register_lowering(self, name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
        entry = self._entries.setdefault(name, _OperatorEntry(name=name))
        entry.lowering = fn
        entry.metadata.update(metadata)
        return entry

    def register_runtime_kernel(self, name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
        entry = self._entries.setdefault(name, _OperatorEntry(name=name))
        entry.runtime_kernel = fn
        entry.metadata.update(metadata)
        return entry

    def get(self, name: str) -> _OperatorEntry | None:
        return self._entries.get(name)

    def list(self) -> list[str]:
        return sorted(self._entries)

    def dispatch(self, name: str, *args: Any, prefer_runtime: bool = True, **kwargs: Any) -> Any:
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"unknown tessera op: {name}")
        if prefer_runtime and entry.runtime_kernel is not None:
            return entry.runtime_kernel(*args, **kwargs)
        if not prefer_runtime and entry.reference is not None:
            return entry.reference(*args, **kwargs)
        if entry.lowering is not None:
            return entry.lowering(*args, **kwargs)
        if entry.reference is not None:
            return entry.reference(*args, **kwargs)
        raise NotImplementedError(f"tessera op {name!r} has no registered implementation")


_ops_registry = _OperatorRegistry()


def _register_reference(name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
    return _ops_registry.register_reference(name, fn, **metadata)


def _register_lowering(name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
    return _ops_registry.register_lowering(name, fn, **metadata)


def _register_runtime_kernel(name: str, fn: Callable[..., Any], **metadata: Any) -> _OperatorEntry:
    return _ops_registry.register_runtime_kernel(name, fn, **metadata)

#: Longest `._data` wrapper chain any Tessera tensor type presents
#: (`nn.Parameter` -> `DistributedArray` -> ndarray is two hops); the
#: limit turns a cyclic or unknown wrapper into a diagnostic instead of
#: an infinite loop.
_UNWRAP_DEPTH_LIMIT = 8

#: Stable diagnostic code for "this value is not a tensor Tessera can operate
#: on". Registered in `tessera.compiler.diagnostic_codes` and drift-gated by
#: `tests/unit/test_diagnostic_code_registry.py`.
_UNWRAP_DIAGNOSTIC_CODE = "E_TENSOR_UNWRAP"


def _make_ops_namespace() -> types.SimpleNamespace:
    """Build the tessera.ops namespace with Phase 1 numpy-backed stubs."""
    import numpy as np

    def gemm(
        A, B, bias=None, residual=None, *, epilogue=None, activation="none",
        output_dtype=None,
    ):
        """Matrix multiply A @ B."""
        if hasattr(A, "_data"):
            A = A._data
        if hasattr(B, "_data"):
            B = B._data
        requested_output_dtype = None
        if output_dtype is None:
            out = np.matmul(A, B)
        else:
            requested_output_dtype = str(output_dtype).lower()
            if requested_output_dtype not in {"fp16", "bf16", "fp32"}:
                raise ValueError("matmul output_dtype must be fp16, bf16 or fp32")
            # Match the scheduled low-precision contract: keep the fp32
            # accumulator through the epilogue, then convert the final result.
            accum_a = np.asarray(A, dtype=np.float32)
            accum_b = np.asarray(B, dtype=np.float32)
            out = np.matmul(accum_a, accum_b)
        if bias is not None or residual is not None or activation != "none":
            if epilogue is not None:
                raise ValueError(
                    "gemm accepts either epilogue= or explicit "
                    "bias/residual/activation arguments, not both"
                )
            if bias is not None:
                out = out + (bias._data if hasattr(bias, "_data") else bias)
            if activation == "relu":
                out = relu(out)
            elif activation == "gelu":
                out = gelu(out)
            elif activation == "silu":
                out = silu(out)
            elif activation != "none":
                raise ValueError(
                    "gemm activation must be one of none, relu, gelu, silu"
                )
            if residual is not None:
                out = out + (
                    residual._data if hasattr(residual, "_data") else residual
                )
        if epilogue:
            out = fused_epilogue(out, **epilogue)
        if requested_output_dtype == "fp16":
            out = out.astype(np.float16)
        elif requested_output_dtype == "bf16":
            import ml_dtypes
            out = out.astype(ml_dtypes.bfloat16)
        return out

    def matmul(
        A, B, bias=None, residual=None, *, epilogue=None, activation="none",
        output_dtype=None,
    ):
        return gemm(
            A, B, epilogue=epilogue, bias=bias, residual=residual,
            activation=activation, output_dtype=output_dtype,
        )

    def batched_gemm(A, B, epilogue=None):
        return gemm(A, B, epilogue=epilogue)

    def es_low_rank_correction(
        x, member_ids, key, *, out_dim, rank, sigma, epoch=0,
        score="gaussian", antithetic=True, numeric_policy=None,
    ):
        """Member-keyed, materialization-free ES low-rank correction."""
        from .rng import RNGKey
        from .stdlib.es import low_rank_correction

        if not isinstance(key, RNGKey):
            state = np.asarray(key, dtype=np.uint64).reshape(-1)
            if state.shape != (2,):
                raise ValueError("key must be RNGKey or a two-element integer tensor")
            key = RNGKey(seed_high=int(state[0]), seed_low=int(state[1]))
        policy = {"storage": "fp32", "accum": "fp32"}
        if numeric_policy is not None:
            policy.update(dict(numeric_policy))
        return low_rank_correction(
            x, member_ids, key, out_dim=int(out_dim), rank=int(rank),
            sigma=float(sigma), epoch=int(epoch), score=str(score),
            antithetic=bool(antithetic), accum=str(policy.get("accum")),
        )

    def einsum(*tensors, spec=None, equation=None):
        from .compiler.contractions import canonical_call
        options = {k: v for k, v in (("spec", spec), ("equation", equation)) if v is not None}
        tensors, options = canonical_call(tensors, options)
        tensors = tuple(t._data if hasattr(t, "_data") else t for t in tensors)
        return np.einsum(options["equation"], *tensors)

    def factorized_matmul(A, B, rank: int):
        out = gemm(A, B)
        u, s, vh = np.linalg.svd(out, full_matrices=False)
        r = max(1, min(int(rank), s.shape[-1]))
        # s needs an explicit row axis so leading batch dims broadcast:
        # u[..., :r] is (..., M, r) while s[..., :r] is (..., r) — without
        # the None the batched case mis-broadcasts (PR #594 review).
        return (u[..., :r] * s[..., None, :r]) @ vh[..., :r, :]

    def grouped_gemm(x, weights, group_sizes, *, kind="contiguous", alignment=None,
                     quant=None):
        """Ragged grouped matmul — the MoE expert-FFN compute core.

        ``x`` shape ``(T, K)`` holds tokens **sorted by expert assignment**;
        ``weights`` shape ``(E, K, N)`` holds one weight matrix per expert;
        ``group_sizes`` shape ``(E,)`` (summing to ``T``) gives the token count
        per expert. Row block ``e`` of the output is ``x[block e] @ weights[e]``,
        i.e. each contiguous group is multiplied by *its own* expert weight.
        Returns ``(T, N)``. Distinct from ``batched_gemm`` (equal-size batches):
        groups are ragged, so the per-expert blocks vary in length.

        ``kind`` is the grouped-layout family (``compiler.grouped_layout``):
        ``contiguous`` (default) / ``dense`` are implemented; ``masked`` /
        ``k_grouped`` are rejected with a clear diagnostic rather than silently
        computing contiguous.  ``alignment`` (when given) enforces that every
        group's row count is a multiple of it (the tiled-kernel contract).
        """
        from .compiler import grouped_layout as _gl
        if kind not in _gl.GROUPED_KINDS:
            raise ValueError(
                f"grouped_gemm: unknown kind {kind!r}; expected one of {_gl.GROUPED_KINDS}")
        if kind not in _gl.APPLE_SUPPORTED_GROUPED_KINDS:
            raise NotImplementedError(
                f"grouped_gemm: kind={kind!r} is not implemented yet — the "
                f"reference + Apple backend support only "
                f"{', '.join(_gl.APPLE_SUPPORTED_GROUPED_KINDS)} (masked / "
                f"k_grouped need a per-group tiled kernel; planned for Phase G).")
        xa = np.asarray(x._data if hasattr(x, "_data") else x)
        w = np.asarray(weights._data if hasattr(weights, "_data") else weights)
        gs = np.asarray(group_sizes).astype(np.int64).reshape(-1)
        if alignment is not None:
            _gl.validate_grouped_alignment(gs, int(alignment))
        if xa.ndim != 2:
            raise ValueError(f"grouped_gemm: x must be (T, K); got {xa.shape}")
        if w.ndim != 3 or w.shape[0] != gs.shape[0]:
            raise ValueError(
                f"grouped_gemm: weights {w.shape} must be (E, K, N) with "
                f"E == len(group_sizes)={gs.shape[0]}")
        if w.shape[1] != xa.shape[1]:
            raise ValueError(
                f"grouped_gemm: K mismatch — x K={xa.shape[1]}, weights K={w.shape[1]}")
        T = xa.shape[0]
        if int(gs.sum()) != T:
            raise ValueError(
                f"grouped_gemm: group_sizes sum {int(gs.sum())} != T={T}")
        # Rung B — quantized grouped GEMM: quantize x + per-expert w per the
        # canonical scale layout for `quant`, dequant-compute, run the f32 GEMM.
        out_dtype = xa.dtype
        if quant is not None:
            xa, w = _gl.apply_quant_for_grouped(
                xa, w, quant, quantize_fp8=quantize_fp8,
                quantize_nvfp4=quantize_nvfp4, dequantize_nvfp4=dequantize_nvfp4)
        out = np.zeros((T, w.shape[2]), dtype=out_dtype)
        off = 0
        for e in range(w.shape[0]):
            n = int(gs[e])
            if n:
                out[off:off + n] = (xa[off:off + n] @ w[e]).astype(out_dtype)
            off += n
        return out

    def dequant_matmul(x, packed_w, *, backend: str = "reference"):
        """Fused dequantize-into-GEMM: ``y = x @ dequant(packed_w)`` with an
        fp32 accumulator (model-class roadmap M1 keystone).

        ``packed_w`` is a :class:`tessera.stdlib.quant.PackedQuantTensor`
        (packed INT4/INT8/FP8 codes + a separate per-group scale tensor).
        ``backend="apple_gpu"`` runs the per-group matmuls on the Metal lane.
        """
        from .stdlib import quant as _q
        return _q.dequant_matmul(x, packed_w, backend=backend)

    def dequant_grouped_gemm(x, packed_experts, group_sizes, *,
                             backend: str = "reference"):
        """Quantized M-grouped grouped GEMM — token block ``e`` matmul'd by
        expert ``e``'s :class:`PackedQuantTensor` via :func:`dequant_matmul`
        (the M2 quantized-MoE expert-FFN core)."""
        from .stdlib import quant as _q
        return _q.dequant_grouped_gemm(x, packed_experts, group_sizes, backend=backend)

    def quantized_matmul(x, w_packed, scales, biases, *, group_size: int = 64):
        """P3 packed-int4 quantized matmul: ``y = x @ dequant(w_packed)^T`` where
        ``w_packed`` is packed 4-bit codes + per-group affine ``scale·code + bias``
        (see :func:`tessera.quantization.quantize_int4_packed`). Graph IR op
        ``tessera.quantized_matmul``; ``@jit(target="apple_gpu")`` runs the packed
        Metal kernel. This numpy reference dequantizes then matmuls."""
        from .quantization import dequantize_int4_packed
        xa = np.asarray(x._data if hasattr(x, "_data") else x, dtype=np.float32)
        k = int(xa.shape[-1])
        wdq = dequantize_int4_packed(
            w_packed, scales, biases, k=k, group_size=int(group_size))
        return xa @ np.asarray(wdq, np.float32).T

    def tri_solve(A, b, lower: bool = True):
        if hasattr(A, "_data"):
            A = A._data
        if hasattr(b, "_data"):
            b = b._data
        tri = np.tril(A) if lower else np.triu(A)
        return np.linalg.solve(tri, b)

    def cholesky(A):
        if hasattr(A, "_data"):
            A = A._data
        return np.linalg.cholesky(A)

    def qr(A):
        if hasattr(A, "_data"):
            A = A._data
        return np.linalg.qr(A)

    def svd(A):
        if hasattr(A, "_data"):
            A = A._data
        return np.linalg.svd(A, full_matrices=False)

    def cholesky_solve(L, b):
        # L is the lower Cholesky factor of an SPD matrix; solve (L Lᵀ) x = b.
        if hasattr(L, "_data"):
            L = L._data
        if hasattr(b, "_data"):
            b = b._data
        L = np.asarray(L)
        y = np.linalg.solve(np.tril(L), b)
        return np.linalg.solve(np.swapaxes(np.tril(L), -1, -2), y)

    def lu(A):
        # LAPACK getrf-style factorization: returns (packed_lu, pivots).
        if hasattr(A, "_data"):
            A = A._data
        from scipy.linalg import lu_factor
        lu_packed, piv = lu_factor(np.asarray(A))
        return lu_packed, piv

    def layer_norm(x, gamma=None, beta=None, eps: float = 1e-5):
        if hasattr(x, "_data"):
            x = x._data
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        y = (x - mean) / np.sqrt(var + eps)
        if gamma is not None:
            y = y * np.asarray(gamma)
        if beta is not None:
            y = y + np.asarray(beta)
        return y

    def _rmsnorm(x, eps: float):
        if hasattr(x, "_data"):
            x = x._data
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    def rmsnorm(x, gamma=None, eps: float = 1e-5, *, numeric_policy=None):
        if numeric_policy is None:
            y = _rmsnorm(x, eps=eps)
            return y if gamma is None else y * np.asarray(gamma)
        from ._normalization_policy import working_array
        working, storage = working_array(x, numeric_policy)
        y = _rmsnorm(working, eps=eps)
        if gamma is not None:
            y = y * np.asarray(gamma, dtype=working.dtype)
        return y.astype(storage)

    def rmsnorm_safe(x, eps: float = 1e-6):
        return _rmsnorm(x, eps=eps)

    def softmax(x, axis: int = -1):
        if hasattr(x, "_data"):
            x = x._data
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)

    def softmax_safe(x, axis: int = -1):
        return softmax(x, axis=axis)

    from ._block_attnres_ops import (
        attn_with_stats,
        depth_attn,
        softmax_finalize,
        softmax_merge,
    )

    def reduce(x, op: str = "sum", axis=None, keepdims: bool = False):
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        # The reference evaluates exactly the ODS ReductionKindAttr set
        # (sum/max/min/mean), the same set every executor reads through
        # `reduction_kind`; anything else refuses with a registered code.
        from .compiler.reduction_kind import apply_reduction, reduction_kind
        kind = reduction_kind({"kind": op}, where="tessera.ops.reduce reference")
        return apply_reduction(np, kind, x, axis=axis, keepdims=keepdims)

    def sum(x, axis=None, keepdims: bool = False):
        return reduce(x, op="sum", axis=axis, keepdims=keepdims)

    def sigmoid(x):
        if hasattr(x, "_data"):
            x = x._data
        return 1.0 / (1.0 + np.exp(-x))

    def gelu(x):
        if hasattr(x, "_data"):
            x = x._data
        # `np.sqrt(...)` yields a float64 SCALAR, which is "strong" under NumPy 2
        # promotion and silently drags an f32 input up to f64 -- doubling
        # precision and memory for an elementwise activation, contrary to
        # Decision #15a (storage dtype lives on the tensor). `float(...)` makes
        # it a weak Python scalar so the result follows x's dtype, which is what
        # relu / silu / tanh / sigmoid already do.
        _k = float(np.sqrt(2.0 / np.pi))
        return x * 0.5 * (1.0 + np.tanh(_k * (x + 0.044715 * x**3)))

    def tanh(x):
        if hasattr(x, "_data"):
            x = x._data
        return np.tanh(x)

    def softcap(x, *, cap: float):
        """Gemma-style logit soft-capping: ``cap * tanh(x / cap)`` bounds values
        to ``(-cap, cap)`` smoothly. Used for attention and final logits."""
        if hasattr(x, "_data"):
            x = x._data
        cap = float(cap)
        if cap <= 0.0:
            raise ValueError("softcap cap must be positive")
        return cap * np.tanh(np.asarray(x) / cap)

    def add(x, y=None, *, scalar=None):
        if hasattr(x, "_data"):
            x = x._data
        if y is not None and hasattr(y, "_data"):
            y = y._data
        rhs = scalar if y is None else y
        return np.asarray(x) + rhs

    def mul(x, y=None, *, scalar=None):
        if hasattr(x, "_data"):
            x = x._data
        if y is not None and hasattr(y, "_data"):
            y = y._data
        rhs = scalar if y is None else y
        return np.asarray(x) * rhs

    def score_combine(base, delta, *, gamma: float = 1.0):
        """Diffusion-guidance score composition: ``base + gamma * delta``.

        This is deliberately just the algebraic bridge into Graph IR. CGG still
        orchestrates favored/unfavored denoisers in the library layer.
        """
        if hasattr(base, "_data"):
            base = base._data
        if hasattr(delta, "_data"):
            delta = delta._data
        base_arr = np.asarray(base)
        delta_arr = np.asarray(delta)
        if base_arr.shape != delta_arr.shape:
            raise ValueError(
                "score_combine expects base and delta to have identical shapes; "
                f"got base {base_arr.shape}, delta {delta_arr.shape}"
            )
        return base_arr + float(gamma) * delta_arr

    def relu(x):
        if hasattr(x, "_data"):
            x = x._data
        return np.maximum(0, x)

    def silu(x):
        if hasattr(x, "_data"):
            x = x._data
        return x / (1.0 + np.exp(-x))

    def silu_mul(a, b):
        """Fused SiLU-and-multiply primitive: silu(a) * b.

        Single op (rather than `mul(silu(a), b)`) so the Schedule IR fusion
        recognizer can match the SwiGLU 3-op chain `matmul → silu_mul → matmul`
        and emit a fused `tessera.swiglu_fused` op for backends that ship a
        fused MLP-block kernel (Apple GPU MSL, NVIDIA WGMMA epilogue, etc.).
        """
        if hasattr(a, "_data"):
            a = a._data
        if hasattr(b, "_data"):
            b = b._data
        a = np.asarray(a)
        b = np.asarray(b)
        s = a / (1.0 + np.exp(-a))
        return s * b

    def swiglu(x, W_gate, W_up, W_down):
        """SwiGLU MLP block decomposed as `gemm → gemm → silu_mul → gemm`.

        Calls into the wrapped ops (`ops.gemm`, `ops.silu_mul`) so an active
        autodiff tape records the four primitives. The Schedule IR fusion
        recognizer matches this chain and emits `tessera.swiglu_fused` for
        backends with a fused MLP-block kernel (Apple GPU MSL, NVIDIA WGMMA
        epilogue, etc.).
        """
        # Resolve via the namespace at call time so the wrapped versions
        # (installed by autodiff.install_op_wrappers) are picked up.
        gate = ops.gemm(x, W_gate)
        up = ops.gemm(x, W_up)
        hidden = ops.silu_mul(gate, up)
        return ops.gemm(hidden, W_down)

    def moe_swiglu_block(x, w_gate, w_up, w_down, group_sizes, *,
                         kind="contiguous", alignment=None, quant=None):
        """Local SwiGLU-fused MoE expert-FFN block over grouped tokens.

        The MoE expert feed-forward core: each contiguous token group runs its
        own expert's gate/up/down projections through SwiGLU —
        ``grouped_gemm(x, W_gate)`` and ``grouped_gemm(x, W_up)`` →
        ``silu_mul`` → ``grouped_gemm(·, W_down)``.

        Shapes: ``x`` ``(T, K)``; ``w_gate`` / ``w_up`` ``(E, K, F)``;
        ``w_down`` ``(E, F, N)``; ``group_sizes`` ``(E,)``.  Returns ``(T, N)``.
        Honors the grouped-layout contract (``kind`` / ``alignment``) and an
        optional ``quant`` dtype on *every* grouped GEMM (Rungs A/B).

        This is the **local** MegaMoE precursor — the expert FFN fused as one
        block, with no token dispatch/combine and no comm/compute overlap (the
        distributed MegaMoE remains the deferred north star).
        """
        def gg(a, b):
            return grouped_gemm(a, b, group_sizes, kind=kind,
                                alignment=alignment, quant=quant)
        gate = gg(x, w_gate)
        up = gg(x, w_up)
        hidden = silu_mul(gate, up)
        return gg(hidden, w_down)

    # ── Theme 9 utility tensor ops (Tier 3 #8) ──────────────────────────────
    # Small numpy-reference primitives that several advanced examples want
    # for shape munging / masking / range generation. Each ships with a VJP
    # in `python/tessera/autodiff/vjp.py` so they compose with the tape.

    def arange(start, stop=None, step=1, dtype="fp32"):
        """`numpy.arange` over a ``[start, stop)`` range with the given step.

        Single-arg form (``arange(stop)``) starts at 0, mirroring numpy. The
        result is a 1-D array. Non-differentiable — produces no `.grad`.
        """
        if stop is None:
            stop = start
            start = 0
        np_dtype = {"fp16": np.float16, "fp32": np.float32, "fp64": np.float64,
                    "i32": np.int32, "i64": np.int64}.get(dtype, np.float32)
        return np.arange(start, stop, step, dtype=np_dtype)

    def gather(x, indices, *, axis=0):
        """Gather slices of ``x`` along ``axis`` per integer ``indices``.

        Mirrors ``numpy.take(x, indices, axis=axis)``. ``indices`` may be any
        int dtype. Differentiable through ``x``; ``indices`` is treated as a
        non-tensor argument by the tape.
        """
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(indices, "_data"):
            indices = indices._data
        x = np.asarray(x)
        idx = np.asarray(indices, dtype=np.int64)
        return np.take(x, idx, axis=axis)

    def clip(x, *, min_val=None, max_val=None, min=None, max=None):
        """Element-wise clamp into ``[min_val, max_val]``.

        Either bound may be ``None`` to leave that side open. Mirrors
        ``numpy.clip``. The VJP routes upstream cotangents only through
        elements that weren't clamped (a straight-through estimator).

        ``min``/``max`` are accepted as ergonomic aliases for
        ``min_val``/``max_val`` (the canonical names). All are keyword-only so
        the autodiff tape captures them as ``entry.kwargs`` for the VJP —
        non-tensor positional args would otherwise be dropped by
        ``_make_wrapper``. ``vjp_clip`` coalesces the aliases too, so the
        backward clamp stays correct regardless of which spelling is used.
        """
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        lo = min_val if min_val is not None else min
        hi = max_val if max_val is not None else max
        return np.clip(x, lo, hi)

    def masked_fill(x, mask, *, value):
        """Replace elements of ``x`` where ``mask`` is True with ``value``.

        ``mask`` must broadcast against ``x``. Used heavily by attention masks
        and constraint-projected softmax (``-inf`` fill before softmax).
        Differentiable through ``x``; ``mask`` is recorded but
        non-differentiable. ``value`` is keyword-only so the tape captures it
        as ``entry.kwargs`` for the VJP.
        """
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(mask, "_data"):
            mask = mask._data
        x = np.asarray(x)
        mask = np.asarray(mask, dtype=bool)
        out = x.copy()
        out[np.broadcast_to(mask, out.shape)] = value
        return out

    def masked_scatter(x, mask, source):
        """VLM modality fusion — overwrite ``x`` at every True position of
        ``mask`` with consecutive elements of ``source`` (row-major).

        This is the ``combined[mask] = image_embd`` splice that injects
        projected patch embeddings into the ``<|image|>`` placeholder slots of
        the token-embedding sequence. ``mask`` broadcasts against ``x`` (the
        VLM case is a per-token ``(B, S)`` mask over an ``(B, S, D)`` embedding
        sequence, so each True token consumes one ``D``-vector row of
        ``source``). Matches ``torch.Tensor.masked_scatter`` semantics: source
        is consumed in flattened order; only the first ``mask.sum()`` elements
        are used.

        Differentiable through ``x`` and ``source``; ``mask`` is recorded but
        non-differentiable. Gradient flows to ``x`` only at the *unmasked*
        positions and to ``source`` only at the consumed positions.
        """
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(mask, "_data"):
            mask = mask._data
        if hasattr(source, "_data"):
            source = source._data
        x = np.asarray(x)
        mask = np.asarray(mask, dtype=bool)
        # Native numpy boolean indexing: a same-shape mask selects scalars, a
        # leading-prefix mask (the VLM (B,S) mask over an (B,S,D) embedding
        # sequence) selects whole trailing rows. ``x[mask]`` gives the selected
        # block shape either way; we consume that many source elements.
        selected_shape = x[mask].shape
        total = int(np.prod(selected_shape)) if selected_shape else 0
        src_flat = np.asarray(source).reshape(-1)
        if src_flat.size < total:
            raise ValueError(
                f"masked_scatter: source has {src_flat.size} elements but mask "
                f"selects {total} positions — source must supply at least as "
                f"many values as the mask selects."
            )
        out = x.copy().astype(np.result_type(x, src_flat))
        out[mask] = src_flat[:total].reshape(selected_shape)
        return out

    # ── VLM image preprocessing pack ─────────────────────────────────────────
    # resize → center_crop → normalize is the standard VLM transform; the
    # general `interpolate` resampler backs both variable-resolution inputs and
    # positional-embedding-table interpolation. Layout is one of
    # nchw/nhwc/chw/hwc; shape params are keyword-only so `x` is the sole
    # differentiable positional input. Shared resample/layout helpers (also used
    # by the VJP/JVP rules) live in tessera._image_ops.
    from . import _image_ops as _imgops
    _img_unwrap = _imgops.img_unwrap
    _img_canon = _imgops.img_canon
    _resample_nchw = _imgops.resample_nchw

    def image_resize(x, *, size, mode="bilinear", align_corners=False,
                     layout="nchw", antialias=False):
        """Resize an image tensor's spatial dims. ``size`` is either an int
        (resize the *shorter* side to that length, preserving aspect ratio —
        the VLM transform's step 1) or a ``(H_out, W_out)`` pair. Bilinear by
        default; differentiable through ``x``.
        """
        if antialias:
            raise NotImplementedError(
                "image_resize: antialias is not modeled in the numpy reference "
                "yet — pass antialias=False (the resample is a plain bilinear "
                "gather). Tracked for the backend kernel lane."
            )
        x = _img_unwrap(x)
        nchw, restore = _img_canon(x, layout)
        _, _, h, w = nchw.shape
        if isinstance(size, (tuple, list)):
            out_hw = (int(size[0]), int(size[1]))
        else:
            short = min(h, w)
            scale = float(size) / float(short)
            out_hw = (int(round(h * scale)), int(round(w * scale)))
        return restore(_resample_nchw(nchw, out_hw, mode, align_corners))

    def interpolate(x, *, size=None, scale_factor=None, mode="bilinear",
                    align_corners=False, layout="nchw"):
        """General spatial resampler (bilinear/nearest). Specify exactly one of
        ``size`` (``(H_out, W_out)``) or ``scale_factor`` (float). Backs
        dynamic-resolution image inputs and positional-embedding interpolation.
        Differentiable through ``x``.
        """
        if (size is None) == (scale_factor is None):
            raise ValueError(
                "interpolate: pass exactly one of size or scale_factor."
            )
        x = _img_unwrap(x)
        nchw, restore = _img_canon(x, layout)
        _, _, h, w = nchw.shape
        if size is not None:
            out_hw = (int(size[0]), int(size[1]))
        else:
            out_hw = (int(round(h * float(scale_factor))),
                      int(round(w * float(scale_factor))))
        return restore(_resample_nchw(nchw, out_hw, mode, align_corners))

    def center_crop(x, *, size, layout="nchw"):
        """Crop the central ``size`` region (int → square, or ``(H, W)``) —
        the VLM transform's step 2. Differentiable: the gradient is a
        zero-padded scatter back into the crop window.
        """
        x = _img_unwrap(x)
        nchw, restore = _img_canon(x, layout)
        n, c, h, w = nchw.shape
        ch, cw = (int(size), int(size)) if not isinstance(size, (tuple, list)) \
            else (int(size[0]), int(size[1]))
        top, left = _imgops.center_crop_bounds(h, w, ch, cw)
        # Copy, not a view — a primitive must not alias its input (mutating the
        # crop would otherwise mutate the source tensor).
        out = nchw[:, :, top:top + ch, left:left + cw].copy()
        return restore(out)

    def image_normalize(x, *, mean, std, layout="nchw"):
        """Per-channel affine ``(x - mean) / std`` to the encoder's expected
        input distribution — the VLM transform's step 3. ``mean``/``std`` are
        scalars or per-channel vectors (length C). Differentiable through ``x``
        (``dx = dout / std``); ``mean``/``std`` are non-differentiable.
        """
        x = _img_unwrap(x).astype(np.float64)
        nchw, restore = _img_canon(x, layout)
        c = nchw.shape[1]
        mean_a = np.asarray(mean, dtype=np.float64).reshape(-1)
        std_a = np.asarray(std, dtype=np.float64).reshape(-1)
        if mean_a.size not in (1, c) or std_a.size not in (1, c):
            raise ValueError(
                f"image_normalize: mean/std must be scalar or per-channel "
                f"(C={c}); got mean={mean_a.size}, std={std_a.size}."
            )
        if np.any(std_a == 0):
            raise ValueError("image_normalize: std must be nonzero.")
        m = mean_a.reshape(1, -1, 1, 1) if mean_a.size == c else mean_a.reshape(1, 1, 1, 1)
        s = std_a.reshape(1, -1, 1, 1) if std_a.size == c else std_a.reshape(1, 1, 1, 1)
        return restore((nchw - m) / s)

    # ── VLM patch embedder (Gemma-4 style) ───────────────────────────────────

    def patchify(x, *, patch_size, layout="nchw"):
        """Split an image into flattened patches — the embedder's first step.
        ``(B, C, H, W) → (B, nh*nw, C*P*P)`` via reshape→permute→reshape (a pure
        layout op, differentiable). H and W must be divisible by ``patch_size``.
        Always returns batched output; 3-D (chw/hwc) inputs gain a leading
        batch of 1.
        """
        x = _img_unwrap(x)
        nchw, _ = _img_canon(x, layout)
        b, c, h, w = nchw.shape
        p = int(patch_size)
        if h % p or w % p:
            raise ValueError(
                f"patchify: H={h}, W={w} must be divisible by patch_size={p}."
            )
        nh, nw = h // p, w // p
        t = nchw.reshape(b, c, nh, p, nw, p)
        t = np.transpose(t, (0, 2, 4, 1, 3, 5))  # (B, nh, nw, C, P, P)
        return t.reshape(b, nh * nw, c * p * p)

    def factorized_pos_emb(row, col, *, grid_h, grid_w):
        """Factorized 2-D positional embedding: ``pos[i*gw + j] = row[i] +
        col[j]`` over a ``grid_h × grid_w`` patch grid. ``row``/``col`` are
        learned tables of shape ``(>=grid_h, D)`` / ``(>=grid_w, D)`` — 8× fewer
        params than a full table. Returns ``(grid_h*grid_w, D)``; differentiable
        through both tables.
        """
        row = _img_unwrap(row)
        col = _img_unwrap(col)
        gh, gw = int(grid_h), int(grid_w)
        if row.shape[0] < gh or col.shape[0] < gw:
            raise ValueError(
                f"factorized_pos_emb: tables too small — row {row.shape[0]} < "
                f"grid_h {gh} or col {col.shape[0]} < grid_w {gw}."
            )
        if row.shape[-1] != col.shape[-1]:
            raise ValueError(
                f"factorized_pos_emb: row dim {row.shape[-1]} != col dim "
                f"{col.shape[-1]}."
            )
        r = row[:gh]
        cc = col[:gw]
        pos = r[:, None, :] + cc[None, :, :]      # (gh, gw, D)
        return pos.reshape(gh * gw, row.shape[-1])

    def mrope_2d(x, positions, inv_freq, *, sections):
        """Multimodal RoPE (Qwen2-VL M-RoPE): rotary embedding whose
        head-dim pairs are partitioned into ``sections`` (e.g. temporal /
        height / width), each rotated by its own position axis.

        ``x``: ``(..., S, Hd)`` (Hd even) — rotary over the last dim with the
        standard even/odd pairing. ``positions``: ``(n_axes, S)`` per-token
        coordinate per axis. ``inv_freq``: ``(Hd//2,)`` base frequencies.
        ``sections``: per-axis pair counts, summing to ``Hd//2``. Reduces to
        plain `rope` when there is a single section. Differentiable through
        ``x``; ``positions``/``inv_freq`` are non-differentiable.
        """
        x = np.asarray(_img_unwrap(x))
        positions = np.asarray(_img_unwrap(positions))
        inv_freq = np.asarray(_img_unwrap(inv_freq)).reshape(-1)
        hd = x.shape[-1]
        if hd % 2:
            raise ValueError("mrope_2d requires an even head dimension.")
        hd2 = hd // 2
        if int(sum(sections)) != hd2:
            raise ValueError(
                f"mrope_2d: sections {tuple(sections)} sum to {int(sum(sections))}, "
                f"expected Hd//2 = {hd2}."
            )
        if positions.ndim != 2 or positions.shape[0] != len(sections):
            raise ValueError(
                f"mrope_2d: positions must be (n_axes={len(sections)}, S); got "
                f"{positions.shape}."
            )
        if inv_freq.shape[0] != hd2:
            raise ValueError(
                f"mrope_2d: inv_freq has {inv_freq.shape[0]} entries, expected {hd2}."
            )
        axis_of_pair = np.concatenate(
            [np.full(int(s), a, dtype=np.int64) for a, s in enumerate(sections)]
        )                                                      # (Hd2,)
        pos_per_pair = positions[axis_of_pair]                 # (Hd2, S)
        angle = (pos_per_pair * inv_freq[:, None]).T           # (S, Hd2)
        cos = np.cos(angle)
        sin_ = np.sin(angle)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        out = np.empty(x.shape, dtype=np.result_type(x, angle))
        out[..., 0::2] = even * cos - odd * sin_
        out[..., 1::2] = even * sin_ + odd * cos
        return out

    # ── VLM token reduction + resampler (P2) ─────────────────────────────────

    def pixel_unshuffle(x, *, downscale_factor, layout="nchw"):
        """Space-to-depth token reduction (Idefics3 / InternVL "pixel shuffle"):
        ``(B,C,H,W) → (B, C*r², H/r, W/r)`` — fewer spatial tokens, wider
        channels. Pure rearrange, differentiable (VJP = pixel_shuffle).
        """
        x = _img_unwrap(x)
        nchw, restore = _img_canon(x, layout)
        return restore(_imgops.pixel_unshuffle_nchw(nchw, int(downscale_factor)))

    def pixel_shuffle(x, *, upscale_factor, layout="nchw"):
        """Depth-to-space: ``(B, C*r², H, W) → (B, C, H*r, W*r)``. Inverse of
        pixel_unshuffle; differentiable (VJP = pixel_unshuffle).
        """
        x = _img_unwrap(x)
        nchw, restore = _img_canon(x, layout)
        return restore(_imgops.pixel_shuffle_nchw(nchw, int(upscale_factor)))

    def cross_attention(q, k, v, *, scale=None, mask=None):
        """Scaled-dot-product cross-attention: query attends to a separate
        key/value source (Flamingo / BLIP-2 / Q-Former). ``q``:
        ``(..., Sq, d)``, ``k``: ``(..., Sk, d)``, ``v``: ``(..., Sk, dv)``.
        Returns ``(..., Sq, dv)``. Differentiable through q, k, v; ``mask``
        (additive, broadcast to the ``(..., Sq, Sk)`` scores) is non-diff.
        """
        q = np.asarray(_img_unwrap(q))
        k = np.asarray(_img_unwrap(k))
        v = np.asarray(_img_unwrap(v))
        d = q.shape[-1]
        sc = (1.0 / np.sqrt(d)) if scale is None else float(scale)
        s = np.matmul(q, np.swapaxes(k, -1, -2)) * sc        # (..., Sq, Sk)
        if mask is not None:
            s = s + np.asarray(_img_unwrap(mask))
        s = s - np.max(s, axis=-1, keepdims=True)
        p = np.exp(s)
        p = p / np.sum(p, axis=-1, keepdims=True)
        return np.matmul(p, v)                               # (..., Sq, dv)

    def perceiver_resampler(latents, x, *, scale=None):
        """Perceiver/Q-Former resampler: a fixed set of learned ``latents``
        (queries) cross-attend to a variable-length image feature sequence
        ``x`` (keys/values), compressing it to ``len(latents)`` tokens. A
        composite over the wrapped ``tessera.ops.cross_attention``, so the tape
        records it; differentiable through latents and x.
        """
        import tessera as _ts
        return _ts.ops.cross_attention(latents, x, x, scale=scale)

    def sin(x):
        if hasattr(x, "_data"):
            x = x._data
        return np.sin(x)

    def adam(
        param,
        grad,
        moment1,
        moment2,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        step: int = 1,
        *,
        compute_dtype: str = "fp32",
        state_dtype: str = "fp32",
        master_dtype: str | None = None,
        cast_updates_to_param_dtype: bool = True,
    ):
        """Functional Adam optimizer step.

        Returns ``(new_param, new_moment1, new_moment2)`` and keeps optimizer
        state explicit so it can lower as a pure CPU compiler op.
        """
        del master_dtype  # Low-level Adam keeps state explicit; tree API owns master params.
        values = []
        for value in (param, grad, moment1, moment2):
            values.append(value._data if hasattr(value, "_data") else value)
        param, grad, moment1, moment2 = values
        dtype_map = {
            "fp16": np.float16,
            "f16": np.float16,
            "float16": np.float16,
            "bf16": np.float32,
            "bfloat16": np.float32,
            "fp32": np.float32,
            "f32": np.float32,
            "float32": np.float32,
            "fp64": np.float64,
            "f64": np.float64,
            "float64": np.float64,
        }
        compute_np = dtype_map.get(compute_dtype, np.float32)
        state_np = dtype_map.get(state_dtype, np.float32)
        param_dtype = np.asarray(param).dtype
        param = np.asarray(param).astype(compute_np, copy=False)
        grad = np.asarray(grad).astype(compute_np, copy=False)
        moment1 = np.asarray(moment1).astype(compute_np, copy=False)
        moment2 = np.asarray(moment2).astype(compute_np, copy=False)
        new_m = beta1 * moment1 + (1.0 - beta1) * grad
        new_v = beta2 * moment2 + (1.0 - beta2) * (grad * grad)
        m_hat = new_m / (1.0 - beta1**step)
        v_hat = new_v / (1.0 - beta2**step)
        new_param = param - lr * m_hat / (np.sqrt(v_hat) + eps)
        if cast_updates_to_param_dtype:
            new_param = new_param.astype(param_dtype, copy=False)
        new_m = new_m.astype(state_np, copy=False)
        new_v = new_v.astype(state_np, copy=False)
        return new_param, new_m, new_v

    def sgd(params, grads, state=None, **kwargs):
        # The compiler ABI is the stateless flat-tensor update. Preserve the
        # pytree optimizer API for explicit dictionary state callers.
        if isinstance(params, np.ndarray) and isinstance(grads, np.ndarray):
            lr = float(kwargs.get("lr", 1.0e-3))
            return np.asarray(params) - lr * np.asarray(grads)
        from . import optim as _optim
        return _optim.sgd(params, grads, state, **kwargs)

    def adamw(params, grads, state=None, moment2=None, **kwargs):
        if isinstance(state, np.ndarray) and isinstance(moment2, np.ndarray):
            p = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            m = np.asarray(state, dtype=np.float32)
            v = np.asarray(moment2, dtype=np.float32)
            lr = float(kwargs.get("lr", 1.0e-3))
            beta1 = float(kwargs.get("beta1", 0.9))
            beta2 = float(kwargs.get("beta2", 0.999))
            eps = float(kwargs.get("eps", 1.0e-8))
            weight_decay = float(kwargs.get("weight_decay", 0.0))
            step = int(kwargs.get("step", 1))
            new_m = beta1 * m + (1.0 - beta1) * g
            new_v = beta2 * v + (1.0 - beta2) * g * g
            update = new_m / (1.0 - beta1**step)
            update /= np.sqrt(new_v / (1.0 - beta2**step)) + eps
            new_p = p.astype(np.float32) - lr * (update + weight_decay * p)
            return new_p.astype(p.dtype, copy=False), new_m, new_v
        from . import optim as _optim
        return _optim.adamw(params, grads, state, **kwargs)

    def momentum(
        params,
        grads,
        state=None,
        *,
        lr: float = 1.0e-3,
        momentum: float = 0.9,
        compute_dtype: str = "fp32",
        state_dtype: str = "fp32",
        master_dtype: str | None = None,
        cast_updates_to_param_dtype: bool = True,
    ):
        if isinstance(state, np.ndarray):
            p = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            velocity = float(momentum) * np.asarray(state, dtype=np.float32) + g
            updated = p.astype(np.float32) - float(lr) * velocity
            return updated.astype(p.dtype, copy=False), velocity
        from . import optim as _optim
        return _optim.momentum(
            params, grads, state, lr=lr, momentum=momentum,
            compute_dtype=compute_dtype, state_dtype=state_dtype,
            master_dtype=master_dtype,
            cast_updates_to_param_dtype=cast_updates_to_param_dtype,
        )

    # MSW-3 optimizer breadth. Each carries the compiler-visible FLAT ABI the
    # other catalog optimizers have -- state as explicit tensor operands,
    # returning `(new_param, *new_state)` -- alongside the tree form (review on
    # #695). The first version forwarded straight to `tessera.optim`, so a flat
    # call handed an ndarray to `_resolve_state`, which reads dictionary slots
    # and rejected it: a catalog entry whose declared operands could not
    # actually be passed.
    #
    # `midpoint_sgd` is deliberately NOT here; see the note in `op_catalog`.

    def adagrad(params, grads, state=None, **kwargs):
        if isinstance(state, np.ndarray):
            p_ = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            m = np.asarray(state, dtype=np.float32) + g * g
            lr = float(kwargs.get("lr", 1.0e-2))
            eps = float(kwargs.get("eps", 1.0e-8))
            new_p = p_.astype(np.float32) - lr * (g / (eps + np.sqrt(m)))
            return new_p.astype(p_.dtype, copy=False), m
        from . import optim as _optim
        return _optim.adagrad(params, grads, state, **kwargs)

    def rmsprop(params, grads, state=None, **kwargs):
        if isinstance(state, np.ndarray):
            p_ = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            beta = float(kwargs.get("beta", 0.9))
            eps = float(kwargs.get("eps", 1.0e-8))
            lr = float(kwargs.get("lr", 1.0e-3))
            m = beta * np.asarray(state, dtype=np.float32) + (1.0 - beta) * g * g
            second = m
            if kwargs.get("bias_adjusted", False):
                # ABSENT is not 1, for the reason recorded on the flat adafactor
                # ABI: a stateful caller that never passes `step` would take the
                # step-1 correction forever, inflating every update by
                # 1/(1 - beta) -- 10x at the default beta. Refuse instead.
                if "step" not in kwargs:
                    raise ValueError(
                        "flat rmsprop with bias_adjusted=True needs an explicit "
                        "1-based `step`: the flat ABI carries no state dict to "
                        "read it from, and defaulting to 1 would apply the "
                        "first-step correction on every call, inflating updates "
                        f"by 1/(1 - beta) = {1.0 / (1.0 - beta):.1f}x forever.")
                second = m / (1.0 - beta ** int(kwargs["step"]))
            new_p = p_.astype(np.float32) - lr * (g / (eps + np.sqrt(second)))
            return new_p.astype(p_.dtype, copy=False), m
        from . import optim as _optim
        return _optim.rmsprop(params, grads, state, **kwargs)

    def adadelta(params, grads, state=None, delta_state=None, **kwargs):
        # All-or-nothing: the flat ABI's two state tensors arrive together or
        # not at all, which is what makes the operand list decodable from
        # position (arity 2 or 4, never 3). Falling through to the tree form
        # with one ndarray produced a diagnostic about a missing DICT slot and
        # pointed at `state=None` -- true of the tree API, useless to a flat
        # caller whose actual mistake was omitting the second tensor.
        if isinstance(state, np.ndarray) != isinstance(delta_state, np.ndarray):
            raise ValueError(
                "flat adadelta takes BOTH state tensors (state, delta_state) or "
                "neither; got only one. The two accumulators advance together, "
                "so a call carrying one of them has no defined meaning."
            )
        if isinstance(state, np.ndarray) and isinstance(delta_state, np.ndarray):
            p_ = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            beta = float(kwargs.get("beta", 0.9))
            delta = float(kwargs.get("delta", 0.9))
            eps = float(kwargs.get("eps", 1.0e-6))
            lr = float(kwargs.get("lr", 1.0))
            m = beta * np.asarray(state, dtype=np.float32) + (1.0 - beta) * g * g
            d_prev = np.asarray(delta_state, dtype=np.float32)
            s = lr * np.sqrt((eps + d_prev) / (eps + m)) * g
            new_p = p_.astype(np.float32) - s
            d_new = delta * d_prev + (1.0 - delta) * s * s
            return new_p.astype(p_.dtype, copy=False), m, d_new
        from . import optim as _optim
        return _optim.adadelta(params, grads, state, **kwargs)

    def shampoo(params, grads, state=None, right_state=None, **kwargs):
        # All-or-nothing: the flat ABI's two state tensors arrive together or
        # not at all, which is what makes the operand list decodable from
        # position (arity 2 or 4, never 3). Falling through to the tree form
        # with one ndarray produced a diagnostic about a missing DICT slot and
        # pointed at `state=None` -- true of the tree API, useless to a flat
        # caller whose actual mistake was omitting the second tensor.
        if isinstance(state, np.ndarray) != isinstance(right_state, np.ndarray):
            raise ValueError(
                "flat shampoo takes BOTH state tensors (state, right_state) or "
                "neither; got only one. The two accumulators advance together, "
                "so a call carrying one of them has no defined meaning."
            )
        if isinstance(state, np.ndarray) and isinstance(right_state, np.ndarray):
            from . import optim as _optim

            p_ = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            mat = _optim._shampoo_matrix(g).astype(np.float32)
            eps = float(kwargs.get("eps", 1.0e-4))
            lr = float(kwargs.get("lr", 1.0e-3))
            left = np.asarray(state, dtype=np.float32) + mat @ mat.T
            right = np.asarray(right_state, dtype=np.float32) + mat.T @ mat
            step = (_optim._inverse_fourth_root(left, eps=eps) @ mat
                    @ _optim._inverse_fourth_root(right, eps=eps))
            new_p = p_.astype(np.float32) - lr * step.reshape(p_.shape)
            return new_p.astype(p_.dtype, copy=False), left, right
        from . import optim as _optim
        return _optim.shampoo(params, grads, state, **kwargs)

    def nesterov(
        params,
        grads,
        state=None,
        *,
        lr: float = 1.0e-3,
        momentum: float = 0.9,
        compute_dtype: str = "fp32",
        state_dtype: str = "fp32",
        master_dtype: str | None = None,
        cast_updates_to_param_dtype: bool = True,
    ):
        if isinstance(state, np.ndarray):
            p = np.asarray(params)
            g = np.asarray(grads, dtype=np.float32)
            coefficient = float(momentum)
            velocity = coefficient * np.asarray(state, dtype=np.float32) + g
            update = g + coefficient * velocity
            updated = p.astype(np.float32) - float(lr) * update
            return updated.astype(p.dtype, copy=False), velocity
        from . import optim as _optim
        return _optim.nesterov(
            params, grads, state, lr=lr, momentum=momentum,
            compute_dtype=compute_dtype, state_dtype=state_dtype,
            master_dtype=master_dtype,
            cast_updates_to_param_dtype=cast_updates_to_param_dtype,
        )

    def adafactor(params, grads, state=None, column_state=None, **kwargs):
        # Compiler-visible flat ABIs keep optimizer state as explicit tensor
        # operands.  A full state returns ``(new_param, new_state)``; factored
        # row/column state returns ``(new_param, new_row, new_column)``.  The
        # public tree optimizer and its dictionary state remain unchanged.
        #
        # ``step`` follows the flat ``adam``/``adamw`` ABI above: a 1-based
        # kwarg, because the flat form carries no state dictionary to read it
        # from.  It selects the bias-corrected second-moment decay
        # (`optim.adafactor_decay`); without it the first updates are inflated
        # by 1/sqrt(1 - beta2**step).
        #
        # ABSENT is not the same as 1.  adafactor_decay(b2, 1) is exactly 0 --
        # correct for a genuine first step, where v_1 = g^2 -- so defaulting a
        # missing ``step`` to 1 would make every call of a stateful caller that
        # never passes one discard the moments it just supplied, turning a
        # stateful optimizer into a stateless one with no diagnostic. Such a
        # caller keeps the legacy uncorrected decay instead: no bias
        # correction, exactly as before this ABI grew a step, and strictly
        # better than silently resetting its state.
        if isinstance(state, np.ndarray):
            from . import optim as _optim

            param = np.asarray(params)
            grad = np.asarray(grads, dtype=np.float32)
            row_or_full = np.asarray(state, dtype=np.float32)
            if param.shape != grad.shape:
                raise ValueError("flat Adafactor parameter and gradient must match")
            lr = np.float32(float(kwargs.get("lr", 1.0e-3)))
            nominal_beta2 = float(kwargs.get("beta2", 0.999))
            # One implementation of the absent-step rule, shared with the
            # compiled x86/ROCm forwards and the VJP state contract.
            beta2 = np.float32(
                _optim.adafactor_effective_decay(nominal_beta2, kwargs.get("step"))
            )
            eps = np.float32(float(kwargs.get("eps", 1.0e-30)))
            grad2 = grad * grad
            if column_state is None:
                if row_or_full.shape != grad.shape:
                    raise ValueError("full Adafactor state must match parameter shape")
                new_state = beta2 * row_or_full + (np.float32(1.0) - beta2) * grad2
                update = grad / (np.sqrt(np.maximum(new_state, eps)) + eps)
                return param - lr * update, new_state
            column = np.asarray(column_state, dtype=np.float32)
            if grad.ndim < 2:
                raise ValueError("factored Adafactor requires rank-2+ parameters")
            if row_or_full.shape != grad.shape[:-1] or column.shape != (grad.shape[-1],):
                raise ValueError("factored Adafactor row/column state shapes are invalid")
            reduce_axes = tuple(range(grad.ndim - 1))
            new_row = beta2 * row_or_full + (np.float32(1.0) - beta2) * grad2.mean(axis=-1)
            new_column = beta2 * column + (np.float32(1.0) - beta2) * grad2.mean(axis=reduce_axes)
            safe_row = np.maximum(new_row, eps)
            scale = safe_row[..., None] * np.maximum(new_column, eps) / max(
                float(np.mean(safe_row)), float(eps)
            )
            update = grad / (np.sqrt(scale) + eps)
            return param - lr * update, new_row, new_column
        from . import optim as _optim
        tree_kwargs = dict(kwargs)
        declared_step = tree_kwargs.pop("step", None)
        if declared_step is not None:
            # The tree ABI owns the step counter inside its state dict.  A
            # caller that also declares one must agree with it: silently
            # preferring either would make the two ABIs disagree on which
            # decay was applied (Decision #21a — semantic keys never default).
            if state is not None and not isinstance(state, dict):
                raise ValueError(
                    "tree Adafactor state must be the optimizer state dict "
                    f"carrying 'step'; got {type(state).__name__}"
                )
            carried = 0 if state is None else int(state.get("step", 0))
            if int(declared_step) != carried + 1:
                raise ValueError(
                    "tree Adafactor derives its step from state['step']; "
                    f"declared step={int(declared_step)} disagrees with the "
                    f"carried state step {carried} (expected {carried + 1})"
                )
        return _optim.adafactor(params, grads, state, **tree_kwargs)

    def lion(params, grads, state=None, **kwargs):
        # The compiler-visible flat ABI carries the moment tensor directly and
        # returns ``(new_param, new_moment)``.  The public tree optimizer keeps
        # its dictionary state ABI below.  Keeping these two representations
        # explicit makes Lion traceable without manufacturing or inspecting a
        # Python state dictionary inside Graph IR.
        if isinstance(state, np.ndarray):
            param = np.asarray(params)
            grad = np.asarray(grads)
            moment = np.asarray(state, dtype=np.float32)
            if param.shape != grad.shape or param.shape != moment.shape:
                raise ValueError("flat Lion operands must have matching shapes")
            lr = float(kwargs.get("lr", 1.0e-4))
            beta1 = float(kwargs.get("beta1", 0.9))
            beta2 = float(kwargs.get("beta2", 0.99))
            weight_decay = float(kwargs.get("weight_decay", 0.0))
            lr32 = np.float32(lr)
            update = np.float32(beta1) * moment + np.float32(1.0 - beta1) * grad.astype(
                np.float32, copy=False
            )
            new_moment = np.float32(beta2) * moment + np.float32(1.0 - beta2) * grad.astype(
                np.float32, copy=False
            )
            new_param = param.astype(np.float32, copy=False)
            if weight_decay:
                new_param = new_param * np.float32(1.0 - lr * weight_decay)
            new_param = new_param - lr32 * np.sign(update)
            return new_param.astype(param.dtype, copy=False), new_moment
        from . import optim as _optim
        return _optim.lion(params, grads, state, **kwargs)

    def transpose(x, axes=None):
        if hasattr(x, "_data"):
            x = x._data
        return np.transpose(x, axes)

    def cast(x, dtype: str):
        if hasattr(x, "_data"):
            x = x._data
        _map = {
            "bf16": np.float32,
            "fp16": np.float16,
            "fp32": np.float32,
            "fp64": np.float64,
        }
        return x.astype(_map.get(dtype, np.float32))

    def stop_gradient(x):
        """Return ``x`` while terminating compiler/tape differentiation."""
        if hasattr(x, "_data"):
            x = x._data
        return np.asarray(x)

    def dropout(x, p: float = 0.1, rng=None, training: bool = True, seed: int | None = None):
        if not training:
            return x
        if hasattr(x, "_data"):
            x = x._data
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout p must be in [0.0, 1.0)")
        if rng is not None and hasattr(rng, "_generator"):
            generator = rng._generator()
        else:
            generator = rng if rng is not None else np.random.default_rng(None if seed is None else int(seed))
        mask = generator.binomial(1, 1 - p, x.shape) / (1 - p)
        # binomial() returns int64 and the scale makes it float64, so `x * mask`
        # promoted an f32 input to f64. Match x's dtype instead (same values,
        # same scaling) -- see the gelu note above.
        if np.issubdtype(np.asarray(x).dtype, np.floating):
            mask = mask.astype(np.asarray(x).dtype, copy=False)
        return x * mask

    def conv2d(x, weight, bias=None, stride=1, padding=0, layout: str = "nhwc", epilogue=None):
        """Reference NHWC/HWIO conv2d used by the frontend CPU path."""
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(weight, "_data"):
            weight = weight._data
        def pair(v):
            if isinstance(v, (tuple, list)):
                return int(v[0]), int(v[1])
            return int(v), int(v)
        stride_h, stride_w = pair(stride)
        pad_h, pad_w = pair(padding)
        x_pad = np.pad(x, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)))
        batch, in_h, in_w, _ = x_pad.shape
        k_h, k_w, _, out_c = weight.shape
        out_h = (in_h - k_h) // stride_h + 1
        out_w = (in_w - k_w) // stride_w + 1
        out = np.zeros((batch, out_h, out_w, out_c), dtype=np.result_type(x, weight))
        for i in range(out_h):
            for j in range(out_w):
                window = x_pad[:, i * stride_h:i * stride_h + k_h, j * stride_w:j * stride_w + k_w, :]
                out[:, i, j, :] = np.tensordot(window, weight, axes=([1, 2, 3], [0, 1, 2]))
        if bias is not None:
            out = out + bias
        if epilogue:
            out = fused_epilogue(out, **epilogue)
        return out

    def conv3d(x, weight, bias=None, stride=1, padding=0, layout: str = "ndhwc", epilogue=None):
        """Reference NDHWC/DHWIO conv3d used by the TSOL CPU path."""
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(weight, "_data"):
            weight = weight._data
        def triple(v):
            if isinstance(v, (tuple, list)):
                return int(v[0]), int(v[1]), int(v[2])
            return int(v), int(v), int(v)
        stride_d, stride_h, stride_w = triple(stride)
        pad_d, pad_h, pad_w = triple(padding)
        x_pad = np.pad(x, ((0, 0), (pad_d, pad_d), (pad_h, pad_h), (pad_w, pad_w), (0, 0)))
        batch, in_d, in_h, in_w, _ = x_pad.shape
        k_d, k_h, k_w, _, out_c = weight.shape
        out_d = (in_d - k_d) // stride_d + 1
        out_h = (in_h - k_h) // stride_h + 1
        out_w = (in_w - k_w) // stride_w + 1
        out = np.zeros((batch, out_d, out_h, out_w, out_c), dtype=np.result_type(x, weight))
        for od in range(out_d):
            for oh in range(out_h):
                for ow in range(out_w):
                    window = x_pad[
                        :,
                        od * stride_d:od * stride_d + k_d,
                        oh * stride_h:oh * stride_h + k_h,
                        ow * stride_w:ow * stride_w + k_w,
                        :,
                    ]
                    out[:, od, oh, ow, :] = np.tensordot(window, weight, axes=([1, 2, 3, 4], [0, 1, 2, 3]))
        if bias is not None:
            out = out + bias
        if epilogue:
            out = fused_epilogue(out, **epilogue)
        return out

    def paged_attention(Q, kv_state, *, scale=None, causal: bool = False,
                        token_indices=None):
        """Attention that consumes a :class:`tessera.cache.PagedKVState`.

        The unifying KV-ABI consumer (Workstream A): reads the page table,
        gathers (staging + dequantizing through the protocol), runs attention.
        ``Q`` is ``(num_heads, q_len, head_dim)``. Lazy import avoids an
        import-time cycle with the cache package.
        """
        from .cache.paged_kv import paged_attention as _pa
        return _pa(Q, kv_state, scale=scale, causal=causal,
                   token_indices=token_indices)

    def flash_attn(
        Q,
        K=None,
        V=None,
        scale=None,
        causal: bool = False,
        cache=None,
        dropout_p: float = 0.0,
        params=None,
        deterministic=None,
        seed: int | None = None,
        attn_bias=None,
        kv_state=None,
        lse_checkpoint: str | None = None,
        bias=None,
    ):
        if bias is not None:
            if attn_bias is not None:
                raise ValueError("flash_attn accepts only one of bias and attn_bias")
            attn_bias = bias
        if lse_checkpoint not in (None, "saved"):
            raise ValueError("flash_attn lse_checkpoint must be None or saved")
        if kv_state is not None and lse_checkpoint is not None:
            raise ValueError("saved row LSE requires dense K/V attention")
        # PagedKVState consumer alias: flash_attn(Q, kv_state=state) routes to
        # the unifying KV ABI instead of dense K/V (Workstream A).
        if kv_state is not None:
            return paged_attention(Q, kv_state, scale=scale, causal=causal)
        # Phase 1: naive attention (Phase 3: tile-level FA-4)
        for arr in [Q, K, V]:
            if hasattr(arr, "_data"):
                arr = arr._data
        if hasattr(Q, "_data"):
            Q = Q._data
        if hasattr(K, "_data"):
            K = K._data
        if hasattr(V, "_data"):
            V = V._data
        if hasattr(attn_bias, "_data"):
            attn_bias = attn_bias._data
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError("dropout_p must be in [0.0, 1.0)")
        d = Q.shape[-1]
        if scale is None:
            scale = 1.0 / np.sqrt(d)
        # Rank-4 dense attention maps each contiguous query-head group to
        # its KV head, matching the semantic Graph/native checkpoint contract.
        if Q.ndim == K.ndim == V.ndim == 4:
            hq, hk, hv = Q.shape[1], K.shape[1], V.shape[1]
            if hk <= 0 or hq <= 0 or hk != hv or hq % hk:
                raise ValueError("flash_attn requires query heads divisible by matching K/V heads")
            if hq != hk:
                K = np.repeat(K, hq // hk, axis=1)
                V = np.repeat(V, hq // hk, axis=1)
        scores = np.matmul(Q, K.swapaxes(-1, -2)) * scale
        # attn_bias substrate: additive (B, Sq, Sk) score bias (DFlash sliding-
        # layer / general structured mask), applied pre-softmax and pre-causal.
        if attn_bias is not None:
            scores = scores + np.asarray(attn_bias)
        if causal:
            q_len, k_len = scores.shape[-2], scores.shape[-1]
            mask = np.triu(
                np.ones((q_len, k_len), dtype=bool),
                k=1 + max(k_len - q_len, 0),
            )
            scores = np.where(mask, -np.inf, scores)
        weights = softmax(scores)
        if dropout_p > 0.0:
            rng = np.random.default_rng(seed)
            keep = rng.binomial(1, 1.0 - dropout_p, weights.shape)
            weights = weights * keep / (1.0 - dropout_p)
        output = np.matmul(weights, V)
        if lse_checkpoint == "saved":
            row_max = np.max(scores.astype(np.float32), axis=-1, keepdims=True)
            row_lse = row_max[..., 0] + np.log(np.sum(
                np.exp(scores.astype(np.float32) - row_max), axis=-1))
            return output, row_lse.astype(np.float32)
        return output

    # ── attention_variants_plan, LA-1 — Linear / kernel-feature attention ──
    # Linear attention recurrence:
    #     S_t = S_{t-1} + φ(K_t)^T V_t          (state update)
    #     O_t = φ(Q_t) @ S_t                     (output)
    # with optional decay g_t:
    #     S_t = decay_t * S_{t-1} + φ(K_t)^T V_t
    #
    # Two evaluation forms:
    #   * recurrent (chunk_size=None or 1) — true streaming form, O(S)
    #   * chunked-parallel (chunk_size=C)  — fold C-token chunks against S in
    #                                         parallel, then chain chunks
    #                                         sequentially. Trains as fast as
    #                                         flash_attn on long contexts.
    # Both forms produce bit-equivalent results at fp64.

    _LINEAR_ATTN_FEATURE_MAPS = ("elu", "relu", "identity", "polynomial_2")

    def _linear_attn_apply_feature_map(x: "np.ndarray", name: str) -> "np.ndarray":
        if name == "elu":
            return np.where(x > 0, x + 1.0, np.exp(x))  # elu(x) + 1, always > 0
        if name == "relu":
            return np.maximum(x, 0.0)
        if name == "identity":
            return x
        if name == "polynomial_2":
            return x * x
        raise ValueError(
            f"feature_map must be one of {_LINEAR_ATTN_FEATURE_MAPS}; got {name!r}"
        )

    def _linear_attn_impl(
        Q,
        K,
        V,
        *,
        feature_map: str,
        state,
        chunk_size,
        decay,
        causal: bool,
    ):
        """Shared kernel for ``linear_attn`` (returns O) and
        ``linear_attn_state`` (returns the post-update state). Single
        function so the math stays in one place; the public ops are
        thin returns of ``[0]`` / ``[1]`` so each is a tape-friendly
        single-tensor op (matches the ``lstm_cell`` precedent).
        """
        if feature_map not in _LINEAR_ATTN_FEATURE_MAPS:
            raise ValueError(
                f"feature_map must be one of {_LINEAR_ATTN_FEATURE_MAPS}; "
                f"got {feature_map!r}"
            )
        for name, arr in (("Q", Q), ("K", K), ("V", V)):
            if hasattr(arr, "_data"):
                pass  # accessed below
        if hasattr(Q, "_data"):
            Q = Q._data
        if hasattr(K, "_data"):
            K = K._data
        if hasattr(V, "_data"):
            V = V._data
        Q = np.asarray(Q)
        K = np.asarray(K)
        V = np.asarray(V)
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError(
                f"linear_attn expects rank-4 (B, H, S, D) tensors; got "
                f"Q.ndim={Q.ndim}, K.ndim={K.ndim}, V.ndim={V.ndim}"
            )
        B, H, S, D_qk = Q.shape
        if K.shape[:3] != (B, H, S) or K.shape[3] != D_qk:
            raise ValueError(
                f"K shape {K.shape} must match (B, H, S, D_qk) = ({B}, {H}, {S}, {D_qk})"
            )
        if V.shape[:3] != (B, H, S):
            raise ValueError(
                f"V shape {V.shape} must match (B, H, S, *) = ({B}, {H}, {S}, *)"
            )
        D_v = V.shape[3]

        phi_Q = _linear_attn_apply_feature_map(Q, feature_map)
        phi_K = _linear_attn_apply_feature_map(K, feature_map)

        if decay is not None:
            if hasattr(decay, "_data"):
                decay = decay._data
            decay = np.asarray(decay)
            if decay.shape != (B, H, S):
                raise ValueError(
                    f"decay shape {decay.shape} must match (B, H, S) = "
                    f"({B}, {H}, {S})"
                )

        # Non-causal short-circuit: folds to a single matmul, plus the
        # cumulative ΣK^T V state for chained calls.
        if not causal:
            kv_sum = np.einsum("bhsd,bhse->bhde", phi_K, V)
            if state is not None:
                kv_sum = state + kv_sum
            O = np.einsum("bhsd,bhde->bhse", phi_Q, kv_sum)
            return O, kv_sum

        # Causal recurrence. Initial state: zeros or carried-over.
        if state is None:
            S_state = np.zeros((B, H, D_qk, D_v), dtype=np.float64)
        else:
            if hasattr(state, "_data"):
                state = state._data
            S_state = np.asarray(state, dtype=np.float64).copy()
        O = np.zeros((B, H, S, D_v), dtype=np.float64)

        if chunk_size is None or chunk_size <= 0 or chunk_size >= S:
            # Pure recurrent form.
            for t in range(S):
                if decay is not None:
                    # decay shape (B, H); broadcast over (D_qk, D_v).
                    g = decay[:, :, t][:, :, None, None]
                    S_state = g * S_state
                # S += φ(K_t)^T @ V_t — outer product per (B, H).
                S_state = S_state + np.einsum(
                    "bhd,bhe->bhde", phi_K[:, :, t, :], V[:, :, t, :]
                )
                O[:, :, t, :] = np.einsum(
                    "bhd,bhde->bhe", phi_Q[:, :, t, :], S_state
                )
        else:
            # Chunked-parallel form. Within each chunk, compute the chunk's
            # output as: chunk_O = φ(Q_c) @ S_prev + intra_chunk_causal_term.
            # The intra-chunk causal term is computed via a small recurrent
            # walk over the chunk; bit-equivalent to the pure recurrent form.
            for chunk_start in range(0, S, chunk_size):
                chunk_end = min(chunk_start + chunk_size, S)
                phi_Q_c = phi_Q[:, :, chunk_start:chunk_end, :]
                phi_K_c = phi_K[:, :, chunk_start:chunk_end, :]
                V_c = V[:, :, chunk_start:chunk_end, :]
                # 1) Inter-chunk: every Q sees the pre-chunk state.
                inter = np.einsum("bhsd,bhde->bhse", phi_Q_c, S_state)
                # 2) Intra-chunk: for each position t inside the chunk,
                #    O_t += sum over r ≤ t of (φ(Q_t)·φ(K_r)) * V_r * decay_factor
                C = chunk_end - chunk_start
                intra = np.zeros((B, H, C, D_v), dtype=np.float64)
                for t in range(C):
                    for r in range(t + 1):
                        coef = np.einsum(
                            "bhd,bhd->bh", phi_Q_c[:, :, t, :], phi_K_c[:, :, r, :]
                        )
                        if decay is not None:
                            # Apply product of decays from r+1..t to the
                            # contribution from position r.
                            for s in range(r + 1, t + 1):
                                coef = coef * decay[:, :, chunk_start + s]
                        intra[:, :, t, :] += coef[:, :, None] * V_c[:, :, r, :]
                O[:, :, chunk_start:chunk_end, :] = inter + intra
                # Update S_state by walking the chunk recurrently.
                for t in range(C):
                    if decay is not None:
                        g = decay[:, :, chunk_start + t][:, :, None, None]
                        S_state = g * S_state
                    S_state = S_state + np.einsum(
                        "bhd,bhe->bhde", phi_K_c[:, :, t, :], V_c[:, :, t, :]
                    )

        # Preserve input dtype on the way out — match the convention
        # of the other tape-friendly ops (gemm, mul, etc.).
        out_dtype = np.result_type(Q, K, V)
        return O.astype(out_dtype), S_state.astype(out_dtype)

    def linear_attn(
        Q, K, V, *, feature_map: str = "elu", state=None,
        chunk_size=None, decay=None, causal: bool = True,
    ):
        """Linear / kernel-feature attention. Returns just the output ``O``.

        Inputs:
            Q, K  shape ``(B, H, S, D_qk)``
            V     shape ``(B, H, S, D_v)``
            state optional ``(B, H, D_qk, D_v)`` recurrent state from a prior
                  chunk. ``None`` = fresh start.
            decay optional ``(B, H, S)`` per-token multiplicative decay (RetNet
                  / GLA / Mamba2-selective). ``None`` = no decay.

        For chained-chunk inference, pair with :func:`linear_attn_state`
        to get the post-update state — both ops take the same args and
        run the same kernel; the split keeps each op as a single-tensor
        return so the autograd tape can record them.

        See ``docs/audit/domain/DOMAIN_AUDIT.md`` Variant 2.
        """
        O, _ = _linear_attn_impl(
            Q, K, V, feature_map=feature_map, state=state,
            chunk_size=chunk_size, decay=decay, causal=causal,
        )
        return O

    def linear_attn_state(
        Q, K, V, *, feature_map: str = "elu", state=None,
        chunk_size=None, decay=None, causal: bool = True,
    ):
        """Companion to :func:`linear_attn` — returns just the post-update
        state ``S_out`` (shape ``(B, H, D_qk, D_v)``). Run it alongside
        ``linear_attn`` to chain chunks during inference."""
        _, S_out = _linear_attn_impl(
            Q, K, V, feature_map=feature_map, state=state,
            chunk_size=chunk_size, decay=decay, causal=causal,
        )
        return S_out

    # ── attention_variants_plan, LA-4 — Power attention + Retention ─────────
    # Both are linear-cost causal attention variants that fit on the same
    # (Q, K, V) state-recurrence backbone as `linear_attn`, with their own
    # parametric structure:
    #   * power_attn:  φ(Q) = Q^deg pointwise (symmetric power attention,
    #                  Buckman/Edelmuth). state-width = `state` attr.
    #   * retention:   RetNet equation 4 — multiplicative decay + degree.
    #                  Returns (O, state, sum_of_keys) for training/inference
    #                  variants.
    #
    # Promoted from the `power_retention` example (now under `archive/examples/`) so callers can
    # spell `@jit(target="apple_gpu") def block(q, k, v): return
    # ts.ops.power_attn(...)` once the backend lowering lands. Today the
    # forward path is the numpy reference; per-backend kernels (Hopper
    # CUDA in the example folder, ROCm HIP variant) wait on Phase G.

    def power_attn(Q, K, V, *, state: int = 64, window=None, deg: int = 2,
                   causal: bool = True):
        """Symmetric power attention.

        ``φ(x) = x^deg`` element-wise (no exp / kernel feature map). The
        ``state`` attribute reserves the recurrent state width;
        ``window`` (optional) clamps to a sliding window over the most
        recent ``window`` keys.
        """
        if hasattr(Q, "_data"):
            Q = Q._data
        if hasattr(K, "_data"):
            K = K._data
        if hasattr(V, "_data"):
            V = V._data
        Q = np.asarray(Q)
        K = np.asarray(K)
        V = np.asarray(V)
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError(
                f"power_attn expects rank-4 (B, H, S, D) tensors; got "
                f"Q.ndim={Q.ndim}, K.ndim={K.ndim}, V.ndim={V.ndim}"
            )
        if deg < 1:
            raise ValueError(f"deg must be >= 1; got {deg}")
        # Use linear_attn with a polynomial feature map of the requested
        # degree. deg=2 maps directly to "polynomial_2"; higher degrees
        # use a custom power function inline.
        if deg == 2:
            return _linear_attn_impl(
                Q, K, V, feature_map="polynomial_2", state=None,
                chunk_size=None, decay=None, causal=causal,
            )[0]
        # Generic polynomial deg path (window currently passes through
        # without a hard-coded windowing fast path — kernel-level
        # windowing is a Phase G follow-up).
        Q_p = Q.astype(np.float64) ** deg
        K_p = K.astype(np.float64) ** deg
        return _linear_attn_impl(
            Q_p, K_p, V, feature_map="identity", state=None,
            chunk_size=None, decay=None, causal=causal,
        )[0]

    def retention(Q, K, V, *, log_g=None, deg: int = 2, chunk: int = 128,
                  switch_over=None, causal: bool = True):
        """RetNet-style retention with multiplicative decay.

        ``log_g`` is the per-token log-decay tensor of shape ``(B, H, S)``;
        ``None`` defaults to no decay. ``deg`` raises Q/K to a power
        before the recurrence (matches the example folder's
        ``Power_RetentionOp`` defaults). Returns just ``O`` here — for
        the (O, state, sum_of_keys) triple that the RetNet paper uses,
        call :func:`retention_state` and :func:`retention_sum_of_keys`
        alongside this op (same single-tensor-per-op convention as
        ``lstm_cell`` / ``linear_attn``).
        """
        if hasattr(Q, "_data"):
            Q = Q._data
        if hasattr(K, "_data"):
            K = K._data
        if hasattr(V, "_data"):
            V = V._data
        Q = np.asarray(Q, dtype=np.float64)
        K = np.asarray(K, dtype=np.float64)
        V = np.asarray(V, dtype=np.float64)
        if log_g is not None:
            if hasattr(log_g, "_data"):
                log_g = log_g._data
            decay = np.exp(np.asarray(log_g, dtype=np.float64))
        else:
            decay = None
        Q_p = Q ** deg
        K_p = K ** deg
        return _linear_attn_impl(
            Q_p, K_p, V, feature_map="identity", state=None,
            chunk_size=chunk, decay=decay, causal=causal,
        )[0].astype(np.result_type(Q, V))

    def lightning_attention(Q, K, V, *, state=None, chunk_size=None,
                            decay=None, causal: bool = True,
                            return_state: bool = False,
                            state_dtype: str = "fp32"):
        """Lightning-style linear attention.

        Reference form reuses Tessera's stable linear-attention recurrence
        with the identity feature map. Recurrent state is accumulated in fp32
        by default and returned only when ``return_state=True``.
        """
        O, S_out = _linear_attn_impl(
            Q, K, V, feature_map="identity", state=state,
            chunk_size=chunk_size, decay=decay, causal=causal,
        )
        S_out = S_out.astype(np.float32 if state_dtype in ("fp32", "bf16") else O.dtype, copy=False)
        return (O, S_out) if return_state else O

    def gated_attention(Q, K, V, gate, *, scale=None, causal: bool = True,
                        gate_activation: str = "sigmoid"):
        """Softmax attention multiplied by a learned gate."""
        if hasattr(gate, "_data"):
            gate = gate._data
        attn = flash_attn(Q, K, V, scale=scale, causal=causal)
        gate_arr = np.asarray(gate)
        if gate_activation == "sigmoid":
            gate_arr = 1.0 / (1.0 + np.exp(-gate_arr))
        elif gate_activation not in ("identity", "none"):
            raise ValueError("gate_activation must be 'sigmoid', 'identity', or 'none'")
        return attn * np.broadcast_to(gate_arr, attn.shape)

    def _delta_attention_impl(Q, K, V, *, gate=None, beta=None, decay=None,
                              state=None, causal: bool = True,
                              return_state: bool = False,
                              state_dtype: str = "fp32",
                              modified: bool = False,
                              erase: bool = False):
        # NOTE (Track L L3.1): `erase=False` (DEFAULT, backward-compatible) is
        # `Ŝ_t = α_t·Ŝ_{t-1} + β_t·k_t v_tᵀ` — *gated linear attention*, NOT the
        # delta rule (it omits the DeltaNet `(I − β_t k_t k_tᵀ)` erase term).
        # `erase=True` opts into the genuine gated delta rule
        # (`Ŝ_t = α_t·Ŝ_{t-1} + β_t·k_t·(v_t − α_t·v̂_t)ᵀ`, `v̂_t = Ŝ_{t-1}ᵀk_t`),
        # matching `tessera.stdlib.delta_rule.gated_delta_rule_recurrent`.  The
        # DEFAULT is intentionally NOT flipped — that would change shipped
        # numerics for every caller; this is an opt-in (a future major version may
        # flip it).  Real DeltaNet usage requires L2-normalized keys (else f32 is
        # ill-conditioned — see the L1.1 finding).
        if hasattr(Q, "_data"): Q = Q._data
        if hasattr(K, "_data"): K = K._data
        if hasattr(V, "_data"): V = V._data
        out_dtype = np.result_type(Q, K, V)
        Q = np.asarray(Q, dtype=np.float64)
        K = np.asarray(K, dtype=np.float64)
        V = np.asarray(V, dtype=np.float64)
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError("delta attention expects rank-4 (B, H, S, D) tensors")
        B, H, S, D_qk = Q.shape
        D_v = V.shape[-1]
        if state is None:
            S_state = np.zeros((B, H, D_qk, D_v), dtype=np.float64)
        else:
            if hasattr(state, "_data"): state = state._data
            S_state = np.asarray(state, dtype=np.float64).copy()
        if gate is not None:
            if hasattr(gate, "_data"): gate = gate._data
            gate_arr = 1.0 / (1.0 + np.exp(-np.asarray(gate, dtype=np.float64)))
        else:
            gate_arr = None
        if beta is not None:
            if hasattr(beta, "_data"): beta = beta._data
            beta_arr = np.asarray(beta, dtype=np.float64)
        else:
            beta_arr = None
        if decay is not None:
            if hasattr(decay, "_data"): decay = decay._data
            decay_arr = np.asarray(decay, dtype=np.float64)
        else:
            decay_arr = None

        O = np.zeros((B, H, S, D_v), dtype=np.float64)
        if not causal:
            # Non-causal reference: build a single state over the full sequence.
            weights = np.ones((B, H, S), dtype=np.float64) if beta_arr is None else beta_arr
            S_state = np.einsum("bhs,bhsd,bhse->bhde", weights, K, V)
            O = np.einsum("bhsd,bhde->bhse", Q, S_state)
        else:
            for t in range(S):
                k_t = K[:, :, t, :]
                target = V[:, :, t, :]
                if erase:
                    # v̂_t = Ŝ_{t-1}ᵀ k_t (from the OLD state); target = v − α·v̂.
                    v_hat = np.einsum("bhd,bhde->bhe", k_t, S_state)
                    a_s = (decay_arr[:, :, t][:, :, None] if decay_arr is not None else 1.0)
                    target = target - a_s * v_hat
                if decay_arr is not None:
                    S_state = decay_arr[:, :, t][:, :, None, None] * S_state
                weight = 1.0 if beta_arr is None else beta_arr[:, :, t][:, :, None, None]
                delta = np.einsum("bhd,bhe->bhde", k_t, target)
                if modified:
                    # Kimi-style modified delta keeps the update bounded and
                    # smooth for the numpy reference path.
                    delta = delta / (1.0 + np.linalg.norm(delta, axis=(-2, -1), keepdims=True))
                S_state = S_state + weight * delta
                O[:, :, t, :] = np.einsum("bhd,bhde->bhe", Q[:, :, t, :], S_state)
        if gate_arr is not None:
            O = O * np.broadcast_to(gate_arr, O.shape)
        O = O.astype(out_dtype, copy=False)
        state_np_dtype = np.float32 if state_dtype in ("fp32", "bf16") else out_dtype
        S_state = S_state.astype(state_np_dtype, copy=False)
        return (O, S_state) if return_state else O

    def gated_deltanet(Q, K, V, gate=None, beta=None, decay=None, *,
                       state=None, causal: bool = True,
                       return_state: bool = False,
                       state_dtype: str = "fp32", erase: bool = False):
        """Gated DeltaNet recurrence.  ``erase=False`` (default) is gated linear
        attention (backward-compatible); ``erase=True`` is the genuine DeltaNet
        rule (L3.1) — see ``tessera.stdlib.delta_rule``."""
        return _delta_attention_impl(
            Q, K, V, gate=gate, beta=beta, decay=decay, state=state,
            causal=causal, return_state=return_state, state_dtype=state_dtype,
            erase=erase,
        )

    def kimi_delta_attention(Q, K, V, gate=None, beta=None, decay=None, *,
                             state=None, causal: bool = True,
                             return_state: bool = False,
                             state_dtype: str = "fp32", erase: bool = False):
        """Kimi Delta Attention reference op.  ``erase`` as in `gated_deltanet`."""
        return _delta_attention_impl(
            Q, K, V, gate=gate, beta=beta, decay=decay, state=state,
            causal=causal, return_state=return_state, state_dtype=state_dtype,
            erase=erase,
        )

    def modified_delta_attention(Q, K, V, gate=None, beta=None, decay=None, *,
                                 state=None, causal: bool = True,
                                 return_state: bool = False,
                                 state_dtype: str = "fp32", erase: bool = False):
        """Modified Delta Attention with a bounded delta update.  ``erase`` as in
        `gated_deltanet`."""
        return _delta_attention_impl(
            Q, K, V, gate=gate, beta=beta, decay=decay, state=state,
            causal=causal, return_state=return_state, state_dtype=state_dtype,
            modified=True, erase=erase,
        )

    # ── attention_variants_plan, NSA — Native Sparse Attention primitives ───
    # DeepSeek's Native Sparse Attention pattern: three branches that all
    # operate on the same Q/K/V but with different sparsity / locality
    # patterns. The branches are jointly trainable; a learnable per-query
    # gate decides how much weight goes to each.

    def attn_sliding_window(Q, K, V, *, window_size: int, causal: bool = True):
        """NSA branch 1 — sliding-window attention (dense local context).

        Each query attends only to the most recent ``window_size`` keys.
        Output shape matches Q. Inputs are rank-4 ``(B, H, S, D)``.
        """
        if hasattr(Q, "_data"): Q = Q._data
        if hasattr(K, "_data"): K = K._data
        if hasattr(V, "_data"): V = V._data
        Q = np.asarray(Q); K = np.asarray(K); V = np.asarray(V)
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError(
                "attn_sliding_window expects rank-4 (B, H, S, D) tensors"
            )
        if window_size <= 0:
            raise ValueError(f"window_size must be positive; got {window_size}")
        d = Q.shape[-1]
        scale = 1.0 / np.sqrt(d)
        scores = np.matmul(Q, np.swapaxes(K, -1, -2)) * scale
        # Mask: position i can attend only to positions in (i - window_size, i].
        S_q, S_k = scores.shape[-2], scores.shape[-1]
        i_idx = np.arange(S_q)[:, None]
        j_idx = np.arange(S_k)[None, :]
        # Outside window: j > i (future) or j < i - window_size + 1 (too old)
        if causal:
            mask = (j_idx > i_idx) | (j_idx < i_idx - window_size + 1)
        else:
            mask = (
                (j_idx > i_idx + window_size // 2)
                | (j_idx < i_idx - window_size // 2)
            )
        scores = np.where(mask, -np.inf, scores)
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        # Guard zero-sum rows (no positions in window) → uniform dist.
        row_sum = e.sum(axis=-1, keepdims=True)
        row_sum = np.where(row_sum == 0, 1.0, row_sum)
        weights = e / row_sum
        return np.matmul(weights, V)

    def attn_local_window_2d(Q, K, V, *, window=(1, 1)):
        """2D local-window attention for spatial grids (Gap 4, 2026-05-20).

        Generalizes ``attn_sliding_window`` from a 1D sequence axis to a
        2D spatial grid.  Each query at grid position ``(h, w)`` attends
        to a ``(2 * window[0] + 1) × (2 * window[1] + 1)`` neighborhood
        of keys centered at the same position.

        Shapes:
            Q : ``(B, H, Hq, Wq, D)``
            K : ``(B, H, Hk, Wk, D)`` — Hk = Hq, Wk = Wq for self-attention
            V : ``(B, H, Hk, Wk, D)``
            window : ``(rh, rw)`` half-widths (rh=rw=1 ⇒ 3×3 neighborhood)
            output : ``(B, H, Hq, Wq, D)``

        Use cases:
            * weather / climate models — Q-cells attend to local KV-patches
            * vision transformers with spatial locality bias
            * neural cellular automata

        v1 reference is a straightforward numpy implementation: for each
        (h, w) we materialize a (2rh+1)(2rw+1)-key local block, compute
        standard attention against it, and write back to the output.
        Native lowering is a stencil-shaped 2D-window kernel — manifest
        slot reserved across apple_gpu / nvidia_sm90 / rocm.
        """
        if hasattr(Q, "_data"): Q = Q._data
        if hasattr(K, "_data"): K = K._data
        if hasattr(V, "_data"): V = V._data
        Q = np.asarray(Q); K = np.asarray(K); V = np.asarray(V)
        if Q.ndim != 5 or K.ndim != 5 or V.ndim != 5:
            raise ValueError(
                "attn_local_window_2d expects rank-5 (B, H, Hq, Wq, D) tensors; "
                f"got Q.ndim={Q.ndim}, K.ndim={K.ndim}, V.ndim={V.ndim}"
            )
        if K.shape[2:4] != V.shape[2:4]:
            raise ValueError(
                "K and V must agree on spatial axes (Hk, Wk); "
                f"got K.shape[2:4]={K.shape[2:4]}, V.shape[2:4]={V.shape[2:4]}"
            )
        if Q.shape[2:4] != K.shape[2:4]:
            # v1 restriction — same spatial layout for Q and K/V.  A
            # future extension can support strided / downsampled KV.
            raise ValueError(
                "attn_local_window_2d v1 requires Q and K to share spatial "
                f"axes; got Q={Q.shape[2:4]} K={K.shape[2:4]}"
            )

        rh, rw = window
        if rh < 0 or rw < 0:
            raise ValueError(
                f"window half-widths must be non-negative; got {window!r}"
            )
        B, H, Hq, Wq, D = Q.shape
        scale = 1.0 / np.sqrt(D)
        # ── Ask 4-A: vectorised im2col lowering ──────────────────────────
        # The original implementation nested Python loops 4 deep over
        # (B, H, h, w).  This refactor lifts the entire (h, w) iteration
        # into a single vectorised gather + masked-softmax + weighted-sum
        # pass so the hot path stays inside numpy.  Bitwise-matches the
        # earlier oracle on every test shape; matches a stricter oracle
        # at fp32 tolerance.  The backend manifest's planned slot points
        # at a fused 2D-window kernel that lowers this same im2col shape
        # to a single MSL / WGMMA / MFMA tile.
        rH, rW = 2 * rh + 1, 2 * rw + 1
        # Per-axis gather indices and in-bounds masks.
        # h_idx[h, ph] = h + (ph - rh) in [-rh, Hq + rh - 1].
        h_off = np.arange(rH) - rh                      # (rH,)
        w_off = np.arange(rW) - rw                      # (rW,)
        h_raw = np.arange(Hq)[:, None] + h_off[None, :]  # (Hq, rH)
        w_raw = np.arange(Wq)[:, None] + w_off[None, :]  # (Wq, rW)
        h_mask = (h_raw >= 0) & (h_raw < Hq)             # (Hq, rH)
        w_mask = (w_raw >= 0) & (w_raw < Wq)             # (Wq, rW)
        h_idx = np.clip(h_raw, 0, Hq - 1)                # clip for valid gather
        w_idx = np.clip(w_raw, 0, Wq - 1)
        # Combined patch mask: (Hq, Wq, rH, rW).
        patch_mask = h_mask[:, None, :, None] & w_mask[None, :, None, :]
        K_idx = K[:, :, h_idx][:, :, :, :, w_idx]
        # K_idx has shape (B, H, Hq, rH, Wq, rW, D).  Transpose to
        # (B, H, Hq, Wq, rH, rW, D), then flatten the patch dims.
        K_patch = np.transpose(K_idx, (0, 1, 2, 4, 3, 5, 6))
        V_idx = V[:, :, h_idx][:, :, :, :, w_idx]
        V_patch = np.transpose(V_idx, (0, 1, 2, 4, 3, 5, 6))
        K_flat = K_patch.reshape(B, H, Hq, Wq, rH * rW, D)
        V_flat = V_patch.reshape(B, H, Hq, Wq, rH * rW, D)
        mask_flat = patch_mask.reshape(Hq, Wq, rH * rW)
        # Scores: (B, H, Hq, Wq, K=rH*rW).
        scores = np.einsum("bhijd,bhijkd->bhijk", Q, K_flat) * scale
        # Masked softmax.  Set OOB entries to -inf so they vanish from the
        # exponent; per-position max subtraction keeps the exp numerically
        # stable.
        neg_inf = np.float32("-inf") if scores.dtype == np.float32 else -np.inf
        scores = np.where(mask_flat[None, None, :, :, :], scores, neg_inf)
        scores -= scores.max(axis=-1, keepdims=True)
        e = np.exp(scores)
        # Re-mask after exp because exp(-inf) → 0 already, but exp(scores
        # after subtraction) may be exp(0) for the all-OOB row's bias.
        e = np.where(mask_flat[None, None, :, :, :], e, 0.0)
        weights = e / e.sum(axis=-1, keepdims=True)
        out = np.einsum("bhijk,bhijkd->bhijd", weights, V_flat)
        return out

    def attn_compressed_blocks(Q, K_c, V_c):
        """NSA branch 2 — attention over compressed-block summaries.

        ``K_c`` / ``V_c`` are pre-computed per-block summaries of shape
        ``(B, H, num_blocks, D)``; queries attend to those summaries
        directly (dense over a much smaller key space). The
        compression itself is the ``compress_blocks`` op below.
        """
        if hasattr(Q, "_data"): Q = Q._data
        if hasattr(K_c, "_data"): K_c = K_c._data
        if hasattr(V_c, "_data"): V_c = V_c._data
        Q = np.asarray(Q); K_c = np.asarray(K_c); V_c = np.asarray(V_c)
        if Q.ndim != 4 or K_c.ndim != 4 or V_c.ndim != 4:
            raise ValueError(
                "attn_compressed_blocks expects rank-4 tensors"
            )
        d = Q.shape[-1]
        scale = 1.0 / np.sqrt(d)
        scores = np.matmul(Q, np.swapaxes(K_c, -1, -2)) * scale
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights = e / e.sum(axis=-1, keepdims=True)
        return np.matmul(weights, V_c)

    def attn_top_k_blocks(Q, K, V, *, scores, top_k: int, block_size: int,
                           causal: bool = True):
        """NSA branch 3 — top-k block-selected attention.

        ``scores`` shape ``(B, H, S_q, num_blocks)`` — typically the dot
        product between Q and per-block compressed summaries. Per query
        we take the ``top_k`` highest-scoring blocks and run dense
        attention across the *full* K/V tokens within those blocks.

        Returns ``(B, H, S_q, D)``.

        ``causal=True`` further masks any block strictly after the
        query's own block.
        """
        if hasattr(Q, "_data"): Q = Q._data
        if hasattr(K, "_data"): K = K._data
        if hasattr(V, "_data"): V = V._data
        if hasattr(scores, "_data"): scores = scores._data
        Q = np.asarray(Q); K = np.asarray(K); V = np.asarray(V)
        scores = np.asarray(scores)
        if Q.ndim != 4 or K.ndim != 4 or V.ndim != 4:
            raise ValueError("attn_top_k_blocks expects rank-4 Q/K/V")
        B, H, S_q, D = Q.shape
        S_k = K.shape[2]
        if S_k % block_size != 0:
            raise ValueError(
                f"S_k={S_k} not divisible by block_size={block_size}"
            )
        num_blocks = S_k // block_size
        if scores.shape != (B, H, S_q, num_blocks):
            raise ValueError(
                f"scores shape {scores.shape} must equal (B, H, S_q, num_blocks) = "
                f"({B}, {H}, {S_q}, {num_blocks})"
            )
        if top_k > num_blocks:
            raise ValueError(f"top_k={top_k} > num_blocks={num_blocks}")

        # Apply causal block mask BEFORE selecting top-k.
        scores_masked = scores.copy()
        if causal:
            q_block = np.arange(S_q) // block_size  # which block each query lives in
            blk_idx = np.arange(num_blocks)[None, None, None, :]
            q_blk = q_block[None, None, :, None]
            future_mask = blk_idx > q_blk
            scores_masked = np.where(future_mask, -np.inf, scores_masked)

        # Per (B, H, S_q) row: pick the top_k block indices.
        topk_idx = np.argpartition(-scores_masked, top_k - 1, axis=-1)[..., :top_k]
        # Sort the top_k indices for determinism.
        topk_idx = np.sort(topk_idx, axis=-1)

        # For each query, gather its top_k blocks of K/V (block_size tokens each)
        # and run dense attention.
        out = np.zeros((B, H, S_q, V.shape[-1]), dtype=np.result_type(Q, K, V))
        scale = 1.0 / np.sqrt(D)
        for b in range(B):
            for h in range(H):
                for sq in range(S_q):
                    # Concatenate the top_k blocks → (top_k * block_size, D).
                    blocks = topk_idx[b, h, sq]
                    rows = []
                    val_rows = []
                    for blk in blocks:
                        start = blk * block_size
                        end = start + block_size
                        rows.append(K[b, h, start:end, :])
                        val_rows.append(V[b, h, start:end, :])
                    K_sel = np.concatenate(rows, axis=0)
                    V_sel = np.concatenate(val_rows, axis=0)
                    s = (Q[b, h, sq, :] @ K_sel.T) * scale
                    e = np.exp(s - s.max())
                    w = e / e.sum()
                    out[b, h, sq, :] = w @ V_sel
        return out

    def compress_blocks(K, V, *, block_size: int, w_compress=None):
        """NSA helper — chunk K/V into ``block_size``-sized groups and
        produce per-block summaries.

        With ``w_compress=None`` the summary is the per-block mean (a
        common choice that has zero learnable parameters). With
        ``w_compress`` shape ``(block_size, 1)`` (or a learnable matrix
        ``(block_size, summary_size)``), the summary is a learnable
        linear projection over the block.

        Returns ``(K_compressed, V_compressed)`` of shape
        ``(B, H, num_blocks, D)``.
        """
        if hasattr(K, "_data"): K = K._data
        if hasattr(V, "_data"): V = V._data
        K = np.asarray(K); V = np.asarray(V)
        if K.ndim != 4 or V.ndim != 4:
            raise ValueError("compress_blocks expects rank-4 K and V")
        B, H, S, D = K.shape
        D_v = V.shape[-1]
        if S % block_size != 0:
            raise ValueError(
                f"S={S} not divisible by block_size={block_size}"
            )
        num_blocks = S // block_size
        K_blk = K.reshape(B, H, num_blocks, block_size, D)
        V_blk = V.reshape(B, H, num_blocks, block_size, D_v)
        if w_compress is None:
            return K_blk.mean(axis=-2), V_blk.mean(axis=-2)
        if hasattr(w_compress, "_data"):
            w_compress = w_compress._data
        w_compress = np.asarray(w_compress)
        if w_compress.shape != (block_size, 1):
            raise ValueError(
                f"w_compress shape {w_compress.shape} must equal "
                f"(block_size, 1) = ({block_size}, 1)"
            )
        # einsum: (B, H, num_blocks, block_size, D) @ (block_size, 1)
        # → (B, H, num_blocks, 1, D) → squeeze → (B, H, num_blocks, D).
        K_c = np.einsum("bhnsd,sx->bhnxd", K_blk, w_compress)[..., 0, :]
        V_c = np.einsum("bhnsd,sx->bhnxd", V_blk, w_compress)[..., 0, :]
        return K_c, V_c

    def deepseek_sparse_attention(Q, K, V, gate_logits=None, *,
                                  window_size: int, block_size: int,
                                  top_k: int, causal: bool = True):
        """DeepSeek/NSA wrapper over sliding, compressed, and top-k branches."""
        K_c, V_c = compress_blocks(K, V, block_size=block_size)
        branch_sliding = attn_sliding_window(Q, K, V, window_size=window_size, causal=causal)
        branch_compressed = attn_compressed_blocks(Q, K_c, V_c)
        scores = np.matmul(np.asarray(Q), np.swapaxes(np.asarray(K_c), -1, -2))
        branch_topk = attn_top_k_blocks(
            Q, K, V, scores=scores, top_k=top_k, block_size=block_size, causal=causal
        )
        if gate_logits is None:
            weights = np.full(branch_sliding.shape[:-1] + (3,), 1.0 / 3.0, dtype=np.float64)
        else:
            if hasattr(gate_logits, "_data"):
                gate_logits = gate_logits._data
            logits = np.asarray(gate_logits, dtype=np.float64)
            e = np.exp(logits - logits.max(axis=-1, keepdims=True))
            weights = e / e.sum(axis=-1, keepdims=True)
        return (
            branch_sliding * weights[..., 0:1]
            + branch_compressed * weights[..., 1:2]
            + branch_topk * weights[..., 2:3]
        ).astype(np.result_type(Q, K, V), copy=False)

    # ── MSA — MiniMax Sparse Attention (arXiv:2606.13392) ──────────────────
    # MSA differs structurally from DeepSeek/NSA above: NSA *blends* three
    # branches (sliding + compressed + top-k) through a learned gate. MSA is a
    # single exact block-sparse path fronted by a lightweight Index Branch.
    # The Index Branch scores KV blocks and selects a Top-k subset *per GQA
    # group* (shared by every query head in the group), then the Main Branch
    # runs exact attention over only the selected blocks. Selection is exp-free
    # (raw dot products), deterministic, and always includes each query's own
    # ("local") block.

    def msa_index_scores(Q, K, *, block_size: int, scale=None):
        """MSA Index Branch — exp-free per-GQA-group KV-block scores.

        ``Q`` ``(B, Hq, Sq, D)``, ``K`` ``(B, Hkv, Sk, D)`` with
        ``Hq % Hkv == 0``. Query heads in a group are mean-pooled into a
        single group query; each KV block is summarized by its mean key.
        Returns raw (un-softmaxed) scores ``(B, Hkv, Sq, num_blocks)`` —
        one score per (GQA group, query position, KV block). Intentionally
        exp-free: Top-k selection consumes the raw dot products directly.
        """
        from tessera.stdlib import attention as _attn
        return _attn.msa_index_scores(Q, K, block_size=block_size, scale=scale)

    def msa_select_blocks(scores, *, top_k: int, block_size: int,
                          force_local_block: bool = True, causal: bool = True,
                          q_positions=None):
        """MSA Top-k block selection (per GQA group, per query position).

        ``scores`` ``(B, Hkv, Sq, num_blocks)`` from ``msa_index_scores``.
        Returns sorted int64 block ids ``(B, Hkv, Sq, top_k)``. Selection is
        exp-free and deterministic (ties broken by ascending block id). With
        ``causal`` the block strictly after a query's own block is excluded
        before selection; with ``force_local_block`` each query's own block is
        always selected. For early queries with fewer than ``top_k`` causally
        valid blocks, the extra slots fall onto future blocks whose tokens are
        fully masked by the Main Branch (so they contribute nothing).
        """
        from tessera.stdlib import attention as _attn
        return _attn.msa_select_blocks(
            scores, top_k=top_k, block_size=block_size,
            force_local_block=force_local_block, causal=causal,
            q_positions=q_positions,
        )

    def msa_sparse_attention(Q, K, V, *, block_size: int, top_k: int,
                             force_local_block: bool = True, causal: bool = True,
                             scale=None, q_positions=None, selected_block_ids=None,
                             return_debug: bool = False):
        """MiniMax Sparse Attention — exact block-sparse attention over the
        Index-Branch-selected KV blocks.

        ``Q`` ``(B, Hq, Sq, D)``, ``K``/``V`` ``(B, Hkv, Sk, D)`` with
        ``Hq % Hkv == 0``. The Index Branch selects ``top_k`` KV blocks per
        GQA group; the Main Branch runs exact softmax attention over the union
        of those blocks' full tokens (token-level causal masking applied when
        ``causal``). Returns ``(B, Hq, Sq, Dv)``. When ``top_k == num_blocks``
        this is bit-for-bit dense GQA attention.

        With ``return_debug`` returns ``(O, debug)`` where ``debug`` carries
        ``selected_block_ids`` ``(B, Hkv, Sq, top_k)``, ``coverage`` (mean
        fraction of causally-valid KV blocks attended), and ``local_block_hit``
        (fraction of rows whose own block was selected).
        """
        from tessera.stdlib import attention as _attn
        return _attn.msa_sparse_attention(
            Q, K, V, block_size=block_size, top_k=top_k,
            force_local_block=force_local_block, causal=causal, scale=scale,
            q_positions=q_positions, selected_block_ids=selected_block_ids,
            return_debug=return_debug,
        )

    # ── Multimodal compiler contracts ───────────────────────────────────────
    def image_preprocess(image, *, image_size=None, dtype="f32"):
        """Compiler-visible image preprocess contract.

        Reference behavior is intentionally minimal: convert to a numeric array.
        Production preprocessors can replace this with decode/resize/normalize
        lowering while preserving the op name.
        """
        arr = np.asarray(image)
        if dtype in {"f32", "float32"}:
            return arr.astype(np.float32, copy=False)
        return arr

    def video_frame_sample(video, *, max_frames: int = 4, strategy: str = "uniform"):
        """Compiler-visible video frame sampling contract."""
        frames = np.asarray(video)
        if frames.shape[0] <= max_frames:
            return frames
        if strategy == "first":
            return frames[:max_frames]
        idx = np.linspace(0, frames.shape[0] - 1, max_frames).round().astype(np.int64)
        return frames[idx]

    def patch_embed(media, *, patch_size: int = 14, weight=None, bias=None):
        """Patchify media and optionally project flattened patches."""
        x = np.asarray(media, dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4:
            raise ValueError(f"patch_embed expects HWC or NHWC input, got shape {x.shape}")
        n, h, w, c = x.shape
        ph = h // patch_size
        pw = w // patch_size
        if ph < 1 or pw < 1:
            raise ValueError("patch_size is larger than the media spatial dimensions")
        cropped = x[:, :ph * patch_size, :pw * patch_size, :]
        patches = cropped.reshape(n, ph, patch_size, pw, patch_size, c)
        flat = patches.transpose(0, 1, 3, 2, 4, 5).reshape(n, ph * pw, patch_size * patch_size * c)
        if weight is None:
            return flat
        out = flat @ np.asarray(weight)
        if bias is not None:
            out = out + np.asarray(bias)
        return out

    def patch_merge(patches, *, spatial_merge_size: int = 2, temporal_merge_size: int = 1):
        """Merge neighboring patch tokens for image/video towers."""
        x = np.asarray(patches)
        merge = max(1, int(spatial_merge_size) * int(spatial_merge_size) * int(temporal_merge_size))
        usable = (x.shape[-2] // merge) * merge
        if usable == 0:
            return x
        merged = x[..., :usable, :].reshape(*x.shape[:-2], usable // merge, merge, x.shape[-1]).mean(axis=-2)
        if usable == x.shape[-2]:
            return merged
        return np.concatenate([merged, x[..., usable:, :]], axis=-2)

    def media_project(media_tokens, weight=None, bias=None):
        """Project image/video tower tokens into decoder hidden space."""
        x = np.asarray(media_tokens, dtype=np.float32)
        if weight is None:
            return x
        out = x @ np.asarray(weight)
        if bias is not None:
            out = out + np.asarray(bias)
        return out

    def splice_embeddings(text_embeddings, media_embeddings, spans):
        """Replace span rows in a decoder embedding matrix with media rows."""
        x = np.asarray(text_embeddings, dtype=np.float64).copy()
        if isinstance(media_embeddings, dict):
            lookup = media_embeddings
        else:
            lookup = {i: value for i, value in enumerate(media_embeddings)}
        for ordinal, span in enumerate(spans):
            start = int(span["start"] if isinstance(span, dict) else span.start)
            end = int(span["end"] if isinstance(span, dict) else span.end)
            kind = str(span.get("kind", "") if isinstance(span, dict) else getattr(span, "kind", ""))
            value = None
            for key in (ordinal, str(ordinal), kind, f"{kind}:{ordinal}"):
                if key in lookup:
                    value = lookup[key]
                    break
            if value is None:
                raise ValueError(f"missing media embedding for span {ordinal}")
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape != x[start:end].shape:
                raise ValueError(f"media span {ordinal} shape {arr.shape} != {x[start:end].shape}")
            x[start:end] = arr
        return x

    # ── JEPA / latent prediction compiler contracts ─────────────────────────
    def jepa_mask_blocks_2d(shape, *, block_size: int, mask_ratio: float, seed: int = 0):
        h, w = (int(v) for v in tuple(shape)[-2:])
        bh = max(1, (h + block_size - 1) // block_size)
        bw = max(1, (w + block_size - 1) // block_size)
        rng = np.random.default_rng(seed)
        mask = rng.random((bh, bw)) < float(mask_ratio)
        return mask

    def jepa_mask_tubes_3d(shape, *, tube_size: int, mask_ratio: float, seed: int = 0):
        t, h, w = (int(v) for v in tuple(shape)[-3:])
        tt = max(1, (t + tube_size - 1) // tube_size)
        rng = np.random.default_rng(seed)
        return rng.random((tt, h, w)) < float(mask_ratio)

    def jepa_gather_context(tokens, mask):
        x = np.asarray(tokens)
        m = np.asarray(mask, dtype=bool).reshape(-1)
        return x[..., ~m, :]

    def jepa_gather_targets(tokens, mask):
        x = np.asarray(tokens)
        m = np.asarray(mask, dtype=bool).reshape(-1)
        return x[..., m, :]

    def jepa_stop_gradient(x):
        return np.asarray(x).copy()

    def jepa_ema_update(target, source, *, decay: float):
        return np.asarray(target) * float(decay) + np.asarray(source) * (1.0 - float(decay))

    def jepa_latent_predict(context, predictor_weight=None, predictor_bias=None):
        x = np.asarray(context, dtype=np.float32)
        if predictor_weight is None:
            return x
        out = x @ np.asarray(predictor_weight)
        if predictor_bias is not None:
            out = out + np.asarray(predictor_bias)
        return out

    def jepa_l2_loss(prediction, target):
        diff = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
        return np.mean(diff * diff)

    def memory_index_select(indexer_keys, query, *, block_size: int,
                            threshold: float = 0.5, causal: bool = True,
                            scale=None, fallback_local: bool = True):
        """LSA selector — sigmoid-threshold historical-block selection.

        Returns the boolean selection mask ``(B, H, S_q, num_blocks)``. See
        ``tessera.lsa.memory_index_select`` for the full contract (D3).
        """
        from tessera import lsa as _lsa
        return _lsa.memory_index_select(
            indexer_keys, query, block_size=block_size, threshold=threshold,
            causal=causal, scale=scale, fallback_local=fallback_local,
        ).mask

    def memory_index_score(indexer_keys, query, *, scale=None):
        """Differentiable LSA indexer scoring head — sigmoid(query·keysᵀ·scale).

        The trainable scoring surface for indexer keys (closed-form VJP+JVP). See
        ``tessera.lsa.memory_index_score``.
        """
        from tessera import lsa as _lsa
        return _lsa.memory_index_score(indexer_keys, query, scale=scale)

    def memory_index_select_ste(indexer_keys, query, *, threshold: float = 0.5, scale=None):
        """Straight-through hard block selection for LSA indexer training.

        Hard 0/1 mask forward; straight-through (sigmoid) gradient backward. See
        ``tessera.lsa.memory_index_select_ste``.
        """
        from tessera import lsa as _lsa
        return _lsa.memory_index_select_ste(indexer_keys, query, threshold=threshold, scale=scale)

    def lookahead_sparse_attention(Q, K, V, *, window_size: int, block_size: int,
                                   tau: int = 64, threshold: float = 0.5,
                                   causal: bool = True, indexer_keys=None,
                                   scale=None):
        """LSA composite policy — local window ∪ selected historical blocks.

        Pure per call (D2): ``tau`` is the caller-owned re-selection cadence and
        does not change a single forward's math. Delegates to the oracle in
        ``tessera.lsa`` so the Graph IR / runtime lanes validate against one
        reference.
        """
        from tessera import lsa as _lsa
        return _lsa.lookahead_sparse_attention(
            Q, K, V, window_size=window_size, block_size=block_size, tau=tau,
            threshold=threshold, causal=causal, indexer_keys=indexer_keys, scale=scale,
        )

    def hybrid_attention(Q, K, V, *, pattern: str = "auto",
                         layer_index: int = 0, gate=None, beta=None,
                         decay=None, state=None, w_dkv=None, w_uk=None,
                         w_uv=None, q_mla=None, causal: bool = True,
                         return_state: bool = False,
                         state_dtype: str = "fp32"):
        """Named hybrid attention policy wrapper.

        ``ling_1_7_mla_lightning`` uses Lightning Attention for seven layers
        and MLA on the eighth. ``kimi_kda_mla`` alternates Kimi Delta and MLA.
        If MLA weights are not supplied, the MLA slot falls back to softmax
        attention so the reference op remains runnable in unit tests.
        """
        def mla_or_softmax():
            if w_dkv is not None and w_uk is not None and w_uv is not None:
                return mla_decode_fused(K, w_dkv, w_uk, w_uv, Q if q_mla is None else q_mla, causal=causal)
            return flash_attn(Q, K, V, causal=causal)

        normalized = pattern.lower()
        if normalized in ("ling_1_7_mla_lightning", "ling2_5", "ling_2_5"):
            if int(layer_index) % 8 == 7:
                return mla_or_softmax()
            return lightning_attention(
                Q, K, V, state=state, decay=decay, causal=causal,
                return_state=return_state, state_dtype=state_dtype,
            )
        if normalized in ("kimi_kda_mla", "kimi_linear", "kimi"):
            if int(layer_index) % 2 == 1:
                return mla_or_softmax()
            return kimi_delta_attention(
                Q, K, V, gate=gate, beta=beta, decay=decay, state=state,
                causal=causal, return_state=return_state, state_dtype=state_dtype,
            )
        if normalized in ("gated_deltanet", "delta"):
            return gated_deltanet(
                Q, K, V, gate=gate, beta=beta, decay=decay, state=state,
                causal=causal, return_state=return_state, state_dtype=state_dtype,
            )
        if normalized in ("lightning", "auto"):
            return lightning_attention(
                Q, K, V, state=state, decay=decay, causal=causal,
                return_state=return_state, state_dtype=state_dtype,
            )
        raise ValueError(f"unknown hybrid attention pattern: {pattern!r}")

    # ── execution_roadmap.md, Phase F-MoR — Mixture of Recursions ───────────
    # Bae et al. 2025 "Mixture-of-Recursions" — adaptive computation via
    # per-token recursion depth. A learned router assigns each token to a
    # depth d ∈ [1, max_depth]; the layer is applied recursively to a
    # token until it hits its target depth, then the token's hidden state
    # freezes for the rest of the recursion loop. Computational savings
    # follow from "easy" tokens routing to lower depths.
    #
    # Three primitive ops mirror the staged-recursion pattern:
    #   * mor_router(x, w_router, max_depth) → per-token depth (int).
    #   * mor_partition(x, depth, s) → mask telling which tokens are still
    #     "active" at recursion step s (i.e. depth[token] >= s).
    #   * mor_scatter(full, active_updated, depth, s) → write back the
    #     updated hidden states from the active tokens at step s.
    #
    # The corresponding `tessera.nn.MixtureOfRecursions` Module composes
    # these with a user-provided per-step layer to implement the full
    # recursion loop.

    def mor_router(x, w_router, *, max_depth: int):
        """Per-token depth router (token-choice variant).

        Inputs:
            x          shape ``(B, S, D)`` hidden states.
            w_router   shape ``(D, max_depth)`` learnable projection.
            max_depth  number of recursion steps (max depth = 1).

        Returns int64 tensor of shape ``(B, S)`` with values in
        ``[1, max_depth]`` selecting per-token target recursion depth.
        Argmax over the router logits + 1 (so depth=0 is reserved for
        the "no-op" case the caller can handle separately).
        """
        if hasattr(x, "_data"): x = x._data
        if hasattr(w_router, "_data"): w_router = w_router._data
        x = np.asarray(x)
        w_router = np.asarray(w_router)
        if x.ndim != 3:
            raise ValueError(
                f"mor_router expects rank-3 (B, S, D) input; got {x.shape}"
            )
        if w_router.shape != (x.shape[-1], max_depth):
            raise ValueError(
                f"w_router shape {w_router.shape} must equal "
                f"(D, max_depth) = ({x.shape[-1]}, {max_depth})"
            )
        if max_depth <= 0:
            raise ValueError(f"max_depth must be positive; got {max_depth}")
        logits = np.matmul(x, w_router)  # (B, S, max_depth)
        return (np.argmax(logits, axis=-1).astype(np.int64) + 1)

    def mor_partition(x, depth, *, step: int):
        """Boolean mask of tokens still active at recursion ``step``.

        A token is active iff its router-assigned depth is at least
        ``step``. Returns a bool ndarray of shape ``(B, S)``.

        ``step`` is 1-indexed (matches the recursion-block layout in
        ``archive/examples/advanced/Tessera_MoR/``).
        """
        if hasattr(x, "_data"): x = x._data
        if hasattr(depth, "_data"): depth = depth._data
        x = np.asarray(x); depth = np.asarray(depth)
        if x.ndim != 3:
            raise ValueError(f"mor_partition expects rank-3 x; got {x.shape}")
        if depth.shape != x.shape[:2]:
            raise ValueError(
                f"depth shape {depth.shape} must equal x.shape[:2] "
                f"({x.shape[:2]})"
            )
        if step <= 0:
            raise ValueError(f"step must be positive; got {step}")
        return depth >= step

    def mor_scatter(full, updated, mask):
        """Inverse of partition: write ``updated`` values back into
        ``full`` at the positions where ``mask`` is True.

        Inputs:
            full     shape ``(B, S, D)`` the full hidden state buffer.
            updated  shape ``(B, S, D)`` updated values (only the
                     positions where mask is True are written).
            mask     shape ``(B, S)`` bool — which positions to update.

        Returns a new ``(B, S, D)`` array with the masked-in values
        replaced. Tokens whose mask is False keep their original
        ``full`` value (they "freeze" — the canonical MoR behaviour
        once a token hits its target depth).
        """
        if hasattr(full, "_data"): full = full._data
        if hasattr(updated, "_data"): updated = updated._data
        if hasattr(mask, "_data"): mask = mask._data
        full = np.asarray(full)
        updated = np.asarray(updated)
        mask = np.asarray(mask, dtype=bool)
        if full.ndim != 3 or updated.ndim != 3:
            raise ValueError("mor_scatter expects rank-3 full and updated")
        if full.shape != updated.shape:
            raise ValueError(
                f"full shape {full.shape} must equal updated shape "
                f"{updated.shape}"
            )
        if mask.shape != full.shape[:2]:
            raise ValueError(
                f"mask shape {mask.shape} must equal full.shape[:2] "
                f"({full.shape[:2]})"
            )
        # Broadcast mask along the last (D) dim.
        m = mask[..., None]
        return np.where(m, updated, full)

    def qkv_projection(x, W_qkv):
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(W_qkv, "_data"):
            W_qkv = W_qkv._data
        y = np.matmul(x, W_qkv)
        return tuple(np.split(y, 3, axis=-1))

    def moe(x, experts, router: str = "topk", k: int = 1, transport=None, deterministic=None, scores=None, route=None):
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(experts, "_data"):
            experts = experts._data
        experts = list(experts)
        if not experts:
            return x
        if callable(experts[0]):
            expert = experts[0]
            return expert(x)
        x_arr = np.asarray(x)
        experts_arr = np.asarray(experts)
        if experts_arr.ndim == 2:
            experts_arr = experts_arr[None, :, :]
        if experts_arr.ndim != 3:
            raise ValueError("moe experts must be stacked as (num_experts, in_dim, out_dim)")
        if x_arr.shape[-1] != experts_arr.shape[1]:
            raise ValueError(
                f"moe input dim {x_arr.shape[-1]} does not match expert dim {experts_arr.shape[1]}"
            )
        tokens = x_arr.reshape(-1, x_arr.shape[-1])
        num_experts = experts_arr.shape[0]
        if route is not None:
            route_arr = np.asarray(route, dtype=np.int64).reshape(-1)
        elif scores is not None:
            route_arr = np.argmax(np.asarray(scores).reshape(tokens.shape[0], num_experts), axis=-1)
        else:
            route_arr = np.arange(tokens.shape[0], dtype=np.int64) % num_experts
        if route_arr.shape[0] != tokens.shape[0]:
            raise ValueError("moe route length must match token count")
        route_arr = np.mod(route_arr, num_experts)
        out = np.empty((tokens.shape[0], experts_arr.shape[2]), dtype=np.result_type(tokens, experts_arr))
        for token_idx, expert_idx in enumerate(route_arr):
            out[token_idx] = tokens[token_idx] @ experts_arr[int(expert_idx)]
        return out.reshape(x_arr.shape[:-1] + (experts_arr.shape[2],))

    def moe_dispatch(x, route, transport=None):
        """Gather token rows for explicit i32 slot indices, or a DispatchPlan.

        The tensor form is local movement: x[T,H], route[S] -> [S,H].
        Repeated token indices produce repeated output rows.
        """
        from .stdlib.moe import DispatchPlan, dispatch as _dispatch
        if transport is not None:
            raise ValueError("moe_dispatch local tensor/plan form requires transport=None")
        if isinstance(route, DispatchPlan):
            return _dispatch(x, route)
        xa = np.asarray(x._data if hasattr(x, "_data") else x)
        token = np.asarray(route._data if hasattr(route, "_data") else route)
        if xa.ndim != 2 or token.ndim != 1 or token.dtype != np.int32:
            raise ValueError("moe_dispatch requires x[T,H] and explicit int32 token-of-slot[S]")
        if np.any(token < 0) or np.any(token >= xa.shape[0]):
            raise ValueError("moe_dispatch token-of-slot is outside the input token range")
        return xa[token]

    def moe_combine(partials, inverse_route, reduce: str = "sum"):
        if hasattr(partials, "_data"):
            partials = partials._data
        arr = np.asarray(partials)
        return arr.mean(axis=0) if reduce == "mean" and arr.ndim > 0 else arr.sum(axis=0) if reduce == "sum" and arr.ndim > 1 else arr

    def all_reduce(x, axis: int | str = "dp", op: str = "sum", deterministic=None):
        # Phase 1 stub: single-rank, no-op
        if hasattr(x, "_data"):
            x = x._data
        return x

    def reduce_scatter(x, axis: int | str = "dp", op: str = "sum", deterministic=None):
        if hasattr(x, "_data"):
            x = x._data
        return x

    def all_gather(x, axis: int | str = "dp", deterministic=None):
        if hasattr(x, "_data"):
            x = x._data
        return x

    def all_to_all(x, axis: int | str = "dp", deterministic=None):
        if hasattr(x, "_data"):
            x = x._data
        return x

    def _dtype_for(dtype):
        dtype_map = {
            "bf16": np.float32,
            "fp16": np.float16,
            "fp32": np.float32,
            "fp64": np.float64,
            "float16": np.float16,
            "float32": np.float32,
            "float64": np.float64,
            "int32": np.int32,
            "bool": np.bool_,
        }
        return dtype_map.get(str(dtype), np.float32)

    def rng_uniform(shape, dtype="fp32", seed=None, lo: float = 0.0, hi: float = 1.0):
        rng = np.random.default_rng(None if seed is None else int(seed))
        return rng.uniform(float(lo), float(hi), tuple(shape)).astype(_dtype_for(dtype))

    def rng_normal(shape, dtype="fp32", seed=None, mean: float = 0.0, std: float = 1.0):
        rng = np.random.default_rng(None if seed is None else int(seed))
        return rng.normal(float(mean), float(std), tuple(shape)).astype(_dtype_for(dtype))

    def _explicit_philox_state(key, counter):
        key_words = np.asarray(key, dtype=np.uint64).reshape(-1)
        counter_words = np.asarray(counter, dtype=np.uint64).reshape(-1)
        if key_words.size != 2 or counter_words.size != 1:
            raise ValueError(
                "explicit Philox RNG requires key[2] and counter[1] uint64 words"
            )
        seed = int(key_words[0]) ^ int(key_words[1])
        return seed, int(counter_words[0])

    def rng_philox_uniform(key, counter, shape, dtype="fp32", low: float = 0.0,
                           high: float = 1.0, domain: str = "default"):
        del domain  # content-addressed semantic domain; key derivation owns it.
        from . import rng_device
        seed, counter_base = _explicit_philox_state(key, counter)
        n = int(np.prod(tuple(shape), dtype=np.int64))
        values = rng_device.philox_uniform(seed, counter_base, n)
        out = np.float32(low) + np.float32(high - low) * values
        return out.reshape(tuple(shape)).astype(_dtype_for(dtype))

    def rng_philox_normal(key, counter, shape, dtype="fp32", mean: float = 0.0,
                          stddev: float = 1.0, domain: str = "default"):
        del domain
        from . import rng_device
        seed, counter_base = _explicit_philox_state(key, counter)
        n = int(np.prod(tuple(shape), dtype=np.int64))
        return rng_device.normal(
            seed, n, mean=float(mean), std=float(stddev),
            counter_base=counter_base,
        ).reshape(tuple(shape)).astype(_dtype_for(dtype))

    def fused_epilogue(x, bias=None, activation="linear", residual=None, dropout_p: float = 0.0, cast_dtype=None, **kwargs):
        if hasattr(x, "_data"):
            x = x._data
        if bias is not None:
            x = x + bias
        if residual is not None:
            x = x + (residual._data if hasattr(residual, "_data") else residual)
        if activation == "gelu":
            x = gelu(x)
        elif activation == "relu":
            x = relu(x)
        elif activation == "silu":
            x = silu(x)
        if dropout_p:
            x = dropout(x, p=float(dropout_p))
        if cast_dtype is not None:
            x = cast(x, cast_dtype)
        return x

    def _axis_from_axes(axis: int = -1, axes=None) -> int:
        return int(axis if axes is None else tuple(axes)[-1])

    def _fft_norm(value: object) -> typing.Literal["backward", "ortho", "forward"]:
        normalized = str(value)
        if normalized not in {"backward", "forward", "ortho"}:
            raise ValueError("FFT normalization must be backward, forward, or ortho")
        return typing.cast(
            typing.Literal["backward", "ortho", "forward"], normalized
        )

    # `np.fft.*` always computes AND returns in double, so a f32 signal came
    # back as complex128 and an inverse transform as float64. That contradicts
    # the numeric policy this family already declares -- `_spectral_policy` is
    # `storage="fp32", accum="fp32"` ("FFT numerics need the full mantissa",
    # meaning fp32) -- and it is the same defect as `cos(int32) -> float64`:
    # the host library's precision choice overriding the compiler's.
    #
    # Computing in double and STORING BACK is the right shape (NumPy has no
    # single-precision FFT), and is the same "compute at a safe precision,
    # store at the declared dtype" pattern as the reduced-precision work --
    # here it narrows the result rather than widening the compute.
    def _complex_for(real_dtype) -> "np.dtype":
        """The complex type whose components match this real storage width.

        INTEGER inputs promote to the declared compute float FIRST, then pick
        their complex width from that. Choosing on raw byte width instead made
        `fft(int64)` return complex128 while Graph IR's `_complex_of` inferred
        complex64 -- reintroducing exactly the runtime-versus-compiler dtype
        mismatch this work exists to remove, by a path that only integer inputs
        take. An integer has no float storage width to inherit; it gets the
        declared one (`COMPUTE_FLOAT_DTYPE`, fp32), same as every other
        integer-input op.
        """
        dt = np.dtype(real_dtype)
        if dt.kind in ("i", "u", "b"):
            return np.dtype("complex64")
        return np.dtype("complex128" if dt.itemsize >= 8 else "complex64")

    def _real_for(complex_dtype) -> "np.dtype":
        """The inverse: complex64 -> float32, complex128 -> float64."""
        return np.dtype("float64" if np.dtype(complex_dtype).itemsize >= 16
                        else "float32")

    def fft(x, axis: int = -1, axes=None, norm: str = "backward"):
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        want = _complex_for(x.dtype) if x.dtype.kind != "c" else x.dtype
        return np.fft.fft(
            x, axis=_axis_from_axes(axis, axes), norm=_fft_norm(norm)
        ).astype(want, copy=False)

    def ifft(xf, axis: int = -1, axes=None, norm: str = "backward"):
        if hasattr(xf, "_data"):
            xf = xf._data
        xf = np.asarray(xf)
        want = xf.dtype if xf.dtype.kind == "c" else _complex_for(xf.dtype)
        return np.fft.ifft(
            xf, axis=_axis_from_axes(axis, axes), norm=_fft_norm(norm)
        ).astype(want, copy=False)

    def rfft(x, axis: int = -1, axes=None, norm: str = "backward"):
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        want = _complex_for(x.dtype)
        return np.fft.rfft(
            x, axis=_axis_from_axes(axis, axes), norm=_fft_norm(norm)
        ).astype(want, copy=False)

    def irfft(xf, axis: int = -1, axes=None, n=None, norm: str = "backward"):
        # The one member of the family that returns REAL values, not complex.
        # It was exempted alongside the other three under "returns complex64,
        # which is planned_gated" -- a sentence true of its siblings and simply
        # wrong here.
        if hasattr(xf, "_data"):
            xf = xf._data
        xf = np.asarray(xf)
        want = _real_for(xf.dtype) if xf.dtype.kind == "c" else xf.dtype
        out = np.fft.irfft(
            xf, n=n, axis=_axis_from_axes(axis, axes), norm=_fft_norm(norm)
        )
        return out.astype(want, copy=False)

    def dct(x, type: int = 2, axis: int = -1, norm: str = "backward"):
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        dct_type = int(type)
        if dct_type not in {1, 2, 3, 4}:
            raise ValueError("tessera.ops.dct requires type in {1, 2, 3, 4}")
        if norm not in {"backward", "forward", "ortho"}:
            raise ValueError("tessera.ops.dct norm must be backward, forward, or ortho")
        axis_idx = axis if axis >= 0 else x.ndim + axis
        if axis_idx < 0 or axis_idx >= x.ndim:
            raise ValueError(f"dct axis {axis} is invalid for rank {x.ndim}")
        moved = np.moveaxis(x, axis_idx, -1)
        n = moved.shape[-1]
        if dct_type == 1 and n < 2:
            raise ValueError("DCT-I requires a transform length greater than one")
        source = np.arange(n, dtype=np.float64)
        frequency = np.arange(n, dtype=np.float64)
        if dct_type == 1:
            basis = 2.0 * np.cos(
                np.pi * np.outer(source, frequency) / float(n - 1)
            )
            basis[0, :] = 1.0
            basis[-1, :] = (-1.0) ** frequency
        elif dct_type == 2:
            basis = 2.0 * np.cos(
                np.pi * np.outer(2.0 * source + 1.0, frequency)
                / float(2 * n)
            )
        elif dct_type == 3:
            basis = 2.0 * np.cos(
                np.pi * np.outer(source, 2.0 * frequency + 1.0)
                / float(2 * n)
            )
            basis[0, :] = 1.0
        else:
            basis = 2.0 * np.cos(
                np.pi
                * np.outer(2.0 * source + 1.0, 2.0 * frequency + 1.0)
                / float(4 * n)
            )
        result = moved.astype(np.float64) @ basis
        logical_length = 2 * (n - 1) if dct_type == 1 else 2 * n
        if norm == "forward":
            result /= float(logical_length)
        elif norm == "ortho":
            result /= np.sqrt(float(logical_length))
        want = x.dtype if x.dtype.kind == "f" else np.dtype("float32")
        return np.moveaxis(result, -1, axis_idx).astype(want, copy=False)

    def spectral_conv(x, w, axis: int = -1, norm: str = "backward"):
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(w, "_data"):
            w = w._data
        x = np.asarray(x)
        w = np.asarray(w)
        axis_idx = axis if axis >= 0 else x.ndim + axis
        if x.ndim != w.ndim or axis_idx < 0 or axis_idx >= x.ndim:
            raise ValueError("spectral_conv requires equal ranks and a valid axis")
        n = x.shape[axis_idx] + w.shape[axis_idx] - 1
        nfft = 1 << int(np.ceil(np.log2(n)))
        y = np.fft.irfft(
            np.fft.rfft(x, nfft, axis=axis_idx, norm=_fft_norm(norm))
            * np.fft.rfft(w, nfft, axis=axis_idx, norm=_fft_norm(norm)),
            nfft,
            axis=axis_idx,
            norm=_fft_norm(norm),
        )
        # FULL convolution keeps the whole support (n + m - 1), and the result
        # stays at the input's width rather than numpy's f64.
        want = x.dtype if x.dtype.kind == "f" else np.dtype("float32")
        crop = [slice(None)] * y.ndim
        crop[axis_idx] = slice(0, n)
        return y[tuple(crop)].astype(want, copy=False)

    def stft(
        x,
        win,
        hop: int,
        *,
        axis: int = -1,
        n_fft: int | None = None,
        center: bool = False,
        pad_mode: str = "constant",
        onesided: bool = True,
        norm: str = "backward",
    ):
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(win, "_data"):
            win = win._data
        x = np.asarray(x)
        win = np.asarray(win)
        if win.ndim < 1:
            raise ValueError("stft window must have a trailing sample dimension")
        axis_idx = axis if axis >= 0 else x.ndim + axis
        if axis_idx < 0 or axis_idx >= x.ndim:
            raise ValueError(f"stft axis {axis} is invalid for rank {x.ndim}")
        hop = int(hop)
        fft_length = int(n_fft if n_fft is not None else win.shape[-1])
        if hop <= 0 or fft_length < win.shape[-1]:
            raise ValueError("stft requires hop > 0 and n_fft >= window length")
        if pad_mode not in {"constant", "reflect"}:
            raise ValueError("stft pad_mode must be 'constant' or 'reflect'")
        moved = np.moveaxis(x, axis_idx, -1)
        if center:
            width = fft_length // 2
            pad_width = [(0, 0)] * (moved.ndim - 1) + [(width, width)]
            if pad_mode == "constant":
                moved = np.pad(moved, pad_width, mode="constant")
            else:
                moved = np.pad(moved, pad_width, mode="reflect")
        if moved.shape[-1] < fft_length:
            moved = np.pad(
                moved,
                [(0, 0)] * (moved.ndim - 1)
                + [(0, fft_length - moved.shape[-1])],
                mode="constant",
            )
        batch_shape = moved.shape[:-1]
        if win.ndim - 1 > len(batch_shape):
            raise ValueError("stft window batch rank exceeds the signal batch rank")
        aligned_window_shape = (1,) * (len(batch_shape) - win.ndim + 1) + win.shape
        try:
            batch_window = np.broadcast_to(
                win.reshape(aligned_window_shape), batch_shape + (win.shape[-1],)
            )
        except ValueError as exc:
            raise ValueError("stft window batch dimensions are not broadcastable") from exc
        padded_window = np.zeros(batch_shape + (fft_length,), dtype=win.dtype)
        window_offset = (fft_length - win.shape[-1]) // 2
        padded_window[..., window_offset : window_offset + win.shape[-1]] = batch_window
        # `np.fft.rfft` computes and returns in double, so an f32 signal came
        # back complex128. Compute wide, store at the input's component width
        # -- the same contract `fft`/`rfft` above follow. These three spectral
        # helpers call `np.fft.*` directly rather than going through `ops.rfft`,
        # which is why fixing that op did not reach them.
        want = _complex_for(x.dtype)
        frames = []
        for start in range(0, moved.shape[-1] - fft_length + 1, hop):
            framed = moved[..., start : start + fft_length] * padded_window
            transform = np.fft.rfft if onesided else np.fft.fft
            frames.append(transform(framed, axis=-1, norm=_fft_norm(norm)))
        result = np.stack(frames, axis=-2).astype(want, copy=False)
        lead_rank = x.ndim - 1
        order = (
            list(range(axis_idx))
            + [lead_rank, lead_rank + 1]
            + list(range(axis_idx, lead_rank))
        )
        return np.transpose(result, order)

    def istft(
        xf,
        win,
        hop: int,
        *,
        axis: int = -1,
        n_fft: int | None = None,
        center: bool = False,
        length: int | None = None,
        onesided: bool = True,
        norm: str = "backward",
    ):
        if hasattr(xf, "_data"):
            xf = xf._data
        if hasattr(win, "_data"):
            win = win._data
        xf = np.asarray(xf)
        win = np.asarray(win)
        if win.ndim < 1:
            raise ValueError("istft window must have a trailing sample dimension")
        axis_idx = axis if axis >= 0 else xf.ndim + axis
        if axis_idx <= 0 or axis_idx >= xf.ndim:
            raise ValueError("istft frequency axis requires a preceding frame axis")
        frame_axis = axis_idx - 1
        moved = np.moveaxis(xf, (frame_axis, axis_idx), (-2, -1))
        frame_count = moved.shape[-2]
        # Match STFT and the established public contract: absent an explicit
        # transform length, the window owns n_fft.  Inferring it from the
        # spectrum broke older callers whose stored spectrum was truncated or
        # padded; those callers remain valid while wider transforms opt in via
        # n_fft=.
        fft_length = int(n_fft if n_fft is not None else win.shape[-1])
        if fft_length < win.shape[-1] or int(hop) <= 0:
            raise ValueError("istft requires hop > 0 and n_fft >= window length")
        batch_shape = moved.shape[:-2]
        if win.ndim - 1 > len(batch_shape):
            raise ValueError("istft window batch rank exceeds the spectrum batch rank")
        aligned_window_shape = (1,) * (len(batch_shape) - win.ndim + 1) + win.shape
        try:
            batch_window = np.broadcast_to(
                win.reshape(aligned_window_shape), batch_shape + (win.shape[-1],)
            )
        except ValueError as exc:
            raise ValueError("istft window batch dimensions are not broadcastable") from exc
        padded_window = np.zeros(batch_shape + (fft_length,), dtype=win.dtype)
        window_offset = (fft_length - win.shape[-1]) // 2
        padded_window[..., window_offset : window_offset + win.shape[-1]] = batch_window
        out = np.zeros(
            moved.shape[:-2] + ((frame_count - 1) * int(hop) + fft_length,),
            dtype=np.float64,
        )
        weight = np.zeros_like(out)
        for idx in range(frame_count):
            inverse = np.fft.irfft if onesided else np.fft.ifft
            frame = np.real(
                inverse(
                    moved[..., idx, :], n=fft_length, axis=-1,
                    norm=_fft_norm(norm)
                )
            ) * padded_window
            start = idx * int(hop)
            out[..., start : start + fft_length] += frame
            weight[..., start : start + fft_length] += padded_window * padded_window
        # The f64 accumulator is deliberate -- overlap-add sums many frames --
        # but the RESULT is stored at the width implied by the spectrum, not at
        # the accumulator's.
        want = _real_for(xf.dtype) if xf.dtype.kind == "c" else xf.dtype
        result = out / np.maximum(weight, 1e-12)
        if center:
            width = fft_length // 2
            result = result[..., width : result.shape[-1] - width]
        if length is not None:
            requested = int(length)
            if requested < 0:
                raise ValueError("istft length must be non-negative")
            if result.shape[-1] < requested:
                result = np.pad(
                    result,
                    [(0, 0)] * (result.ndim - 1)
                    + [(0, requested - result.shape[-1])],
                )
            else:
                result = result[..., :requested]
        result = result.astype(want, copy=False)
        lead_rank = xf.ndim - 2
        order = (
            list(range(frame_axis))
            + [lead_rank]
            + list(range(frame_axis, lead_rank))
        )
        return np.transpose(result, order)

    def spectral_filter(Xf, Hf):
        if hasattr(Xf, "_data"):
            Xf = Xf._data
        if hasattr(Hf, "_data"):
            Hf = Hf._data
        return np.asarray(Xf) * np.asarray(Hf)

    def spmm_coo(A_coo, B):
        if hasattr(A_coo, "_data"):
            A_coo = A_coo._data
        if hasattr(B, "_data"):
            B = B._data
        if isinstance(A_coo, tuple) and len(A_coo) == 3:
            coords, values, shape = A_coo
            dense = np.zeros(tuple(shape), dtype=np.asarray(values).dtype)
            coords = np.asarray(coords)
            dense[coords[:, 0], coords[:, 1]] = values
            return dense @ B
        return np.asarray(A_coo) @ B

    def spmm_csr(A_csr, B):
        if hasattr(A_csr, "_data"):
            A_csr = A_csr._data
        if hasattr(B, "_data"):
            B = B._data
        if isinstance(A_csr, tuple) and len(A_csr) == 4:
            indptr, indices, values, shape = A_csr
            dense = np.zeros(tuple(shape), dtype=np.asarray(values).dtype)
            for row in range(len(indptr) - 1):
                dense[row, np.asarray(indices)[indptr[row]:indptr[row + 1]]] = np.asarray(values)[indptr[row]:indptr[row + 1]]
            return dense @ B
        return np.asarray(A_csr) @ B

    def sddmm(A, B, mask):
        if hasattr(A, "_data"):
            A = A._data
        if hasattr(B, "_data"):
            B = B._data
        if hasattr(mask, "_data"):
            mask = mask._data
        return (np.asarray(A) @ np.asarray(B)) * np.asarray(mask)

    def bsmm(X, W_bsr, meta=None):
        if hasattr(X, "_data"):
            X = X._data
        if hasattr(W_bsr, "_data"):
            W_bsr = W_bsr._data
        return np.asarray(X) @ np.asarray(W_bsr)

    def segment_reduce(x, seg_ids, op: str = "sum"):
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(seg_ids, "_data"):
            seg_ids = seg_ids._data
        x = np.asarray(x)
        seg_ids = np.asarray(seg_ids)
        out = []
        for seg in np.unique(seg_ids):
            values = x[seg_ids == seg]
            if op == "max":
                out.append(values.max(axis=0))
            elif op == "min":
                out.append(values.min(axis=0))
            elif op == "mean":
                out.append(values.mean(axis=0))
            elif op == "prod":
                out.append(values.prod(axis=0))
            else:
                out.append(values.sum(axis=0))
        return np.stack(out, axis=0)

    #: Layout names that genuinely denote the identity permutation. Anything
    #: else is rejected rather than ignored -- see `rearrange`.
    _IDENTITY_LAYOUTS = frozenset({"row_major", "identity", "c", "contiguous"})

    def rearrange(x, layout, axes_lengths=None):
        """Permute axes by an explicit permutation, or assert an identity layout.

        The string branch used to `return np.asarray(x)` for ANY string, so an
        einops-style spell like ``"a b -> b a"`` was accepted and silently
        ignored -- the caller asked for a transpose and got the original array
        back, with no error and a correct-looking shape for square inputs.

        `layout` selects SEMANTICS, so Decision #21a applies: it fails closed.
        A permutation is honoured, a known identity name is a no-op, and
        anything else is a named error rather than a quiet wrong answer.
        """
        if hasattr(x, "_data"):
            x = x._data
        if isinstance(layout, (tuple, list)):
            return np.transpose(x, tuple(layout))
        if layout is None or (isinstance(layout, str)
                              and layout.strip().lower() in _IDENTITY_LAYOUTS):
            return np.asarray(x)
        if isinstance(layout, str) and "->" in layout:
            from .compiler.layout_algebra import rearrange_plan

            value = np.asarray(x)
            plan = rearrange_plan(value.shape, layout, axes_lengths=axes_lengths)
            expanded = value.reshape(plan.expanded_shape)
            permuted = np.transpose(expanded, plan.permutation)
            return permuted.reshape(plan.output_shape)
        raise ValueError(
            f"rearrange layout {layout!r} is not a permutation or a known "
            f"identity layout {sorted(_IDENTITY_LAYOUTS)}. Pass an explicit "
            f"axis permutation such as (0, 2, 1); an einops-style spec is not "
            f"interpreted and must not be silently ignored."
        )

    def pack(x, layout):
        return rearrange(x, layout if isinstance(layout, (tuple, list)) else None)

    def unpack(x):
        if hasattr(x, "_data"):
            x = x._data
        return np.asarray(x)

    def tile_view(x, BM: int, BN: int, BK=None):
        if hasattr(x, "_data"):
            x = x._data
        return np.asarray(x)

    def rope(x, theta, axes: str = "qk"):
        """Reference rotary position embedding over the innermost dimension."""
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(theta, "_data"):
            theta = theta._data
        x = np.asarray(x)
        theta = np.asarray(theta)
        if x.shape[-1] % 2 != 0:
            raise ValueError("rope requires an even innermost dimension")
        even = x[..., 0::2]
        odd = x[..., 1::2]
        if theta.shape[-1] == x.shape[-1]:
            theta = theta[..., 0::2]
        cos = np.cos(theta)
        sin = np.sin(theta)
        rotated = np.empty_like(x)
        rotated[..., 0::2] = even * cos - odd * sin
        rotated[..., 1::2] = even * sin + odd * cos
        return rotated

    class ReferenceKVCache:
        def __init__(self):
            self.keys = []
            self.values = []

        def append(self, key, value):
            self.keys.append(np.asarray(key._data if hasattr(key, "_data") else key))
            self.values.append(np.asarray(value._data if hasattr(value, "_data") else value))
            return self

        def prune(self, max_entries=None):
            if max_entries is not None:
                self.keys = self.keys[-int(max_entries):]
                self.values = self.values[-int(max_entries):]
            return self

    def kv_cache_append(cache, key, value):
        # Phase B2: prefer the new opaque handle type when given; otherwise
        # fall back to the legacy `ReferenceKVCache`. Both surfaces stay live.
        from .cache import KVCacheHandle as _KVCacheHandle
        if isinstance(cache, _KVCacheHandle):
            return cache.append(key, value)
        if not isinstance(cache, ReferenceKVCache):
            cache = ReferenceKVCache()
        return cache.append(key, value)

    def kv_cache_prune(cache, max_entries=None, max_seq=None):
        from .cache import KVCacheHandle as _KVCacheHandle
        limit = max_entries if max_entries is not None else max_seq
        if isinstance(cache, _KVCacheHandle):
            if limit is None:
                return cache
            return cache.prune(int(limit))
        if not isinstance(cache, ReferenceKVCache):
            cache = ReferenceKVCache()
        return cache.prune(limit)

    def kv_cache_update(cache, key, value):
        """Functional KV-cache update — preferred over the legacy
        :func:`tessera.ops.kv_cache_append` name.

        Same dispatch semantics as ``kv_cache_append``: works on both the
        Phase B2 ``KVCacheHandle`` and the legacy ``ReferenceKVCache``.
        """
        return kv_cache_append(cache, key, value)

    def kv_cache_read(cache, start, end=None, *, page_table=None):
        """Read a cache-handle (K, V) pair or an explicit physical-page tensor.

        With page_table=i32[LP], f32 pages[P,PS,H,D] produce one tensor
        [end-start,H,D]. Logical pages may repeat or reorder physical pages.
        Bounds are static nonempty integers; end defaults to start+1.

        For Phase B2 ``KVCacheHandle``, returns numpy views of the trailing
        time axis. ``start`` is required; ``end`` defaults to ``start+1`` for
        the common single-token decode path.

        For the legacy ``ReferenceKVCache`` (a list-of-tensors), returns
        stacked arrays across the requested entries.
        """
        # Explicit physical-page tensor form. Cache handles keep their
        # separate two-result API below.
        if page_table is not None:
            pages = np.asarray(cache._data if hasattr(cache, "_data") else cache)
            table = np.asarray(page_table._data if hasattr(page_table, "_data") else page_table)
            if pages.ndim != 4 or pages.dtype != np.float32 or table.ndim != 1 or table.dtype != np.int32:
                raise ValueError("paged kv_cache_read requires f32 pages[P,PS,H,D] and int32 page_table[LP]")
            if any(d <= 0 for d in pages.shape) or table.size == 0:
                raise ValueError("paged kv_cache_read requires positive page dimensions and a nonempty table")
            if (not isinstance(start, (int, np.integer)) or isinstance(start, (bool, np.bool_))
                    or (end is not None and (not isinstance(end, (int, np.integer))
                                            or isinstance(end, (bool, np.bool_))))):
                raise ValueError("paged kv_cache_read bounds must be integers")
            start = int(start)
            stop = start + 1 if end is None else int(end)
            if start < 0 or stop <= start or stop > table.size * pages.shape[1]:
                raise ValueError("paged kv_cache_read interval exceeds logical page capacity")
            if np.any(table < 0) or np.any(table >= pages.shape[0]):
                raise ValueError("paged kv_cache_read page_table references an invalid physical page")
            logical = np.arange(start, stop, dtype=np.int64)
            return pages[table[logical // pages.shape[1]], logical % pages.shape[1]]
        from .cache import KVCacheHandle as _KVCacheHandle
        if isinstance(cache, _KVCacheHandle):
            return cache.read(int(start), None if end is None else int(end))
        if isinstance(cache, ReferenceKVCache):
            stop = end if end is not None else start + 1
            ks = np.stack(cache.keys[start:stop], axis=0) if cache.keys else np.zeros(0)
            vs = np.stack(cache.values[start:stop], axis=0) if cache.values else np.zeros(0)
            return ks, vs
        raise TypeError(f"kv_cache_read: unsupported cache type {type(cache).__name__}")

    def quantize_kv(k, v, *, bits: int = 4, symmetric: bool = True):
        """Block-quantize K/V tensors to ``bits``-bit integers per token.

        Per-token symmetric quantization (default): each ``(num_heads, head_dim)``
        slice has its own ``scale`` such that the largest absolute value maps to
        ``2^(bits-1) - 1``. For asymmetric, an additional ``zero_point`` per
        token is returned.

        Returns ``(k_q, v_q, scale, zero_point)`` where:
          * ``k_q`` / ``v_q`` are int8/int16 arrays with the same shape as input
          * ``scale`` is the per-token scale factor, shape ``(seq, 1, 1)``
          * ``zero_point`` is per-token offset (zeros in symmetric mode)

        Phase E1 of the execution roadmap.
        """
        if not 2 <= bits <= 8:
            raise ValueError(f"bits must be in [2, 8]; got {bits}")
        if hasattr(k, "_data"):
            k = k._data
        if hasattr(v, "_data"):
            v = v._data
        k = np.asarray(k)
        v = np.asarray(v)
        if k.shape != v.shape:
            raise ValueError(f"k/v shapes must match; got {k.shape} vs {v.shape}")
        if k.ndim != 3:
            raise ValueError(f"quantize_kv expects (seq, num_heads, head_dim); got {k.shape}")

        q_max = (1 << (bits - 1)) - 1
        q_min = -q_max  # symmetric range
        store_dtype = np.int8 if bits <= 8 else np.int16

        # Per-token K and V scales (one each)
        k_amax = np.max(np.abs(k), axis=(1, 2), keepdims=True)
        v_amax = np.max(np.abs(v), axis=(1, 2), keepdims=True)
        k_scale = np.maximum(k_amax / q_max, 1e-12)
        v_scale = np.maximum(v_amax / q_max, 1e-12)

        if symmetric:
            k_q = np.clip(np.round(k / k_scale), q_min, q_max).astype(store_dtype)
            v_q = np.clip(np.round(v / v_scale), q_min, q_max).astype(store_dtype)
            zero_point = np.zeros_like(k_scale)
        else:
            k_min = np.min(k, axis=(1, 2), keepdims=True)
            v_min = np.min(v, axis=(1, 2), keepdims=True)
            k_scale = np.maximum((np.max(k, axis=(1, 2), keepdims=True) - k_min) / (2 * q_max), 1e-12)
            v_scale = np.maximum((np.max(v, axis=(1, 2), keepdims=True) - v_min) / (2 * q_max), 1e-12)
            k_q = np.clip(np.round((k - k_min) / k_scale + q_min), q_min, q_max).astype(store_dtype)
            v_q = np.clip(np.round((v - v_min) / v_scale + q_min), q_min, q_max).astype(store_dtype)
            zero_point = np.stack([k_min, v_min], axis=0)

        # Stack scales: shape (2, seq, 1, 1) where [0] is K, [1] is V
        scale = np.stack([k_scale, v_scale], axis=0)
        return k_q, v_q, scale, zero_point

    def dequantize_kv(k_q, v_q, scale, zero_point=None, *, symmetric: bool = True):
        """Inverse of :func:`quantize_kv`. Returns ``(k, v)`` as fp32 arrays."""
        k_q = np.asarray(k_q)
        v_q = np.asarray(v_q)
        scale = np.asarray(scale)
        if scale.shape[0] != 2:
            raise ValueError(f"scale must stack K and V scales; got shape {scale.shape}")
        k_scale, v_scale = scale[0], scale[1]
        if symmetric or zero_point is None:
            k = k_q.astype(np.float32) * k_scale.astype(np.float32)
            v = v_q.astype(np.float32) * v_scale.astype(np.float32)
            return k, v
        # asymmetric: zero_point[0] = k_min, zero_point[1] = v_min
        k_min, v_min = zero_point[0], zero_point[1]
        bits_q_min = -((1 << (k_q.dtype.itemsize * 8 - 1)) - 1)
        k = (k_q.astype(np.float32) - bits_q_min) * k_scale.astype(np.float32) + k_min
        v = (v_q.astype(np.float32) - bits_q_min) * v_scale.astype(np.float32) + v_min
        return k, v

    # ── Theme 10 fp8 quantize/dequantize ops ────────────────────────────────
    # Per-tensor symmetric fp8 quantization (the convention used by
    # transformer-engine, Megatron-LM fp8, and the Jet_nemotron / Nemotron
    # examples). E4M3 has 3 mantissa bits, exponent bias 7, no inf, max
    # representable normal value 448.0. E5M2 has 2 mantissa bits, exp bias
    # 15, supports inf, max 57344.0.
    #
    # API contract:
    #   quantize_fp8(x, *, format="e4m3", scale=None) → (x_q_as_fp32, scale)
    #   dequantize_fp8(x_q, scale, *, format="e4m3") → x_fp32
    #
    # `x_q` is returned as fp32 (numerically equal to its fp8-rounded
    # value) so the rest of the pipeline can keep using float arithmetic.
    # When `ml_dtypes` is installed the quantization uses native
    # `float8_e4m3fn` / `float8_e5m2` cast for accurate rounding; otherwise
    # a pure-numpy emulation rounds to the fp8 grid by snapping the mantissa.
    #
    # Per-backend GPU lowering (Hopper tcgen05 fp8 mma, ROCm OCP fp8) is
    # deferred to Phase G — the Python op surface unblocks the example
    # paths today.

    _FP8_FORMATS = {
        # bias 7 / max 448 is OCP E4M3, and on RDNA4 it is a HARDWARE MODE, not
        # the only encoding. ISA 7.5 gives each 8-bit format two biases
        # selected by F8_Mode: E4M3 is bias 7 / max 448 (mode 0, OCP) or bias 8
        # / max 240 (mode 1), and BF8 likewise 15 or 16. The two also differ in
        # NaN encoding, and mode 1 E4M3 has no INF.
        #
        # We never set F8_Mode; we rely on the default matching this table.
        # What actually verifies it is the exactness of the gfx1201 FP8 device
        # rows: the biases differ by one, so every nonzero value differs by 2x
        # per operand and a matmul would come out 4x wrong -- impossible to
        # pass an exact check. Those rows are the guard, which is worth knowing
        # before anyone relaxes them to a tolerance.
        #
        # A second hardware knob, FP16_OVFL (ISA 7.6.2), decides what an
        # F32->FP8 overflow yields: saturate to +/-max_E4M3 when 1, NaN when 0.
        # It does not affect us TODAY only because nothing converts on the
        # device -- checked 2026-09-20, no cvt_pk_fp8 / cvt_sr_fp8 / cvt_f32_fp8
        # in any emitter; FP8 arrives packed from the host. That is a
        # precondition, not a property: the first device-side quantise or FP8
        # epilogue inherits this question, and host and device must agree on
        # overflow or the disagreement shows up only on out-of-range data.
        "e4m3": {"max_normal": 448.0, "mantissa_bits": 3, "exp_bias": 7},
        "e5m2": {"max_normal": 57344.0, "mantissa_bits": 2, "exp_bias": 15},
    }

    def _ml_dtypes_fp8():
        """Return ``(e4m3_dtype, e5m2_dtype)`` if ``ml_dtypes`` is installed,
        otherwise ``(None, None)``. Soft import — we don't want a hard
        dependency just for the fp8 fast path."""
        try:
            import ml_dtypes
            return ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2
        except Exception:
            return None, None

    def _round_to_fp_grid_numpy(
        x: "np.ndarray", *, max_normal: float, mantissa_bits: int,
    ) -> "np.ndarray":
        """Pure-numpy mantissa-snap rounding to a low-precision float grid.

        Generalizes the fp8 fallback to fp6 / fp4 by parameterizing
        ``mantissa_bits`` and ``max_normal``. For each value, compute the
        ULP at its magnitude (``2**(e - mantissa_bits)`` where ``e`` is the
        unbiased binary exponent), round to the nearest multiple, then
        saturate at ``max_normal``.
        """
        x = np.asarray(x, dtype=np.float32)
        sign = np.sign(x)
        ax = np.abs(x)
        ax = np.minimum(ax, max_normal)
        with np.errstate(divide="ignore"):
            e = np.where(ax > 0, np.floor(np.log2(ax + 1e-38)), 0)
        ulp = 2.0 ** (e - mantissa_bits)
        rounded = np.round(ax / ulp) * ulp
        rounded = np.minimum(rounded, max_normal)
        return (sign * rounded).astype(np.float32)

    # Backwards-compat alias for the original fp8 helper name. Keeps any
    # external callsite working while the codebase migrates to the
    # generic helper.
    def _round_to_fp8_grid_numpy(x: "np.ndarray", *, format: str) -> "np.ndarray":
        spec = _FP8_FORMATS[format]
        # The dict values are intentionally mixed (max_normal: float,
        # mantissa_bits: int, exp_bias: int) but mypy widens to
        # ``dict[str, float]``; cast the integer fields back.
        return _round_to_fp_grid_numpy(
            x, max_normal=spec["max_normal"], mantissa_bits=int(spec["mantissa_bits"]),
        )

    def quantize_fp8(x, *, format: str = "e4m3", scale=None):
        """Per-tensor symmetric fp8 quantization.

        ``format`` is ``"e4m3"`` (default) or ``"e5m2"``. When ``scale`` is
        ``None`` it is computed from the input as
        ``amax(|x|) / max_normal_for_format`` (with a small floor). The
        return is ``(x_q_as_fp32, scale)`` where ``x_q_as_fp32`` is the
        fp8-rounded value cast back to fp32 — downstream ops can keep
        using float arithmetic without bridge code.
        """
        if format not in _FP8_FORMATS:
            raise ValueError(
                f"format must be 'e4m3' or 'e5m2'; got {format!r}"
            )
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x, dtype=np.float32)
        spec = _FP8_FORMATS[format]
        max_normal = spec["max_normal"]
        if scale is None:
            amax = np.max(np.abs(x))
            scale = float(np.maximum(amax / max_normal, 1e-12))
        scaled = x / scale
        # Saturate before the cast — ml_dtypes' native float8 cast turns
        # finite-but-out-of-range values into nan/inf (IEEE behaviour),
        # but for fp8 quantization the canonical convention is to clip to
        # the format's max_normal.
        scaled = np.clip(scaled, -max_normal, max_normal)
        e4m3, e5m2 = _ml_dtypes_fp8()
        if e4m3 is not None:
            target = e4m3 if format == "e4m3" else e5m2
            rounded = scaled.astype(target).astype(np.float32)
        else:
            rounded = _round_to_fp8_grid_numpy(scaled, format=format)
        return rounded * np.float32(scale), np.float32(scale)

    def dequantize_fp8(x_q, scale, *, format: str = "e4m3"):
        """Inverse of :func:`quantize_fp8`. Returns the fp32 array.

        The forward is already lossy (fp8 rounding); ``dequantize_fp8`` is
        provided for clean call-site symmetry with ``quantize_fp8`` and to
        match the canonical-API spelling.
        """
        if format not in _FP8_FORMATS:
            raise ValueError(
                f"format must be 'e4m3' or 'e5m2'; got {format!r}"
            )
        x_q = np.asarray(x_q, dtype=np.float32)
        # quantize_fp8 already rescales by the scale factor on the way out,
        # so the dequant is a no-op. Keeping it as an op so the IR layer
        # can intercept the pair (quantize → dequantize) for fusion or
        # cancellation.
        return x_q.astype(np.float32)

    # ── Deferred-items plan, Item 2 — fp6 / fp4 / nvfp4 quantize ops ───────
    # Mirror of the fp8 framework above with format-specific bit-grids.
    # Per-tensor symmetric (fp6 / fp4) or block-scaled (nvfp4). Per-backend
    # GPU lowering (Hopper/Blackwell `cvt.fp4`/`cvt.fp6` PTX, ROCm OCP fp6/fp4
    # mfma) is deferred to Phase G — this is the Python op surface unblock.

    _FP6_FORMATS = {
        # IEEE-style binary float layouts. max_normal = (2 - 2^-mantissa) * 2^(emax)
        # where emax = (2^exp_bits - 1) - exp_bias - 1 (no inf reservation).
        "e2m3": {"max_normal": 7.5, "mantissa_bits": 3},   # exp_bits=2
        "e3m2": {"max_normal": 28.0, "mantissa_bits": 2},  # exp_bits=3
    }
    _FP4_FORMATS = {
        # E2M1: 1 sign + 2 exp + 1 mantissa. max_normal = 1.5 * 2^2 = 6.0.
        "e2m1": {"max_normal": 6.0, "mantissa_bits": 1},
    }

    def quantize_fp6(x, *, format: str = "e3m2", scale=None):
        """Per-tensor symmetric fp6 quantization.

        ``format`` is ``"e2m3"`` (3 mantissa bits, max ±7.5 — favors
        precision) or ``"e3m2"`` (2 mantissa bits, max ±28 — favors
        range). Returns ``(x_q_as_fp32, scale)`` matching the fp8 API.
        """
        if format not in _FP6_FORMATS:
            raise ValueError(
                f"format must be 'e2m3' or 'e3m2'; got {format!r}"
            )
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x, dtype=np.float32)
        spec = _FP6_FORMATS[format]
        max_normal = spec["max_normal"]
        if scale is None:
            amax = np.max(np.abs(x))
            scale = float(np.maximum(amax / max_normal, 1e-12))
        scaled = np.clip(x / scale, -max_normal, max_normal)
        rounded = _round_to_fp_grid_numpy(
            scaled, max_normal=max_normal,
            mantissa_bits=int(spec["mantissa_bits"]),
        )
        return rounded * np.float32(scale), np.float32(scale)

    def dequantize_fp6(x_q, scale, *, format: str = "e3m2"):
        """Inverse of :func:`quantize_fp6`. Pair-wise op so the IR layer
        can intercept (quantize → dequantize) for fusion."""
        if format not in _FP6_FORMATS:
            raise ValueError(
                f"format must be 'e2m3' or 'e3m2'; got {format!r}"
            )
        return np.asarray(x_q, dtype=np.float32)

    def quantize_fp4(x, *, format: str = "e2m1", scale=None):
        """Per-tensor symmetric fp4 quantization. Only ``"e2m1"`` is
        supported today (the format Blackwell hardware exposes)."""
        if format not in _FP4_FORMATS:
            raise ValueError(f"format must be 'e2m1'; got {format!r}")
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x, dtype=np.float32)
        spec = _FP4_FORMATS[format]
        max_normal = spec["max_normal"]
        if scale is None:
            amax = np.max(np.abs(x))
            scale = float(np.maximum(amax / max_normal, 1e-12))
        scaled = np.clip(x / scale, -max_normal, max_normal)
        rounded = _round_to_fp_grid_numpy(
            scaled, max_normal=max_normal,
            mantissa_bits=int(spec["mantissa_bits"]),
        )
        return rounded * np.float32(scale), np.float32(scale)

    def dequantize_fp4(x_q, scale, *, format: str = "e2m1"):
        """Inverse of :func:`quantize_fp4`."""
        if format not in _FP4_FORMATS:
            raise ValueError(f"format must be 'e2m1'; got {format!r}")
        return np.asarray(x_q, dtype=np.float32)

    def quantize_nvfp4(x, *, block_size: int = 16):
        """NVFP4 — block-scaled fp4 (Blackwell convention).

        Per-block (default 16 elements along the last axis) symmetric
        E2M1 quantization with one fp32 scale factor per block. Returns
        ``(x_q_as_fp32, scales)`` where ``scales.shape == x.shape[:-1] +
        (num_blocks,)``.
        """
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x, dtype=np.float32)
        if x.shape[-1] % block_size != 0:
            raise ValueError(
                f"last dim {x.shape[-1]} must be divisible by block_size "
                f"{block_size} for NVFP4"
            )
        # Unified onto the faithful compiler-side contract
        # (compiler/microscaling.py): bit-accurate E2M1 codes with the spec's
        # per-block FP8-E4M3 scale (the prior path used an fp32 block scale).
        # Returns the dequantized fp32 (legacy fake-quant signature) + the
        # per-block scales as fp32 for call-site symmetry.
        from .compiler import microscaling as _ms
        fmt = _ms.LowPrecisionFormat(
            "nvfp4", "fp4_e2m1", _ms.ScaleLayout(block_size, -1, "fp8_e4m3"))
        q = _ms.quantize(x, fmt)
        dq = _ms.dequantize(q).astype(np.float32)
        return dq, np.asarray(q.scales, np.float32)

    def dequantize_scaled(codes, scale):
        """FP8 storage codes times a broadcast f32 scale, rounded once to f32.

        ``codes`` hold ``fp8_e4m3``/``fp8_e5m2`` storage; ``scale`` is f32 with
        the same rank and each axis 1 or the codes' extent. Unlike
        :func:`dequantize_fp8`, the input is codes, not a rescaled payload.
        SM120-SAVED-LSE-SCALED-FP8-KV-20261025.
        """
        from .dtype import canonicalize_dtype
        codes = getattr(codes, "_data", codes)
        scale = getattr(scale, "_data", scale)
        codes, scale = np.asarray(codes), np.asarray(scale)
        if canonicalize_dtype(str(codes.dtype), allow_planned_gated=True) not in {"fp8_e4m3", "fp8_e5m2"}:
            raise ValueError("dequantize_scaled requires fp8_e4m3 or fp8_e5m2 storage codes")
        if scale.dtype != np.float32:
            raise ValueError("dequantize_scaled requires an f32 scale")
        if scale.ndim != codes.ndim or any(
                extent not in (1, logical) for extent, logical in zip(scale.shape, codes.shape)):
            raise ValueError("dequantize_scaled scale axes must each be 1 or the codes extent")
        return codes.astype(np.float32) * scale

    def quantize_scaled(values, scale, *, format):
        """f32(value) / scale, saturated and rounded once to FP8 storage codes.

        The inverse storage map of :func:`dequantize_scaled`. ``values`` are
        f16/bf16/f32; ``scale`` is f32 with the same rank, each axis 1 or the
        values' extent. Each quotient is the IEEE f32 division (round to
        nearest, ties to even), then rounds to ``format`` (``"fp8_e4m3"`` or
        ``"fp8_e5m2"``, required) with ties to even and finite saturation:
        out-of-range values and infinities become the signed largest finite
        code, and every NaN becomes the canonical code 0x7F.
        SM120-W11-FP8-RHS-20261026.
        """
        from .dtype import canonicalize_dtype
        import ml_dtypes
        values = getattr(values, "_data", values)
        scale = getattr(scale, "_data", scale)
        values, scale = np.asarray(values), np.asarray(scale)
        if format not in ("fp8_e4m3", "fp8_e5m2"):
            raise ValueError("quantize_scaled requires format='fp8_e4m3' or 'fp8_e5m2'")
        if canonicalize_dtype(str(values.dtype), allow_planned_gated=True) not in {"fp16", "bf16", "fp32"}:
            raise ValueError("quantize_scaled requires f16, bf16 or f32 values")
        if scale.dtype != np.float32:
            raise ValueError("quantize_scaled requires an f32 scale")
        if scale.ndim != values.ndim or any(
                extent not in (1, logical) for extent, logical in zip(scale.shape, values.shape)):
            raise ValueError("quantize_scaled scale axes must each be 1 or the values extent")
        target = np.dtype(ml_dtypes.float8_e4m3fn if format == "fp8_e4m3" else ml_dtypes.float8_e5m2)
        largest = np.float32(ml_dtypes.finfo(target).max)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            quotient = values.astype(np.float32) / scale
        # Saturate before the cast: the native cast maps out-of-range finite
        # values to NaN (E4M3FN) or infinity (E5M2); NaN passes through clip.
        codes = np.clip(quotient, -largest, largest).astype(target)
        # Every NaN becomes the canonical code 0x7F in both formats (what
        # cvt.rn.satfinite produces); the cast alone would pick 0x7E for E5M2.
        codes.view(np.uint8)[np.isnan(quotient)] = 0x7F
        return codes

    def nvfp4_expand(codes, scales, projection_globals, *, row_offsets, numeric_policy):
        """Expand E2M1 codes exactly; round the projection scale product once."""
        from .compiler.nvfp4_expansion import reference_nvfp4_expand
        return reference_nvfp4_expand(codes, scales, projection_globals,
            row_offsets=row_offsets, numeric_policy=numeric_policy)

    def nvfp4_requantize(codes, scales, projection_globals, *, row_offsets, numeric_policy):
        """Explicit joint-SSE checkpoint conversion, returning codes/scales/loss."""
        from .compiler.rocm_nvfp4_ingest import reference_nvfp4_requantize
        return reference_nvfp4_requantize(codes, scales, projection_globals,
            row_offsets=row_offsets, numeric_policy=numeric_policy)

    def mxfp4_folded_storage(codes, exponents, *, storage_contract):
        """Lossless storage preparation for the explicit gfx1201 folded consumer."""
        from .compiler.rocm_mxfp4_storage import reference_mxfp4_folded_storage
        return reference_mxfp4_folded_storage(codes,exponents,storage_contract=storage_contract)


    def scaled_matmul(a, b, scale_a, scale_b, *, physical_contract=None, numeric_policy, scale_layout,
                      transposeA=False, transposeB=False, batching=None):
        """Explicit physical scaled product; native JIT support is profile-specific."""
        if physical_contract is None:
            from .compiler.reference_typed_scaled_matmul import reference_typed_scaled_matmul
            return reference_typed_scaled_matmul(a,b,scale_a,scale_b,
                numeric_policy=numeric_policy,scale_layout=scale_layout,
                transposeA=transposeA,transposeB=transposeB,batching=batching)
        from .compiler.rocm_nvfp4_program import reference_scaled_matmul
        return reference_scaled_matmul(a,b,scale_a,scale_b,
            physical_contract=physical_contract,numeric_policy=numeric_policy,scale_layout=scale_layout,
            transposeA=transposeA,transposeB=transposeB,batching=batching)


    def dequantize_nvfp4(x_q, scales, *, block_size: int = 16):
        """Inverse of :func:`quantize_nvfp4`."""
        return np.asarray(x_q, dtype=np.float32)

    # ── Theme 5 — Multi-Latent Attention (MLA) primitives ──────────────────
    # Anchors the MLA shape in the IR: compress hidden → latent, cache only
    # the latent, expand to K/V at read time. The three projection ops are
    # numerically gemms, but distinct op_names so a future FlashMLA target
    # pass can match the chain end-to-end (compress → cache → expand →
    # absorbed-attention) and emit a single fused kernel on Hopper/Blackwell.
    #
    # See `examples/advanced/mla/flashmla_tessera.md` for the design story.

    def latent_kv_compress(x, w_dkv):
        """Compress a hidden state to the MLA latent dim:
        ``c = x @ W_dkv`` where ``W_dkv: [hidden_dim, latent_dim]``.

        Numerically a matmul; the distinct op_name is the IR anchor for
        backend-specific fusion (FlashMLA on H100/H200, e.g.).
        """
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(w_dkv, "_data"):
            w_dkv = w_dkv._data
        return np.matmul(x, w_dkv)

    def latent_kv_expand_k(c, w_uk):
        """Expand the cached latent back to K: ``K = c @ W_uk`` where
        ``W_uk: [latent_dim, num_heads * head_dim]``. The result has shape
        compatible with the attention kernels' K input.

        In production (Phase G FlashMLA), W_uk gets *absorbed* into the
        score-matrix path so the K matrix is never materialized — that's
        the 93%+ KV-cache memory saving DeepSeek reports. The distinct
        op_name anchors that fusion.
        """
        if hasattr(c, "_data"):
            c = c._data
        if hasattr(w_uk, "_data"):
            w_uk = w_uk._data
        return np.matmul(c, w_uk)

    def latent_kv_expand_v(c, w_uv):
        """Expand the cached latent back to V: ``V = c @ W_uv``. Mirror
        of :func:`latent_kv_expand_k`."""
        if hasattr(c, "_data"):
            c = c._data
        if hasattr(w_uv, "_data"):
            w_uv = w_uv._data
        return np.matmul(c, w_uv)

    # attention_variants_plan, MLA-1 — fused decode op (numpy reference).
    # Result of the Schedule IR MLAFusionPass collapsing
    #   c = x @ W_dkv  → K = c @ W_uk  → V = c @ W_uv  → flash_attn(Q, K, V)
    # into a single op carrying (x, W_dkv, W_uk, W_uv, Q). On backends
    # without a fused absorb-K kernel this just expands back to the chain.
    def mla_decode_fused(x, w_dkv, w_uk, w_uv, q, *, scale=None,
                          causal: bool = False):
        """Fused MLA decode block (numpy reference).

        ``q`` shape: ``(B, S_q, D_q)`` (or rank-3 with H = 1 implicit).
        Returns ``O`` of the same shape as ``q``.
        """
        if hasattr(x, "_data"): x = x._data
        if hasattr(w_dkv, "_data"): w_dkv = w_dkv._data
        if hasattr(w_uk, "_data"): w_uk = w_uk._data
        if hasattr(w_uv, "_data"): w_uv = w_uv._data
        if hasattr(q, "_data"): q = q._data
        c = np.matmul(x, w_dkv)
        K = np.matmul(c, w_uk)
        V = np.matmul(c, w_uv)
        return flash_attn(q, K, V, scale=scale, causal=causal)

    def rope_split(x, *, rope_dim: int):
        """Split a tensor's last dim into ``(rope_part, no_rope_part)``.

        The first ``rope_dim`` channels along the last axis are returned
        as ``rope_part`` (these get RoPE applied); the rest are returned
        unchanged. Used by MLA's decoupled-RoPE design — the positional
        encoding only touches the rope_dim slice, so the compressed
        latent doesn't have to carry positional information.

        ``rope_dim`` must be ≤ ``x.shape[-1]``. Returns a 2-tuple.
        """
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        if rope_dim < 0 or rope_dim > x.shape[-1]:
            raise ValueError(
                f"rope_dim must be in [0, {x.shape[-1]}]; got {rope_dim}"
            )
        return x[..., :rope_dim], x[..., rope_dim:]

    def rope_merge(rope_part, no_rope_part):
        """Inverse of :func:`rope_split` — concatenate the two parts along
        the last axis."""
        if hasattr(rope_part, "_data"):
            rope_part = rope_part._data
        if hasattr(no_rope_part, "_data"):
            no_rope_part = no_rope_part._data
        return np.concatenate(
            [np.asarray(rope_part), np.asarray(no_rope_part)], axis=-1
        )

    def depthwise_conv1d(x, w, *, kernel_size: int, padding: int = 0, causal: bool = False, state=None):
        """Depthwise 1-D convolution (one filter per channel).

        Inputs:
          * `x` shape `(N, C, L)`
          * `w` shape `(C, K)` — one filter per channel
          * `state` shape `(N, C, K-1)` or None — prepended to `x` for the conv,
            enabling chunked / streaming inference. Phase D1 of the
            execution roadmap.

        Output: `(N, C, L_out)` where `L_out = L_full - K + 1`,
        `L_full = L + (state.shape[-1] if state else 0) + (K-1 if causal else 2*padding)`.

        For streaming, the next-call state is
        `np.concatenate([state, x], axis=-1)[..., -(K-1):]` if `K > 1`.
        """
        if hasattr(x, "_data"):
            x = x._data
        if hasattr(w, "_data"):
            w = w._data
        x = np.asarray(x)
        w = np.asarray(w)
        if x.ndim != 3:
            raise ValueError(f"depthwise_conv1d expects (N, C, L) input; got shape {x.shape}")
        N, C, L = x.shape
        K = int(kernel_size)
        if w.shape != (C, K):
            raise ValueError(f"depthwise_conv1d weight shape {w.shape} does not match (C={C}, K={K})")

        if state is not None:
            if hasattr(state, "_data"):
                state = state._data
            state = np.asarray(state)
            if state.shape != (N, C, K - 1):
                raise ValueError(f"state shape {state.shape} does not match (N, C, K-1)=({N}, {C}, {K - 1})")
            x_full = np.concatenate([state, x], axis=-1)
        elif causal:
            x_full = np.pad(x, ((0, 0), (0, 0), (K - 1, 0)))
        else:
            x_full = np.pad(x, ((0, 0), (0, 0), (int(padding), int(padding))))

        L_out = x_full.shape[-1] - K + 1
        if L_out <= 0:
            raise ValueError(f"depthwise_conv1d: non-positive output length {L_out}")
        out = np.zeros((N, C, L_out), dtype=x.dtype)
        for k in range(K):
            out += x_full[..., k:k + L_out] * w[None, :, k:k + 1]
        return out

    def lstm_cell(x_t, h_prev, c_prev, W_ih, W_hh, b_ih=None, b_hh=None):
        """One-step LSTM cell. Returns packed ``(B, 2*hidden_size)`` of ``concat([h_t, c_t])``.

        Packing the two outputs in the last dim is the v1 workaround for the
        single-output autodiff tape. Use ``lstm_state_h`` / ``lstm_state_c`` to
        extract the parts under tape (slicing into the packed value isn't
        traced because numpy slicing returns a fresh ``ndarray`` object).

        Phase H2 of the execution roadmap — the state-propagation primitive
        for RNN cells.
        """
        if hasattr(x_t, "_data"):
            x_t = x_t._data
        if hasattr(h_prev, "_data"):
            h_prev = h_prev._data
        if hasattr(c_prev, "_data"):
            c_prev = c_prev._data
        if hasattr(W_ih, "_data"):
            W_ih = W_ih._data
        if hasattr(W_hh, "_data"):
            W_hh = W_hh._data
        x_t = np.asarray(x_t)
        h_prev = np.asarray(h_prev)
        c_prev = np.asarray(c_prev)
        W_ih = np.asarray(W_ih)
        W_hh = np.asarray(W_hh)
        H = h_prev.shape[-1]
        gates = x_t @ W_ih.T + h_prev @ W_hh.T
        if b_ih is not None:
            if hasattr(b_ih, "_data"):
                b_ih = b_ih._data
            gates = gates + np.asarray(b_ih)
        if b_hh is not None:
            if hasattr(b_hh, "_data"):
                b_hh = b_hh._data
            gates = gates + np.asarray(b_hh)
        i_g, f_g, g_g, o_g = (
            gates[..., :H], gates[..., H:2*H], gates[..., 2*H:3*H], gates[..., 3*H:4*H]
        )
        i = 1.0 / (1.0 + np.exp(-i_g))
        f = 1.0 / (1.0 + np.exp(-f_g))
        g = np.tanh(g_g)
        o = 1.0 / (1.0 + np.exp(-o_g))
        c_t = f * c_prev + i * g
        h_t = o * np.tanh(c_t)
        return np.concatenate([h_t, c_t], axis=-1)

    def lstm_state_h(packed):
        """Extract ``h_t`` from a packed lstm_cell output. Traced for autodiff."""
        if hasattr(packed, "_data"):
            packed = packed._data
        packed = np.asarray(packed)
        H = packed.shape[-1] // 2
        # Return a contiguous copy so id() is distinct from any view; the
        # autodiff wrapper records this op's output as the tape entry.
        return packed[..., :H].copy()

    def lstm_state_c(packed):
        """Extract ``c_t`` from a packed lstm_cell output. Traced for autodiff."""
        if hasattr(packed, "_data"):
            packed = packed._data
        packed = np.asarray(packed)
        H = packed.shape[-1] // 2
        return packed[..., H:].copy()

    def depthwise_conv2d(
        x, w, *, kernel_size, stride=(1, 1), padding=(0, 0), causal=False
    ):
        """Depthwise 2-D convolution (NHWC; one filter per channel).

        Inputs:
          * ``x`` shape ``(N, H, W, C)``
          * ``w`` shape ``(kH, kW, C)`` — one filter per channel
          * ``kernel_size`` int or ``(kH, kW)`` tuple
          * ``stride`` int or ``(sH, sW)`` tuple
          * ``padding`` int or ``(pH, pW)`` tuple — symmetric pad on H/W
          * ``causal`` — if True, pad only the top + left (kernel_size-1) edges
            so output[n, h, w, c] depends only on inputs at ``h' <= h`` and
            ``w' <= w``.

        Output: ``(N, H_out, W_out, C)``.

        D3 follow-up of the execution roadmap. Streaming-state variant
        (matching the D1 ``state=`` kwarg) is left for a follow-on; this v1
        is single-shot.
        """
        def _pair(v):
            if isinstance(v, (tuple, list)):
                return (int(v[0]), int(v[1]))
            return (int(v), int(v))

        kH, kW = _pair(kernel_size)
        sH, sW = _pair(stride)
        pH, pW = _pair(padding)

        if hasattr(x, "_data"):
            x = x._data
        if hasattr(w, "_data"):
            w = w._data
        x = np.asarray(x)
        w = np.asarray(w)
        if x.ndim != 4:
            raise ValueError(f"depthwise_conv2d expects (N, H, W, C); got {x.shape}")
        N, H, W, C = x.shape
        if w.shape != (kH, kW, C):
            raise ValueError(
                f"depthwise_conv2d weight shape {w.shape} must be (kH={kH}, kW={kW}, C={C})"
            )

        if causal:
            x_pad = np.pad(x, ((0, 0), (kH - 1, 0), (kW - 1, 0), (0, 0)))
        else:
            x_pad = np.pad(x, ((0, 0), (pH, pH), (pW, pW), (0, 0)))

        H_full = x_pad.shape[1]
        W_full = x_pad.shape[2]
        H_out = (H_full - kH) // sH + 1
        W_out = (W_full - kW) // sW + 1
        if H_out <= 0 or W_out <= 0:
            raise ValueError(
                f"depthwise_conv2d: non-positive output (H_out={H_out}, W_out={W_out})"
            )

        out = np.zeros((N, H_out, W_out, C), dtype=x.dtype)
        for kh in range(kH):
            for kw in range(kW):
                # x_pad[:, kh:kh+H_out*sH:sH, kw:kw+W_out*sW:sW, :] would do strides;
                # for clarity keep the simple case (stride=1) explicit.
                if sH == 1 and sW == 1:
                    patch = x_pad[:, kh:kh + H_out, kw:kw + W_out, :]
                else:
                    patch = x_pad[:, kh:kh + H_out * sH:sH, kw:kw + W_out * sW:sW, :]
                out += patch * w[None, kh:kh + 1, kw:kw + 1, :]
        return out

    def online_softmax(x, *, axis: int = -1, state=None):
        """Numerically stable softmax with optional streaming state.

        Two call patterns:

        1. **Single chunk (no state)** — equivalent to `tessera.ops.softmax`.
        2. **Streaming** — pass `state=(running_max, running_sum)` carried over
           from the previous chunk's :func:`tessera.ops.online_softmax_state`
           call. Returns the per-chunk softmax of `x` against the cumulative
           running stats.

        State protocol is `(running_max, running_sum)` numpy tensors over
        every dim except ``axis`` (which has size 1, kept dims). The narrow
        protocol matches v1; a future revision may switch to an opaque handle.

        Phase D2 of the execution roadmap.
        """
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        if state is None:
            m = x.max(axis=axis, keepdims=True)
            e = np.exp(x - m)
            s = e.sum(axis=axis, keepdims=True)
            return e / s
        prev_m, prev_s = state
        prev_m = np.asarray(prev_m)
        prev_s = np.asarray(prev_s)
        chunk_m = x.max(axis=axis, keepdims=True)
        new_m = np.maximum(prev_m, chunk_m)
        new_s = prev_s * np.exp(prev_m - new_m) + np.exp(x - new_m).sum(axis=axis, keepdims=True)
        return np.exp(x - new_m) / new_s

    def selective_ssm(x, A, B, C, delta, *, gate=None, state=None, chunk_size: int = 128):
        """Mamba2-style selective state-space model (numpy reference path).

        Inputs:
          * ``x`` shape ``(B, S, D)`` — input sequence
          * ``A`` shape ``(D, N)`` or ``(D,)`` — state-matrix diagonal. If
            1-d, broadcast over ``N`` (taken from B/C). Typically negative.
          * ``B`` shape ``(B, S, N)`` — input projection
          * ``C`` shape ``(B, S, N)`` — output projection
          * ``delta`` shape ``(B, S, D)`` — selective time-step (controls
            per-token dynamics)
          * ``gate`` shape ``(B, S, D)`` or None — optional output gate
          * ``state`` shape ``(B, D, N)`` or None — optional initial state
            (for chunked / streaming inference)
          * ``chunk_size`` — internal chunked-scan size; affects numerical
            layout, not correctness

        Returns ``y`` shape ``(B, S, D)``.

        Algorithm (per token t, channel d, state dim n):
            A_bar = exp(delta[b,t,d] * A[d,n])
            B_bar = delta[b,t,d] * B[b,t,n]
            h[t,d,n] = A_bar * h[t-1,d,n] + B_bar * x[b,t,d]
            y[t,d] = sum_n C[b,t,n] * h[t,d,n]

        Phase D3 of the execution roadmap. **Differentiable** — both
        reverse-mode (``tessera.autodiff.vjp._VJPS["selective_ssm"]``) and
        forward-mode (``tessera.autodiff.jvp._JVPS["selective_ssm"]``) rules
        are registered, so this op backprops through a tape directly. (The
        earlier "forward-only in v1" note predated the Phase D3 adjoint
        landing and no longer applies.)
        """
        for arr_name, arr in (("x", x), ("A", A), ("B", B), ("C", C), ("delta", delta)):
            if hasattr(arr, "_data"):
                pass  # `np.asarray` below handles the unwrap via __array__
        x = np.asarray(x)
        A = np.asarray(A)
        B_arr = np.asarray(B)
        C_arr = np.asarray(C)
        delta = np.asarray(delta)

        if x.ndim != 3:
            raise ValueError(f"selective_ssm: x must be (B, S, D); got {x.shape}")
        Bsz, S, D = x.shape
        if delta.shape != (Bsz, S, D):
            raise ValueError(f"selective_ssm: delta {delta.shape} != x {x.shape}")
        if B_arr.ndim != 3 or B_arr.shape[:2] != (Bsz, S):
            raise ValueError(f"selective_ssm: B must be (B, S, N); got {B_arr.shape}")
        if C_arr.shape != B_arr.shape:
            raise ValueError(
                f"selective_ssm: C shape {C_arr.shape} must match B shape {B_arr.shape}"
            )
        N = B_arr.shape[2]

        if A.ndim == 1:
            if A.shape[0] != D:
                raise ValueError(f"selective_ssm: A 1-d shape {A.shape} != (D={D},)")
            A2d = np.broadcast_to(A[:, None], (D, N))
        elif A.ndim == 2:
            if A.shape != (D, N):
                raise ValueError(f"selective_ssm: A 2-d shape {A.shape} != (D={D}, N={N})")
            A2d = A
        else:
            raise ValueError(f"selective_ssm: A must be (D,) or (D, N); got {A.shape}")

        # Initial state h: (B, D, N)
        if state is not None:
            state = np.asarray(state)
            if state.shape != (Bsz, D, N):
                raise ValueError(
                    f"selective_ssm: state shape {state.shape} must be (B, D, N)=({Bsz}, {D}, {N})"
                )
            h = state.astype(x.dtype, copy=True)
        else:
            h = np.zeros((Bsz, D, N), dtype=x.dtype)

        y = np.zeros((Bsz, S, D), dtype=x.dtype)

        # Chunked scan — purely a layout choice, doesn't change semantics.
        for chunk_start in range(0, S, max(1, int(chunk_size))):
            chunk_end = min(S, chunk_start + max(1, int(chunk_size)))
            for t in range(chunk_start, chunk_end):
                # delta_t: (B, D) ; A2d: (D, N) → A_bar: (B, D, N)
                A_bar = np.exp(delta[:, t, :, None] * A2d[None, :, :])
                # B_bar: (B, D, N) — delta * B
                B_bar = delta[:, t, :, None] * B_arr[:, t, None, :]
                # x_t: (B, D) → broadcast to (B, D, N)
                h = A_bar * h + B_bar * x[:, t, :, None]
                # y_t = sum over n of C[b,t,n] * h[b,d,n]
                y[:, t, :] = np.einsum("bdn,bn->bd", h, C_arr[:, t, :])

        if gate is not None:
            gate = np.asarray(gate)
            if gate.shape != y.shape:
                raise ValueError(
                    f"selective_ssm: gate shape {gate.shape} must match output {y.shape}"
                )
            y = y * gate

        return y

    def online_softmax_state(x, *, axis: int = -1, state=None):
        """Compute the new ``(running_max, running_sum)`` state for streaming softmax.

        Pure helper — non-differentiable on purpose. Pair with
        :func:`tessera.ops.online_softmax` for chunked decoding:

        ::

            y_a = ops.online_softmax(x_a)
            state = ops.online_softmax_state(x_a)
            y_b = ops.online_softmax(x_b, state=state)
            state = ops.online_softmax_state(x_b, state=state)
            ...
        """
        if hasattr(x, "_data"):
            x = x._data
        x = np.asarray(x)
        if state is None:
            m = x.max(axis=axis, keepdims=True)
            e = np.exp(x - m)
            return (m, e.sum(axis=axis, keepdims=True))
        prev_m, prev_s = np.asarray(state[0]), np.asarray(state[1])
        chunk_m = x.max(axis=axis, keepdims=True)
        new_m = np.maximum(prev_m, chunk_m)
        new_s = prev_s * np.exp(prev_m - new_m) + np.exp(x - new_m).sum(axis=axis, keepdims=True)
        return (new_m, new_s)

    # ─────────────────────────────────────────────────────────────────────
    # S-series sprint S2 — reductions, stability primitives, numeric helpers,
    # and comparisons. Each is a numpy-reference op exposed via tessera.ops.*
    # so autodiff/jit can pick them up. VJPs land in autodiff/vjp.py.
    # ─────────────────────────────────────────────────────────────────────

    def _unwrap(x):
        """Peel tensor wrappers down to the underlying numpy buffer.

        Peels **transitively**: a ``nn.Parameter`` wraps a ``DistributedArray``
        which wraps the ndarray, so a single ``x._data`` stops one level short
        and ``np.asarray`` then produces a 0-d *object* array. That was silent —
        `ops.stack([Parameter, Parameter])` returned a ``dtype=object`` array
        and reported success on a gradient path (MC8,
        ``docs/audit/compiler/MATRIX_CALCULUS_REVIEW.md``).

        Fails closed if the peel does not reach real numeric data, rather than
        handing back an object array for a downstream op to trip over.
        """
        seen = 0
        value = x
        while hasattr(value, "_data") and not isinstance(value, np.ndarray):
            value = value._data
            seen += 1
            if seen > _UNWRAP_DEPTH_LIMIT:
                raise TypeError(
                    f"{_UNWRAP_DIAGNOSTIC_CODE}: could not reach a numpy buffer after "
                    f"{_UNWRAP_DEPTH_LIMIT} `._data` hops from a "
                    f"{type(x).__name__}; the wrapper chain is cyclic or deeper "
                    f"than any Tessera tensor type."
                )
        arr = np.asarray(value)
        # bool/int/uint/float/complex are the dtypes a Tessera op can compute
        # on. Anything else — object (the Parameter-in-a-list symptom), strings,
        # datetimes — is not a tensor, and letting it through produces either a
        # `dtype=object` result that reports success or a raw numpy error from
        # deep inside a reduction.
        if arr.dtype.kind not in "biufc":
            detail = (
                "an object array" if arr.dtype == object
                else f"dtype {arr.dtype!s}"
            )
            raise TypeError(
                f"{_UNWRAP_DIAGNOSTIC_CODE}: unwrapping a {type(x).__name__} produced "
                f"{detail} (shape {arr.shape}), not numeric data. A Tessera op "
                f"never operates on non-numeric arrays; this means the value is "
                f"not a tensor, or its wrapper does not expose `._data`."
            )
        return arr

    def _unwrap_sequence(op_name: str, xs, *, param: str = "xs"):
        """Unwrap every element of a sequence operand, failing closed per element.

        Sequence-valued operands (``cat``/``stack``) bypass the tape's
        top-level argument conversion, so their elements arrive as whatever the
        caller passed — including ``nn.Parameter``. Unwrapping them here is what
        keeps the two paths agreeing, and naming the offending index is what
        turns numpy's ``"zero-dimensional arrays cannot be concatenated"`` into
        a diagnostic that says which argument was wrong.
        """
        # An ndarray whose leading axis enumerates the operands is a valid
        # sequence — `np.concatenate`/`np.stack` have always accepted it, and
        # the autodiff law harness produces exactly this shape when it
        # perturbs a sequence operand (`np.asarray(list_of_arrays)`). A 0-d or
        # 1-d array has no such reading: its "elements" are scalars, which
        # neither op can combine.
        if isinstance(xs, (np.ndarray, np.generic)):
            arr = np.asarray(xs)
            if arr.ndim < 2:
                raise TypeError(
                    f"{_UNWRAP_DIAGNOSTIC_CODE}: {op_name} expects a sequence of "
                    f"tensors for `{param}` — a list/tuple, or an array whose "
                    f"leading axis enumerates them. Got a {arr.ndim}-d array, "
                    f"whose elements are scalars."
                )
            items = list(arr)
        elif not hasattr(xs, "__iter__"):
            raise TypeError(
                f"{_UNWRAP_DIAGNOSTIC_CODE}: {op_name} expects a sequence of tensors for "
                f"`{param}`, got {type(xs).__name__}."
            )
        else:
            items = list(xs)
        if not items:
            raise ValueError(
                f"{_UNWRAP_DIAGNOSTIC_CODE}: {op_name} received an empty sequence for "
                f"`{param}`; there is nothing to combine."
            )
        out = []
        for i, item in enumerate(items):
            try:
                out.append(_unwrap(item))
            except TypeError as exc:
                raise TypeError(
                    f"{_UNWRAP_DIAGNOSTIC_CODE}: {op_name}(`{param}`) element {i} is not a "
                    f"tensor Tessera can operate on ({type(item).__name__}): {exc}"
                ) from exc
        return out

    # Reductions ----------------------------------------------------------
    def mean(x, axis=None, keepdims: bool = False):
        return np.mean(_unwrap(x), axis=axis, keepdims=keepdims)

    def prod(x, axis=None, keepdims: bool = False):
        return np.prod(_unwrap(x), axis=axis, keepdims=keepdims)

    def amax(x, axis=None, keepdims: bool = False):
        return np.max(_unwrap(x), axis=axis, keepdims=keepdims)

    def amin(x, axis=None, keepdims: bool = False):
        return np.min(_unwrap(x), axis=axis, keepdims=keepdims)

    def max_reduce(x, axis=None, keepdims: bool = False):
        return amax(x, axis=axis, keepdims=keepdims)

    def min_reduce(x, axis=None, keepdims: bool = False):
        return amin(x, axis=axis, keepdims=keepdims)

    def var(x, axis=None, keepdims: bool = False, ddof: int = 0):
        return np.var(_unwrap(x), axis=axis, keepdims=keepdims, ddof=ddof)

    def std(x, axis=None, keepdims: bool = False, ddof: int = 0):
        return np.std(_unwrap(x), axis=axis, keepdims=keepdims, ddof=ddof)

    def argmax(x, axis: int | None = None, keepdims: bool = False):
        return np.argmax(_unwrap(x), axis=axis, keepdims=keepdims)

    def argmin(x, axis: int | None = None, keepdims: bool = False):
        return np.argmin(_unwrap(x), axis=axis, keepdims=keepdims)

    def cumsum(x, axis: int = -1):
        return np.cumsum(_unwrap(x), axis=axis)

    def cumprod(x, axis: int = -1):
        return np.cumprod(_unwrap(x), axis=axis)

    def cummax(x, axis: int = -1):
        return np.maximum.accumulate(_unwrap(x), axis=axis)

    def cummin(x, axis: int = -1):
        return np.minimum.accumulate(_unwrap(x), axis=axis)

    # Numerical-stability primitives -------------------------------------
    def logsumexp(x, axis=None, keepdims: bool = False):
        a = _unwrap(x)
        m = np.max(a, axis=axis, keepdims=True)
        # `m` may be -inf for an all-(-inf) row; clamp to avoid nan in exp(a-m).
        m_safe = np.where(np.isfinite(m), m, np.zeros_like(m))
        out = np.log(np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)) + m_safe
        if not keepdims:
            out = np.squeeze(out, axis=axis) if axis is not None else out.reshape(())
        return out

    def log_softmax(x, axis: int = -1):
        a = _unwrap(x)
        m = np.max(a, axis=axis, keepdims=True)
        shifted = a - m
        return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))

    def log1p(x):
        return np.log1p(_unwrap(x))

    def expm1(x):
        return np.expm1(_unwrap(x))

    def softplus(x):
        # log(1 + exp(x)) computed as max(x,0) + log1p(exp(-|x|)) for stability.
        a = _unwrap(x)
        return np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))

    def sigmoid_safe(x):
        # 1/(1+exp(-x)) computed branch-wise so neither branch overflows.
        # For x >= 0: 1 / (1 + exp(-x))     (uses exp of negative arg).
        # For x <  0: exp(x) / (1 + exp(x)) (uses exp of negative arg).
        a = _unwrap(x)
        return np.where(
            a >= 0,
            1.0 / (1.0 + np.exp(-np.abs(a))),
            np.exp(-np.abs(a)) / (1.0 + np.exp(-np.abs(a))),
        )

    # Scalar math breadth -------------------------------------------------
    def sub(x, y):
        return np.subtract(_unwrap(x), _unwrap(y))

    def div(x, y):
        return np.divide(_unwrap(x), _unwrap(y))

    def floor_div(x, y):
        return np.floor_divide(_unwrap(x), _unwrap(y))

    def mod(x, y):
        return np.mod(_unwrap(x), _unwrap(y))

    def exp(x):
        return np.exp(_unwrap(x))

    def log(x):
        return np.log(_unwrap(x))

    def sqrt(x):
        return np.sqrt(_unwrap(x))

    def rsqrt(x):
        return np.reciprocal(np.sqrt(_unwrap(x)))

    def pow(x, y):
        return np.power(_unwrap(x), _unwrap(y))

    def cos(x):
        return np.cos(_unwrap(x))

    def tan(x):
        return np.tan(_unwrap(x))

    def sinh(x):
        return np.sinh(_unwrap(x))

    def cosh(x):
        return np.cosh(_unwrap(x))

    def asin(x):
        return np.arcsin(_unwrap(x))

    def acos(x):
        return np.arccos(_unwrap(x))

    def atan(x):
        return np.arctan(_unwrap(x))

    def atan2(y, x):
        return np.arctan2(_unwrap(y), _unwrap(x))

    def erf(x):
        # NumPy 2.0+ no longer guarantees np.erf; vectorize math.erf to keep
        # the reference path dependency-light.
        a = _unwrap(x)
        return np.vectorize(math.erf, otypes=[np.float64])(a).astype(a.dtype, copy=False)

    def erfc(x):
        a = _unwrap(x)
        return np.vectorize(math.erfc, otypes=[np.float64])(a).astype(a.dtype, copy=False)

    def lgamma(x):
        a = _unwrap(x)
        return np.vectorize(math.lgamma, otypes=[np.float64])(a).astype(a.dtype, copy=False)

    def _digamma_scalar(x):
        # Reflection formula handles negative non-integers; poles return nan.
        x = float(x)
        if x <= 0.0:
            if abs(x - round(x)) < 1e-12:
                return float("nan")
            return _digamma_scalar(1.0 - x) - math.pi / math.tan(math.pi * x)
        result = 0.0
        while x < 8.0:
            result -= 1.0 / x
            x += 1.0
        inv = 1.0 / x
        inv2 = inv * inv
        # Asymptotic expansion: psi(x) = log(x) - 1/(2x) - 1/(12x^2)
        # + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) ...
        return (
            result
            + math.log(x)
            - 0.5 * inv
            - inv2 / 12.0
            + inv2 * inv2 / 120.0
            - inv2 * inv2 * inv2 / 252.0
            + inv2 * inv2 * inv2 * inv2 / 240.0
        )

    def digamma(x):
        a = _unwrap(x)
        return np.vectorize(_digamma_scalar, otypes=[np.float64])(a).astype(a.dtype, copy=False)

    # Numeric helpers + comparisons --------------------------------------
    def clamp(x, min=None, max=None):
        a = _unwrap(x)
        if min is None and max is None:
            return a
        return np.clip(a, a_min=min, a_max=max)

    def where(cond, x, y):
        return np.where(_unwrap(cond), _unwrap(x), _unwrap(y))

    def absolute(x):
        return np.abs(_unwrap(x))

    def abs(x):
        return absolute(x)

    def sign(x):
        return np.sign(_unwrap(x))

    def reciprocal(x):
        return np.reciprocal(_unwrap(x))

    def floor(x):
        return np.floor(_unwrap(x))

    def ceil(x):
        return np.ceil(_unwrap(x))

    def round(x):
        return np.round(_unwrap(x))

    def trunc(x):
        return np.trunc(_unwrap(x))

    def minimum(x, y):
        # IEEE-754-2019 tie ordering (min tie -> -0.0), not np.minimum:
        # numpy's ±0 tie sign is host-ISA-dependent — see _ieee_minmax.
        from ._ieee_minmax import ieee_minimum
        return ieee_minimum(_unwrap(x), _unwrap(y))

    def maximum(x, y):
        from ._ieee_minmax import ieee_maximum
        return ieee_maximum(_unwrap(x), _unwrap(y))

    def isnan(x):
        return np.isnan(_unwrap(x))

    def isinf(x):
        return np.isinf(_unwrap(x))

    def isfinite(x):
        return np.isfinite(_unwrap(x))

    def eq(x, y):
        return np.equal(_unwrap(x), _unwrap(y))

    def ne(x, y):
        return np.not_equal(_unwrap(x), _unwrap(y))

    def lt(x, y):
        return np.less(_unwrap(x), _unwrap(y))

    def le(x, y):
        return np.less_equal(_unwrap(x), _unwrap(y))

    def gt(x, y):
        return np.greater(_unwrap(x), _unwrap(y))

    def ge(x, y):
        return np.greater_equal(_unwrap(x), _unwrap(y))

    def logical_and(x, y):
        return np.logical_and(_unwrap(x), _unwrap(y))

    def logical_or(x, y):
        return np.logical_or(_unwrap(x), _unwrap(y))

    def logical_not(x):
        return np.logical_not(_unwrap(x))

    def logical_xor(x, y):
        return np.logical_xor(_unwrap(x), _unwrap(y))

    def bitwise_and(x, y):
        return np.bitwise_and(_unwrap(x), _unwrap(y))

    def bitwise_or(x, y):
        return np.bitwise_or(_unwrap(x), _unwrap(y))

    def bitwise_xor(x, y):
        return np.bitwise_xor(_unwrap(x), _unwrap(y))

    def bitwise_not(x):
        return np.bitwise_not(_unwrap(x))

    # Tensor algebra + indexing -----------------------------------------
    def reshape(x, shape):
        return np.reshape(_unwrap(x), tuple(shape))

    def view(x, shape):
        return reshape(x, shape)

    def flatten(x, start_axis: int = 0, end_axis: int = -1):
        a = _unwrap(x)
        ndim = a.ndim
        start = start_axis if start_axis >= 0 else ndim + start_axis
        end = end_axis if end_axis >= 0 else ndim + end_axis
        if start < 0 or end >= ndim or start > end:
            raise ValueError(f"invalid flatten axes {start_axis}, {end_axis} for rank {ndim}")
        flat = int(np.prod(a.shape[start:end + 1]))
        return np.reshape(a, a.shape[:start] + (flat,) + a.shape[end + 1:])

    def squeeze(x, axis=None):
        return np.squeeze(_unwrap(x), axis=axis)

    def unsqueeze(x, axis: int):
        return np.expand_dims(_unwrap(x), axis=axis)

    def permute(x, axes):
        return np.transpose(_unwrap(x), axes=tuple(axes))

    def broadcast(x, shape):
        return np.broadcast_to(_unwrap(x), tuple(shape))

    def expand(x, shape):
        return broadcast(x, shape)

    def cat(xs, axis: int = 0):
        return np.concatenate(_unwrap_sequence("cat", xs), axis=axis)

    def stack(xs, axis: int = 0):
        return np.stack(_unwrap_sequence("stack", xs), axis=axis)

    def split(x, indices_or_sections, axis: int = 0):
        return tuple(np.array_split(_unwrap(x), indices_or_sections, axis=axis)
                     if isinstance(indices_or_sections, int)
                     else np.split(_unwrap(x), indices_or_sections, axis=axis))

    def chunk(x, chunks: int, axis: int = 0):
        return tuple(np.array_split(_unwrap(x), chunks, axis=axis))

    def pad(x, pad_width, mode: str = "constant", constant_values=0):
        a = _unwrap(x)
        # numpy's `pad` is heavily overloaded on the ``mode`` literal;
        # we accept a free-form string at this layer (validated by
        # numpy at runtime).  Cast through ``Any`` for mypy.
        np_pad: Any = np.pad
        if mode == "constant":
            return np_pad(a, pad_width, mode=mode, constant_values=constant_values)
        return np_pad(a, pad_width, mode=mode)

    def tile(x, reps):
        return np.tile(_unwrap(x), reps)

    def repeat(x, repeats, axis=None):
        return np.repeat(_unwrap(x), repeats, axis=axis)

    def roll(x, shift, axis=None):
        return np.roll(_unwrap(x), shift=shift, axis=axis)

    def flip(x, axis=None):
        return np.flip(_unwrap(x), axis=axis)

    def dynamic_slice(x, start_indices, slice_sizes):
        a = _unwrap(x)
        if len(start_indices) != a.ndim or len(slice_sizes) != a.ndim:
            raise ValueError("start_indices and slice_sizes must match input rank")
        slices = tuple(
            builtins.slice(int(start), int(start) + int(size))
            for start, size in zip(start_indices, slice_sizes)
        )
        return a[slices]

    def slice_op(x, start_indices, slice_sizes):
        return dynamic_slice(x, start_indices, slice_sizes)

    def select(x, index: int, axis: int = 0):
        return np.take(_unwrap(x), int(index), axis=axis)

    def dynamic_update_slice(x, update, start_indices):
        a = np.array(_unwrap(x), copy=True)
        u = _unwrap(update)
        if len(start_indices) != a.ndim:
            raise ValueError("start_indices must match input rank")
        slices = tuple(
            builtins.slice(int(start), int(start) + int(size))
            for start, size in zip(start_indices, u.shape)
        )
        a[slices] = u
        return a

    def take(x, indices, axis: int | None = None):
        return np.take(_unwrap(x), _unwrap(indices).astype(np.int64), axis=axis)

    def index_select(x, indices, axis: int = 0):
        return take(x, indices, axis=axis)

    def _scatter_base(x, indices, updates, *, axis: int = 0, mode: str = "set", reduce: str = "sum"):
        out = np.array(_unwrap(x), copy=True)
        idx = _unwrap(indices).astype(np.int64)
        upd = _unwrap(updates)
        ax = axis if axis >= 0 else out.ndim + axis
        out_m = np.moveaxis(out, ax, 0)
        upd_m = np.moveaxis(upd, ax, 0) if upd.ndim == out.ndim else upd
        if idx.ndim == 1:
            if mode == "set":
                out_m[idx] = upd_m
            elif reduce == "sum":
                np.add.at(out_m, idx, upd_m)
            elif reduce == "min":
                np.minimum.at(out_m, idx, upd_m)
            elif reduce == "max":
                np.maximum.at(out_m, idx, upd_m)
            else:
                raise ValueError(f"unsupported scatter_reduce reduce={reduce!r}")
        else:
            if mode == "set":
                np.put_along_axis(out, idx, upd, axis=ax)
                return out
            if reduce != "sum":
                raise ValueError("non-1D scatter_reduce only supports reduce='sum' today")
            np.add.at(out_m, idx, upd_m)
        return np.moveaxis(out_m, 0, ax)

    def scatter(x, indices, updates, axis: int = 0):
        return _scatter_base(x, indices, updates, axis=axis, mode="set")

    def scatter_add(x, indices, updates, axis: int = 0):
        return _scatter_base(x, indices, updates, axis=axis, mode="add", reduce="sum")

    def scatter_reduce(x, indices, updates, axis: int = 0, reduce: str = "sum"):
        return _scatter_base(x, indices, updates, axis=axis, mode="add", reduce=reduce)

    def index_update(x, indices, updates, axis: int = 0):
        return scatter(x, indices, updates, axis=axis)

    def nonzero(x):
        return np.nonzero(_unwrap(x))

    def count_nonzero(x, axis=None, keepdims: bool = False):
        """Count of non-zero / truthy elements along ``axis`` (LDT candidate
        cardinality). Reduction over a boolean predicate; version-independent."""
        a = np.asarray(_unwrap(x))
        return (a != 0).sum(axis=axis, keepdims=keepdims)

    def popcount(x):
        """Per-element population count (number of set bits) of an integer
        tensor — e.g. candidates-remaining for a bitmask-encoded lattice cell.
        Elementwise, shape-preserving, non-negative integers.

        Always returns the declared index width (`INDEX_DTYPE`). The two
        implementations below disagree about the result dtype --
        `np.bitwise_count` (numpy >= 2.0) returns the INPUT's width, so
        `popcount(int8)` gave uint8, while the masking fallback always produced
        int64. The *values* matched, so nothing failed; only the dtype moved,
        and it moved with whichever NumPy the host imported. That is not a
        contract, and it is why this op sat in `DELIBERATELY_UNDECLARED` under
        "pinning one would be wrong". Pinning one is the entire job.
        """
        from .compiler.op_catalog import INDEX_DTYPE

        a = np.asarray(_unwrap(x))
        index_dtype = np.dtype(INDEX_DTYPE)
        if hasattr(np, "bitwise_count"):          # numpy >= 2.0 fast path
            return np.asarray(np.bitwise_count(a)).astype(index_dtype, copy=False)
        v = a.astype(np.uint64, copy=True)        # numpy < 2.0 masking fallback
        out = np.zeros(v.shape, dtype=index_dtype)
        while np.any(v):
            out += (v & np.uint64(1)).astype(index_dtype)
            v >>= np.uint64(1)
        return out

    def masked_categorical(logits, mask, key=None, axis: int = -1):
        """Categorical decision over ``logits`` restricted to a candidate
        ``mask`` (masked-out positions get ``-inf`` so they're never chosen).
        ``key=None`` → deterministic greedy ``argmax`` (testable); a seed/key →
        a Gumbel-max sample over the surviving candidates. Returns indices
        (non-differentiable)."""
        z = np.asarray(_unwrap(logits), dtype=np.float64)
        m = np.asarray(_unwrap(mask)).astype(bool)
        masked = np.where(m, z, -np.inf)
        if key is None:
            return np.argmax(masked, axis=axis)
        seed = key if isinstance(key, (int, np.integer)) else (abs(hash(key)) % (2**32))
        rng = np.random.default_rng(int(seed))
        g = -np.log(-np.log(rng.random(size=masked.shape) + 1e-20) + 1e-20)
        return np.argmax(np.where(np.isfinite(masked), masked + g, -np.inf), axis=axis)

    def top_k(x, k: int, axis: int = -1):
        a = _unwrap(x)
        idx = np.argsort(a, axis=axis)
        idx = np.take(idx, np.arange(a.shape[axis] - k, a.shape[axis]), axis=axis)
        idx = np.flip(idx, axis=axis)
        values = np.take_along_axis(a, idx, axis=axis)
        return values, idx

    def embedding(table, ids):
        """Trainable embedding lookup ``table[ids]`` (row gather).

        A tape-traced alternative to raw numpy indexing so the embedding
        ``table`` (a Parameter) receives gradients via scatter-add (VJP in
        ``autodiff/vjp.py``). ``ids`` is an integer index tensor (any shape);
        the output appends the trailing ``embedding_dim`` axis.
        """
        tb = table
        while hasattr(tb, "_data"):
            tb = tb._data
        ix = ids
        while hasattr(ix, "_data"):
            ix = ix._data
        return np.asarray(tb)[np.asarray(ix, dtype=np.int64)]

    def top_k_routing(logits, *, k: int, axis: int = -1):
        """Differentiable hard top-k routing weights.

        Returns a full-width ``(..., E)`` tensor that is the softmax over each
        row's top-``k`` logits at those ``k`` positions and zero elsewhere — the
        gate weights for a hard top-k MoE. ``k`` is keyword-only so it stays in
        the autodiff tape's kwargs (a non-differentiable config), and the VJP
        (registered in ``autodiff/vjp.py``) routes gradient to the selected
        logits via the sparse softmax jacobian.
        """
        z = np.asarray(_unwrap(logits))
        E = z.shape[axis]
        if not (1 <= k <= E):
            raise ValueError(f"top_k_routing: k={k} out of [1, E={E}]")
        # Select top-k by descending sort (stable, deterministic tie-break).
        order = np.argsort(-z, axis=axis, kind="stable")
        topk_idx = np.take(order, np.arange(k), axis=axis)
        mask = np.zeros_like(z, dtype=bool)
        np.put_along_axis(mask, topk_idx, True, axis=axis)
        masked = np.where(mask, z, -np.inf)
        m = np.max(masked, axis=axis, keepdims=True)
        e = np.where(mask, np.exp(masked - m), 0.0)
        return (e / e.sum(axis=axis, keepdims=True)).astype(z.dtype)

    def sort(x, axis: int = -1, descending: bool = False):
        out = np.sort(_unwrap(x), axis=axis)
        return np.flip(out, axis=axis) if descending else out

    def argsort(x, axis: int = -1, descending: bool = False):
        out = np.argsort(_unwrap(x), axis=axis)
        return np.flip(out, axis=axis) if descending else out

    def _lazy_module_fn(module_name: str, fn_name: str):
        def _wrapper(*args, **kwargs):
            module = __import__(f"tessera.{module_name}", fromlist=[fn_name])
            return getattr(module, fn_name)(*args, **kwargs)
        return _wrapper

    linear_general_ref = _lazy_module_fn("nn.functional", "linear_general")
    alibi_ref = _lazy_module_fn("nn.functional", "alibi")
    ntk_rope_ref = _lazy_module_fn("nn.functional", "ntk_rope")
    multi_head_attention_ref = _lazy_module_fn("nn.functional", "multi_head_attention")
    gqa_attention_ref = _lazy_module_fn("nn.functional", "gqa_attention")
    mqa_attention_ref = _lazy_module_fn("nn.functional", "mqa_attention")
    mla_decode_ref = _lazy_module_fn("nn.functional", "mla_decode")
    group_norm_ref = _lazy_module_fn("nn.functional", "group_norm")
    instance_norm_ref = _lazy_module_fn("nn.functional", "instance_norm")
    weight_norm_ref = _lazy_module_fn("nn.functional", "weight_norm")
    fake_quantize_ref = _lazy_module_fn("quantization", "fake_quantize")

    def _training_loss_gradients(
        prediction, target, cotangent, *, kind, parameter=1.0,
        reduction="mean",
    ):
        p = np.asarray(_unwrap(prediction))
        t = np.asarray(_unwrap(target))
        dy = np.asarray(_unwrap(cotangent))
        error = p - t
        if kind == "mse":
            local = 2.0 * error
            target_local = None
        elif kind == "bce":
            sigmoid = np.where(
                p >= 0.0,
                1.0 / (1.0 + np.exp(-p)),
                np.exp(p) / (1.0 + np.exp(p)),
            )
            local = sigmoid - t
            target_local = -p
        elif kind == "mae":
            local = np.sign(error)
            target_local = None
        elif kind == "huber":
            local = np.where(
                np.abs(error) <= parameter, error,
                parameter * np.sign(error),
            )
            target_local = None
        elif kind == "smooth_l1":
            local = np.where(
                np.abs(error) < parameter, error / parameter,
                np.sign(error),
            )
            target_local = None
        else:
            raise ValueError(f"unsupported training loss kind {kind!r}")
        scale = 1.0 / p.size if reduction == "mean" else 1.0
        gradient = (local * dy * scale).astype(p.dtype)
        target_gradient = (
            target_local * dy * scale
            if target_local is not None else -gradient
        ).astype(p.dtype)
        return gradient, target_gradient

    def training_loss_sgd_ref(
        prediction, target, cotangent, param, *, kind, parameter=1.0,
        reduction="mean", lr,
    ):
        gradient, target_gradient = _training_loss_gradients(
            prediction, target, cotangent, kind=kind, parameter=parameter,
            reduction=reduction,
        )
        updated = np.asarray(_unwrap(param)) - lr * gradient
        return updated, target_gradient

    def training_loss_adamw_ref(
        prediction, target, cotangent, param, moment1, moment2, *, kind,
        parameter=1.0, reduction="mean", lr=1.0e-3, beta1=0.9,
        beta2=0.999, eps=1.0e-8, weight_decay=0.01, step=1,
    ):
        gradient, target_gradient = _training_loss_gradients(
            prediction, target, cotangent, kind=kind, parameter=parameter,
            reduction=reduction,
        )
        p = np.asarray(_unwrap(param))
        m = beta1 * np.asarray(_unwrap(moment1)) + (1.0 - beta1) * gradient
        v = (
            beta2 * np.asarray(_unwrap(moment2))
            + (1.0 - beta2) * gradient * gradient
        )
        update = (
            (m / (1.0 - beta1**step))
            / (np.sqrt(v / (1.0 - beta2**step)) + eps)
            + weight_decay * p
        )
        return p - lr * update, m, v, target_gradient

    mse_loss_ref = _lazy_module_fn("losses", "mse_loss")
    mae_loss_ref = _lazy_module_fn("losses", "mae_loss")
    huber_loss_ref = _lazy_module_fn("losses", "huber_loss")
    smooth_l1_loss_ref = _lazy_module_fn("losses", "smooth_l1_loss")
    log_cosh_loss_ref = _lazy_module_fn("losses", "log_cosh_loss")
    cross_entropy_loss_ref = _lazy_module_fn("losses", "cross_entropy_loss")
    label_smoothed_cross_entropy_ref = _lazy_module_fn(
        "losses", "label_smoothed_cross_entropy")
    binary_cross_entropy_loss_ref = _lazy_module_fn("losses", "binary_cross_entropy_loss")
    asymmetric_bce_ref = _lazy_module_fn("losses", "asymmetric_bce")
    z_loss_ref = _lazy_module_fn("losses", "z_loss")
    # Calibrated decision heads — proper scoring rules + soft calibration error.
    brier_loss_ref = _lazy_module_fn("losses", "brier_loss")
    binary_brier_loss_ref = _lazy_module_fn("losses", "binary_brier_loss")
    ordinal_logistic_loss_ref = _lazy_module_fn("losses", "ordinal_logistic_loss")
    soft_binned_ece_ref = _lazy_module_fn("calibration", "soft_binned_ece")
    load_balance_loss_ref = _lazy_module_fn("losses", "load_balance_loss")
    ddpm_noise_pred_loss_ref = _lazy_module_fn("losses", "ddpm_noise_pred_loss")
    score_matching_loss_ref = _lazy_module_fn("losses", "score_matching_loss")
    # EBM training losses (#5) — CD / PCD / ISM / DSM.
    contrastive_divergence_loss_ref = _lazy_module_fn("losses", "contrastive_divergence_loss")
    persistent_cd_loss_ref = _lazy_module_fn("losses", "persistent_cd_loss")
    implicit_score_matching_loss_ref = _lazy_module_fn("losses", "implicit_score_matching_loss")
    denoising_score_matching_loss_ref = _lazy_module_fn("losses", "denoising_score_matching_loss")
    vlb_loss_ref = _lazy_module_fn("losses", "vlb_loss")
    kl_divergence_ref = _lazy_module_fn("losses", "kl_divergence")
    js_divergence_ref = _lazy_module_fn("losses", "js_divergence")
    normalize_group_advantages_ref = _lazy_module_fn("rl", "normalize_group_advantages")
    ppo_policy_loss_ref = _lazy_module_fn("rl", "ppo_policy_loss")
    grpo_policy_loss_ref = _lazy_module_fn("rl", "grpo_policy_loss")
    cispo_policy_loss_ref = _lazy_module_fn("rl", "cispo_policy_loss")

    references = {
        "gemm": gemm,
        "matmul": matmul,
        "batched_gemm": batched_gemm,
        "es_low_rank_correction": es_low_rank_correction,
        "einsum": einsum,
        "factorized_matmul": factorized_matmul,
        "grouped_gemm": grouped_gemm,
        "moe_swiglu_block": moe_swiglu_block,
        "dequant_matmul": dequant_matmul,
        "dequant_grouped_gemm": dequant_grouped_gemm,
        "quantized_matmul": quantized_matmul,
        "tri_solve": tri_solve,
        "cholesky": cholesky,
        "cholesky_solve": cholesky_solve,
        "lu": lu,
        "qr": qr,
        "svd": svd,
        "conv2d": conv2d,
        "conv3d": conv3d,
        "layer_norm": layer_norm,
        "softmax": softmax,
        "softmax_safe": softmax_safe,
        "attn_with_stats": attn_with_stats,
        "depth_attn": depth_attn,
        "softmax_merge": softmax_merge,
        "softmax_finalize": softmax_finalize,
        "reduce": reduce,
        "sum": sum,
        "gelu": gelu,
        "tanh": tanh,
        "softcap": softcap,
        "add": add,
        "mul": mul,
        "score_combine": score_combine,
        "relu": relu,
        "sigmoid": sigmoid,
        "sin": sin,
        "silu": silu,
        "silu_mul": silu_mul,
        "arange": arange,
        "gather": gather,
        "clip": clip,
        "masked_fill": masked_fill,
        "masked_scatter": masked_scatter,
        "image_resize": image_resize,
        "interpolate": interpolate,
        "center_crop": center_crop,
        "image_normalize": image_normalize,
        "patchify": patchify,
        "factorized_pos_emb": factorized_pos_emb,
        "mrope_2d": mrope_2d,
        "pixel_unshuffle": pixel_unshuffle,
        "pixel_shuffle": pixel_shuffle,
        "cross_attention": cross_attention,
        "adam": adam,
        "transpose": transpose,
        "stop_gradient": stop_gradient,
        "cast": cast,
        "dropout": dropout,
        "qkv_projection": qkv_projection,
        "flash_attn": flash_attn,
        "linear_attn": linear_attn,
        "linear_attn_state": linear_attn_state,
        "power_attn": power_attn,
        "retention": retention,
        "attn_sliding_window": attn_sliding_window,
        # Gap 4 (2026-05-20): 2D spatial-grid local-window attention.
        "attn_local_window_2d": attn_local_window_2d,
        "attn_compressed_blocks": attn_compressed_blocks,
        "attn_top_k_blocks": attn_top_k_blocks,
        # Phase F-MoR — Mixture of Recursions primitives.
        "mor_router": mor_router,
        "mor_partition": mor_partition,
        "mor_scatter": mor_scatter,
        "moe": moe,
        "moe_dispatch": moe_dispatch,
        "moe_combine": moe_combine,
        "all_reduce": all_reduce,
        "reduce_scatter": reduce_scatter,
        "all_gather": all_gather,
        "all_to_all": all_to_all,
        "rng_uniform": rng_uniform,
        "rng_normal": rng_normal,
        "rng_philox_uniform": rng_philox_uniform,
        "rng_philox_normal": rng_philox_normal,
        "fused_epilogue": fused_epilogue,
        "fft": fft,
        "ifft": ifft,
        "rfft": rfft,
        "irfft": irfft,
        "stft": stft,
        "istft": istft,
        "spectral_filter": spectral_filter,
        "dct": dct,
        "spectral_conv": spectral_conv,
        "spmm_coo": spmm_coo,
        "spmm_csr": spmm_csr,
        "sddmm": sddmm,
        "bsmm": bsmm,
        "segment_reduce": segment_reduce,
        "rearrange": rearrange,
        "pack": pack,
        "unpack": unpack,
        "tile_view": tile_view,
        "rmsnorm": rmsnorm,
        "rmsnorm_safe": rmsnorm_safe,
        "rope": rope,
        "kv_cache_append": kv_cache_append,
        "kv_cache_update": kv_cache_update,
        "kv_cache_prune": kv_cache_prune,
        "kv_cache_read": kv_cache_read,
        "depthwise_conv1d": depthwise_conv1d,
        "depthwise_conv2d": depthwise_conv2d,
        "lstm_cell": lstm_cell,
        "lstm_state_h": lstm_state_h,
        "lstm_state_c": lstm_state_c,
        "online_softmax": online_softmax,
        "online_softmax_state": online_softmax_state,
        "quantize_kv": quantize_kv,
        "dequantize_kv": dequantize_kv,
        "quantize_fp8": quantize_fp8,
        "dequantize_fp8": dequantize_fp8,
        "quantize_fp6": quantize_fp6,
        "dequantize_fp6": dequantize_fp6,
        "quantize_fp4": quantize_fp4,
        "dequantize_fp4": dequantize_fp4,
        "quantize_nvfp4": quantize_nvfp4,
        "nvfp4_expand": nvfp4_expand,
        "dequantize_scaled": dequantize_scaled,
        "quantize_scaled": quantize_scaled,
        "nvfp4_requantize": nvfp4_requantize,
        "mxfp4_folded_storage": mxfp4_folded_storage,
        "scaled_matmul": scaled_matmul,
        "dequantize_nvfp4": dequantize_nvfp4,
        "latent_kv_compress": latent_kv_compress,
        "latent_kv_expand_k": latent_kv_expand_k,
        "latent_kv_expand_v": latent_kv_expand_v,
        "mla_decode_fused": mla_decode_fused,
        "rope_split": rope_split,
        "rope_merge": rope_merge,
        "alibi": alibi_ref,
        "ntk_rope": ntk_rope_ref,
        "multi_head_attention": multi_head_attention_ref,
        "gqa_attention": gqa_attention_ref,
        "mqa_attention": mqa_attention_ref,
        "mla_decode": mla_decode_ref,
        "fake_quantize": fake_quantize_ref,
        "selective_ssm": selective_ssm,
        # S-series sprint S2 — reductions
        "mean": mean,
        "prod": prod,
        "amax": amax,
        "amin": amin,
        "max": max_reduce,
        "min": min_reduce,
        "var": var,
        "std": std,
        "argmax": argmax,
        "argmin": argmin,
        "cumsum": cumsum,
        "cumprod": cumprod,
        "cummax": cummax,
        "cummin": cummin,
        # S2 — numerical-stability primitives
        "logsumexp": logsumexp,
        "log_softmax": log_softmax,
        "log1p": log1p,
        "expm1": expm1,
        "softplus": softplus,
        "sigmoid_safe": sigmoid_safe,
        "sub": sub,
        "div": div,
        "floor_div": floor_div,
        "mod": mod,
        "exp": exp,
        "log": log,
        "sqrt": sqrt,
        "rsqrt": rsqrt,
        "pow": pow,
        "cos": cos,
        "tan": tan,
        "sinh": sinh,
        "cosh": cosh,
        "asin": asin,
        "acos": acos,
        "atan": atan,
        "atan2": atan2,
        "erf": erf,
        "erfc": erfc,
        "lgamma": lgamma,
        "digamma": digamma,
        # S2 — numeric helpers
        "clamp": clamp,
        "where": where,
        "absolute": absolute,
        "abs": abs,
        "sign": sign,
        "reciprocal": reciprocal,
        "floor": floor,
        "ceil": ceil,
        "round": round,
        "trunc": trunc,
        "minimum": minimum,
        "maximum": maximum,
        "isnan": isnan,
        "isinf": isinf,
        "isfinite": isfinite,
        # S2 — comparisons
        "eq": eq,
        "ne": ne,
        "lt": lt,
        "le": le,
        "gt": gt,
        "ge": ge,
        # S2 — logical / bitwise
        "logical_and": logical_and,
        "logical_or": logical_or,
        "logical_not": logical_not,
        "logical_xor": logical_xor,
        "bitwise_and": bitwise_and,
        "bitwise_or": bitwise_or,
        "bitwise_xor": bitwise_xor,
        "bitwise_not": bitwise_not,
        # S2 — tensor algebra + indexing
        "reshape": reshape,
        "view": view,
        "flatten": flatten,
        "squeeze": squeeze,
        "unsqueeze": unsqueeze,
        "permute": permute,
        "broadcast": broadcast,
        "expand": expand,
        "cat": cat,
        "stack": stack,
        "split": split,
        "chunk": chunk,
        "pad": pad,
        "tile": tile,
        "repeat": repeat,
        "roll": roll,
        "flip": flip,
        "slice": slice_op,
        "select": select,
        "dynamic_slice": dynamic_slice,
        "dynamic_update_slice": dynamic_update_slice,
        "take": take,
        "index_select": index_select,
        "scatter": scatter,
        "scatter_add": scatter_add,
        "scatter_reduce": scatter_reduce,
        "index_update": index_update,
        "nonzero": nonzero,
        "count_nonzero": count_nonzero,
        "popcount": popcount,
        "masked_categorical": masked_categorical,
        "top_k": top_k,
        "sort": sort,
        "argsort": argsort,
        "linear_general": linear_general_ref,
        "sgd": sgd,
        "training.loss_sgd": training_loss_sgd_ref,
        "training.loss_adamw": training_loss_adamw_ref,
        "mse_loss": mse_loss_ref,
        "mae_loss": mae_loss_ref,
        "huber_loss": huber_loss_ref,
        "smooth_l1_loss": smooth_l1_loss_ref,
        "log_cosh_loss": log_cosh_loss_ref,
        "cross_entropy_loss": cross_entropy_loss_ref,
        "label_smoothed_cross_entropy": label_smoothed_cross_entropy_ref,
        "binary_cross_entropy_loss": binary_cross_entropy_loss_ref,
        "kl_divergence": kl_divergence_ref,
        "js_divergence": js_divergence_ref,
        "group_norm": group_norm_ref,
        "instance_norm": instance_norm_ref,
        "weight_norm": weight_norm_ref,
        "asymmetric_bce": asymmetric_bce_ref,
        "z_loss": z_loss_ref,
        "brier_loss": brier_loss_ref,
        "binary_brier_loss": binary_brier_loss_ref,
        "ordinal_logistic_loss": ordinal_logistic_loss_ref,
        "soft_binned_ece": soft_binned_ece_ref,
        "load_balance_loss": load_balance_loss_ref,
        "ddpm_noise_pred_loss": ddpm_noise_pred_loss_ref,
        "score_matching_loss": score_matching_loss_ref,
        "contrastive_divergence_loss": contrastive_divergence_loss_ref,
        "persistent_cd_loss": persistent_cd_loss_ref,
        "implicit_score_matching_loss": implicit_score_matching_loss_ref,
        "denoising_score_matching_loss": denoising_score_matching_loss_ref,
        "vlb_loss": vlb_loss_ref,
        "normalize_group_advantages": normalize_group_advantages_ref,
        "ppo_policy_loss": ppo_policy_loss_ref,
        "grpo_policy_loss": grpo_policy_loss_ref,
        "cispo_policy_loss": cispo_policy_loss_ref,
        "adamw": adamw,
        "momentum": momentum,
        "nesterov": nesterov,
        "adafactor": adafactor,
        "lion": lion,
        "adagrad": adagrad,
        "rmsprop": rmsprop,
        "adadelta": adadelta,
        "shampoo": shampoo,
        "gated_attention": gated_attention,
        "hybrid_attention": hybrid_attention,
        "deepseek_sparse_attention": deepseek_sparse_attention,
        "msa_index_scores": msa_index_scores,
        "msa_select_blocks": msa_select_blocks,
        "msa_sparse_attention": msa_sparse_attention,
        "image_preprocess": image_preprocess,
        "video_frame_sample": video_frame_sample,
        "patch_embed": patch_embed,
        "patch_merge": patch_merge,
        "media_project": media_project,
        "splice_embeddings": splice_embeddings,
        "jepa_mask_blocks_2d": jepa_mask_blocks_2d,
        "jepa_mask_tubes_3d": jepa_mask_tubes_3d,
        "jepa_gather_context": jepa_gather_context,
        "jepa_gather_targets": jepa_gather_targets,
        "jepa_stop_gradient": jepa_stop_gradient,
        "jepa_ema_update": jepa_ema_update,
        "jepa_latent_predict": jepa_latent_predict,
        "jepa_l2_loss": jepa_l2_loss,
        "memory_index_select": memory_index_select,
        "memory_index_score": memory_index_score,
        "memory_index_select_ste": memory_index_select_ste,
        "lookahead_sparse_attention": lookahead_sparse_attention,
        "lightning_attention": lightning_attention,
        "gated_deltanet": gated_deltanet,
        "kimi_delta_attention": kimi_delta_attention,
        "modified_delta_attention": modified_delta_attention,
    }
    # E3 (2026-05-20) — M7 Visual Complex Analysis numpy reference
    # surface.  All 20 M7 ops live in ``tessera.complex.*`` and have
    # closed-form numpy implementations today; wire them into the
    # ops registry so ``tessera.ops.registry.list()`` reports them
    # alongside the rest of the OP_SPECS catalog.
    from tessera import complex as _ts_complex  # noqa: E402
    m7_references = {
        "complex_mul":                _ts_complex.complex_mul,
        "complex_div":                _ts_complex.complex_div,
        "complex_exp":                _ts_complex.complex_exp,
        "complex_log":                _ts_complex.complex_log,
        "complex_sqrt":               _ts_complex.complex_sqrt,
        "complex_pow":                _ts_complex.complex_pow,
        "complex_conjugate":          _ts_complex.complex_conjugate,
        "complex_abs":                _ts_complex.complex_abs,
        "complex_arg":                _ts_complex.complex_arg,
        "mobius":                     _ts_complex.mobius,
        "mobius_from_three_points":   _ts_complex.mobius_from_three_points,
        "stereographic":              _ts_complex.stereographic,
        "cross_ratio":                _ts_complex.cross_ratio,
        "is_concyclic":               _ts_complex.is_concyclic,
        "check_cauchy_riemann":       _ts_complex.check_cauchy_riemann,
        "dz":                         _ts_complex.dz,
        "dbar":                       _ts_complex.dbar,
        "laplacian_2d":               _ts_complex.laplacian_2d,
        "conformal_jacobian":         _ts_complex.conformal_jacobian,
        "conformal_energy_on_sphere": _ts_complex.conformal_energy_on_sphere,
    }
    references.update(m7_references)
    # ``ebm_energy_quadratic`` / ``ebm_langevin_step`` were added to
    # ``OP_SPECS`` (Graph IR ODS + verifiers, 2026) but their numpy
    # references were never wired into the ops registry, leaving them in
    # the catalog yet absent from ``tessera.ops.registry.list()`` and
    # ``PYTHON_API_SPEC.md``.  Register the real EBM reference impls so
    # the OP_SPECS ⊆ registry invariant holds.
    from tessera import ebm as _ts_ebm  # noqa: E402
    references.update({
        "ebm_energy_quadratic": _ts_ebm.energy_quadratic,
        "ebm_langevin_step": _ts_ebm.langevin_step,
    })
    # Canonical GA shim: tessera.ops.clifford_* flat-coefficient wrappers over the
    # tessera.ga.* Multivector lane (which already GPU-dispatches to the cl30
    # kernels). Registering here puts them on the tessera.ops surface AND through
    # the autodiff tape (so their VJP/JVP in autodiff/{vjp,jvp}.py are honored).
    from . import _clifford_ops as _clifford_ops_mod
    references.update(_clifford_ops_mod.CLIFFORD_OPS)
    # Canonical EBM shim: tessera.ops.ebm_* flat-array wrappers over the
    # tessera.ebm.* lane (tensor-clean subset; several GPU-dispatch to dedicated
    # MSL kernels). Same unification as the clifford shim — onto tessera.ops +
    # through the tape so their VJP/JVP in autodiff/{vjp,jvp}.py are honored.
    from . import _ebm_ops as _ebm_ops_mod
    references.update(_ebm_ops_mod.EBM_OPS)
    # Differentiable routing/lookup primitives (G1/G2): registered so the
    # autodiff tape wraps them (install_op_wrappers iterates the registry) and
    # their VJPs in autodiff/vjp.py are honored — `top_k_routing` (sparse-softmax
    # hard-MoE gate) and `embedding` (trainable row lookup via scatter-add).
    references.update({
        "top_k_routing": top_k_routing,
        "embedding": embedding,
    })
    def varlen_sdpa(Q, K, V, *, cu_seqlens_q, cu_seqlens_k,
                    causal=False, scale=None):
        """Variable-length (packed-sequence) SDPA — Cosmos-3 "two-way flat
        attention" (Graph IR op ``tessera.varlen_sdpa``). Decomposes to per-block
        ``flash_attn`` over the packed streams; lazy-imported to avoid the
        ``tessera.nn.varlen → tessera.ops`` import cycle."""
        from .nn.varlen import varlen_sdpa as _impl
        return _impl(Q, K, V, cu_seqlens_q=cu_seqlens_q,
                     cu_seqlens_k=cu_seqlens_k, causal=causal, scale=scale)

    # Register varlen_sdpa as a reference op so it appears in
    # tessera.ops.registry.list() (keeps the op-catalog ↔ registry invariant in
    # test_operator_registry_foundation consistent with its OP_SPECS entry).
    references["varlen_sdpa"] = varlen_sdpa

    def spec_accept(draft, target):
        """SD1 greedy speculative-decode acceptance (Graph IR op
        ``tessera.spec_accept``). ``draft`` is P×D and ``target`` is P×(D+1)
        integer token ids; returns ``[accepted_path_idx, accepted_prefix_length,
        bonus_token]`` (i32) — the longest-accepted-prefix path (first wins ties),
        the run-length of leading ``draft[p,i] == target[p,i]`` matches, and the
        bonus ``target[path, length]``. Mirrors the ``tessera.speculative`` greedy
        reference (``_ref_spec_accept`` / ``dflash_linear_verify``)."""
        import numpy as _np
        d = _np.asarray(draft)
        t = _np.asarray(target)
        P, depth = d.shape
        bp, bl, bb = 0, -1, 0
        for p in range(P):
            length = 0
            for i in range(depth):
                if int(d[p, i]) == int(t[p, i]):
                    length += 1
                else:
                    break
            if length > bl:
                bl, bp = length, p
                bb = int(t[p, length])
        return _np.array([bp, bl, bb], dtype=_np.int32)

    # Register spec_accept so it appears in tessera.ops.registry.list() and is
    # dispatchable (keeps the OP_SPECS ↔ registry invariant; SD1).
    references["spec_accept"] = spec_accept

    def spec_accept_sample(draft, target_probs, draft_probs, accept_u, resid_u):
        """SD1-2 distribution-preserving (Leviathan) rejection-sampling acceptance
        (Graph IR op ``tessera.spec_accept_sample``). Per drafted position the
        draft token is accepted iff ``accept_u[i]*p_draft <= p_target`` (the
        division-free ``accept_u[i] <= min(1, p_target/p_draft)``); on the first
        reject a corrected token is drawn from the residual
        ``normalize(relu(target-draft))`` by CDF inversion of ``resid_u``; a fully
        accepted chain draws a bonus from ``target_probs``'s extra row. RNG is
        explicit (the uniforms are inputs). Returns ``(D+2)`` i32
        ``[accepted, t0, …, t_D]`` (``accepted+1`` valid tokens). Mirrors
        ``dflash.py:dflash_speculative_verify`` under CDF-inversion sampling."""
        import numpy as _np
        d = _np.asarray(draft).reshape(-1)
        tp = _np.asarray(target_probs, dtype=_np.float64)
        dp = _np.asarray(draft_probs, dtype=_np.float64)
        au = _np.asarray(accept_u, dtype=_np.float64).reshape(-1)
        ru = float(_np.asarray(resid_u).reshape(-1)[0])
        D = d.shape[0]

        def _cdf(u, w):
            s = float(w.sum())
            if s <= 0.0:
                return int(_np.argmax(w))
            tgt, cum = u * s, 0.0
            for k in range(len(w)):
                cum += float(w[k])
                if cum > tgt:
                    return k
            return len(w) - 1

        out = _np.zeros(D + 2, dtype=_np.int32)
        accepted, done = 0, False
        for i in range(D):
            tok = int(d[i])
            pd, pt = float(dp[i, tok]), float(tp[i, tok])
            if pd > 0.0 and au[i] * pd <= pt:
                out[1 + i] = tok
                accepted += 1
            else:
                out[1 + i] = _cdf(ru, _np.maximum(tp[i] - dp[i], 0.0))
                done = True
                break
        if not done:
            out[1 + D] = _cdf(ru, tp[D])
        out[0] = accepted
        return out

    references["spec_accept_sample"] = spec_accept_sample

    def cache_commit(cache, accepted_length):
        """SD1-3 speculative-decode commit (Graph IR op ``tessera.cache.commit``):
        advance a cache handle's cursor to keep ``accepted_length`` tokens — the
        accepted prefix stays, the rejected draft tail is dropped. A typed state
        effect at the IR level (no hidden Python mutation). Returns the handle for
        chaining. Supports both handle families:

          * KV (``KVCacheHandle``, has ``current_seq``) → ``advance_kv`` trims to
            keep the first ``accepted_length`` tokens;
          * SSM (``SSMStateHandle``, has ``count``/``rollback``) → rewinds the ring
            buffer to keep the first ``accepted_length`` replay tokens
            (``rollback(count - accepted_length)``), the SSM analogue of the trim.
        """
        n = int(accepted_length)
        if hasattr(cache, "current_seq"):          # KVCacheHandle
            from .speculative import advance_kv
            return advance_kv(cache, n)
        if hasattr(cache, "count") and hasattr(cache, "rollback"):  # SSMStateHandle
            return cache.rollback(max(0, int(cache.count) - n))
        raise TypeError(
            "cache_commit needs a KV (current_seq) or SSM (count/rollback) handle")

    def cache_rollback(cache, num_rejected):
        """SD1-3 speculative-decode rollback (Graph IR op
        ``tessera.cache.rollback``): rewind a cache handle's cursor over the last
        ``num_rejected`` draft tokens — ``SSMStateHandle.rollback`` (ring-buffer
        cursor rewind, the SSM speculative undo) or ``KVCacheHandle.trim`` (KV).
        A typed state effect at the IR level. Returns the handle for chaining."""
        n = int(num_rejected)
        if hasattr(cache, "rollback"):
            return cache.rollback(n)
        if hasattr(cache, "trim"):
            return cache.trim(n)
        raise TypeError(
            "cache_rollback needs a handle with .rollback (SSM) or .trim (KV)")

    references["cache_commit"] = cache_commit
    references["cache_rollback"] = cache_rollback

    def spec_accept_tree_sample(target_log_probs, draft_log_probs, accept_u):
        """SD1 tree (multi-path) Leviathan rejection acceptance (Graph IR op
        ``tessera.spec_accept_tree_sample``) — the device form of
        ``tessera.speculative.batch_verify``. Over P paths each D deep, accept the
        draft token at ``(p, i)`` iff ``accept_u[p,i] <= exp(target_log_probs[p,i]
        - draft_log_probs[p,i])``; each path's accepted prefix is the leading run
        of accepts; returns ``[accepted_path_idx, accepted_prefix_length]`` for the
        longest-prefix path (first wins ties). RNG is explicit (``accept_u``)."""
        import numpy as _np
        tlp = _np.asarray(target_log_probs, dtype=_np.float32)
        dlp = _np.asarray(draft_log_probs, dtype=_np.float32)
        au = _np.asarray(accept_u, dtype=_np.float32)
        accept = au <= _np.exp(tlp - dlp)
        P = tlp.shape[0]
        best_p, best_len = 0, -1
        for p in range(P):
            length = 0
            for ok in accept[p]:
                if bool(ok):
                    length += 1
                else:
                    break
            if length > best_len:
                best_len, best_p = length, p
        return _np.array([best_p, best_len], dtype=_np.int32)

    references["spec_accept_tree_sample"] = spec_accept_tree_sample

    def target_verify(tokens, logits):
        """SD1-4 speculative-decode target verification I/O contract (Graph IR op
        ``tessera.target_verify``). Given the verified-position context ``tokens``
        (current committed token + the D draft tokens; ``S = D+1`` positions) and
        the (composed, external) target model's raw ``logits`` at those positions
        (``S × V``), returns the contract-shaped per-position target
        **probabilities** ``S × V`` (a ``softmax`` over the vocab) — exactly the
        ``target_probs`` operand ``spec_accept_sample`` consumes (its accept ratio
        and residual read probabilities, not log-probs). Callers that want
        log-probs (``spec_accept_tree_sample`` / ``batch_verify``) take ``log`` of
        the result. A composed model call, not a fused kernel; the op pins the
        (S × V) batching contract."""
        import numpy as _np
        lg = _np.asarray(logits, dtype=_np.float64)
        if lg.ndim != 2:
            raise ValueError("logits must be S x V")
        if _np.asarray(tokens).reshape(-1).shape[0] != lg.shape[0]:
            raise ValueError("tokens length must equal logits rows (S)")
        e = _np.exp(lg - lg.max(axis=-1, keepdims=True))
        return (e / e.sum(axis=-1, keepdims=True)).astype(_np.float32)

    references["target_verify"] = target_verify

    for op_name, fn in references.items():
        _register_reference(op_name, fn, backend="numpy")
        _register_lowering(op_name, lambda *args, _op=op_name, **kwargs: {"op": _op, "status": "artifact_only"}, backend="graph_ir")

    _ns = types.SimpleNamespace(
        varlen_sdpa=varlen_sdpa,
        spec_accept=spec_accept,
        spec_accept_sample=spec_accept_sample,
        cache_commit=cache_commit,
        cache_rollback=cache_rollback,
        spec_accept_tree_sample=spec_accept_tree_sample,
        target_verify=target_verify,
        paged_attention=paged_attention,
        clifford_geometric_product=_clifford_ops_mod.clifford_geometric_product,
        clifford_wedge=_clifford_ops_mod.clifford_wedge,
        clifford_left_contraction=_clifford_ops_mod.clifford_left_contraction,
        clifford_inner=_clifford_ops_mod.clifford_inner,
        clifford_rotor_sandwich=_clifford_ops_mod.clifford_rotor_sandwich,
        clifford_reverse=_clifford_ops_mod.clifford_reverse,
        clifford_grade_involution=_clifford_ops_mod.clifford_grade_involution,
        clifford_conjugate=_clifford_ops_mod.clifford_conjugate,
        clifford_grade_projection=_clifford_ops_mod.clifford_grade_projection,
        clifford_hodge_star=_clifford_ops_mod.clifford_hodge_star,
        clifford_ext_deriv=_clifford_ops_mod.clifford_ext_deriv,
        clifford_vec_deriv=_clifford_ops_mod.clifford_vec_deriv,
        clifford_codiff=_clifford_ops_mod.clifford_codiff,
        clifford_exp=_clifford_ops_mod.clifford_exp,
        clifford_log=_clifford_ops_mod.clifford_log,
        clifford_norm=_clifford_ops_mod.clifford_norm,
        clifford_norm_squared=_clifford_ops_mod.clifford_norm_squared,
        ebm_energy_quadratic=_ebm_ops_mod.ebm_energy_quadratic,
        ebm_self_verify=_ebm_ops_mod.ebm_self_verify,
        ebm_refinement=_ebm_ops_mod.ebm_refinement,
        ebm_inner_step=_ebm_ops_mod.ebm_inner_step,
        ebm_langevin_step_philox=_ebm_ops_mod.ebm_langevin_step_philox,
        registry=_ops_registry,
        register_reference=_register_reference,
        register_lowering=_register_lowering,
        register_runtime_kernel=_register_runtime_kernel,
        gemm=gemm,
        matmul=matmul,
        batched_gemm=batched_gemm,
        es_low_rank_correction=es_low_rank_correction,
        einsum=einsum,
        factorized_matmul=factorized_matmul,
        grouped_gemm=grouped_gemm,
        moe_swiglu_block=moe_swiglu_block,
        dequant_matmul=dequant_matmul,
        dequant_grouped_gemm=dequant_grouped_gemm,
        quantized_matmul=quantized_matmul,
        tri_solve=tri_solve,
        cholesky=cholesky,
        cholesky_solve=cholesky_solve,
        lu=lu,
        qr=qr,
        svd=svd,
        layer_norm=layer_norm,
        softmax=softmax,
        softmax_safe=softmax_safe,
        attn_with_stats=attn_with_stats,
        depth_attn=depth_attn,
        softmax_merge=softmax_merge,
        softmax_finalize=softmax_finalize,
        reduce=reduce,
        sum=sum,
        sigmoid=sigmoid,
        gelu=gelu,
        tanh=tanh,
        softcap=softcap,
        add=add,
        mul=mul,
        score_combine=score_combine,
        relu=relu,
        silu=silu,
        silu_mul=silu_mul,
        swiglu=swiglu,
        arange=arange,
        gather=gather,
        clip=clip,
        masked_fill=masked_fill,
        masked_scatter=masked_scatter,
        image_resize=image_resize,
        interpolate=interpolate,
        center_crop=center_crop,
        image_normalize=image_normalize,
        patchify=patchify,
        factorized_pos_emb=factorized_pos_emb,
        mrope_2d=mrope_2d,
        pixel_unshuffle=pixel_unshuffle,
        pixel_shuffle=pixel_shuffle,
        cross_attention=cross_attention,
        perceiver_resampler=perceiver_resampler,
        rmsnorm=rmsnorm,
        rmsnorm_safe=rmsnorm_safe,
        sin=sin,
        adam=adam,
        adamw=adamw,
        momentum=momentum,
        nesterov=nesterov,
        adafactor=adafactor,
        lion=lion,
        adagrad=adagrad,
        rmsprop=rmsprop,
        adadelta=adadelta,
        shampoo=shampoo,
        transpose=transpose,
        stop_gradient=stop_gradient,
        cast=cast,
        dropout=dropout,
        conv2d=conv2d,
        conv3d=conv3d,
        qkv_projection=qkv_projection,
        flash_attn=flash_attn,
        linear_attn=linear_attn,
        linear_attn_state=linear_attn_state,
        power_attn=power_attn,
        retention=retention,
        gated_attention=gated_attention,
        hybrid_attention=hybrid_attention,
        deepseek_sparse_attention=deepseek_sparse_attention,
        msa_index_scores=msa_index_scores,
        msa_select_blocks=msa_select_blocks,
        msa_sparse_attention=msa_sparse_attention,
        image_preprocess=image_preprocess,
        video_frame_sample=video_frame_sample,
        patch_embed=patch_embed,
        patch_merge=patch_merge,
        media_project=media_project,
        splice_embeddings=splice_embeddings,
        jepa_mask_blocks_2d=jepa_mask_blocks_2d,
        jepa_mask_tubes_3d=jepa_mask_tubes_3d,
        jepa_gather_context=jepa_gather_context,
        jepa_gather_targets=jepa_gather_targets,
        jepa_stop_gradient=jepa_stop_gradient,
        jepa_ema_update=jepa_ema_update,
        jepa_latent_predict=jepa_latent_predict,
        jepa_l2_loss=jepa_l2_loss,
        memory_index_select=memory_index_select,
        memory_index_score=memory_index_score,
        memory_index_select_ste=memory_index_select_ste,
        lookahead_sparse_attention=lookahead_sparse_attention,
        lightning_attention=lightning_attention,
        gated_deltanet=gated_deltanet,
        kimi_delta_attention=kimi_delta_attention,
        modified_delta_attention=modified_delta_attention,
        attn_sliding_window=attn_sliding_window,
        attn_local_window_2d=attn_local_window_2d,
        attn_compressed_blocks=attn_compressed_blocks,
        attn_top_k_blocks=attn_top_k_blocks,
        compress_blocks=compress_blocks,
        mor_router=mor_router,
        mor_partition=mor_partition,
        mor_scatter=mor_scatter,
        moe=moe,
        moe_dispatch=moe_dispatch,
        moe_combine=moe_combine,
        all_reduce=all_reduce,
        reduce_scatter=reduce_scatter,
        all_gather=all_gather,
        all_to_all=all_to_all,
        rng_uniform=rng_uniform,
        rng_normal=rng_normal,
        rng_philox_uniform=rng_philox_uniform,
        rng_philox_normal=rng_philox_normal,
        fused_epilogue=fused_epilogue,
        fft=fft,
        ifft=ifft,
        rfft=rfft,
        irfft=irfft,
        stft=stft,
        istft=istft,
        spectral_filter=spectral_filter,
        dct=dct,
        spectral_conv=spectral_conv,
        spmm_coo=spmm_coo,
        spmm_csr=spmm_csr,
        sddmm=sddmm,
        bsmm=bsmm,
        segment_reduce=segment_reduce,
        rearrange=rearrange,
        pack=pack,
        unpack=unpack,
        tile_view=tile_view,
        rope=rope,
        ReferenceKVCache=ReferenceKVCache,
        kv_cache_append=kv_cache_append,
        kv_cache_update=kv_cache_update,
        kv_cache_prune=kv_cache_prune,
        kv_cache_read=kv_cache_read,
        depthwise_conv1d=depthwise_conv1d,
        depthwise_conv2d=depthwise_conv2d,
        lstm_cell=lstm_cell,
        lstm_state_h=lstm_state_h,
        lstm_state_c=lstm_state_c,
        online_softmax=online_softmax,
        online_softmax_state=online_softmax_state,
        quantize_kv=quantize_kv,
        dequantize_kv=dequantize_kv,
        quantize_fp8=quantize_fp8,
        dequantize_fp8=dequantize_fp8,
        quantize_fp6=quantize_fp6,
        dequantize_fp6=dequantize_fp6,
        quantize_fp4=quantize_fp4,
        dequantize_fp4=dequantize_fp4,
        quantize_nvfp4=quantize_nvfp4,
        nvfp4_expand=nvfp4_expand,
        dequantize_scaled=dequantize_scaled,
        quantize_scaled=quantize_scaled,
        nvfp4_requantize=nvfp4_requantize,
        mxfp4_folded_storage=mxfp4_folded_storage,
        scaled_matmul=scaled_matmul,
        dequantize_nvfp4=dequantize_nvfp4,
        latent_kv_compress=latent_kv_compress,
        latent_kv_expand_k=latent_kv_expand_k,
        latent_kv_expand_v=latent_kv_expand_v,
        mla_decode_fused=mla_decode_fused,
        rope_split=rope_split,
        rope_merge=rope_merge,
        alibi=alibi_ref,
        ntk_rope=ntk_rope_ref,
        multi_head_attention=multi_head_attention_ref,
        gqa_attention=gqa_attention_ref,
        mqa_attention=mqa_attention_ref,
        mla_decode=mla_decode_ref,
        fake_quantize=fake_quantize_ref,
        selective_ssm=selective_ssm,
        # S-series sprint S2 — reductions, stability, numeric helpers,
        # comparisons. See `_make_ops_namespace`'s S2 block for definitions.
        mean=mean,
        prod=prod,
        amax=amax,
        amin=amin,
        max=max_reduce,
        min=min_reduce,
        var=var,
        std=std,
        argmax=argmax,
        argmin=argmin,
        cumsum=cumsum,
        cumprod=cumprod,
        cummax=cummax,
        cummin=cummin,
        logsumexp=logsumexp,
        log_softmax=log_softmax,
        log1p=log1p,
        expm1=expm1,
        softplus=softplus,
        sigmoid_safe=sigmoid_safe,
        sub=sub,
        div=div,
        floor_div=floor_div,
        mod=mod,
        exp=exp,
        log=log,
        sqrt=sqrt,
        rsqrt=rsqrt,
        pow=pow,
        cos=cos,
        tan=tan,
        sinh=sinh,
        cosh=cosh,
        asin=asin,
        acos=acos,
        atan=atan,
        atan2=atan2,
        erf=erf,
        erfc=erfc,
        lgamma=lgamma,
        digamma=digamma,
        clamp=clamp,
        where=where,
        absolute=absolute,
        abs=abs,
        sign=sign,
        reciprocal=reciprocal,
        floor=floor,
        ceil=ceil,
        round=round,
        trunc=trunc,
        minimum=minimum,
        maximum=maximum,
        isnan=isnan,
        isinf=isinf,
        isfinite=isfinite,
        eq=eq,
        ne=ne,
        lt=lt,
        le=le,
        gt=gt,
        ge=ge,
        logical_and=logical_and,
        logical_or=logical_or,
        logical_not=logical_not,
        logical_xor=logical_xor,
        bitwise_and=bitwise_and,
        bitwise_or=bitwise_or,
        bitwise_xor=bitwise_xor,
        bitwise_not=bitwise_not,
        reshape=reshape,
        view=view,
        flatten=flatten,
        squeeze=squeeze,
        unsqueeze=unsqueeze,
        permute=permute,
        broadcast=broadcast,
        expand=expand,
        cat=cat,
        stack=stack,
        split=split,
        chunk=chunk,
        pad=pad,
        tile=tile,
        repeat=repeat,
        roll=roll,
        flip=flip,
        slice=slice_op,
        select=select,
        dynamic_slice=dynamic_slice,
        dynamic_update_slice=dynamic_update_slice,
        take=take,
        index_select=index_select,
        scatter=scatter,
        scatter_add=scatter_add,
        scatter_reduce=scatter_reduce,
        index_update=index_update,
        nonzero=nonzero,
        count_nonzero=count_nonzero,
        popcount=popcount,
        masked_categorical=masked_categorical,
        top_k=top_k,
        top_k_routing=top_k_routing,
        embedding=embedding,
        sort=sort,
        argsort=argsort,
        linear_general=linear_general_ref,
        sgd=sgd,
        mse_loss=mse_loss_ref,
        mae_loss=mae_loss_ref,
        huber_loss=huber_loss_ref,
        smooth_l1_loss=smooth_l1_loss_ref,
        log_cosh_loss=log_cosh_loss_ref,
        cross_entropy_loss=cross_entropy_loss_ref,
        label_smoothed_cross_entropy=label_smoothed_cross_entropy_ref,
        binary_cross_entropy_loss=binary_cross_entropy_loss_ref,
        kl_divergence=kl_divergence_ref,
        js_divergence=js_divergence_ref,
        group_norm=group_norm_ref,
        instance_norm=instance_norm_ref,
        weight_norm=weight_norm_ref,
        asymmetric_bce=asymmetric_bce_ref,
        z_loss=z_loss_ref,
        brier_loss=brier_loss_ref,
        binary_brier_loss=binary_brier_loss_ref,
        ordinal_logistic_loss=ordinal_logistic_loss_ref,
        soft_binned_ece=soft_binned_ece_ref,
        load_balance_loss=load_balance_loss_ref,
        ddpm_noise_pred_loss=ddpm_noise_pred_loss_ref,
        score_matching_loss=score_matching_loss_ref,
        contrastive_divergence_loss=contrastive_divergence_loss_ref,
        persistent_cd_loss=persistent_cd_loss_ref,
        implicit_score_matching_loss=implicit_score_matching_loss_ref,
        denoising_score_matching_loss=denoising_score_matching_loss_ref,
        vlb_loss=vlb_loss_ref,
        normalize_group_advantages=normalize_group_advantages_ref,
        ppo_policy_loss=ppo_policy_loss_ref,
        grpo_policy_loss=grpo_policy_loss_ref,
        cispo_policy_loss=cispo_policy_loss_ref,
    )

    # ── W2.2 — the complex family reaches `tessera.ops` ───────────────────
    #
    # These 16 ops are in the op catalog, several already have Apple GPU MSL
    # kernels and per-target capability entries, and none of them had a
    # `tessera.ops` entry point -- so no `@jit` body could emit any of them.
    # Measured 2026-08-03: 19 of the 24 catalog ops with no ops entry were this
    # family, making it the single largest reachability gap in the compiler.
    #
    # Bound lazily by name from `tessera.complex` rather than imported at
    # module scope: `tessera/__init__` builds this namespace during package
    # init, and `tessera.complex` imports back from `tessera`, so an eager
    # import is a cycle. A missing name is skipped rather than raising -- the
    # catalog is the contract, and `test_ops_reachability.py` is what fails if
    # one goes absent.
    def _bind_complex_family(namespace) -> None:
        import importlib

        try:
            mod = importlib.import_module("tessera.complex")
        except Exception:  # pragma: no cover - complex surface unavailable
            return
        for name in (
            "complex_abs", "complex_arg", "complex_conjugate", "complex_div",
            "complex_exp", "complex_log", "complex_mul", "complex_pow",
            "complex_sqrt", "cross_ratio", "is_concyclic", "mobius",
            "mobius_from_three_points", "stereographic", "laplacian_2d",
            "conformal_energy_on_sphere",
        ):
            fn = getattr(mod, name, None)
            if fn is not None and not hasattr(namespace, name):
                setattr(namespace, name, fn)

    _bind_complex_family(_ns)

    # Three more catalog ops that existed but had no ops entry point.
    # `nesterov` lives on `tessera.optim` beside `sgd`/`momentum`, which ARE
    # bound here -- it was simply missed. The two fused loss+optimizer steps
    # were registered only in the runtime reference table below, so the catalog
    # named a Graph IR op the frontend could not reach.
    #
    # `training.loss_*` are DOTTED names, matching how the catalog spells them;
    # bound with setattr and read with getattr, as the catalog itself does.
    try:
        from .optim import nesterov as _nesterov_ref

        if not hasattr(_ns, "nesterov"):
            _ns.nesterov = _nesterov_ref
    except Exception:  # pragma: no cover - optim surface unavailable
        pass
    for _dotted, _fn in (("training.loss_sgd", training_loss_sgd_ref),
                         ("training.loss_adamw", training_loss_adamw_ref)):
        if getattr(_ns, _dotted, None) is None:
            setattr(_ns, _dotted, _fn)

    return _ns


ops = _make_ops_namespace()


def _enforce_storage_dtype_preservation(namespace) -> None:
    """Compute at a safe precision, store at the operand's dtype (#15a).

    This started as a post-hoc cast of the RESULT, which made the dtype right
    while leaving the VALUE wrong -- `rmsnorm_safe` at fp16 still returned 0.0
    (sum(x**2) overflowed to inf inside the op, then x/inf underflowed), and a
    dtype-only gate happily passed it. Masking the symptom is worse than the
    original bug, because it looks fixed.

    So the wrapper now does what mixed precision actually means:

        upcast reduced-precision float inputs -> compute at f32 -> store back

    That is Decision #15a directly: accumulation width is `numeric_policy`,
    storage dtype belongs to the tensor. It genuinely repairs the numerics --
    sum(x**2) no longer overflows, because it never happens at fp16 -- rather
    than relabeling a wrong answer.

    Only fp16/bf16 are promoted. f32 and f64 are left alone: they are already
    at or above the compute width, and f64 is the oracle path.
    """
    import functools

    import numpy as _np

    try:
        from .compiler.op_catalog import _SPECS, shape_rule_for
    except Exception:  # pragma: no cover - catalog unavailable during bootstrap
        return

    from .compiler.op_catalog import dtype_source_index

    # Rules whose contract includes "the result carries an operand's storage
    # dtype". Which operand is per-rule, not always the first -- see
    # `dtype_source_index`; assuming operand 0 silently converted a bf16
    # candidate tensor to f32 for ebm_self_verify.
    preserving = {
        "attention_value_width",
        "same_as_first",
        "reduce_all",
        "reduce_trailing",
        "select_from_second",
        # W1.4 wave 2. Every rule here derives its result dtype from an
        # operand, so each op belongs under the storage contract -- and
        # classifying an op is what puts it there. Several were measured
        # widening f32 -> f64 (`msa_index_scores`, `memory_index_score`,
        # `memory_index_select_ste`, `retention`) purely because nothing was
        # enforcing the contract on an unclassified op.
        "matmul_trailing",
        "same_as_second",
        "conv_spatial",
        "index_along_axis",
        "drop_axis",
        "insert_axis",
        "from_slice_sizes",
        "pad",
        "scores_per_block",
        "layout_permute",
        "split_equal",
        "split_halves",
        "qkv_projection",
        "top_k",
        "state_matrix",
        "moe_dispatch",
    }
    targets = {
        spec.public_name: dtype_source_index(spec.graph_name)
        for spec in _SPECS
        if shape_rule_for(spec.graph_name) in preserving
    }

    def _is_float_storage(dtype) -> bool:
        """Float test that works for bf16 and the fp8 types.

        The standard idioms silently exclude them: `dtype.kind == "f"` reports
        'V' for bf16, and `np.issubdtype(dt, np.floating)` is False. Both are
        common in NumPy-shaped code and both skip exactly the dtypes an
        accelerator pipeline runs in.
        """
        if dtype is None:
            return False
        if dtype.kind == "f":
            return True
        try:
            import ml_dtypes as _ml

            _ml.finfo(dtype)
            return True
        except Exception:
            return False

    def _is_reduced(dtype) -> bool:
        """fp16 / bf16 / fp8 — narrower than the f32 compute width."""
        if not _is_float_storage(dtype):
            return False
        return dtype.itemsize < 4

    def _storage_dtype(value):
        data = getattr(value, "_data", value)
        dtype = getattr(data, "dtype", None)
        if not _is_float_storage(dtype):
            return None
        return dtype

    def _is_integer_storage(value) -> bool:
        data = getattr(value, "_data", value)
        dtype = getattr(data, "dtype", None)
        return dtype is not None and dtype.kind in ("i", "u")

    _COMPUTE = _np.float32

    def _promote(value):
        """Reduced-precision float arrays compute at f32; everything else is
        passed through untouched (ints, bools, scalars, non-arrays)."""
        data = getattr(value, "_data", value)
        if isinstance(data, (_np.ndarray, _np.generic)) and _is_reduced(
            getattr(data, "dtype", None)
        ):
            return _np.asarray(data).astype(_COMPUTE, copy=False)
        return value

    def _wrap(fn, dtype_source: int = 0):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            source = args[dtype_source] if len(args) > dtype_source else (
                args[0] if args else None
            )
            want = _storage_dtype(source) if source is not None else None
            if want is None:
                out = fn(*args, **kwargs)
                # INTEGER input to a float-producing op. NumPy picks the result
                # float width from the INTEGER's width -- int8 -> f16,
                # int16 -> f32, int32/int64 -> f64 -- so `cos` returns four
                # different precisions for the same mathematics depending only
                # on how the input was stored. That is NumPy's promotion table
                # leaking into Tessera's type system; a compiler targeting
                # accelerators cannot let storage width of an index-like input
                # choose the compute precision of a transcendental.
                #
                # The declared answer is the compute dtype (Decision #15a), not
                # a derived one. f64 is the oracle path and is 1/64 rate on the
                # GPUs this targets; f16-from-int8 is worse still, silently
                # capping a transcendental at 6.55e4.
                if (
                    source is not None
                    and _is_integer_storage(source)
                    and isinstance(out, (_np.ndarray, _np.generic))
                    and _is_float_storage(out.dtype)
                    and out.dtype != _COMPUTE
                ):
                    return _np.asarray(out).astype(_COMPUTE, copy=False)
                return out

            # Two SEPARATE decisions. Conflating them left f32 broken: an early
            # return for non-reduced inputs skipped the store-back, so ops that
            # widen to f64 kept doing it for f32 callers -- and f32 is very much
            # a production dtype, not just an oracle.
            #
            #   1. PROMOTE inputs only when they are narrower than the compute
            #      width, so the op's internals never run at fp16/bf16.
            #   2. STORE BACK whenever the result widened, regardless of the
            #      input's width.
            explicit_norm_policy = (
                fn.__name__ == "rmsnorm" and kwargs.get("numeric_policy") is not None
            )
            if _is_reduced(want) and not explicit_norm_policy:
                out = fn(
                    *[_promote(a) for a in args],
                    **{k: _promote(v) for k, v in kwargs.items()},
                )
            else:
                out = fn(*args, **kwargs)

            requested_output = kwargs.get("output_dtype")
            if requested_output is not None:
                output_types: dict[str, Any] = {"fp16": _np.float16, "fp32": _np.float32}
                if str(requested_output).lower() == "bf16":
                    import ml_dtypes
                    output_types["bf16"] = ml_dtypes.bfloat16
                try:
                    requested_type = output_types[str(requested_output).lower()]
                except KeyError as exc:
                    raise ValueError("matmul output_dtype must be fp16, bf16 or fp32") from exc
                return _np.asarray(out).astype(requested_type, copy=False)

            # Multi-result ops store back the PRIMARY tensor only. `out[0]` is
            # the value carrying the operand's storage dtype; the rest is
            # auxiliary state with its own declared width -- `gated_deltanet`'s
            # recurrent state and an optimizer's moments are f32 master state
            # on purpose, and dragging them down to bf16/fp16 storage would
            # undo the very mixed-precision contract this wrapper enforces.
            #
            # Getting here mattered: promoting the inputs while being unable to
            # store back through a tuple silently widened the primary result to
            # f32, so declaring a multi-result op storage-preserving made its
            # dtype WORSE than leaving it unclassified.
            if isinstance(out, tuple) and out:
                first = out[0]
                if (isinstance(first, (_np.ndarray, _np.generic))
                        and _is_float_storage(first.dtype)
                        and first.dtype != want):
                    return (_np.asarray(first).astype(want, copy=False),
                            *out[1:])
                return out
            if not isinstance(out, (_np.ndarray, _np.generic)):
                return out
            if _is_float_storage(out.dtype) and out.dtype != want:
                return _np.asarray(out).astype(want, copy=False)
            return out

        return wrapped

    for name, dtype_source in sorted(targets.items()):
        fn = getattr(namespace, name, None)
        if callable(fn):
            setattr(namespace, name, _wrap(fn, dtype_source))


# Phase 2.1c (2026-06-01) — apple_gpu trace-capture interceptor. Backward
# compatible: with no @auto_batch trace active the wrappers call straight
# through to the numpy reference. Inside @auto_batch, calls carrying the
# encode-required kwargs (gamma, rows, cols, …) route to apple_gpu_ops.*.
#
# THIS INSTALL IS LOAD-BEARING AND WAS ACCIDENTALLY DELETED (PR #492 review).
# A refactor of `_enforce_storage_dtype_preservation` replaced a region that
# spanned this call, so the eight canonical intercepted ops silently reverted
# to the numpy reference: `ops.rmsnorm(..., rows=..., cols=...)` then rejects
# the trace-only kwargs and never returns the TraceRef the Apple encode path
# requires. Nothing else in the repo installs it. Guarded by
# tests/unit/test_apple_interception_installed.py.
from . import apple_gpu_ops_interception as _agpu_intercept

_agpu_intercept.install_apple_gpu_interception(ops)

# Enforce dtype LAST so it wraps outermost: the interceptor rebinds rmsnorm /
# layer_norm / softmax / gelu / bmm, and enforcing first would leave those
# unprotected. The outer wrapper is a no-op for trace calls -- a TraceRef has
# no `.dtype`, so `_storage_dtype` returns None and the call passes straight
# through to the interceptor untouched.
_enforce_storage_dtype_preservation(ops)

# Common op aliases kept at the top level for older advanced examples. The
# canonical compiler-visible spelling remains ``tessera.ops.<name>``.
arange = ops.arange
gather = ops.gather
clip = ops.clip
einsum = ops.einsum
masked_fill = ops.masked_fill

# nn module depends on `ops`, so import after the ops namespace is built.
from . import nn  # noqa: E402
from . import aot  # noqa: E402
from . import custom  # noqa: E402
from . import relaxation  # noqa: E402,F401  registers sparsemax/entmax15/soft_top_k/… ops (T1)
from . import game  # noqa: E402,F401  registers game_* coalition-lattice ops (G1)
from . import solvers_ops  # noqa: E402,F401  registers tridiagonal_solve (P2 tranche)
from . import linalg_ops  # noqa: E402,F401  registers the MC1 matrix-function family
from . import metric  # noqa: E402,F401  MC3 metric/tangent protocol for grad(metric=)
from . import data  # noqa: E402
from . import losses  # noqa: E402
from . import memory  # noqa: E402
from . import optim  # noqa: E402
optimizers = types.SimpleNamespace(
    Adam=optim.Adam,
    AdamW=optim.AdamW,
)
from . import rng  # noqa: E402
from . import quantization  # noqa: E402
from . import rl  # noqa: E402
from .quantization import (  # noqa: E402
    CalibrationObserver,
    calibration_observer,
    dequantize_int4,
    dequantize_int8,
    fake_quantize,
    grad_scaler_step,
    quantize_int4,
    quantize_int8,
)
from .custom import (  # noqa: E402
    CustomPrimitive,
    custom_batching,
    custom_call,
    custom_jvp,
    custom_primitive,
    custom_vjp,
)
from .memory import (  # noqa: E402
    MemoryReadResult,
    MemoryTable,
    memory_evict,
    memory_read,
    memory_write,
)

# autodiff installs tape-aware wrappers on `ops.<name>`; load after `ops` and `nn`.
from . import autodiff  # noqa: E402
autocast = autodiff.autocast
rematerialize = autodiff.rematerialize
activation_checkpoint = autodiff.checkpoint
# Refresh top-level op aliases after autodiff installs tape-aware wrappers.
arange = ops.arange
gather = ops.gather
clip = ops.clip
einsum = ops.einsum
masked_fill = ops.masked_fill

# S5/S6 standalone compiler semantics.
from . import control  # noqa: E402
from . import sharding  # noqa: E402
from .control import (  # noqa: E402
    associative_scan,
    axis_index,
    axis_name,
    axis_size,
    cond,
    fori_loop,
    map,
    pmap,
    scan,
    switch,
    value_and_grad,
    vjp,
    while_loop,
)
from .sharding import (  # noqa: E402
    NamedMesh,
    NamedSharding,
    PartitionSpec,
    broadcast_to_axis,
    collective_permute,
    named_sharding,
    partition_spec,
    pmax,
    pmean,
    pmin,
    psum,
    shard_map,
)

# KV-cache handle abstraction (Phase B2 of execution_roadmap.md).
from . import cache  # noqa: E402

# Speculative decoding scheduler primitives (Theme 6).
from . import speculative  # noqa: E402

# DFlash — block-diffusion draft model for flash speculative decoding (P1).
from . import dflash  # noqa: E402
from . import dflash_reference  # noqa: E402
from . import dflash_io  # noqa: E402
from . import dflash_serve  # noqa: E402

# Production model graphs (experimental) — DiffusionGemma block-diffusion MoE.
from . import models  # noqa: E402

# Probability distributions (deferred-items plan, Item 1).
from . import distributions  # noqa: E402

from .runtime import (  # noqa: E402
    NativeBufferValue,
    RuntimeArtifact,
    RuntimeProfile,
    available_backends,
    backend_capabilities,
    compile as compile_artifact,
    get_last_profile,
    launch,
    load_artifact,
    query_backend,
    register_native_launcher,
    unregister_native_launcher,
)

# ─────────────────────────────────────────────────────────────────────────────
# Dtype annotation shorthands
#
# These allow writing:  fn(A: tessera.f16[..., ...])
# as type annotations. In Phase 1 they are plain sentinel objects.
# ─────────────────────────────────────────────────────────────────────────────

class _DtypeAnnotation:
    """Type annotation sentinel for Tessera dtype-annotated tensors."""

    # Each subclass sets ``_dtype`` to a canonical dtype string
    # (``fp16``, ``bf16``, ``fp32``, etc.).  The base default is
    # ``fp32`` so the type-checker can see the attribute on the base
    # class; subclass values always win.
    _dtype: typing.ClassVar[str] = "fp32"

    def __init__(self, dtype: str, shape=None, layout: str | None = None) -> None:
        self.dtype = dtype
        self.shape = shape if isinstance(shape, tuple) else (() if shape is None else (shape,))
        self.layout = layout

    def __class_getitem__(cls, shape):
        return cls(cls._dtype, shape)

    def __getitem__(self, shape):
        return type(self)(shape)

    def __repr__(self) -> str:
        shape = ", ".join("..." if dim is Ellipsis else str(dim) for dim in self.shape) or "..."
        return f"tessera.{self.dtype}[{shape}]"


class f16(_DtypeAnnotation):
    _dtype = "fp16"
    def __init__(self, shape=None):
        super().__init__("fp16", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class bf16(_DtypeAnnotation):
    _dtype = "bf16"
    def __init__(self, shape=None):
        super().__init__("bf16", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class f32(_DtypeAnnotation):
    _dtype = "fp32"
    def __init__(self, shape=None):
        super().__init__("fp32", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class mut_f32(_DtypeAnnotation):
    """Mutable fp32 — write-privileged tensor annotation."""
    _dtype = "fp32"
    def __init__(self, shape=None):
        super().__init__("fp32", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp8_e4m3(_DtypeAnnotation):
    _dtype = "fp8_e4m3"
    def __init__(self, shape=None):
        super().__init__("fp8_e4m3", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp8_e5m2(_DtypeAnnotation):
    _dtype = "fp8_e5m2"
    def __init__(self, shape=None):
        super().__init__("fp8_e5m2", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp6_e2m3(_DtypeAnnotation):
    _dtype = "fp6_e2m3"
    def __init__(self, shape=None):
        super().__init__("fp6_e2m3", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp6_e3m2(_DtypeAnnotation):
    _dtype = "fp6_e3m2"
    def __init__(self, shape=None):
        super().__init__("fp6_e3m2", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp6(fp6_e3m2):
    _dtype = "fp6_e3m2"


class fp4_e2m1(_DtypeAnnotation):
    _dtype = "fp4_e2m1"
    def __init__(self, shape=None):
        super().__init__("fp4_e2m1", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


class fp4(fp4_e2m1):
    _dtype = "fp4_e2m1"


class nvfp4(_DtypeAnnotation):
    _dtype = "nvfp4"
    def __init__(self, shape=None):
        super().__init__("nvfp4", shape)
    def __class_getitem__(cls, shape):
        return cls(shape)


# ─────────────────────────────────────────────────────────────────────────────
# Top-level tensor factories
#
# Thin ergonomic wrappers over `tessera.array.from_domain(...)` with
# `Replicated()` distribution. For sharded construction, use
# `tessera.array.from_domain` directly with an explicit `dist.*`.
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_shape(shape):
    if isinstance(shape, (tuple, list)):
        return tuple(int(d) for d in shape)
    return (int(shape),)


def _make_replicated(shape, dtype, fill):
    return DistributedArray.from_domain(
        Rect(_normalize_shape(shape)),
        dtype=dtype,
        distribution=Replicated(),
        fill=fill,
    )


def zeros(shape, dtype: str = "fp32"):
    """Create a Replicated DistributedArray filled with zeros."""
    return _make_replicated(shape, dtype, "zeros")


def ones(shape, dtype: str = "fp32"):
    """Create a Replicated DistributedArray filled with ones."""
    return _make_replicated(shape, dtype, "ones")


def randn(shape, dtype: str = "fp32"):
    """Create a Replicated DistributedArray filled with N(0,1) samples."""
    return _make_replicated(shape, dtype, "randn")


def empty(shape, dtype: str = "fp32"):
    """Create a Replicated DistributedArray with uninitialized storage."""
    return _make_replicated(shape, dtype, "empty")


def full(shape, fill_value, dtype: str = "fp32"):
    """Create a Replicated DistributedArray filled with `fill_value`."""
    arr = _make_replicated(shape, dtype, "zeros")
    arr._data[...] = fill_value
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# __all__
# ─────────────────────────────────────────────────────────────────────────────

__all__ = [
    # Core types
    "core", "nn", "Tensor", "Module",
    # Distributed API
    "distributed", "Region", "index_launch", "kernel",
    "DistributedArray", "ShardSpec", "MeshSpec",
    "domain", "dist", "array",
    # Compiler
    "compiler", "jit", "require",
    "constraint", "ConstraintSolver", "Divisible", "Range", "Equal",
    "Effect", "EffectLattice",
    # Error types
    "TesseraJitError", "TesseraConstraintError", "TesseraEffectError",
    "TesseraPrivilegeError",
    # Ops namespace + runtime
    "ops", "NativeBufferValue", "RuntimeArtifact", "RuntimeProfile", "available_backends",
    "backend_capabilities", "compile_artifact", "get_last_profile", "launch",
    "load_artifact", "query_backend", "register_native_launcher",
    "unregister_native_launcher",
    # S15 data, S14 AOT, S13 custom primitives, S11 losses, S10 optimizers /
    # schedules, and S9 quantization / numerics
    "data",
    "aot", "custom", "CustomPrimitive", "custom_primitive", "custom_call",
    "custom_vjp", "custom_jvp", "custom_batching",
    "losses", "memory", "optim", "optimizers", "rng", "rl",
    "MemoryReadResult", "MemoryTable", "memory_read", "memory_write",
    "memory_evict",
    "quantization", "CalibrationObserver", "calibration_observer",
    "quantize_int8", "dequantize_int8", "quantize_int4", "dequantize_int4",
    "fake_quantize", "grad_scaler_step",
    # Top-level op compatibility aliases
    "arange", "gather", "clip", "einsum", "masked_fill",
    # Dtype annotations
    "f16", "bf16", "f32", "mut_f32",
    "fp8_e4m3", "fp8_e5m2", "fp6_e2m3", "fp6_e3m2", "fp6",
    "fp4_e2m1", "fp4", "nvfp4",
    # Tensor factories (Replicated)
    "zeros", "ones", "randn", "empty", "full",
    # Auxiliary submodules (debug / profile / autotune / fault-tolerance / observability)
    "shape", "debug", "graph", "telemetry", "profiler", "autotune",
    "collectives", "fault", "elastic", "checkpoint", "server", "arch",
    # Autodiff (Tier 2 v1)
    "autodiff", "autocast", "rematerialize", "activation_checkpoint",
    # KV-cache handle (Phase B2)
    "cache", "distributions",
    # Agent-native MoE training stack (lazily bound — see __getattr__ below)
    "train",
]


def __getattr__(name):
    """Lazily expose heavy optional subpackages on first attribute access.

    PEP 562 module-level ``__getattr__``. ``tessera.train`` (the agent-native
    MoE training stack) is bound lazily rather than imported eagerly: it keeps
    ``import tessera`` cheap and avoids an import cycle (``tessera.train``
    imports ``tessera.ops`` / ``tessera.autodiff``, which are themselves
    initializing while ``tessera/__init__`` runs). ``from tessera import train``
    also resolves through this hook. The agent-native firewall
    (``tests/unit/test_train_agent_native_firewall.py``) still holds — accessing
    ``tessera.train`` must not pull in the compiler audit/registry machinery.
    """
    if name == "train":
        import importlib

        module = importlib.import_module("tessera.train")
        globals()["train"] = module  # cache so subsequent access is direct
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"train"})
