"""Forward-mode autodiff (JVP) engine — deferred-items plan, Item 5c.

A parallel registry to the reverse-mode VJP system in :mod:`vjp`. Each
op gets a JVP rule of the form

    jvp_rule(primal_inputs, tangent_inputs, **kwargs) -> (primal_out, tangent_out)

Forward-mode propagates tangent vectors *through* ops alongside primal
values. The classical "dual number" pattern:

    f(x + ε v) = f(x) + ε * f'(x) v + O(ε²)

For each op, we compute the primal forward and the tangent's
contribution analytically. ``jacfwd`` (in :mod:`transforms`) sweeps
one-hot tangents over the input space and stacks the per-call
``tangent_out`` to assemble columns of the Jacobian.

This is a v1 of the forward-mode engine. We register JVPs only for the
ops a typical example actually exercises through ``jacfwd`` —
``add`` / ``mul`` / ``sub`` / linear-algebra primitives / activations /
``reduce`` / ``transpose`` / ``cast``. Ops outside this set raise
``TesseraAutodiffError`` at JVP-resolution time when on the gradient
path (matching the v1 reverse-mode contract).

Custom JVPs register via :func:`register_jvp` (mirroring
``register_vjp``).
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Tuple

import numpy as np

from .degeneracy import (
    DEGENERACY_DIAGNOSTIC_CODE,
    TesseraDegeneracyError,
    check_factor_rank,
    svd_coupling,
)

from .tape import TesseraAutodiffError


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────


_JVPS: Dict[str, Callable] = {}


def _forward_value(value: Any) -> Any:
    """Expose the ndarray owned by Tensor/Parameter-like public wrappers."""
    if hasattr(value, "_data") and not isinstance(value, np.ndarray):
        inner = value._data
        if hasattr(inner, "_data") and isinstance(inner._data, np.ndarray):
            return inner._data
        if isinstance(inner, np.ndarray):
            return inner
    return value


def _sequence_tangents(trace: "_JVPTrace", primal: Any):
    """Per-element tangents for a sequence operand, or `None` if not one.

    Returns `(tangents, any_tracked)`. Untracked elements get an explicit zero
    tangent so the rule always receives one tangent per element — a rule that
    saw a ragged list would have to guess, and guessing here is how the zero
    tangent got through in the first place.
    """
    if not isinstance(primal, (list, tuple)) or not primal:
        return None
    values = [_forward_value(e) for e in primal]
    if not all(isinstance(v, (np.ndarray, np.generic)) for v in values):
        return None
    tangents: list[Any] = []
    tracked = False
    for v in values:
        t = trace.tangent_for(v)
        if t is not None:
            tracked = True
            tangents.append(t)
        else:
            tangents.append(np.zeros_like(np.asarray(v), dtype=np.float64))
    return tangents, tracked


@dataclass
class _JVPTrace:
    #: id(primal) -> (primal, tangent). The primal is kept ALIVE deliberately.
    #: Keying on `id()` alone is only sound while the object it names still
    #: exists: an intermediate that is garbage-collected mid-trace frees its
    #: address, CPython/numpy can hand the same address to an unrelated array,
    #: and that new array then inherits the dead one's tangent — a silently
    #: wrong derivative with no error. Holding the reference makes the id
    #: unique for the trace's lifetime, which is the same guarantee the reverse
    #: tape gets from `TapeEntry.output`.
    tangents: dict[int, tuple[Any, np.ndarray]] = field(default_factory=dict)

    #: Tangent arrays RETURNED by a nested `jvp` call made inside this trace.
    #: `_ACTIVE_JVP` is a single contextvar, so an inner `jvp` shadows the
    #: outer one completely: every `ops.*` call inside goes to the inner
    #: trace, and the outer trace never sees the output. Without this, the
    #: outer call reported a tangent of ZERO -- so `jvp(jvp(f))` returned 0.0
    #: for a function with a perfectly good second derivative.
    #:
    #: This is the OUTPUT side, and getting there took two corrections
    #: (review on #702). Flagging on entry -- "a nested trace ran" -- turns
    #: every honest zero in a function that nests into a refusal. Flagging on
    #: the inner trace's bound INPUTS is narrower but still wrong: passing the
    #: same array to a nested `jvp` whose result is discarded intersects too,
    #: so a function that nests on its own input and then returns a constant
    #: was refused a legitimate zero. Neither is output-path-specific.
    #:
    #: What actually identifies the shadowing case is that the outer output
    #: IS a tangent some nested call produced -- in `jvp(jvp(f))` the outer
    #: function returns the inner call's tangent verbatim. A discarded nested
    #: result is never returned, so it never appears here.
    #:
    #: The arrays are held alongside their ids for the same reason
    #: `tangents` holds its primals: a collected array frees its address,
    #: numpy can hand it to an unrelated one, and that one would inherit the
    #: flag.
    shadowed_ids: set[int] = field(default_factory=set)
    shadow_keepalive: list = field(default_factory=list)

    def publish_nested(self, tangent: Any) -> None:
        """Record a tangent returned by a nested `jvp` inside this trace."""
        if tangent is None:
            return
        self.shadowed_ids.add(id(tangent))
        self.shadow_keepalive.append(tangent)

    def tangent_for(self, value: Any) -> np.ndarray | None:
        entry = self.tangents.get(id(value))
        return None if entry is None else entry[1]

    def bind(self, primal: Any, tangent: Any) -> None:
        value = _forward_value(primal)
        self.tangents[id(value)] = (value, np.asarray(tangent))

    def record_op(
        self,
        name: str,
        original: Callable,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        # Same split reverse mode makes: a positionally-passed *configuration*
        # argument is not a primal. Without this, `ops.sum(x, 0)` handed the
        # rule a second primal and its `(x,) = primals` unpack raised an
        # unpack error instead of the op's own diagnostic — the forward-mode
        # face of the tape's positional-replay bug (see `tape._route_positional`).
        from .tape import promote_operand_kwargs, split_positional_config
        from .vjp import get_vjp

        # Keyword-spelled operands join the primals first (same promotion
        # reverse mode makes; the VJP rule's slots are the operand-naming
        # authority in both modes) — otherwise `ops.rmsnorm(x, gamma=g)`
        # runs the rule's operand-less branch and the primal itself is
        # silently wrong under AD.
        args, kwargs = promote_operand_kwargs(
            original, args, kwargs, get_vjp(name))
        call_args, routed = split_positional_config(name, original, args)
        if routed:
            kwargs = {**routed, **kwargs}
        primals = tuple(_forward_value(arg) for arg in call_args)
        tangent_inputs: list[Any] = []
        active = False
        for primal in primals:
            tangent = self.tangent_for(primal)
            if tangent is not None:
                active = True
                tangent_inputs.append(tangent)
                continue
            seq = _sequence_tangents(self, primal)
            if seq is not None:
                # A sequence operand (`ops.cat([a, b])`). Its elements are not
                # the argument, so `id(primal)` never matched and the whole
                # argument fell into the `None` branch below — which made the
                # trace inactive and returned a silently ZERO tangent through
                # cat/stack. Look the elements up individually instead.
                elem_tangents, seq_active = seq
                active = active or seq_active
                tangent_inputs.append(elem_tangents)
                continue
            if isinstance(primal, (np.ndarray, np.generic, int, float)) and not isinstance(primal, bool):
                tangent_inputs.append(np.zeros_like(np.asarray(primal), dtype=np.float64))
            else:
                tangent_inputs.append(None)
        if not active:
            return original(*primals, **kwargs)
        rule = get_jvp(name)
        if rule is None:
            raise TesseraAutodiffError(f"op {name!r} has no exact JVP rule on the active tangent path")

        # JVP rules may call public Tessera operations to implement a compound
        # rule. Those calls are internal to this rule and must not recursively
        # enter the outer trace.
        token = _ACTIVE_JVP.set(None)
        try:
            primal_out, tangent_out = rule(primals, tuple(tangent_inputs), **kwargs)
        finally:
            _ACTIVE_JVP.reset(token)
        if isinstance(primal_out, tuple):
            if not isinstance(tangent_out, tuple) or len(tangent_out) != len(primal_out):
                raise TesseraAutodiffError(f"JVP for {name!r} returned incompatible tuple tangent output")
            for primal, tangent in zip(primal_out, tangent_out):
                self.bind(primal, tangent)
        else:
            self.bind(primal_out, tangent_out)
        return primal_out


_ACTIVE_JVP: contextvars.ContextVar[_JVPTrace | None] = contextvars.ContextVar("_tessera_active_jvp", default=None)


def active_jvp_trace() -> _JVPTrace | None:
    """Internal hook consumed by the canonical op wrapper."""
    return _ACTIVE_JVP.get()


def register_jvp(name: str, fn: Callable) -> None:
    """Register or override the JVP rule for ``name`` (matches the
    ``register_vjp`` pattern from the reverse-mode side)."""
    _JVPS[name] = fn


def get_jvp(name: str) -> Callable | None:
    return _JVPS.get(name)


def _jvp(name: str):
    def deco(fn: Callable) -> Callable:
        if name in _JVPS:
            raise ValueError(f"duplicate JVP registration for {name!r} (already bound to {_JVPS[name].__name__})")
        _JVPS[name] = fn
        return fn

    return deco


# ─────────────────────────────────────────────────────────────────────────────
# Built-in JVP rules — limited to ops jacfwd actually exercises today.
# Mirror the structure of vjp_*: signature is
#   jvp(primals, tangents, **kwargs) → (primal_out, tangent_out)
# where primals / tangents are tuples of ndarrays of matching shapes.
# ─────────────────────────────────────────────────────────────────────────────


def _matmul_activation(value, activation):
    if activation == "none":
        return value
    if activation == "relu":
        return np.maximum(0, value)
    if activation == "silu":
        return value / (1.0 + np.exp(-value))
    if activation == "gelu":
        coefficient = float(np.sqrt(2.0 / np.pi))
        return value * 0.5 * (
            1.0 + np.tanh(
                coefficient * (value + 0.044715 * value**3)
            )
        )
    raise ValueError(f"unsupported gemm activation {activation!r}")


def _matmul_activation_derivative(value, activation):
    if activation == "none":
        return np.ones_like(value)
    if activation == "relu":
        return (value > 0).astype(value.dtype)
    if activation == "silu":
        sigmoid = 1.0 / (1.0 + np.exp(-value))
        return sigmoid * (1.0 + value * (1.0 - sigmoid))
    if activation == "gelu":
        coefficient = float(np.sqrt(2.0 / np.pi))
        cubic = 0.044715
        inner = coefficient * (value + cubic * value**3)
        tanh_inner = np.tanh(inner)
        return 0.5 * (1.0 + tanh_inner) + (
            0.5 * value * (1.0 - tanh_inner**2) * coefficient
            * (1.0 + 3.0 * cubic * value**2)
        )
    raise ValueError(f"unsupported gemm activation {activation!r}")


@_jvp("gemm")
def jvp_gemm(primals, tangents, *, bias=None, residual=None,
             activation="none", **_):
    if len(primals) not in (2, 3, 4):
        raise ValueError("gemm JVP requires A, B, and at most bias/residual")
    A, B = primals[:2]
    dA, dB = tangents[:2]
    if len(primals) >= 3:
        bias = primals[2]
        dbias = tangents[2]
    else:
        dbias = None
    if len(primals) == 4:
        residual = primals[3]
        dresidual = tangents[3]
    else:
        dresidual = None
    preactivation = np.matmul(A, B)
    if bias is not None:
        preactivation = preactivation + np.asarray(bias)
    primal_out = _matmul_activation(preactivation, activation)
    if residual is not None:
        primal_out = primal_out + np.asarray(residual)
    # d(A@B) = dA @ B + A @ dB
    dpreactivation = np.matmul(dA, B) + np.matmul(A, dB)
    if dbias is not None:
        dpreactivation = dpreactivation + np.asarray(dbias)
    tangent_out = dpreactivation * _matmul_activation_derivative(
        preactivation, activation
    )
    if dresidual is not None:
        tangent_out = tangent_out + np.asarray(dresidual)
    return primal_out, tangent_out


@_jvp("matmul")
def jvp_matmul(primals, tangents, **kwargs):
    return jvp_gemm(primals, tangents, **kwargs)


@_jvp("depth_attn")
def jvp_depth_attn(primals, tangents, *, eps=1.0e-6, **_):
    """Exact directional product for the canonical depth-attention op."""
    from .._block_attnres_ops import depth_attn_jvp

    query, sources = primals
    query_tangent, sources_tangent = tangents
    return depth_attn_jvp(
        query, sources, query_tangent, sources_tangent, eps=eps
    )


@_jvp("dequant_matmul")
def jvp_dequant_matmul(primals, tangents, **kwargs):
    """``y = x @ dequant(w)`` — STE forward-mode: identical to the GEMM JVP on
    the (dequantized) weight operand."""
    return jvp_gemm(primals, tangents, **kwargs)


@_jvp("add")
def jvp_add(primals, tangents, *, scalar=None, **_):
    # Unary form: forward is `add(x, scalar=c)` — the JVP previously swallowed
    # `scalar` into `**_` and returned the primal UNSHIFTED (AD-LAW-1 swallow
    # triage, same class as jvp_clamp). The tangent is unaffected (constant
    # shift), but the primal half must be the canonical forward.
    if len(primals) == 1:
        x, dx = primals[0], tangents[0]
        if scalar is not None:
            return x + scalar, dx
        return x, dx
    a, b = primals
    da, db = tangents
    return a + b, da + db


@_jvp("mul")
def jvp_mul(primals, tangents, *, scalar=None, **_):
    # Unary form: forward is `mul(x, scalar=c)` — previously both the primal
    # (unscaled x) and the tangent (unscaled dx) were wrong when `scalar` fell
    # into `**_` (AD-LAW-1 swallow triage).
    if len(primals) == 1:
        x, dx = primals[0], tangents[0]
        if scalar is not None:
            return x * scalar, dx * scalar
        return x, dx
    a, b = primals
    da, db = tangents
    return a * b, da * b + a * db


@_jvp("transpose")
def jvp_transpose(primals, tangents, *, axes=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.transpose(x, axes=axes), np.transpose(dx, axes=axes)


_CAST_DTYPE_MAP = {
    # Mirrors the canonical `ops.cast` string map — the tape records the
    # caller's canonical dtype STRING, and `np.astype("fp32")` raises, so
    # this rule previously crashed on every canonically-spelled cast
    # (AD-LAW-1c triage).
    "bf16": np.float32,
    "fp16": np.float16,
    "fp32": np.float32,
    "fp64": np.float64,
}


@_jvp("cast")
def jvp_cast(primals, tangents, *, dtype=None, **_):
    (x,) = primals
    (dx,) = tangents
    if dtype is None:
        return x, dx
    np_dtype = _CAST_DTYPE_MAP.get(dtype, dtype) if isinstance(dtype, str) else dtype
    return x.astype(np_dtype, copy=False), dx.astype(np_dtype, copy=False)


@_jvp("relu")
def jvp_relu(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    return np.maximum(0, x), dx * (x > 0).astype(x.dtype)


@_jvp("sigmoid")
def jvp_sigmoid(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    s = 1.0 / (1.0 + np.exp(-x))
    return s, dx * s * (1.0 - s)


@_jvp("tanh")
def jvp_tanh(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    t = np.tanh(x)
    return t, dx * (1.0 - t * t)


@_jvp("softcap")
def jvp_softcap(primals, tangents, *, cap=None, **_):
    (x,) = primals
    (dx,) = tangents
    c = float(cap)
    t = np.tanh(np.asarray(x) / c)
    return c * t, np.asarray(dx) * (1.0 - t * t)


@_jvp("silu")
def jvp_silu(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    s = 1.0 / (1.0 + np.exp(-x))
    silu_x = x * s
    # d(silu)/dx = s + x * s * (1 - s)
    deriv = s + x * s * (1.0 - s)
    return silu_x, dx * deriv


@_jvp("gelu")
def jvp_gelu(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    k = math.sqrt(2.0 / math.pi)
    inner = k * (x + 0.044715 * x**3)
    t = np.tanh(inner)
    primal_out = x * 0.5 * (1.0 + t)
    dinner_dx = k * (1.0 + 3.0 * 0.044715 * x * x)
    deriv = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dinner_dx
    return primal_out, dx * deriv


@_jvp("sin")
def jvp_sin(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    return np.sin(x), dx * np.cos(x)


@_jvp("clamp")
def jvp_clamp(primals, tangents, *, min=None, max=None, **_):
    # Kwarg names MUST match the forward's and vjp_clamp's (`min`/`max`,
    # shadowing the builtins deliberately) — this rule previously spelled
    # them `min_val`/`max_val`, so bounds recorded by the canonical forward
    # fell into `**_` and the JVP silently computed the *unclamped identity*
    # for both primal and tangent. Caught by AD-LAW-1's canonical-forward
    # chain anchoring; pinned by test_autodiff_laws.py.
    (x,) = primals
    (dx,) = tangents
    lo = -np.inf if min is None else min
    hi = np.inf if max is None else max
    y = np.clip(x, lo, hi)
    mask = np.ones_like(x, dtype=np.float64)
    if min is not None:
        mask = mask * (x > min)
    if max is not None:
        mask = mask * (x < max)
    return y, dx * mask


@_jvp("rope")
def jvp_rope(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.rope, "__wrapped__", _ops.rope)
    return _numeric_jvp_rule(lambda x, theta: fn(x, theta, **kwargs), primals, tangents)


@_jvp("ntk_rope")
def jvp_ntk_rope(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.ntk_rope, "__wrapped__", _ops.ntk_rope)
    return _numeric_jvp_rule(lambda x, theta: fn(x, theta, **kwargs), primals, tangents)


@_jvp("rope_split")
def jvp_rope_split(primals, tangents, *, rope_dim, **_):
    (x,) = primals
    (dx,) = tangents
    return (x[..., :rope_dim], x[..., rope_dim:]), (dx[..., :rope_dim], dx[..., rope_dim:])


@_jvp("rope_merge")
def jvp_rope_merge(primals, tangents, **_):
    rope_part, no_rope_part = primals
    drope, dno = tangents
    return np.concatenate([rope_part, no_rope_part], axis=-1), np.concatenate([drope, dno], axis=-1)


@_jvp("latent_kv_compress")
@_jvp("latent_kv_expand_k")
@_jvp("latent_kv_expand_v")
def jvp_latent_matmul(primals, tangents, **_):
    return jvp_matmul(primals, tangents)


def _jvp_quantize_with(fn_name, primals, tangents, **kwargs):
    from tessera import ops as _ops

    x = primals[0]
    dx = tangents[0]
    fn = getattr(_ops, fn_name)
    original = getattr(fn, "__wrapped__", fn)
    primal = original(x, **kwargs)
    if isinstance(primal, tuple):
        return primal, (dx,) + tuple(np.zeros_like(np.asarray(p)) for p in primal[1:])
    return primal, dx


@_jvp("quantize_fp8")
def jvp_quantize_fp8(primals, tangents, **kwargs):
    return _jvp_quantize_with("quantize_fp8", primals, tangents, **kwargs)


@_jvp("fake_quantize")
def jvp_fake_quantize(primals, tangents, **kwargs):
    return _jvp_quantize_with("fake_quantize", primals, tangents, **kwargs)


@_jvp("dequantize_fp8")
def jvp_dequantize_ste(primals, tangents, **kwargs):
    x_q, scale = primals
    dx_q, _dscale = tangents
    return np.asarray(x_q, dtype=np.float32), dx_q


@_jvp("reduce")
def jvp_reduce(primals, tangents, *, op="sum", axis=None, keepdims=False, **_):
    (x,) = primals
    (dx,) = tangents
    if op != "sum":
        raise TesseraAutodiffError(f"jvp for reduce op={op!r} not registered (only 'sum' in v1)")
    return (
        np.sum(x, axis=axis, keepdims=keepdims),
        np.sum(dx, axis=axis, keepdims=keepdims),
    )


@_jvp("sum")
def jvp_sum(primals, tangents, *, axis=None, keepdims=False, **_):
    return jvp_reduce(primals, tangents, op="sum", axis=axis, keepdims=keepdims)


def _reduce_loss(x: np.ndarray, dx: np.ndarray, reduction: str):
    if reduction == "none":
        return x, dx
    if reduction == "sum":
        return np.sum(x), np.sum(dx)
    if reduction == "mean":
        return np.mean(x), np.mean(dx)
    raise ValueError("reduction must be 'none', 'mean', or 'sum'")


def _numeric_jvp_rule(forward, primals, tangents, *, eps: float = 1e-6):
    primals = tuple(np.asarray(p) for p in primals)
    tangents = tuple(np.asarray(t) for t in tangents)
    primal = forward(*primals)
    plus = forward(*(p + eps * t for p, t in zip(primals, tangents)))
    minus = forward(*(p - eps * t for p, t in zip(primals, tangents)))
    return primal, (np.asarray(plus, dtype=np.float64) - np.asarray(minus, dtype=np.float64)) / (2.0 * eps)


def _tree_add_scaled(tree, tangent, scale: float):
    if tree is None:
        return None
    if tangent is None:
        return tree
    if isinstance(tree, dict):
        out: dict = {}
        for key, value in tree.items():
            # Defensive guard against future tree containers that
            # subclass both ndarray and (bool/str/int); statically
            # unreachable today.
            if isinstance(value, (bool, str, int, np.integer)) and not isinstance(value, np.ndarray):
                out[key] = value
            else:
                out[key] = _tree_add_scaled(value, tangent.get(key) if isinstance(tangent, dict) else None, scale)
        return out
    if isinstance(tree, tuple):
        return tuple(
            _tree_add_scaled(v, tangent[i] if tangent is not None else None, scale) for i, v in enumerate(tree)
        )
    if isinstance(tree, list):
        return [_tree_add_scaled(v, tangent[i] if tangent is not None else None, scale) for i, v in enumerate(tree)]
    return np.asarray(tree) + scale * np.asarray(tangent)


@_jvp("linear_general")
def jvp_linear_general(primals, tangents, *, axis=-1, **_):
    x, W = primals[:2]
    dx, dW = tangents[:2]
    bias = primals[2] if len(primals) > 2 else None
    dbias = tangents[2] if len(tangents) > 2 else None
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(ax if ax >= 0 else x.ndim + ax for ax in axes)
    y = np.tensordot(x, W, axes=(axes, tuple(range(len(axes)))))
    dy = np.tensordot(dx, W, axes=(axes, tuple(range(len(axes))))) + np.tensordot(
        x, dW, axes=(axes, tuple(range(len(axes))))
    )
    if bias is not None:
        y = y + bias
        if dbias is not None:
            dy = dy + dbias
    return y, dy


@_jvp("flash_attn")
def jvp_flash_attn(primals, tangents, **kwargs):
    from tessera import ops as _ops
    if len(primals) not in (3, 4) or len(tangents) != len(primals):
        raise ValueError("attention JVP requires Q/K/V and optional bias")
    q,k,v = (np.asarray(x, dtype=np.float64) for x in primals[:3])
    dq,dk,dv = (np.asarray(x, dtype=np.float64) for x in tangents[:3])
    forward_kwargs = dict(kwargs)
    alias = forward_kwargs.pop("bias", None)
    if alias is not None:
        if forward_kwargs.get("attn_bias") is not None:
            raise ValueError("flash_attn accepts only one of bias and attn_bias")
        forward_kwargs["attn_bias"] = alias
    if len(primals) == 4:
        if forward_kwargs.get("attn_bias") is not None:
            raise ValueError("attention JVP bias must have one operand source")
        forward_kwargs["attn_bias"] = primals[3]
    dropout = float(kwargs.get("dropout_p", 0.0))
    if dropout > 0.0 and kwargs.get("seed") is None:
        from .tape import TesseraAutodiffError
        raise TesseraAutodiffError("attention JVP dropout requires a replayable seed")
    fn = getattr(_ops.flash_attn, "__wrapped__", _ops.flash_attn)
    primal = fn(*primals[:3], **forward_kwargs)
    if q.ndim == k.ndim == v.ndim == 4:
        groups = q.shape[1] // k.shape[1]
        if groups > 1:
            k,v,dk,dv = (np.repeat(x, groups, axis=1) for x in (k,v,dk,dv))
    scale = kwargs.get("scale")
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else float(scale)
    scores = (q @ np.swapaxes(k,-1,-2)) * scale
    dscores = (dq @ np.swapaxes(k,-1,-2) + q @ np.swapaxes(dk,-1,-2)) * scale
    bias = forward_kwargs.get("attn_bias")
    if bias is not None:
        scores += np.asarray(bias, dtype=np.float64)
        if len(primals) == 4: dscores += np.asarray(tangents[3], dtype=np.float64)
    if kwargs.get("causal", False):
        sq,sk = scores.shape[-2:]
        mask = np.arange(sk)[None,:] <= np.arange(sq)[:,None] + max(sk-sq,0)
        scores = np.where(mask, scores, -np.inf)
        dscores = np.where(mask, dscores, 0.0)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities = exp / exp.sum(axis=-1, keepdims=True)
    dlse = (probabilities * dscores).sum(axis=-1)
    dprobabilities = probabilities * (dscores - dlse[...,None])
    weights = probabilities
    if dropout > 0.0:
        rng = np.random.default_rng(kwargs["seed"])
        drop = rng.binomial(1, 1.0-dropout, probabilities.shape) / (1.0-dropout)
        weights, dprobabilities = probabilities * drop, dprobabilities * drop
    tangent = dprobabilities @ v + weights @ dv
    return (primal, (tangent, dlse)) if kwargs.get("lse_checkpoint") == "saved" else (primal, tangent)


@_jvp("linear_attn")
def jvp_linear_attn(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.linear_attn, "__wrapped__", _ops.linear_attn)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("linear_attn_state")
def jvp_linear_attn_state(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.linear_attn_state, "__wrapped__", _ops.linear_attn_state)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("mla_decode_fused")
def jvp_mla_decode_fused(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.mla_decode_fused, "__wrapped__", _ops.mla_decode_fused)
    return _numeric_jvp_rule(lambda x, wd, wk, wv, q: fn(x, wd, wk, wv, q, **kwargs), primals, tangents)


@_jvp("alibi")
def jvp_alibi(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.alibi, "__wrapped__", _ops.alibi)
    primal = fn(**kwargs) if not primals else fn(*primals, **kwargs)
    return primal, np.zeros_like(np.asarray(primal))


@_jvp("multi_head_attention")
def jvp_multi_head_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.multi_head_attention, "__wrapped__", _ops.multi_head_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("gqa_attention")
def jvp_gqa_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.gqa_attention, "__wrapped__", _ops.gqa_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("mqa_attention")
def jvp_mqa_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.mqa_attention, "__wrapped__", _ops.mqa_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("mla_decode")
def jvp_mla_decode(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.mla_decode, "__wrapped__", _ops.mla_decode)
    return _numeric_jvp_rule(lambda *args: fn(*args, **kwargs), primals, tangents)


@_jvp("attn_sliding_window")
def jvp_attn_sliding_window(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.attn_sliding_window, "__wrapped__", _ops.attn_sliding_window)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("attn_local_window_2d")
def jvp_attn_local_window_2d(primals, tangents, **kwargs):
    """Gap 4 (2026-05-20): JVP for 2D local-window attention via the
    numeric forward-mode rule (matches the 1D sliding-window pattern)."""
    from tessera import ops as _ops

    fn = getattr(
        _ops.attn_local_window_2d,
        "__wrapped__",
        _ops.attn_local_window_2d,
    )
    return _numeric_jvp_rule(
        lambda q, k, v: fn(q, k, v, **kwargs),
        primals,
        tangents,
    )


@_jvp("attn_compressed_blocks")
def jvp_attn_compressed_blocks(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.attn_compressed_blocks, "__wrapped__", _ops.attn_compressed_blocks)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("attn_top_k_blocks")
def jvp_attn_top_k_blocks(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.attn_top_k_blocks, "__wrapped__", _ops.attn_top_k_blocks)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("power_attn")
def jvp_power_attn(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.power_attn, "__wrapped__", _ops.power_attn)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("retention")
def jvp_retention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.retention, "__wrapped__", _ops.retention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("lightning_attention")
def jvp_lightning_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.lightning_attention, "__wrapped__", _ops.lightning_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals[:3], tangents[:3])


@_jvp("gated_attention")
def jvp_gated_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.gated_attention, "__wrapped__", _ops.gated_attention)
    return _numeric_jvp_rule(lambda q, k, v, gate: fn(q, k, v, gate, **kwargs), primals, tangents)


@_jvp("deepseek_sparse_attention")
def jvp_deepseek_sparse_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.deepseek_sparse_attention, "__wrapped__", _ops.deepseek_sparse_attention)
    if len(primals) == 3:
        return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)
    return _numeric_jvp_rule(lambda q, k, v, gate: fn(q, k, v, gate, **kwargs), primals, tangents)


@_jvp("msa_index_scores")
def jvp_msa_index_scores(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.msa_index_scores, "__wrapped__", _ops.msa_index_scores)
    kwargs = {k: v for k, v in kwargs.items() if k != "_output_index"}
    return _numeric_jvp_rule(lambda q, k: fn(q, k, **kwargs), primals[:2], tangents[:2])


@_jvp("msa_sparse_attention")
def jvp_msa_sparse_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.msa_sparse_attention, "__wrapped__", _ops.msa_sparse_attention)
    kwargs = {k: v for k, v in kwargs.items() if k not in ("_output_index", "return_debug")}
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals[:3], tangents[:3])


@_jvp("memory_index_score")
def jvp_memory_index_score(primals, tangents, *, scale=None, **_):
    """Forward-mode through P = sigmoid(q·kᵀ·scale)."""
    k, q = primals
    dk, dq = tangents
    k = np.asarray(k, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    dk = np.zeros_like(k) if dk is None else np.asarray(dk, dtype=np.float64)
    dq = np.zeros_like(q) if dq is None else np.asarray(dq, dtype=np.float64)
    sc = float(scale) if scale is not None else 1.0 / np.sqrt(q.shape[-1])
    s = np.matmul(q, np.swapaxes(k, -1, -2)) * sc
    p = 1.0 / (1.0 + np.exp(-s))
    dS = (np.matmul(dq, np.swapaxes(k, -1, -2)) + np.matmul(q, np.swapaxes(dk, -1, -2))) * sc
    return (p, p * (1.0 - p) * dS)


@_jvp("lookahead_sparse_attention")
def jvp_lookahead_sparse_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.lookahead_sparse_attention, "__wrapped__", _ops.lookahead_sparse_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals, tangents)


@_jvp("gated_deltanet")
def jvp_gated_deltanet(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.gated_deltanet, "__wrapped__", _ops.gated_deltanet)
    return _numeric_jvp_rule(lambda *args: fn(*args, **kwargs), primals, tangents)


@_jvp("kimi_delta_attention")
def jvp_kimi_delta_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.kimi_delta_attention, "__wrapped__", _ops.kimi_delta_attention)
    return _numeric_jvp_rule(lambda *args: fn(*args, **kwargs), primals, tangents)


@_jvp("modified_delta_attention")
def jvp_modified_delta_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.modified_delta_attention, "__wrapped__", _ops.modified_delta_attention)
    return _numeric_jvp_rule(lambda *args: fn(*args, **kwargs), primals, tangents)


@_jvp("hybrid_attention")
def jvp_hybrid_attention(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.hybrid_attention, "__wrapped__", _ops.hybrid_attention)
    return _numeric_jvp_rule(lambda q, k, v: fn(q, k, v, **kwargs), primals[:3], tangents[:3])


@_jvp("moe")
def jvp_moe(primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops.moe, "__wrapped__", _ops.moe)
    return _numeric_jvp_rule(lambda x, experts: fn(x, experts, **kwargs), primals, tangents)


@_jvp("moe_dispatch")
def jvp_moe_dispatch(primals, tangents, *, transport=None, **_):
    from tessera import ops
    forward = getattr(ops.moe_dispatch, "__wrapped__", ops.moe_dispatch)
    out = forward(*primals, transport=transport)
    tangent = (np.zeros_like(out) if tangents[0] is None else
               forward(tangents[0], primals[1], transport=transport))
    return out, tangent


@_jvp("moe_combine")
def jvp_moe_combine(primals, tangents, *, reduce="sum", **_):
    partials = primals[0]
    dpartials = tangents[0]
    if reduce == "mean" and np.asarray(partials).ndim > 0:
        return np.asarray(partials).mean(axis=0), np.asarray(dpartials).mean(axis=0)
    if reduce == "sum" and np.asarray(partials).ndim > 1:
        return np.asarray(partials).sum(axis=0), np.asarray(dpartials).sum(axis=0)
    return partials, dpartials


@_jvp("sgd")
def jvp_sgd(primals, tangents, *, lr, **_):
    params, grads = primals
    dparams, dgrads = tangents
    return params - float(lr) * grads, dparams - float(lr) * dgrads


@_jvp("mse_loss")
def jvp_mse_loss(primals, tangents, *, reduction="mean", **_):
    pred, target = primals
    dpred, dtarget = tangents
    err = pred - target
    derr = dpred - dtarget
    return _reduce_loss(err * err, 2.0 * err * derr, reduction)


@_jvp("mae_loss")
def jvp_mae_loss(primals, tangents, *, reduction="mean", **_):
    pred, target = primals
    dpred, dtarget = tangents
    err = pred - target
    return _reduce_loss(np.abs(err), np.sign(err) * (dpred - dtarget), reduction)


@_jvp("huber_loss")
def jvp_huber_loss(primals, tangents, *, delta=1.0, reduction="mean", **_):
    pred, target = primals
    dpred, dtarget = tangents
    err = pred - target
    derr = dpred - dtarget
    d = float(delta)
    loss = np.where(np.abs(err) <= d, 0.5 * err * err, d * (np.abs(err) - 0.5 * d))
    tangent = np.where(np.abs(err) <= d, err, d * np.sign(err)) * derr
    return _reduce_loss(loss, tangent, reduction)


@_jvp("smooth_l1_loss")
def jvp_smooth_l1_loss(primals, tangents, *, beta=1.0, reduction="mean", **_):
    pred, target = primals
    dpred, dtarget = tangents
    err = pred - target
    derr = dpred - dtarget
    b = float(beta)
    loss = np.where(np.abs(err) < b, 0.5 * err * err / b, np.abs(err) - 0.5 * b)
    tangent = np.where(np.abs(err) < b, err / b, np.sign(err)) * derr
    return _reduce_loss(loss, tangent, reduction)


@_jvp("log_cosh_loss")
def jvp_log_cosh_loss(primals, tangents, *, reduction="mean", **_):
    pred, target = primals
    dpred, dtarget = tangents
    err = pred - target
    # Same |e| form the eager loss uses: on the raw error exp(-2e) overflows to
    # inf for e < -354.9, so the primal this rule returns would diverge from
    # losses.log_cosh_loss on exactly the inputs the eager path was fixed for.
    # The tangent is odd in e and stays on the signed error.
    loss = np.abs(err) + np.log1p(np.exp(-2.0 * np.abs(err))) - np.log(2.0)
    return _reduce_loss(loss, np.tanh(err) * (dpred - dtarget), reduction)


@_jvp("binary_cross_entropy_loss")
def jvp_binary_cross_entropy_loss(primals, tangents, *, reduction="mean", **_):
    logits, targets = primals
    dlogits, dtargets = tangents
    loss = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    sigmoid = 1.0 / (1.0 + np.exp(-logits))
    tangent = (sigmoid - targets) * dlogits - logits * dtargets
    return _reduce_loss(loss, tangent, reduction)


@_jvp("asymmetric_bce")
def jvp_asymmetric_bce(primals, tangents, *, pos_weight=1.0, neg_weight=1.0, reduction="mean", **_):
    logits, targets = primals
    dlogits, dtargets = tangents
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    log1p_term = np.log1p(np.exp(-np.abs(z)))
    softplus_neg = np.maximum(-z, 0.0) + log1p_term
    softplus_pos = np.maximum(z, 0.0) + log1p_term
    loss = pos_weight * t * softplus_neg + neg_weight * (1.0 - t) * softplus_pos
    # dL/dz = pos·t·(σ(z)-1) + neg·(1-t)·σ(z);  dL/dt = pos·sp(-z) - neg·sp(z)
    dz = pos_weight * t * (sigmoid - 1.0) + neg_weight * (1.0 - t) * sigmoid
    dt = pos_weight * softplus_neg - neg_weight * softplus_pos
    tangent = dz * dlogits + dt * dtargets
    return _reduce_loss(loss, tangent, reduction)


@_jvp("z_loss")
def jvp_z_loss(primals, tangents, *, reduction="mean", **_):
    (z,) = primals
    (dz,) = tangents
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    denom = e.sum(axis=-1, keepdims=True)
    softmax = e / denom
    lse = m[..., 0] + np.log(denom[..., 0])
    loss = lse * lse
    tangent = 2.0 * lse * np.sum(softmax * dz, axis=-1)  # d(lse²) = 2·lse·(softmax·dz)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("load_balance_loss")
def jvp_load_balance_loss(primals, tangents, *, assignment=None, reduction="mean", **_):
    (p,) = primals
    (dp,) = tangents
    p = np.asarray(p, dtype=np.float64)
    n_experts = p.shape[-1]
    idx = np.argmax(p, axis=-1) if assignment is None else np.asarray(assignment, dtype=np.int64)
    f = np.eye(n_experts, dtype=np.float64)[idx].mean(axis=-2)  # (.., E)
    P = p.mean(axis=-2)  # (.., E)
    aux = n_experts * np.sum(f * P, axis=-1)
    tangent = n_experts * np.sum(f * np.asarray(dp).mean(axis=-2), axis=-1)
    return _reduce_loss(aux, tangent, reduction)


# ─────────────────────────────────────────────────────────────────────────────
# Calibrated decision heads — proper scoring rules + soft calibration error.
# Analytic; paired with the VJPs of the same names in vjp.py.
# ─────────────────────────────────────────────────────────────────────────────


def _float_tangent(tangents, i, like):
    """Tangent ``i`` as float64, or zeros when absent (non-differentiable arg)."""
    if len(tangents) <= i or tangents[i] is None:
        return np.zeros_like(like, dtype=np.float64)
    return np.asarray(tangents[i], dtype=np.float64)


@_jvp("brier_loss")
def jvp_brier_loss(primals, tangents, *, reduction="mean", ignore_index=-100, **_):
    from tessera.losses import _class_targets, _masked_reduce

    logits, targets = primals
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets)
    dz = _float_tangent(tangents, 0, z)
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    p = e / e.sum(axis=-1, keepdims=True)
    if t.dtype.kind in "iu":
        y, valid = _class_targets(t, z.shape, ignore_index)
        dy = np.zeros_like(y)
    else:
        y, valid = t.astype(np.float64), None
        dy = _float_tangent(tangents, 1, y)
    dp = p * (dz - np.sum(p * dz, axis=-1, keepdims=True))
    loss = np.sum((p - y) ** 2, axis=-1)
    tangent = np.sum(2.0 * (p - y) * (dp - dy), axis=-1)
    return (_masked_reduce(loss, valid, reduction),
            _masked_reduce(tangent, valid, reduction))


@_jvp("binary_brier_loss")
def jvp_binary_brier_loss(primals, tangents, *, reduction="mean", **_):
    logits, targets = primals
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    dz = _float_tangent(tangents, 0, z)
    dt = _float_tangent(tangents, 1, t)
    s = 0.5 * (1.0 + np.tanh(0.5 * z))
    loss = (s - t) ** 2
    tangent = 2.0 * (s - t) * (s * (1.0 - s) * dz - dt)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("ordinal_logistic_loss")
def jvp_ordinal_logistic_loss(primals, tangents, *, reduction="mean",
                              ignore_index=-100, **_):
    from tessera.losses import _masked_reduce, _ordinal_indicators

    logits, targets = primals
    z = np.asarray(logits, dtype=np.float64)
    dz = _float_tangent(tangents, 0, z)
    b, valid = _ordinal_indicators(np.asarray(targets), z.shape, ignore_index)
    s = 0.5 * (1.0 + np.tanh(0.5 * z))
    loss = np.sum(np.maximum(z, 0.0) - z * b + np.log1p(np.exp(-np.abs(z))), axis=-1)
    tangent = np.sum((s - b) * dz, axis=-1)
    return (_masked_reduce(loss, valid, reduction),
            _masked_reduce(tangent, valid, reduction))


@_jvp("soft_binned_ece")
def jvp_soft_binned_ece(primals, tangents, *, n_bins=15, temperature=1e-3, **_):
    from tessera.calibration import _check_n_bins, _soft_memberships

    confidences, correct = primals
    c = np.asarray(confidences, dtype=np.float64).reshape(-1)
    a = np.asarray(correct, dtype=np.float64).reshape(-1)
    dc = _float_tangent(tangents, 0, np.asarray(confidences)).reshape(-1)
    da = _float_tangent(tangents, 1, np.asarray(correct)).reshape(-1)
    u, dl = _soft_memberships(c, _check_n_bins(n_bins), float(temperature))
    d = a - c
    r = u.T @ d
    du = u * (dl - np.sum(u * dl, axis=-1, keepdims=True)) * dc[:, None]
    dr = du.T @ d + u.T @ (da - dc)
    return (np.float64(np.sum(np.abs(r)) / c.size),
            np.float64(np.sum(np.sign(r) * dr) / c.size))


# ─────────────────────────────────────────────────────────────────────────────
# Clifford / GA primitives (Cl(3,0)). Linear ops: tangent = op(tangent). Bilinear
# ops f(a,b): tangent = f(da, b) + f(a, db). Norms: directional derivative.
# Validated against finite-difference in tests/unit/test_clifford_ops_autodiff.py.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("clifford_geometric_product")
def jvp_clifford_geometric_product(primals, tangents, **_):
    from .. import _clifford_ops as C

    a, b = primals
    da, db = tangents
    gp = C.clifford_geometric_product
    out = np.asarray(gp(a, b), dtype=np.float64)
    tan = np.asarray(gp(da, b), dtype=np.float64) + np.asarray(gp(a, db), dtype=np.float64)
    return out, tan


@_jvp("clifford_wedge")
def jvp_clifford_wedge(primals, tangents, **_):
    from .. import _clifford_ops as C

    a, b = primals
    da, db = tangents
    out = np.asarray(C.clifford_wedge(a, b), dtype=np.float64)
    tan = np.asarray(C.clifford_wedge(da, b), dtype=np.float64) + np.asarray(C.clifford_wedge(a, db), dtype=np.float64)
    return out, tan


@_jvp("clifford_left_contraction")
def jvp_clifford_left_contraction(primals, tangents, **_):
    from .. import _clifford_ops as C

    a, b = primals
    da, db = tangents
    op = C.clifford_left_contraction
    out = np.asarray(op(a, b), dtype=np.float64)
    tan = np.asarray(op(da, b), dtype=np.float64) + np.asarray(op(a, db), dtype=np.float64)
    return out, tan


@_jvp("clifford_inner")
def jvp_clifford_inner(primals, tangents, **_):
    from .. import _clifford_ops as C

    a, b = primals
    da, db = tangents
    out = np.asarray(C.clifford_inner(a, b), dtype=np.float64)
    tan = np.asarray(C.clifford_inner(da, b), dtype=np.float64) + np.asarray(C.clifford_inner(a, db), dtype=np.float64)
    return out, tan


@_jvp("clifford_rotor_sandwich")
def jvp_clifford_rotor_sandwich(primals, tangents, **_):
    from .. import _clifford_ops as C

    gp = C.clifford_geometric_product
    rev = C.clifford_reverse
    R, x = primals
    dR, dx = tangents
    A = gp(R, x)
    out = np.asarray(gp(A, rev(R)), dtype=np.float64)
    dA = np.asarray(gp(dR, x), dtype=np.float64) + np.asarray(gp(R, dx), dtype=np.float64)
    tan = np.asarray(gp(dA, rev(R)), dtype=np.float64) + np.asarray(gp(A, rev(dR)), dtype=np.float64)
    return out, tan


@_jvp("clifford_hodge_star")
def jvp_clifford_hodge_star(primals, tangents, **_):
    # Linear map → tangent is the op applied to the tangent.
    from .. import _clifford_ops as C

    a = primals[0]
    da = tangents[0]
    return (
        np.asarray(C.clifford_hodge_star(a), dtype=np.float64),
        np.asarray(C.clifford_hodge_star(da), dtype=np.float64),
    )


# Differential-form field operators are linear ⇒ tangent = op(tangent).
@_jvp("clifford_ext_deriv")
def jvp_clifford_ext_deriv(primals, tangents, *, spacing=None, **_):
    from .. import _clifford_ops as C

    out = np.asarray(C.clifford_ext_deriv(primals[0], spacing=spacing), dtype=np.float64)
    tan = np.asarray(C.clifford_ext_deriv(tangents[0], spacing=spacing), dtype=np.float64)
    return out, tan


@_jvp("clifford_vec_deriv")
def jvp_clifford_vec_deriv(primals, tangents, *, spacing=None, **_):
    from .. import _clifford_ops as C

    out = np.asarray(C.clifford_vec_deriv(primals[0], spacing=spacing), dtype=np.float64)
    tan = np.asarray(C.clifford_vec_deriv(tangents[0], spacing=spacing), dtype=np.float64)
    return out, tan


@_jvp("clifford_codiff")
def jvp_clifford_codiff(primals, tangents, *, spacing=None, **_):
    from .. import _clifford_ops as C

    out = np.asarray(C.clifford_codiff(primals[0], spacing=spacing), dtype=np.float64)
    tan = np.asarray(C.clifford_codiff(tangents[0], spacing=spacing), dtype=np.float64)
    return out, tan


@_jvp("clifford_reverse")
def jvp_clifford_reverse(primals, tangents, **_):
    from .. import _clifford_ops as C

    return np.asarray(C.clifford_reverse(primals[0]), dtype=np.float64), np.asarray(
        C.clifford_reverse(tangents[0]), dtype=np.float64
    )


@_jvp("clifford_grade_involution")
def jvp_clifford_grade_involution(primals, tangents, **_):
    from .. import _clifford_ops as C

    return np.asarray(C.clifford_grade_involution(primals[0]), dtype=np.float64), np.asarray(
        C.clifford_grade_involution(tangents[0]), dtype=np.float64
    )


@_jvp("clifford_conjugate")
def jvp_clifford_conjugate(primals, tangents, **_):
    from .. import _clifford_ops as C

    return np.asarray(C.clifford_conjugate(primals[0]), dtype=np.float64), np.asarray(
        C.clifford_conjugate(tangents[0]), dtype=np.float64
    )


@_jvp("clifford_grade_projection")
def jvp_clifford_grade_projection(primals, tangents, *, grade=None, k=None, **_):
    from .. import _clifford_ops as C

    a = primals[0]
    da = tangents[0]
    g = grade if grade is not None else k
    if g is None and len(primals) > 1:
        g = primals[1]
    out = np.asarray(C.clifford_grade_projection(a, grade=int(g)), dtype=np.float64)
    tan = np.asarray(C.clifford_grade_projection(da, grade=int(g)), dtype=np.float64)
    return out, tan


_CLIFFORD_EXP_TERMS = 24
_CLIFFORD_BIVECTOR_IDX = (3, 5, 6)


def _clifford_exp_powers(a64, n_terms):
    from .. import _clifford_ops as C

    gp = C.clifford_geometric_product
    p0 = np.zeros_like(a64)
    p0[..., 0] = 1.0
    powers = [p0]
    for _ in range(n_terms):
        powers.append(np.asarray(gp(powers[-1], a64), dtype=np.float64))
    return powers


@_jvp("clifford_exp")
def jvp_clifford_exp(primals, tangents, **_):
    # d exp(a)[da] = Σ_n (1/n!) Σ_{k<n} aᵏ·da·aⁿ⁻¹⁻ᵏ (validated vs FD).
    from .. import _clifford_ops as C

    gp = C.clifford_geometric_product
    a = np.asarray(primals[0], dtype=np.float64)
    da = np.asarray(tangents[0], dtype=np.float64)
    powers = _clifford_exp_powers(a, _CLIFFORD_EXP_TERMS)
    out = np.asarray(C.clifford_exp(a), dtype=np.float64)
    tan = np.zeros_like(a)
    fact = 1.0
    for n in range(1, _CLIFFORD_EXP_TERMS + 1):
        fact *= n
        for k in range(n):
            tan += np.asarray(gp(gp(powers[k], da), powers[n - 1 - k]), dtype=np.float64) / fact
    return out, tan


@_jvp("clifford_log")
def jvp_clifford_log(primals, tangents, **_):
    # Cl(3,0) closed-form rotor log (θ/2)·B̂ over the scalar+bivector subspace.
    from .. import _clifford_ops as C

    a = np.asarray(primals[0], dtype=np.float64)
    da = np.asarray(tangents[0], dtype=np.float64)
    s = a[..., 0]
    nB = np.sqrt(a[..., 3] ** 2 + a[..., 5] ** 2 + a[..., 6] ** 2)
    safe = np.where(nB > 1e-12, nB, 1.0)
    theta = np.arctan2(nB, s)
    scale = theta / safe
    denom = s * s + nB * nB
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    out = np.asarray(C.clifford_log(a), dtype=np.float64)
    dnB = sum(a[..., i] * da[..., i] for i in _CLIFFORD_BIVECTOR_IDX) / safe
    dtheta = (s * dnB - nB * da[..., 0]) / safe_denom
    dscale = dtheta / safe - theta * dnB / (safe * safe)
    tan = np.zeros_like(a)
    for i in _CLIFFORD_BIVECTOR_IDX:
        tan[..., i] = dscale * a[..., i] + scale * da[..., i]
    return out, tan


@_jvp("clifford_norm_squared")
def jvp_clifford_norm_squared(primals, tangents, **_):
    from .. import _clifford_ops as C

    a = np.asarray(primals[0], dtype=np.float64)
    da = np.asarray(tangents[0], dtype=np.float64)
    g = np.array([float(C.clifford_norm_squared(np.eye(8)[i])) for i in range(8)], dtype=np.float64)
    out = np.asarray(C.clifford_norm_squared(a), dtype=np.float64)
    tan = np.sum(2.0 * g * a * da, axis=-1)
    return out, tan


@_jvp("clifford_norm")
def jvp_clifford_norm(primals, tangents, **_):
    from .. import _clifford_ops as C

    a = np.asarray(primals[0], dtype=np.float64)
    da = np.asarray(tangents[0], dtype=np.float64)
    g = np.array([float(C.clifford_norm_squared(np.eye(8)[i])) for i in range(8)], dtype=np.float64)
    nrm = np.asarray(C.clifford_norm(a), dtype=np.float64)
    safe = np.where(nrm > 0.0, nrm, 1.0)
    out = nrm
    tan = np.sum(g * a * da, axis=-1) / safe
    return out, tan


# ─────────────────────────────────────────────────────────────────────────────
# Energy-based-model primitives (tensor-clean subset — see _ebm_ops).
# Validated against finite-difference in tests/unit/test_ebm_ops_autodiff.py.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("ebm_energy_quadratic")
def jvp_ebm_energy_quadratic(primals, tangents, **_):
    x, y = primals
    dx, dy = tangents
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    out = 0.5 * (diff * diff).sum(axis=tuple(range(1, xa.ndim))) if xa.ndim > 1 else np.asarray(0.5 * diff * diff)
    ddiff = np.asarray(dx, dtype=np.float64) - np.asarray(dy, dtype=np.float64)
    tan = (diff * ddiff).sum(axis=tuple(range(1, xa.ndim))) if xa.ndim > 1 else (diff * ddiff)
    return out, tan


@_jvp("ebm_self_verify")
def jvp_ebm_self_verify(primals, tangents, *, beta=None, **_):
    e = np.asarray(primals[0], dtype=np.float64)
    c = np.asarray(primals[1], dtype=np.float64)
    de = np.asarray(tangents[0], dtype=np.float64)
    dc = np.asarray(tangents[1], dtype=np.float64)
    event = (None,) * (c.ndim - 2)
    if beta is None:
        idx = np.argmin(e, axis=1)
        b = np.arange(e.shape[0])
        return c[b, idx], dc[b, idx]
    logits = -float(beta) * e
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    we = w[(slice(None), slice(None)) + event]
    out = (c * we).sum(axis=1)
    # dw_k = −β·w_k·(de_k − Σ_j w_j de_j)
    ebar = (w * de).sum(axis=1, keepdims=True)
    dw = -float(beta) * w * (de - ebar)
    tan = (dc * we).sum(axis=1) + (c * dw[(slice(None), slice(None)) + event]).sum(axis=1)
    return out, tan


@_jvp("ebm_refinement")
def jvp_ebm_refinement(primals, tangents, *, eta, T, **_):
    y0, grad = primals
    dy0, dgrad = tangents
    out = np.asarray(y0, dtype=np.float64) - float(eta) * int(T) * np.asarray(grad, dtype=np.float64)
    tan = np.asarray(dy0, dtype=np.float64) - float(eta) * int(T) * np.asarray(dgrad, dtype=np.float64)
    return out, tan


@_jvp("ebm_inner_step")
def jvp_ebm_inner_step(primals, tangents, *, eta, noise_scale=0.0, **_):
    y, grad = primals
    dy, dgrad = tangents
    out = np.asarray(y, dtype=np.float64) - float(eta) * np.asarray(grad, dtype=np.float64)
    tan = np.asarray(dy, dtype=np.float64) - float(eta) * np.asarray(dgrad, dtype=np.float64)
    return out, tan


@_jvp("cross_entropy_loss")
def jvp_cross_entropy_loss(
    primals,
    tangents,
    *,
    reduction="mean",
    axis=-1,
    ignore_index=-100,
    label_smoothing=0.0,
    **_,
):
    from tessera import losses as ts_losses

    logits, targets = primals
    dlogits = tangents[0]
    # This rule differentiates by central-differencing the eager loss, so the
    # eager calls must receive every kwarg that changes what that loss computes
    # — dropping them differentiates a different objective.
    kw = dict(reduction=reduction, axis=axis, ignore_index=ignore_index,
              label_smoothing=label_smoothing)
    primal = ts_losses.cross_entropy_loss(logits, targets, **kw)
    eps = 1e-6
    tangent = (
        ts_losses.cross_entropy_loss(logits + eps * dlogits, targets, **kw)
        - ts_losses.cross_entropy_loss(logits - eps * dlogits, targets, **kw)
    ) / (2.0 * eps)
    return primal, tangent


@_jvp("ddpm_noise_pred_loss")
def jvp_ddpm_noise_pred_loss(primals, tangents, *, reduction="mean", **kwargs):
    return jvp_mse_loss(primals, tangents, reduction=reduction, **kwargs)


@_jvp("score_matching_loss")
def jvp_score_matching_loss(primals, tangents, *, reduction="mean", **_):
    primal, tangent = jvp_mse_loss(primals, tangents, reduction=reduction)
    return 0.5 * primal, 0.5 * tangent


@_jvp("vlb_loss")
def jvp_vlb_loss(primals, tangents, *, reduction="mean", **_):
    return _reduce_loss(primals[0], tangents[0], reduction)


# ─────────────────────────────────────────────────────────────────────────────
# EBM4 — energy-based-model training loss JVPs.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("contrastive_divergence_loss")
def jvp_contrastive_divergence_loss(primals, tangents, *, reduction="mean", **_):
    e_pos, e_neg = primals
    de_pos, de_neg = tangents
    primal_diff = np.asarray(e_pos) - np.asarray(e_neg)
    tangent_diff = np.asarray(de_pos) - np.asarray(de_neg)
    return _reduce_loss(primal_diff, tangent_diff, reduction)


@_jvp("persistent_cd_loss")
def jvp_persistent_cd_loss(primals, tangents, *, reduction="mean", **_):
    return jvp_contrastive_divergence_loss(primals, tangents, reduction=reduction)


@_jvp("implicit_score_matching_loss")
def jvp_implicit_score_matching_loss(primals, tangents, *, reduction="mean", **_):
    score, div = primals
    dscore, ddiv = tangents
    s = np.asarray(score, dtype=np.float64)
    ds = np.asarray(dscore, dtype=np.float64)
    d = np.asarray(div, dtype=np.float64)
    dd = np.asarray(ddiv, dtype=np.float64)
    per_sample = 0.5 * (s**2).sum(axis=-1) + d
    per_sample_tan = (s * ds).sum(axis=-1) + dd
    return _reduce_loss(per_sample, per_sample_tan, reduction)


@_jvp("denoising_score_matching_loss")
def jvp_denoising_score_matching_loss(primals, tangents, *, reduction="mean", **_):
    score_noisy, y_clean, y_noisy, sigma = primals
    dscore, dyc, dyn, _dsigma = tangents
    s = np.asarray(score_noisy, dtype=np.float64)
    yc = np.asarray(y_clean, dtype=np.float64)
    yn = np.asarray(y_noisy, dtype=np.float64)
    sig2 = float(sigma) ** 2
    target = -(yn - yc) / sig2
    diff = s - target
    per_sample = 0.5 * (diff**2).sum(axis=-1)
    ds_arr = np.asarray(dscore, dtype=np.float64)
    dyc_arr = np.asarray(dyc, dtype=np.float64)
    dyn_arr = np.asarray(dyn, dtype=np.float64)
    # d(diff)/dt = ds - d(target)/dt = ds - (dyc - dyn) / sig2  (note sign on target).
    dtarget = -(dyn_arr - dyc_arr) / sig2
    ddiff = ds_arr - dtarget
    per_sample_tan = (diff * ddiff).sum(axis=-1)
    return _reduce_loss(per_sample, per_sample_tan, reduction)


@_jvp("normalize_group_advantages")
def jvp_normalize_group_advantages(primals, tangents, **kwargs):
    from tessera import rl as ts_rl

    return _numeric_jvp_rule(lambda r: ts_rl.normalize_group_advantages(r, **kwargs), primals, tangents)


@_jvp("ppo_policy_loss")
def jvp_ppo_policy_loss(primals, tangents, **kwargs):
    from tessera import rl as ts_rl

    return _numeric_jvp_rule(lambda ln, lo, adv: ts_rl.ppo_policy_loss(ln, lo, adv, **kwargs), primals, tangents)


@_jvp("grpo_policy_loss")
def jvp_grpo_policy_loss(primals, tangents, **kwargs):
    from tessera import rl as ts_rl

    if len(primals) == 2:
        return _numeric_jvp_rule(lambda ln, lo: ts_rl.grpo_policy_loss(ln, lo, **kwargs), primals, tangents)
    return _numeric_jvp_rule(
        lambda ln, lo, rewards: ts_rl.grpo_policy_loss(ln, lo, rewards, **kwargs), primals, tangents
    )


@_jvp("cispo_policy_loss")
def jvp_cispo_policy_loss(primals, tangents, **kwargs):
    from tessera import rl as ts_rl

    if len(primals) == 2:
        return _numeric_jvp_rule(lambda ln, lo: ts_rl.cispo_policy_loss(ln, lo, **kwargs), primals, tangents)
    return _numeric_jvp_rule(
        lambda ln, lo, rewards: ts_rl.cispo_policy_loss(ln, lo, rewards, **kwargs), primals, tangents
    )


# ─────────────────────────────────────────────────────────────────────────────
# JVPs paralleling the autodiff hardening pass in `vjp.py` — S11 classification
# / contrastive / sequence + S7 layers/pooling. Each is verified against
# central finite difference in `tests/unit/test_autodiff_loss_layer_coverage.py`.
# ─────────────────────────────────────────────────────────────────────────────


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


# ── S11 classification ─────────────────────────────────────────────────────


@_jvp("focal_loss")
def jvp_focal_loss(primals, tangents, *, gamma=2.0, alpha=None, reduction="mean", **_):
    logits, targets = primals
    dlogits = tangents[0]
    logits_arr = np.asarray(logits).astype(np.float64, copy=False)
    targets_arr = np.asarray(targets).astype(np.int64)
    p = _softmax(logits_arr, axis=-1)
    flat_p = p.reshape(-1, p.shape[-1])
    idx = targets_arr.reshape(-1)
    rng = np.arange(idx.size)
    pt = np.maximum(flat_p[rng, idx], 1e-12)
    loss = -((1.0 - pt) ** gamma) * np.log(pt)
    if alpha is not None:
        loss = float(alpha) * loss
    loss = loss.reshape(targets_arr.shape)

    # dpt/dlogits via softmax Jacobian, applied to `dlogits` tangent.
    flat_dlogits = np.asarray(dlogits).astype(np.float64).reshape(flat_p.shape)
    dpt = pt * (flat_dlogits[rng, idx] - np.sum(flat_p * flat_dlogits, axis=-1))
    one_minus_pt = 1.0 - pt
    dL_dpt = gamma * np.power(one_minus_pt, gamma - 1.0) * np.log(pt) - np.power(one_minus_pt, gamma) / pt
    if alpha is not None:
        dL_dpt = float(alpha) * dL_dpt
    tangent = (dL_dpt * dpt).reshape(targets_arr.shape)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("label_smoothed_cross_entropy")
def jvp_label_smoothed_cross_entropy(primals, tangents, *, smoothing=0.1, reduction="mean", **_):
    logits, targets = primals
    dlogits = tangents[0]
    logits_arr = np.asarray(logits).astype(np.float64, copy=False)
    targets_arr = np.asarray(targets).astype(np.int64)
    n_classes = logits_arr.shape[-1]
    smooth = float(smoothing)
    one_hot = np.full(targets_arr.shape + (n_classes,), smooth / max(1, n_classes - 1), dtype=np.float64)
    np.put_along_axis(one_hot, targets_arr[..., None], 1.0 - smooth, axis=-1)

    sm = _softmax(logits_arr, axis=-1)
    log_sm = np.log(np.maximum(sm, 1e-12))
    loss = -np.sum(one_hot * log_sm, axis=-1)

    dlog_sm = np.asarray(dlogits) - np.sum(sm * np.asarray(dlogits), axis=-1, keepdims=True)
    tangent = -np.sum(one_hot * dlog_sm, axis=-1)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("kl_divergence")
def jvp_kl_divergence(primals, tangents, *, reduction="mean", **_):
    p_log, q = primals
    dp_log, dq = tangents
    p_log = np.asarray(p_log, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    dp_log = np.asarray(dp_log, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    p = np.exp(p_log)
    log_q = np.log(np.maximum(q, 1e-12))
    loss = np.sum(p * (p_log - log_q), axis=-1)

    # d/dp_log [ exp(p_log)*(p_log - log_q) ] = p*(p_log - log_q + 1)
    # d/dq    [ -exp(p_log) * log_q ]         = -p / q
    tangent = np.sum(
        p * (p_log - log_q + 1.0) * dp_log - (p / np.maximum(q, 1e-12)) * dq,
        axis=-1,
    )
    return _reduce_loss(loss, tangent, reduction)


# ── S11 contrastive ─────────────────────────────────────────────────────────


@_jvp("triplet_loss")
def jvp_triplet_loss(primals, tangents, *, margin=1.0, reduction="mean", **_):
    a, p, n = (np.asarray(t, dtype=np.float64) for t in primals)
    da, dp, dn = (np.asarray(t, dtype=np.float64) for t in tangents)
    d_ap = np.linalg.norm(a - p, axis=-1)
    d_an = np.linalg.norm(a - n, axis=-1)
    raw = d_ap - d_an + float(margin)
    active = (raw > 0).astype(np.float64)
    loss = np.maximum(0.0, raw)

    safe_ap = np.maximum(d_ap, 1e-12)
    safe_an = np.maximum(d_an, 1e-12)
    diff_ap = a - p
    diff_an = a - n
    # d ||a-p|| / d a = (a-p)/||a-p||
    tan_ap = np.sum(diff_ap * (da - dp), axis=-1) / safe_ap
    tan_an = np.sum(diff_an * (da - dn), axis=-1) / safe_an
    tangent = active * (tan_ap - tan_an)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("contrastive_loss")
def jvp_contrastive_loss(primals, tangents, *, margin=1.0, reduction="mean", **_):
    a, b, t = primals
    da, db, _dt = tangents
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    da = np.asarray(da, dtype=np.float64)
    db = np.asarray(db, dtype=np.float64)
    diff = a - b
    dist = np.linalg.norm(diff, axis=-1)
    margin_active = np.maximum(0.0, float(margin) - dist)
    loss = t * dist * dist + (1.0 - t) * margin_active * margin_active

    safe = np.maximum(dist, 1e-12)
    tan_dist = np.sum(diff * (da - db), axis=-1) / safe
    tangent = (2.0 * t * dist - 2.0 * (1.0 - t) * margin_active) * tan_dist
    return _reduce_loss(loss, tangent, reduction)


@_jvp("cosine_embedding_loss")
def jvp_cosine_embedding_loss(primals, tangents, *, margin=0.0, reduction="mean", **_):
    a, b, t = primals
    da, db, _dt = tangents
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    da = np.asarray(da, dtype=np.float64)
    db = np.asarray(db, dtype=np.float64)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb + 1e-12
    cos = np.sum(a * b, axis=-1) / denom

    pos_mask = (t > 0).astype(np.float64)
    neg_active = ((cos > float(margin)) & (t <= 0)).astype(np.float64)
    loss = pos_mask * (1.0 - cos) + (1.0 - pos_mask) * np.maximum(0.0, cos - float(margin))
    dL_dcos = -pos_mask + neg_active

    # dcos/da · da = (b · da) / denom - cos * (a · da) / na^2
    dot_a_da = np.sum(a * da, axis=-1)
    dot_b_db = np.sum(b * db, axis=-1)
    dot_a_b_da = np.sum(b * da, axis=-1)
    dot_b_a_db = np.sum(a * db, axis=-1)
    safe_na2 = np.maximum(na * na, 1e-12)
    safe_nb2 = np.maximum(nb * nb, 1e-12)
    dcos = (dot_a_b_da / denom - cos * dot_a_da / safe_na2) + (dot_b_a_db / denom - cos * dot_b_db / safe_nb2)
    tangent = dL_dcos * dcos
    return _reduce_loss(loss, tangent, reduction)


@_jvp("info_nce_loss")
def jvp_info_nce_loss(primals, tangents, *, temperature=0.1, reduction="mean", **_):
    q, p, n = (np.asarray(t, dtype=np.float64) for t in primals)
    dq, dp, dn = (np.asarray(t, dtype=np.float64) for t in tangents)
    pos = np.sum(q * p, axis=-1, keepdims=True)
    neg = np.einsum("bd,bkd->bk", q, n)
    logits = np.concatenate([pos, neg], axis=-1) / float(temperature)
    sm = _softmax(logits, axis=-1)
    one_hot = np.zeros_like(sm)
    one_hot[:, 0] = 1.0
    log_sm = np.log(np.maximum(sm, 1e-12))
    loss = -np.sum(one_hot * log_sm, axis=-1)

    # Tangent of the logits.
    dpos = (np.sum(dq * p + q * dp, axis=-1, keepdims=True)) / float(temperature)
    dneg = (np.einsum("bd,bkd->bk", dq, n) + np.einsum("bd,bkd->bk", q, dn)) / float(temperature)
    dlogits = np.concatenate([dpos, dneg], axis=-1)
    # d log_sm = dlogits - sum(sm * dlogits)
    dlog_sm = dlogits - np.sum(sm * dlogits, axis=-1, keepdims=True)
    tangent = -np.sum(one_hot * dlog_sm, axis=-1)
    return _reduce_loss(loss, tangent, reduction)


# ── S11 sequence ────────────────────────────────────────────────────────────


@_jvp("seq2seq_loss")
def jvp_seq2seq_loss(primals, tangents, *, reduction="mean", **_):
    """Forward-mode of masked cross-entropy. Tangents only flow through logits."""
    logits, targets = primals[:2]
    mask = primals[2] if len(primals) > 2 else None
    dlogits = tangents[0]
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    sm = _softmax(logits_arr, axis=-1)
    log_sm = np.log(np.maximum(sm, 1e-12))
    loss = -np.take_along_axis(log_sm, targets_arr[..., None], axis=-1).squeeze(-1)
    dlog_sm = np.asarray(dlogits) - np.sum(sm * np.asarray(dlogits), axis=-1, keepdims=True)
    tangent = -np.take_along_axis(dlog_sm, targets_arr[..., None], axis=-1).squeeze(-1)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64)
        loss = loss * m
        tangent = tangent * m
        if reduction == "mean":
            _total = float(np.sum(m))
            # Only the ZERO case is clamped (review on #697). `max(sum, 1.0)`
            # also rescaled every sub-unit mask sum, so a float mask like
            # [0.1, 0.1] normalised by 1.0 instead of 0.2. At sum == 0 the
            # masked terms are already zero, so dividing by 1.0 yields the
            # same 0.0 as before -- this changes only the fractional case.
            denom = _total if _total > 0.0 else 1.0
            return np.sum(loss) / denom, np.sum(tangent) / denom
        if reduction == "sum":
            return np.sum(loss), np.sum(tangent)
        return loss, tangent
    return _reduce_loss(loss, tangent, reduction)


# ── S7 normalizations ───────────────────────────────────────────────────────


def _norm_jvp(x: np.ndarray, dx: np.ndarray, axes: tuple[int, ...], eps: float):
    n = float(np.prod([x.shape[ax] for ax in axes]))
    mean = x.mean(axis=axes, keepdims=True)
    var = x.var(axis=axes, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    centered = x - mean
    x_hat = centered * inv_std

    dmean = dx.mean(axis=axes, keepdims=True)
    dvar = (2.0 / n) * np.sum((x - mean) * (dx - dmean), axis=axes, keepdims=True)
    dinv_std = -0.5 * np.power(var + eps, -1.5) * dvar
    dx_hat = (dx - dmean) * inv_std + centered * dinv_std
    return x_hat, dx_hat


@_jvp("group_norm")
def jvp_group_norm(primals, tangents, *, eps=1e-5, **_):
    x, num_groups = primals[:2]
    dx = tangents[0]
    x_arr = np.asarray(x, dtype=np.float32)
    dx_arr = np.asarray(dx, dtype=np.float32)
    n, c = x_arr.shape[:2]
    grouped_x = x_arr.reshape(n, num_groups, c // num_groups, *x_arr.shape[2:])
    grouped_dx = dx_arr.reshape(grouped_x.shape)
    reduce_axes = tuple(range(2, grouped_x.ndim))
    y_hat, dy_hat = _norm_jvp(grouped_x, grouped_dx, reduce_axes, eps)
    return y_hat.reshape(x_arr.shape), dy_hat.reshape(x_arr.shape)


@_jvp("instance_norm")
def jvp_instance_norm(primals, tangents, *, eps=1e-5, **_):
    x = primals[0]
    dx = tangents[0]
    x_arr = np.asarray(x, dtype=np.float32)
    dx_arr = np.asarray(dx, dtype=np.float32)
    reduce_axes = tuple(range(2, x_arr.ndim))
    return _norm_jvp(x_arr, dx_arr, reduce_axes, eps)


# ── S7 layers ───────────────────────────────────────────────────────────────


@_jvp("lora_linear")
def jvp_lora_linear(primals, tangents, *, alpha=1.0, **_):
    x, weight, lora_a, lora_b = primals[:4]
    dx, dW, dA, dB = tangents[:4]
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    a = np.asarray(lora_a, dtype=np.float64)
    b = np.asarray(lora_b, dtype=np.float64)
    rank = a.shape[-1]
    scale = float(alpha) / max(1, rank)
    y = x @ weight + ((x @ a) @ b) * scale
    dy = (
        np.asarray(dx) @ weight
        + x @ np.asarray(dW)
        + ((np.asarray(dx) @ a + x @ np.asarray(dA)) @ b) * scale
        + ((x @ a) @ np.asarray(dB)) * scale
    )
    return y, dy


# ── S7 pooling ──────────────────────────────────────────────────────────────


def _pair(value):
    if isinstance(value, int):
        return (value, value)
    return tuple(value)


@_jvp("max_pool")
def jvp_max_pool(primals, tangents, *, stride=None, padding=0, **_):
    x = primals[0]
    kernel_size = primals[1]
    dx = tangents[0]
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride if stride is not None else kernel_size)
    ph, pw = _pair(padding)
    n, c, h, w = x_arr.shape
    if ph or pw:
        padded = np.pad(x_arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
        padded_dx = np.pad(dx_arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    else:
        padded, padded_dx = x_arr, dx_arr
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (w + 2 * pw - kw) // sw + 1
    y = np.zeros((n, c, out_h, out_w), dtype=np.float64)
    dy = np.zeros_like(y)
    for i in range(out_h):
        for j in range(out_w):
            window = padded[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            window_dx = padded_dx[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            y[:, :, i, j] = window.max(axis=(2, 3))
            flat = window.reshape(n, c, -1)
            dx_flat = window_dx.reshape(n, c, -1)
            argmax = np.argmax(flat, axis=-1)
            for b in range(n):
                for ch in range(c):
                    dy[b, ch, i, j] = dx_flat[b, ch, argmax[b, ch]]
    return y, dy


# ── S7 conv1d ──────────────────────────────────────────────────────────────


@_jvp("conv1d")
def jvp_conv1d(primals, tangents, *, stride=1, padding=0, dilation=1, groups=1, **_):
    """Forward-mode for Conv1d.

    Conv1d is bilinear in (x, W), so the tangent decomposes as

        dy = conv1d(dx, W) + conv1d(x, dW) + dbias

    We import the fp64 helper from the VJP module to avoid recomputing
    the forward path twice through `nn.functional.conv1d` (which casts to
    fp32 and would inject quantization noise into the tangent).
    """
    from tessera.autodiff.vjp import _conv1d_forward_fp64

    x = np.asarray(primals[0], dtype=np.float64)
    w = np.asarray(primals[1], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    dW = np.asarray(tangents[1], dtype=np.float64)

    bias = primals[2] if len(primals) > 2 and primals[2] is not None else None
    dbias = tangents[2] if len(tangents) > 2 and tangents[2] is not None else None

    kw = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
    y = _conv1d_forward_fp64(x, w, **kw)
    dy = _conv1d_forward_fp64(dx, w, **kw) + _conv1d_forward_fp64(x, dW, **kw)
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64).reshape(1, -1, 1)
        if dbias is not None:
            dy = dy + np.asarray(dbias, dtype=np.float64).reshape(1, -1, 1)
    return y, dy


@_jvp("avg_pool")
def jvp_avg_pool(primals, tangents, *, stride=None, padding=0, **_):
    x = primals[0]
    kernel_size = primals[1]
    dx = tangents[0]
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride if stride is not None else kernel_size)
    ph, pw = _pair(padding)
    n, c, h, w = x_arr.shape
    if ph or pw:
        padded = np.pad(x_arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        padded_dx = np.pad(dx_arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    else:
        padded, padded_dx = x_arr, dx_arr
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (w + 2 * pw - kw) // sw + 1
    y = np.zeros((n, c, out_h, out_w), dtype=np.float64)
    dy = np.zeros_like(y)
    for i in range(out_h):
        for j in range(out_w):
            window = padded[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            window_dx = padded_dx[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            y[:, :, i, j] = window.mean(axis=(2, 3))
            dy[:, :, i, j] = window_dx.mean(axis=(2, 3))
    return y, dy


# ─────────────────────────────────────────────────────────────────────────────
# Forward-mode tape — single-pass through the function; collects (primal,
# tangent) pairs per recorded op and returns the final (primal_out,
# tangent_out) for the function's value.
#
# This is intentionally narrow: it only intercepts ops that have a JVP
# registered. Ops without one raise on tape-exit if they're on the
# gradient path.
# ─────────────────────────────────────────────────────────────────────────────


def jvp(fn: Callable, primals, tangents) -> Tuple[Any, Any]:
    """Compute ``(fn(primals), fn'(primals) @ tangents)`` via forward-mode.

    The canonical op wrapper propagates primal/tangent pairs through registered
    JVP rules in one execution. An active operation without a rule fails closed;
    this API never silently substitutes a finite-difference product.
    """
    primal_values = primals if isinstance(primals, tuple) else (primals,)
    tangent_values = tangents if isinstance(tangents, tuple) else (tangents,)
    if len(primal_values) != len(tangent_values):
        raise ValueError("primals and tangents must have matching arity")
    from tessera.compiler.jit import JitFn
    from tessera.compiler.native_public_jvp import requires_native_jvp, native_public_jvp
    if isinstance(fn, JitFn) and requires_native_jvp(fn):
        from .tape import _ACTIVE_TAPE
        if _ACTIVE_JVP.get() is not None or _ACTIVE_TAPE.get() is not None:
            raise TesseraAutodiffError(
                "nested native JVP requires a compiler-owned higher-order product")
        return native_public_jvp(fn, primal_values, tangent_values)
    converted = tuple(np.asarray(value) for value in primal_values)
    trace = _JVPTrace()
    for primal, tangent in zip(converted, tangent_values):
        tangent_array = np.asarray(tangent)
        if tangent_array.shape != primal.shape:
            raise ValueError("primal and tangent shapes must match")
        trace.bind(primal, tangent_array)
    outer = _ACTIVE_JVP.get()
    token = _ACTIVE_JVP.set(trace)
    try:
        primal_out = fn(*converted) if isinstance(primals, tuple) else fn(converted[0])
    finally:
        _ACTIVE_JVP.reset(token)
    if isinstance(primal_out, tuple):
        tuple_tangents = tuple(
            trace.tangent_for(_forward_value(value)) for value in primal_out
        )
        if any(value is None for value in tuple_tangents):
            raise TesseraAutodiffError("function output has no active tangent path")
        if outer is not None:
            for value in tuple_tangents:
                outer.publish_nested(value)
        return primal_out, tuple_tangents
    scalar_tangent = trace.tangent_for(_forward_value(primal_out))
    if scalar_tangent is None:
        # A genuinely tangent-free output is zero -- `fn` ignored its input,
        # and that is a real answer. But an output whose path a NESTED
        # forward trace swallowed is not zero, it is unknown, and returning
        # zero there made `jvp(jvp(f))` silently report 0.0 for a function
        # with a good second derivative. The tuple branch above already
        # refused this case; only the scalar branch failed open.
        # Output-path-specific: refuse only when the value being returned IS
        # a tangent that a nested `jvp` produced. That is the shadowing case
        # -- `jvp(jvp(f))` returns the inner call's tangent verbatim -- and
        # nothing else is.
        if id(_forward_value(primal_out)) in trace.shadowed_ids:
            raise TesseraAutodiffError(
                "jvp: the output's tangent path was consumed by a nested "
                "forward-mode trace, so this call cannot see it. Returning "
                "zero here would be a silently wrong derivative -- the "
                "forward-mode counterpart of the reverse-over-reverse case "
                "AD-WEIL-1/MSW-1 refuses.\n"
                "Forward-over-forward is not composable this way: "
                "`_ACTIVE_JVP` is a single trace, so the inner call captures "
                "every tessera.ops.* call and the outer one sees none.\n"
                "For higher-order derivatives use the jet surface, which "
                "evaluates all orders in ONE pass: "
                "`tessera.autodiff.jet_trace` with `laplacian_exact` / "
                "`TruncatedJet`, or `hvp` for a Hessian-vector product."
            )
        scalar_tangent = np.zeros_like(np.asarray(primal_out), dtype=np.float64)
    if outer is not None:
        outer.publish_nested(scalar_tangent)
    return np.asarray(primal_out), scalar_tangent


# ─────────────────────────────────────────────────────────────────────────────
# JVPs paralleling the deferred-VJP follow-up. CTC's JVP routes through the
# VJP via the scalar-loss "double backward" trick — same approach
# `torch.autograd.functional.jvp` uses internally. The naive forward-mode
# pass through forward-backward DP would be O(T²·V²) per batch; the
# contraction approach is one VJP call per element instead.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("ctc_loss")
def jvp_ctc_loss(primals, tangents, *, blank=0, reduction="mean", **_):
    """Forward-mode CTC via VJP contraction.

    For a scalar loss L = L(x), the directional derivative in tangent v is

        L'(x) · v = ∇L(x) · v

    so once we have a VJP that returns ∇L, the JVP is a dot product. CTC
    decouples per batch element (`L_b` only depends on `log_probs[:, b, :]`),
    so per-batch raw gradients give per-batch tangents — even when
    `reduction='none'` and the "loss" is a length-B vector.

    We obtain raw per-batch gradients by calling the VJP with
    `reduction='sum'` and `dout=1.0`: that path sets every batch's
    cotangent to 1, so `grad_lp[t, b, v] = dL_b/dlog_probs[t, b, v]` exactly.
    Then we contract with the tangent and apply the user's reduction.

    Cost: one CTC VJP call (= one forward + one backward pass per batch
    element) — independent of the tangent's sparsity. This is the same
    cost as the corresponding VJP, so for scalar reductions you can swap
    `vjp` ↔ `jvp` freely.
    """
    from tessera import losses as ts_losses
    from tessera.autodiff.vjp import get_vjp

    log_probs = primals[0]
    targets = primals[1]
    input_lengths = primals[2]
    target_lengths = primals[3]
    dlog_probs = np.asarray(tangents[0], dtype=np.float64)

    primal = ts_losses.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank,
        reduction=reduction,
    )

    # Raw per-batch gradient: with reduction='sum' and dout=1.0 the per-batch
    # cotangent is uniformly 1, so the VJP returns exactly dL_b/dlog_probs.
    ctc_vjp = get_vjp("ctc_loss")
    if ctc_vjp is None:
        raise RuntimeError("ctc_loss VJP is not registered")
    grad_lp_raw, *_ = ctc_vjp(
        1.0,
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank,
        reduction="sum",
    )

    # Per-batch dot product: contract over time (axis 0) and vocab (axis 2).
    per_batch_tan = np.sum(grad_lp_raw * dlog_probs, axis=(0, 2))

    if reduction == "mean":
        return primal, per_batch_tan.mean()
    if reduction == "sum":
        return primal, per_batch_tan.sum()
    # 'none' — per-element tangent matches the per-element primal shape.
    return primal, per_batch_tan


@_jvp("js_divergence")
def jvp_js_divergence(primals, tangents, *, reduction="mean", **_):
    """Forward-mode for Jensen-Shannon. Same closed form as the VJP."""
    p_arr, q_arr = (np.asarray(t, dtype=np.float64) for t in primals)
    dp, dq = (np.asarray(t, dtype=np.float64) for t in tangents)
    m = 0.5 * (p_arr + q_arr)
    log_p_m = np.log(np.maximum(p_arr, 1e-12)) - np.log(np.maximum(m, 1e-12))
    log_q_m = np.log(np.maximum(q_arr, 1e-12)) - np.log(np.maximum(m, 1e-12))
    kl_pm = np.sum(p_arr * log_p_m, axis=-1)
    kl_qm = np.sum(q_arr * log_q_m, axis=-1)
    loss = 0.5 * (kl_pm + kl_qm)

    # Cross-terms cancel: dJS/dp_i = ½ log(p_i/m_i), dJS/dq_i = ½ log(q_i/m_i).
    tangent = np.sum(0.5 * log_p_m * dp + 0.5 * log_q_m * dq, axis=-1)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("wasserstein_distance")
def jvp_wasserstein_distance(primals, tangents, *, reduction="mean", **_):
    """Forward-mode Wasserstein-1: route the tangent through the same sort
    permutations as the primal."""
    x_arr, y_arr = (np.asarray(t, dtype=np.float64) for t in primals)
    dx, dy = (np.asarray(t, dtype=np.float64) for t in tangents)
    pi_x = np.argsort(x_arr, axis=-1)
    pi_y = np.argsort(y_arr, axis=-1)
    x_sorted = np.take_along_axis(x_arr, pi_x, axis=-1)
    y_sorted = np.take_along_axis(y_arr, pi_y, axis=-1)
    dx_sorted = np.take_along_axis(dx, pi_x, axis=-1)
    dy_sorted = np.take_along_axis(dy, pi_y, axis=-1)
    diff = x_sorted - y_sorted
    sign_diff = np.sign(diff)
    loss = np.mean(np.abs(diff), axis=-1)
    tangent = np.mean(sign_diff * (dx_sorted - dy_sorted), axis=-1)
    return _reduce_loss(loss, tangent, reduction)


@_jvp("nt_xent_loss")
def jvp_nt_xent_loss(primals, tangents, *, temperature=0.5, reduction="mean", **_):
    """Forward-mode NT-Xent.

    Pushes `dz` through L2-normalize → Gram → masked log_softmax → positive
    mean. The math mirrors the VJP's chain: the only direction-dependent
    intermediate is `du = (dz - u(u·dz)) / ||z||` (the Jacobian of L2
    normalize applied to the tangent).
    """
    from tessera.autodiff.vjp import _nt_xent_forward_state

    z = np.asarray(primals[0], dtype=np.float64)
    labels = primals[1]
    dz = np.asarray(tangents[0], dtype=np.float64)
    state = _nt_xent_forward_state(z, labels, temperature)
    u, n, sm, pos, K = state["u"], state["n"], state["sm"], state["pos"], state["K"]
    B = z.shape[0]

    # Tangent of the L2 normalize.
    proj = np.sum(dz * u, axis=-1, keepdims=True)
    du = (dz - u * proj) / n

    # Tangent of S = u uᵀ / τ.
    dS = ((du @ u.T) + (u @ du.T)) / float(temperature)
    np.fill_diagonal(dS, 0.0)  # diagonal stays masked at -∞ (no flow).

    # Tangent of log_softmax along last axis: dLP[i, j] = dS[i, j] - Σ_k sm[i,k] dS[i,k].
    sum_sm_dS = np.sum(sm * dS, axis=-1, keepdims=True)
    dLP = dS - sum_sm_dS

    # Per-row primal loss + tangent.
    log_sm = np.where(np.isfinite(sm) & (sm > 0), np.log(np.maximum(sm, 1e-12)), 0.0)
    loss_per_row = -np.sum(np.where(pos, log_sm, 0.0), axis=-1) / K
    no_pos = pos.sum(axis=-1) == 0
    loss_per_row = np.where(no_pos, 0.0, loss_per_row)
    tan_per_row = -np.sum(np.where(pos, dLP, 0.0), axis=-1) / K
    tan_per_row = np.where(no_pos, 0.0, tan_per_row)

    return _reduce_loss(loss_per_row, tan_per_row, reduction)


# ─────────────────────────────────────────────────────────────────────────────
# Sprint 1 — S6 collective JVPs (paralleling the VJPs in `vjp.py`).
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("psum")
def jvp_psum(primals, tangents, axis_name=None, **_):
    arr = np.asarray(primals[0])
    dval = np.asarray(tangents[0])
    return np.sum(arr, axis=0), np.sum(dval, axis=0)


@_jvp("pmean")
def jvp_pmean(primals, tangents, axis_name=None, **_):
    arr = np.asarray(primals[0])
    dval = np.asarray(tangents[0])
    return np.mean(arr, axis=0), np.mean(dval, axis=0)


@_jvp("pmax")
def jvp_pmax(primals, tangents, axis_name=None, **_):
    arr = np.asarray(primals[0]).astype(np.float64, copy=False)
    dval = np.asarray(tangents[0]).astype(np.float64, copy=False)
    m = np.max(arr, axis=0)
    mask = (arr == m[None]).astype(np.float64)
    counts = mask.sum(axis=0)
    tan = np.sum(mask * dval, axis=0) / np.maximum(counts, 1.0)
    return m, tan


@_jvp("pmin")
def jvp_pmin(primals, tangents, axis_name=None, **_):
    arr = np.asarray(primals[0]).astype(np.float64, copy=False)
    dval = np.asarray(tangents[0]).astype(np.float64, copy=False)
    m = np.min(arr, axis=0)
    mask = (arr == m[None]).astype(np.float64)
    counts = mask.sum(axis=0)
    tan = np.sum(mask * dval, axis=0) / np.maximum(counts, 1.0)
    return m, tan


@_jvp("collective_permute")
def jvp_collective_permute(primals, tangents, **kw):
    arr = np.asarray(primals[0])
    pairs = primals[1] if len(primals) > 1 else kw.get("pairs", [])
    dval = np.asarray(tangents[0])
    out = np.empty_like(arr)
    dout = np.empty_like(dval)
    for src, dst in pairs:
        out[int(dst)] = arr[int(src)]
        dout[int(dst)] = dval[int(src)]
    return out, dout


@_jvp("broadcast_to_axis")
def jvp_broadcast_to_axis(primals, tangents, *, axis_size, axis=0, **_):
    val = np.asarray(primals[0])
    dval = np.asarray(tangents[0])
    out = np.stack([val for _ in range(int(axis_size))], axis=axis)
    dout = np.stack([dval for _ in range(int(axis_size))], axis=axis)
    return out, dout


# ─────────────────────────────────────────────────────────────────────────────
# Sprint 2 — stateful optimizer JVPs.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("momentum")
def jvp_momentum(primals, tangents, *, lr, momentum=0.9, **_):
    params, grads = primals[0], primals[1]
    state = primals[2] if len(primals) > 2 else None
    dparams, dgrads = tangents[0], tangents[1]
    dstate = tangents[2] if len(tangents) > 2 else None

    velocity = state["velocity"] if state is not None and "velocity" in state else np.zeros_like(np.asarray(params))
    dvelocity = (
        dstate["velocity"] if (dstate is not None and "velocity" in dstate) else np.zeros_like(np.asarray(params))
    )
    new_velocity = float(momentum) * np.asarray(velocity) + np.asarray(grads)
    d_new_velocity = float(momentum) * np.asarray(dvelocity) + np.asarray(dgrads)
    new_params = np.asarray(params) - float(lr) * new_velocity
    d_new_params = np.asarray(dparams) - float(lr) * d_new_velocity
    return new_params, d_new_params


@_jvp("nesterov")
def jvp_nesterov(primals, tangents, *, lr, momentum=0.9, **_):
    params, grads = primals[0], primals[1]
    state = primals[2] if len(primals) > 2 else None
    dparams, dgrads = tangents[0], tangents[1]
    dstate = tangents[2] if len(tangents) > 2 else None

    velocity = state["velocity"] if state is not None and "velocity" in state else np.zeros_like(np.asarray(params))
    dvelocity = (
        dstate["velocity"] if (dstate is not None and "velocity" in dstate) else np.zeros_like(np.asarray(params))
    )
    m = float(momentum)
    new_velocity = m * np.asarray(velocity) + np.asarray(grads)
    look_ahead = np.asarray(grads) + m * new_velocity
    d_new_velocity = m * np.asarray(dvelocity) + np.asarray(dgrads)
    d_look_ahead = np.asarray(dgrads) + m * d_new_velocity
    new_params = np.asarray(params) - float(lr) * look_ahead
    d_new_params = np.asarray(dparams) - float(lr) * d_look_ahead
    return new_params, d_new_params


@_jvp("adam")
def jvp_adam(primals, tangents, *, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, step=1, **_):
    param, grad, moment1, moment2 = (np.asarray(x, dtype=np.float64) for x in primals)
    dparam, dgrad, dmoment1, dmoment2 = (np.asarray(x, dtype=np.float64) for x in tangents)
    b1, b2 = float(beta1), float(beta2)
    m_new = b1 * moment1 + (1.0 - b1) * grad
    v_new = b2 * moment2 + (1.0 - b2) * grad * grad
    dm_new = b1 * dmoment1 + (1.0 - b1) * dgrad
    dv_new = b2 * dmoment2 + 2.0 * (1.0 - b2) * grad * dgrad
    bc1 = 1.0 - b1 ** int(step)
    bc2 = 1.0 - b2 ** int(step)
    m_hat = m_new / bc1
    v_hat = v_new / bc2
    dm_hat = dm_new / bc1
    dv_hat = dv_new / bc2
    sqrt_v = np.sqrt(v_hat)
    denom = sqrt_v + float(eps)
    update = m_hat / denom
    dsqrt_v = dv_hat / (2.0 * np.maximum(sqrt_v, 1e-12))
    dupdate = (dm_hat * denom - m_hat * dsqrt_v) / (denom * denom)
    return (
        param - float(lr) * update,
        m_new,
        v_new,
    ), (
        dparam - float(lr) * dupdate,
        dm_new,
        dv_new,
    )


@_jvp("adamw")
def jvp_adamw(primals, tangents, *, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, **_):
    params, grads = primals[0], primals[1]
    state = primals[2] if len(primals) > 2 else None
    dparams, dgrads = tangents[0], tangents[1]
    dstate = tangents[2] if len(tangents) > 2 else None

    p = np.asarray(params, dtype=np.float64)
    g = np.asarray(grads, dtype=np.float64)
    dp = np.asarray(dparams, dtype=np.float64)
    dg = np.asarray(dgrads, dtype=np.float64)
    if state is None:
        m_prev = np.zeros_like(p)
        v_prev = np.zeros_like(p)
        step = 0
    else:
        m_prev = np.asarray(state["m"], dtype=np.float64)
        v_prev = np.asarray(state["v"], dtype=np.float64)
        step = int(state["step"])
    if dstate is None:
        dm_prev = np.zeros_like(p)
        dv_prev = np.zeros_like(p)
    else:
        dm_prev = np.asarray(dstate.get("m", np.zeros_like(p)), dtype=np.float64)
        dv_prev = np.asarray(dstate.get("v", np.zeros_like(p)), dtype=np.float64)

    step += 1
    b1, b2 = float(beta1), float(beta2)
    m_new = b1 * m_prev + (1.0 - b1) * g
    v_new = b2 * v_prev + (1.0 - b2) * g * g
    dm_new = b1 * dm_prev + (1.0 - b1) * dg
    dv_new = b2 * dv_prev + (1.0 - b2) * 2.0 * g * dg
    bc1 = 1.0 - b1**step
    bc2 = 1.0 - b2**step
    m_hat = m_new / bc1
    v_hat = v_new / bc2
    dm_hat = dm_new / bc1
    dv_hat = dv_new / bc2
    sqrt_v = np.sqrt(v_hat)
    denom = sqrt_v + float(eps)
    update = m_hat / denom
    dsqrt_v = dv_hat / (2.0 * np.maximum(sqrt_v, 1e-12))
    dupdate = (dm_hat * denom - m_hat * dsqrt_v) / (denom * denom)
    p_decay = p * (1.0 - float(lr) * float(weight_decay))
    dp_decay = dp * (1.0 - float(lr) * float(weight_decay))
    new_params = p_decay - float(lr) * update
    d_new_params = dp_decay - float(lr) * dupdate
    return new_params, d_new_params


@_jvp("lion")
def jvp_lion(primals, tangents, *, lr=1e-4, beta1=0.9, beta2=0.99, weight_decay=0.0, **_):
    params, grads = primals[0], primals[1]
    state = primals[2] if len(primals) > 2 else None
    dparams, dgrads = tangents[0], tangents[1]
    dstate = tangents[2] if len(tangents) > 2 else None

    p = np.asarray(params, dtype=np.float64)
    g = np.asarray(grads, dtype=np.float64)
    dp = np.asarray(dparams, dtype=np.float64)
    if state is None:
        m_prev = np.zeros_like(p)
    else:
        m_prev = np.asarray(state["m"], dtype=np.float64)
    dm_prev = np.zeros_like(p) if dstate is None else np.asarray(dstate.get("m", np.zeros_like(p)), dtype=np.float64)
    update = float(beta1) * m_prev + (1.0 - float(beta1)) * g
    new_m = float(beta2) * m_prev + (1.0 - float(beta2)) * g
    _dnew_m = float(beta2) * dm_prev + (1.0 - float(beta2)) * np.asarray(dgrads, dtype=np.float64)
    decay = 1.0 - float(lr) * float(weight_decay)
    return p * decay - float(lr) * np.sign(update), dp * decay


@_jvp("adafactor")
def jvp_adafactor(primals, tangents, *, lr=1e-3, beta2=0.999, eps=1e-30, **kwargs):
    from tessera import optim as ts_optim

    params, grads = primals[0], primals[1]
    state = primals[2] if len(primals) > 2 else None
    dparams, dgrads = tangents[0], tangents[1]
    dstate = tangents[2] if len(tangents) > 2 else None

    def forward(p, g, s):
        return ts_optim.adafactor(p, g, s, lr=lr, beta2=beta2, eps=eps, **kwargs)[0]

    primal = forward(params, grads, state)
    # The forward's state/compute path is float32 (`compute_dtype="fp32"`),
    # so the FD step must respect fp32's noise floor: central differences
    # with h=1e-6 are dominated by ~1e-7 rounding (measured rel error
    # ~2e-2); h=1e-3 sits near the fp32 optimum (measured ~6e-6).
    # AD-LAW-1l finding, 2026-08-19.
    h = 1e-3
    plus = forward(
        np.asarray(params, dtype=np.float64) + h * np.asarray(dparams, dtype=np.float64),
        np.asarray(grads, dtype=np.float64) + h * np.asarray(dgrads, dtype=np.float64),
        _tree_add_scaled(state, dstate, h),
    )
    minus = forward(
        np.asarray(params, dtype=np.float64) - h * np.asarray(dparams, dtype=np.float64),
        np.asarray(grads, dtype=np.float64) - h * np.asarray(dgrads, dtype=np.float64),
        _tree_add_scaled(state, dstate, -h),
    )
    return primal, (np.asarray(plus, dtype=np.float64) - np.asarray(minus, dtype=np.float64)) / (2.0 * h)


# ─────────────────────────────────────────────────────────────────────────────
# Sprint 3 — Memory architecture: differentiable `memory_read` JVP.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("memory_read")
def jvp_memory_read(primals, tangents, *, top_k=1, normalize=True, **_):
    """Forward-mode for `memory_read`.

    Tangents flow through:
      - `query` (changes scores → top_scores → weights → read)
      - `keys`  (changes scores)
      - `values` (changes gathered tensor directly)

    Top-k indices are treated as constants (matches the VJP convention).
    Returns the primal `MemoryReadResult` and a tuple-of-tangent matching
    its layout: `(d_values, d_indices=None, d_weights, d_scores)`.
    """
    from tessera.memory import MemoryReadResult, MemoryTable

    memory, query = primals[0], primals[1]
    if isinstance(memory, MemoryTable):
        keys = memory.keys
        values = memory.values
    else:
        keys, values = memory
    keys = np.asarray(keys, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    query = np.asarray(query._data if hasattr(query, "_data") else query, dtype=np.float64)

    dmem, dquery = tangents[0], tangents[1]
    if isinstance(dmem, tuple):
        dkeys, dvalues = dmem
    elif isinstance(dmem, MemoryTable):
        dkeys, dvalues = dmem.keys, dmem.values
    elif dmem is None:
        dkeys = np.zeros_like(keys)
        dvalues = np.zeros_like(values)
    else:
        dkeys, dvalues = dmem
    dkeys = np.asarray(dkeys, dtype=np.float64)
    dvalues = np.asarray(dvalues, dtype=np.float64)
    dquery = np.asarray(dquery, dtype=np.float64)

    single_query = query.ndim == 1
    if single_query:
        query = query[None, :]
        dquery = dquery[None, :]
    B = query.shape[0]
    N = keys.shape[0]
    k = min(int(top_k), N)

    scores = query @ keys.T  # (B, N)
    dscores = dquery @ keys.T + query @ dkeys.T

    partition = np.argpartition(-scores, kth=k - 1, axis=-1)[:, :k]
    top_scores = np.take_along_axis(scores, partition, axis=-1)
    order = np.argsort(-top_scores, axis=-1)
    indices = np.take_along_axis(partition, order, axis=-1)  # (B, k)
    top_scores = np.take_along_axis(top_scores, order, axis=-1)
    dtop_scores = np.take_along_axis(dscores, indices, axis=-1)

    if normalize:
        m = np.max(top_scores, axis=-1, keepdims=True)
        e = np.exp(top_scores - m)
        weights = e / np.sum(e, axis=-1, keepdims=True)
        # JVP of softmax: dw = w * (dx - sum(w * dx))
        sum_w_dx = np.sum(weights * dtop_scores, axis=-1, keepdims=True)
        dweights = weights * (dtop_scores - sum_w_dx)
    else:
        weights = np.ones_like(top_scores) / k
        dweights = np.zeros_like(top_scores)

    gathered = values[indices]  # (B, k, *value_shape)
    dgathered = dvalues[indices]
    value_dims = tuple(range(2, gathered.ndim))
    weights_b = weights.reshape(B, k, *([1] * len(value_dims)))
    dweights_b = dweights.reshape(B, k, *([1] * len(value_dims)))
    read = np.sum(gathered * weights_b, axis=1)
    dread = np.sum(gathered * dweights_b + dgathered * weights_b, axis=1)

    if single_query:
        result = MemoryReadResult(values=read[0], indices=indices[0], weights=weights[0], scores=top_scores[0])
        tangent = MemoryReadResult(
            values=dread[0], indices=np.zeros_like(indices[0]), weights=dweights[0], scores=dtop_scores[0]
        )
    else:
        result = MemoryReadResult(values=read, indices=indices, weights=weights, scores=top_scores)
        tangent = MemoryReadResult(values=dread, indices=np.zeros_like(indices), weights=dweights, scores=dtop_scores)
    return result, tangent


# ─────────────────────────────────────────────────────────────────────────────
# Sprint 4 — `cummax` / `cummin` JVPs.
# ─────────────────────────────────────────────────────────────────────────────


def _cumextrema_jvp(x, dx, axis, comparator):
    """Shared forward-mode for cummax/cummin.

    For each output position i, the tangent is the tangent of whichever
    input position currently holds the running extremum (with ties split
    evenly, matching the VJP).
    """
    x = np.asarray(x, dtype=np.float64)
    dx = np.asarray(dx, dtype=np.float64)
    axis = axis if axis >= 0 else x.ndim + axis
    x_perm = np.moveaxis(x, axis, -1)
    dx_perm = np.moveaxis(dx, axis, -1)
    if comparator is np.greater:
        primal = np.maximum.accumulate(x_perm, axis=-1)
    else:
        primal = np.minimum.accumulate(x_perm, axis=-1)
    tangent = np.zeros_like(primal)
    L = x_perm.shape[-1]
    for i in range(L):
        prefix = x_perm[..., : i + 1]
        running = primal[..., i : i + 1]
        mask = (prefix == running).astype(np.float64)
        counts = mask.sum(axis=-1, keepdims=True)
        tangent[..., i] = np.sum(dx_perm[..., : i + 1] * mask, axis=-1) / counts.squeeze(-1)
    return np.moveaxis(primal, -1, axis), np.moveaxis(tangent, -1, axis)


@_jvp("cummax")
def jvp_cummax(primals, tangents, *, axis=-1, **_):
    x = primals[0]
    dx = tangents[0]
    return _cumextrema_jvp(x, dx, axis, np.greater)


@_jvp("cummin")
def jvp_cummin(primals, tangents, *, axis=-1, **_):
    x = primals[0]
    dx = tangents[0]
    return _cumextrema_jvp(x, dx, axis, np.less)


# ─────────────────────────────────────────────────────────────────────────────
# Elementwise / scalar math / reduction / numeric-helper JVP tail.
# Each mirrors the corresponding VJP in `vjp.py`. For pointwise ops the JVP
# is `f'(x) * v`; for binary ops we propagate both tangents.
#
# The helper `_register_unary_elementwise_jvp` batch-registers unary
# pointwise ops given their forward + derivative; specific multi-arg cases
# are spelled out below.
# ─────────────────────────────────────────────────────────────────────────────


def _register_unary_elementwise_jvp(name: str, forward, derivative) -> None:
    """Register a JVP for a unary pointwise op: tangent = f'(x) * v."""

    @_jvp(name)
    def _jvp_impl(primals, tangents, **_):
        x = np.asarray(primals[0], dtype=np.float64)
        dx = np.asarray(tangents[0], dtype=np.float64)
        return np.asarray(forward(x)), derivative(x) * dx

    return _jvp_impl


# --- Unary pointwise (elementwise + scalar_math + numeric_helper) ----------
_register_unary_elementwise_jvp("exp", np.exp, np.exp)
_register_unary_elementwise_jvp("log", np.log, lambda x: 1.0 / x)
_register_unary_elementwise_jvp("log1p", np.log1p, lambda x: 1.0 / (1.0 + x))
_register_unary_elementwise_jvp("expm1", np.expm1, np.exp)
_register_unary_elementwise_jvp("sqrt", np.sqrt, lambda x: 0.5 / np.maximum(np.sqrt(x), 1e-12))
_register_unary_elementwise_jvp("rsqrt", lambda x: 1.0 / np.sqrt(x), lambda x: -0.5 / np.maximum(x**1.5, 1e-12))
_register_unary_elementwise_jvp("cos", np.cos, lambda x: -np.sin(x))
_register_unary_elementwise_jvp("tan", np.tan, lambda x: 1.0 / (np.cos(x) ** 2))
_register_unary_elementwise_jvp("sinh", np.sinh, np.cosh)
_register_unary_elementwise_jvp("cosh", np.cosh, np.sinh)
_register_unary_elementwise_jvp("asin", np.arcsin, lambda x: 1.0 / np.sqrt(np.maximum(1.0 - x * x, 1e-12)))
_register_unary_elementwise_jvp("acos", np.arccos, lambda x: -1.0 / np.sqrt(np.maximum(1.0 - x * x, 1e-12)))
_register_unary_elementwise_jvp("atan", np.arctan, lambda x: 1.0 / (1.0 + x * x))
_register_unary_elementwise_jvp(
    "erf", lambda x: np.vectorize(__import__("math").erf)(x), lambda x: (2.0 / np.sqrt(np.pi)) * np.exp(-x * x)
)
_register_unary_elementwise_jvp(
    "erfc", lambda x: np.vectorize(__import__("math").erfc)(x), lambda x: -(2.0 / np.sqrt(np.pi)) * np.exp(-x * x)
)
# lgamma / digamma reuse the VJP-side polygamma helpers so both modes derive
# from ONE datum. The previous registrations were silent placeholders caught
# by the AD-LAW-1 sweep (lgamma's derivative was a dead `if False` stub
# returning identically 0.0; digamma's whole JVP was identity-with-slope-1),
# so forward-mode through either op computed garbage while reverse mode was
# correct — invisible to reverse-only pointwise tests, fatal to jacfwd/HVP.
# Pinned by test_autodiff_laws.py; the helpers are positive-domain (as are
# the paired VJPs).
def _lgamma_jvp_derivative(x):
    from .vjp import _digamma_positive
    return _digamma_positive(x)


def _digamma_jvp_forward(x):
    from .linear import _resolve_forward
    fwd = _resolve_forward("digamma")
    if fwd is None:  # pragma: no cover — ops namespace always resolves in-tree
        raise TesseraAutodiffError("digamma forward not resolvable")
    return fwd(x)


def _digamma_jvp_derivative(x):
    from .vjp import _trigamma_positive
    return _trigamma_positive(x)


_register_unary_elementwise_jvp(
    "lgamma",
    lambda x: np.vectorize(__import__("math").lgamma)(x),
    _lgamma_jvp_derivative,
)
_register_unary_elementwise_jvp(
    "digamma", _digamma_jvp_forward, _digamma_jvp_derivative
)
_register_unary_elementwise_jvp("reciprocal", lambda x: 1.0 / x, lambda x: -1.0 / (x * x))
_register_unary_elementwise_jvp(
    "softplus", lambda x: np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x))), lambda x: 1.0 / (1.0 + np.exp(-x))
)
_register_unary_elementwise_jvp(
    "sigmoid_safe",
    lambda x: np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x)))),
    lambda x: (lambda s: s * (1.0 - s))(
        np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x))))
    ),
)
_register_unary_elementwise_jvp("absolute", np.abs, np.sign)


# --- Binary pointwise (need both tangents) --------------------------------


@_jvp("sub")
def jvp_sub(primals, tangents, *, scalar=None, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    y = (
        np.asarray(primals[1], dtype=np.float64)
        if len(primals) > 1 and primals[1] is not None
        else float(scalar)
        if scalar is not None
        else None
    )
    dx = np.asarray(tangents[0], dtype=np.float64)
    if y is None:
        return x, dx
    dy = (
        np.asarray(tangents[1], dtype=np.float64) if len(tangents) > 1 and tangents[1] is not None else np.zeros_like(x)
    )
    return x - y, dx - dy


@_jvp("div")
def jvp_div(primals, tangents, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    y = np.asarray(primals[1], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    dy = np.asarray(tangents[1], dtype=np.float64)
    out = x / y
    return out, dx / y - x * dy / (y * y)


@_jvp("pow")
def jvp_pow(primals, tangents, *, exponent=None, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    if exponent is not None:
        p = float(exponent)
        dx = np.asarray(tangents[0], dtype=np.float64)
        return np.power(x, p), p * np.power(x, p - 1.0) * dx
    y = np.asarray(primals[1], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    dy = np.asarray(tangents[1], dtype=np.float64)
    out = np.power(x, y)
    return out, y * np.power(x, y - 1.0) * dx + out * np.log(np.maximum(x, 1e-12)) * dy


@_jvp("atan2")
def jvp_atan2(primals, tangents, **_):
    y = np.asarray(primals[0], dtype=np.float64)
    x = np.asarray(primals[1], dtype=np.float64)
    dy = np.asarray(tangents[0], dtype=np.float64)
    dx = np.asarray(tangents[1], dtype=np.float64)
    denom = x * x + y * y
    return np.arctan2(y, x), (x * dy - y * dx) / np.maximum(denom, 1e-12)


@_jvp("minimum")
def jvp_minimum(primals, tangents, **_):
    a, b = (np.asarray(t, dtype=np.float64) for t in primals[:2])
    da, db = (np.asarray(t, dtype=np.float64) for t in tangents[:2])
    lt = (a < b).astype(np.float64)
    eq = (a == b).astype(np.float64) * 0.5
    out = np.minimum(a, b)
    tangent = da * (lt + eq) + db * ((1.0 - lt) - eq)
    return out, tangent


@_jvp("maximum")
def jvp_maximum(primals, tangents, **_):
    a, b = (np.asarray(t, dtype=np.float64) for t in primals[:2])
    da, db = (np.asarray(t, dtype=np.float64) for t in tangents[:2])
    gt = (a > b).astype(np.float64)
    eq = (a == b).astype(np.float64) * 0.5
    out = np.maximum(a, b)
    tangent = da * (gt + eq) + db * ((1.0 - gt) - eq)
    return out, tangent


@_jvp("where")
def jvp_where(primals, tangents, **_):
    cond, x, y = primals[:3]
    _dc, dx, dy = tangents[:3]
    c = np.asarray(cond)
    out = np.where(c, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    tangent = np.where(c, np.asarray(dx, dtype=np.float64), np.asarray(dy, dtype=np.float64))
    return out, tangent


@_jvp("sign")
def jvp_sign(primals, tangents, **_):
    # sign(x) has zero derivative almost everywhere; per the
    # subgradient convention the tangent is zero.
    x = np.asarray(primals[0], dtype=np.float64)
    return np.sign(x), np.zeros_like(x)


# --- Reductions (need keepdims + axis broadcasting) ------------------------


def _reduction_jvp_broadcast(dx_reduced, axis, keepdims, shape):
    """Re-expand a reduced tangent along the reduce axis for output match."""
    if axis is None:
        if keepdims:
            return np.broadcast_to(dx_reduced, shape)
        return dx_reduced
    if not keepdims:
        return dx_reduced
    return dx_reduced


@_jvp("mean")
def jvp_mean(primals, tangents, *, axis=None, keepdims=False, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    return np.mean(x, axis=axis, keepdims=keepdims), np.mean(dx, axis=axis, keepdims=keepdims)


@_jvp("prod")
def jvp_prod(primals, tangents, *, axis=None, keepdims=False, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    p = np.prod(x, axis=axis, keepdims=True)
    zeros = x == 0
    safe = np.where(zeros, 1.0, x)
    # d/dx_i prod(x) = prod of the OTHER elements. The ratio form prod/x_i is
    # only valid where nothing in the slice is zero: with a single zero the
    # whole product is 0, so every ratio term vanishes and the tangent came out
    # 0 — but the derivative with respect to that zero element is exactly the
    # product of the others, which is generally non-zero. Split by zero count:
    #   0 zeros  -> ratio form
    #   1 zero   -> product of the non-zeros, at the zero's position only
    #   2+ zeros -> every partial derivative is 0
    n_zero = zeros.sum(axis=axis, keepdims=True)
    prod_nonzero = np.prod(safe, axis=axis, keepdims=True)
    deriv = np.where(
        n_zero == 0,
        p / safe,
        np.where(zeros & (n_zero == 1), prod_nonzero, 0.0),
    )
    tan = np.sum(deriv * dx, axis=axis, keepdims=keepdims)
    primal = np.prod(x, axis=axis, keepdims=keepdims)
    return primal, tan


@_jvp("amax")
def jvp_amax(primals, tangents, *, axis=None, keepdims=False, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    mask = (x == m).astype(np.float64)
    counts = mask.sum(axis=axis, keepdims=True)
    # Squeeze only the REDUCED axis. A bare `counts.squeeze()` drops every
    # size-1 axis, so an input carrying an unrelated singleton dimension (e.g.
    # (3,1,5) reduced over axis 2) left counts as (3,) against a (3,1)
    # numerator and broadcast to (3,3). `axis=None` still squeezes all, which
    # is right there because every axis was reduced.
    denom = counts if keepdims else np.squeeze(counts, axis=axis)
    tan = np.sum(mask * dx, axis=axis, keepdims=keepdims) / np.maximum(denom, 1.0)
    return np.max(x, axis=axis, keepdims=keepdims), tan


@_jvp("amin")
def jvp_amin(primals, tangents, *, axis=None, keepdims=False, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    m = np.min(x, axis=axis, keepdims=True)
    mask = (x == m).astype(np.float64)
    counts = mask.sum(axis=axis, keepdims=True)
    # Squeeze only the REDUCED axis. A bare `counts.squeeze()` drops every
    # size-1 axis, so an input carrying an unrelated singleton dimension (e.g.
    # (3,1,5) reduced over axis 2) left counts as (3,) against a (3,1)
    # numerator and broadcast to (3,3). `axis=None` still squeezes all, which
    # is right there because every axis was reduced.
    denom = counts if keepdims else np.squeeze(counts, axis=axis)
    tan = np.sum(mask * dx, axis=axis, keepdims=keepdims) / np.maximum(denom, 1.0)
    return np.min(x, axis=axis, keepdims=keepdims), tan


@_jvp("max")
def jvp_max(primals, tangents, *, axis=None, keepdims=False, **_):
    return jvp_amax(primals, tangents, axis=axis, keepdims=keepdims)


@_jvp("min")
def jvp_min(primals, tangents, *, axis=None, keepdims=False, **_):
    return jvp_amin(primals, tangents, axis=axis, keepdims=keepdims)


@_jvp("var")
def jvp_var(primals, tangents, *, axis=None, keepdims=False, ddof=0, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    mu = np.mean(x, axis=axis, keepdims=True)
    if axis is None:
        n = x.size
    elif isinstance(axis, int):
        n = x.shape[axis]
    else:
        n = int(np.prod([x.shape[ax] for ax in axis]))
    dmu = np.mean(dx, axis=axis, keepdims=True)
    centered = x - mu
    tan_primal = (2.0 / (n - ddof)) * np.sum(centered * (dx - dmu), axis=axis, keepdims=keepdims)
    return np.var(x, axis=axis, keepdims=keepdims, ddof=ddof), tan_primal


@_jvp("std")
def jvp_std(primals, tangents, *, axis=None, keepdims=False, ddof=0, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    sigma = np.std(x, axis=axis, keepdims=keepdims, ddof=ddof)
    primal_var, tan_var = jvp_var((primals[0],), (tangents[0],), axis=axis, keepdims=keepdims, ddof=ddof)
    return sigma, tan_var / (2.0 * np.maximum(sigma, 1e-12))


@_jvp("cumsum")
def jvp_cumsum(primals, tangents, *, axis=-1, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    return np.cumsum(x, axis=axis), np.cumsum(dx, axis=axis)


@_jvp("logsumexp")
def jvp_logsumexp(primals, tangents, *, axis=None, keepdims=False, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    s = np.sum(e, axis=axis, keepdims=True)
    softmax = e / s
    primal = m.squeeze(axis=axis) + np.log(s.squeeze(axis=axis)) if not keepdims and axis is not None else m + np.log(s)
    tan = np.sum(softmax * dx, axis=axis, keepdims=keepdims)
    return primal, tan


@_jvp("log_softmax")
def jvp_log_softmax(primals, tangents, *, axis=-1, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    s = e / np.sum(e, axis=axis, keepdims=True)
    primal = (x - m) - np.log(np.sum(e, axis=axis, keepdims=True))
    tan = dx - np.sum(s * dx, axis=axis, keepdims=True)
    return primal, tan


# ─────────────────────────────────────────────────────────────────────────────
# Long-tail JVP closure (2026-05-10). Mirrors the long-tail VJP additions in
# `vjp.py`. For linear ops the JVP is just the forward applied to the
# tangent; for bilinear ops the JVP is the linearized sum of both
# contributions.
# ─────────────────────────────────────────────────────────────────────────────


# ── Collectives — linear, so JVP = forward(tangent) ───────────────────────


@_jvp("all_reduce")
def jvp_all_reduce(primals, tangents, *, op="sum", axis_name=None, **_):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    if op == "sum":
        return x, dx
    if op == "mean":
        return x, dx
    if op == "max":
        return np.maximum.reduce(x.reshape(1, -1)).reshape(x.shape), dx
    return x, dx


@_jvp("all_gather")
def jvp_all_gather(primals, tangents, *, axis_name=None, axis=0, **_):
    return np.asarray(primals[0]), np.asarray(tangents[0])


@_jvp("all_to_all")
def jvp_all_to_all(primals, tangents, *, axis_name=None, split_axis=0, concat_axis=0, **_):
    return np.asarray(primals[0]), np.asarray(tangents[0])


@_jvp("reduce_scatter")
def jvp_reduce_scatter(primals, tangents, *, op="sum", axis_name=None, axis=0, **_):
    return np.asarray(primals[0]), np.asarray(tangents[0])


# ── Recurrent cells — forward + tangent of activation chain ────────────────


@_jvp("simple_rnn_cell")
def jvp_simple_rnn_cell(primals, tangents, *, activation="tanh", **_):
    x, h, W_ih, W_hh = (np.asarray(p, dtype=np.float64) for p in primals[:4])
    bias = primals[4] if len(primals) > 4 else None
    dx, dh, dW_ih, dW_hh = (np.asarray(t, dtype=np.float64) for t in tangents[:4])
    dbias = tangents[4] if len(tangents) > 4 else None

    pre = x @ W_ih + h @ W_hh
    dpre = dx @ W_ih + x @ dW_ih + dh @ W_hh + h @ dW_hh
    if bias is not None:
        pre = pre + np.asarray(bias, dtype=np.float64)
        if dbias is not None:
            dpre = dpre + np.asarray(dbias, dtype=np.float64)

    if activation == "tanh":
        out = np.tanh(pre)
        return out, dpre * (1.0 - out * out)
    if activation == "relu":
        return np.maximum(pre, 0.0), dpre * (pre > 0).astype(np.float64)
    raise ValueError(f"unsupported activation {activation!r}")


@_jvp("gru_cell")
def jvp_gru_cell(primals, tangents, **_):
    """GRU cell forward + tangent. Uses re-forward with tangent propagation
    through each gate.

    AD-LAW-1l finding (2026-08-19): this rule previously read only the
    first four primals — a call carrying ``b_ih``/``b_hh`` got a
    *bias-free* primal (a different function than `vjp_gru_cell`, which
    adds the biases) and the bias tangents were silently dropped. Pinned
    by ``test_gru_cell_jvp_carries_the_biases``.
    """
    x, h, W_ih, W_hh = (np.asarray(p, dtype=np.float64) for p in primals[:4])
    dx, dh, dW_ih, dW_hh = (np.asarray(t, dtype=np.float64) for t in tangents[:4])
    gates_x = x @ W_ih
    gates_h = h @ W_hh
    dgates_x = dx @ W_ih + x @ dW_ih
    dgates_h = dh @ W_hh + h @ dW_hh
    if len(primals) > 4 and primals[4] is not None:
        gates_x = gates_x + np.asarray(primals[4], dtype=np.float64)
        dgates_x = dgates_x + _t(4, tangents, primals[4])
    if len(primals) > 5 and primals[5] is not None:
        gates_h = gates_h + np.asarray(primals[5], dtype=np.float64)
        dgates_h = dgates_h + _t(5, tangents, primals[5])
    x_z, x_r, x_n = np.split(gates_x, 3, axis=-1)
    h_z, h_r, h_n = np.split(gates_h, 3, axis=-1)
    dx_z, dx_r, dx_n = np.split(dgates_x, 3, axis=-1)
    dh_z, dh_r, dh_n = np.split(dgates_h, 3, axis=-1)

    pre_z = x_z + h_z
    pre_r = x_r + h_r
    dpre_z = dx_z + dh_z
    dpre_r = dx_r + dh_r
    z = 1.0 / (1.0 + np.exp(-pre_z))
    r = 1.0 / (1.0 + np.exp(-pre_r))
    dz = z * (1.0 - z) * dpre_z
    dr = r * (1.0 - r) * dpre_r

    pre_n = x_n + r * h_n
    dpre_n = dx_n + dr * h_n + r * dh_n
    n = np.tanh(pre_n)
    dn = (1.0 - n * n) * dpre_n

    h_new = (1.0 - z) * n + z * h
    dh_new = -dz * n + (1.0 - z) * dn + dz * h + z * dh
    return h_new, dh_new


# ── Quantization STE — pass tangent through ────────────────────────────────


def _ste_quant_jvp_unary(primals, tangents):
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    return x, dx


def _ste_dequant_jvp(primals, tangents, scale_arg_idx=1, block_size=None):
    """Forward twin of `_ste_dequant_vjp`; same per-block scale handling.

    `float(scale)` crashed on nvfp4's per-block scale array (AD-LAW-1g).
    """
    from .vjp import _broadcast_block_scale

    q = primals[0]
    scale = primals[scale_arg_idx] if len(primals) > scale_arg_idx else None
    dq = np.asarray(tangents[0], dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if scale is None:
        return q_arr, dq
    s = _broadcast_block_scale(scale, q_arr.shape, block_size)
    return q_arr * s, dq * s


for _name in ("quantize_fp4", "quantize_fp6", "quantize_nvfp4"):

    def _make(_n=_name):
        @_jvp(_n)
        def _impl(primals, tangents, **_):
            return _ste_quant_jvp_unary(primals, tangents)

        return _impl

    _make()

# Only nvfp4's canonical forward declares `block_size` (per-block scales);
# the others take a scalar scale, so declaring the key on their rules would
# invent vocabulary the forward does not have (AD-LAW-1g).
for _name in ("dequantize_fp4", "dequantize_fp6", "dequantize_int4"):

    def _make(_n=_name):
        @_jvp(_n)
        def _impl(primals, tangents, **_):
            return _ste_dequant_jvp(primals, tangents)

        return _impl

    _make()
del _name


@_jvp("dequantize_nvfp4")
def jvp_dequantize_nvfp4(primals, tangents, *, block_size=None, **_):
    """Per-block scales: `block_size` is read, not swallowed, so the scale
    expands exactly as the canonical forward blocks it (AD-LAW-1g)."""
    return _ste_dequant_jvp(primals, tangents, block_size=block_size)


# ── Spectral family — linear in primal input ───────────────────────────────


@_jvp("fft")
def jvp_fft(primals, tangents, *, axis=-1, axes=None, norm="backward",
            normalization=None, **_):
    """FFT is linear — JVP is FFT applied to the tangent on the same axis.

    `norm`/`normalization` (the vjp_fft alias pair) previously fell into
    `**_`, so `norm="ortho"` callers got backward-normalized primal AND
    tangent — wrong by a factor of √n (AD-LAW-1 swallow triage).
    """
    x = np.asarray(primals[0], dtype=np.complex128)
    dx = np.asarray(tangents[0], dtype=np.complex128)
    ax = axes[-1] if axes is not None else axis
    nrm = normalization or norm
    return np.fft.fft(x, axis=ax, norm=nrm), np.fft.fft(dx, axis=ax, norm=nrm)


@_jvp("ifft")
def jvp_ifft(primals, tangents, *, axis=-1, axes=None, norm="backward",
             normalization=None, **_):
    """Inverse FFT is linear — JVP is iFFT applied to the tangent.
    Norm handling per jvp_fft (AD-LAW-1 swallow triage)."""
    x = np.asarray(primals[0], dtype=np.complex128)
    dx = np.asarray(tangents[0], dtype=np.complex128)
    ax = axes[-1] if axes is not None else axis
    nrm = normalization or norm
    return np.fft.ifft(x, axis=ax, norm=nrm), np.fft.ifft(dx, axis=ax, norm=nrm)


@_jvp("rfft")
def jvp_rfft(primals, tangents, *, axis=-1, axes=None, norm="backward",
             normalization=None, **_):
    """Real FFT is linear — JVP is rfft applied to the tangent.
    Norm handling per jvp_fft (AD-LAW-1 swallow triage)."""
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    ax = axes[-1] if axes is not None else axis
    nrm = normalization or norm
    return np.fft.rfft(x, axis=ax, norm=nrm), np.fft.rfft(dx, axis=ax, norm=nrm)


@_jvp("irfft")
def jvp_irfft(primals, tangents, *, axis=-1, axes=None, n=None, norm="backward",
              normalization=None, **_):
    """Inverse real FFT is linear — JVP is irfft applied to the tangent.
    Norm handling per jvp_fft (AD-LAW-1 swallow triage)."""
    x = np.asarray(primals[0], dtype=np.complex128)
    dx = np.asarray(tangents[0], dtype=np.complex128)
    ax = axes[-1] if axes is not None else axis
    nrm = normalization or norm
    return (np.fft.irfft(x, n=n, axis=ax, norm=nrm),
            np.fft.irfft(dx, n=n, axis=ax, norm=nrm))




@_jvp("dct")
def jvp_dct(
    primals, tangents, *, axis=-1, type=2, norm="backward",
    normalization=None, **_,
):
    """The selected DCT is linear, so its JVP uses the same basis."""
    dct_type = int(type)
    if dct_type not in {1, 2, 3, 4}:
        raise ValueError("dct JVP requires type in {1, 2, 3, 4}")
    x = np.asarray(primals[0], dtype=np.float64)
    dx = np.asarray(tangents[0], dtype=np.float64)
    axis_idx = axis if axis >= 0 else x.ndim + axis
    x_moved = np.moveaxis(x, axis_idx, -1)
    dx_moved = np.moveaxis(dx, axis_idx, -1)
    N = x_moved.shape[-1]
    if dct_type == 1 and N < 2:
        raise ValueError("DCT-I requires a transform length greater than one")
    source = np.arange(N, dtype=np.float64)
    frequency = np.arange(N, dtype=np.float64)
    if dct_type == 1:
        basis = 2.0 * np.cos(np.pi * np.outer(source, frequency) / (N - 1))
        basis[0, :] = 1.0
        basis[-1, :] = (-1.0) ** frequency
    elif dct_type == 2:
        basis = 2.0 * np.cos(np.pi * np.outer(2 * source + 1, frequency) / (2 * N))
    elif dct_type == 3:
        basis = 2.0 * np.cos(np.pi * np.outer(source, 2 * frequency + 1) / (2 * N))
        basis[0, :] = 1.0
    else:
        basis = 2.0 * np.cos(np.pi * np.outer(2 * source + 1, 2 * frequency + 1) / (4 * N))
    out = x_moved @ basis
    dout = dx_moved @ basis
    active_norm = normalization or norm
    logical_length = 2 * (N - 1) if dct_type == 1 else 2 * N
    if active_norm == "forward":
        out /= float(logical_length)
        dout /= float(logical_length)
    elif active_norm == "ortho":
        scale = np.sqrt(float(logical_length))
        out /= scale
        dout /= scale
    elif active_norm != "backward":
        raise ValueError("dct JVP normalization must be backward, forward, or ortho")
    return np.moveaxis(out, -1, axis_idx), np.moveaxis(dout, -1, axis_idx)


@_jvp("spectral_filter")
def jvp_spectral_filter(primals, tangents, **_):
    """Y = Xf · Hf — the canonical forward is a COMPLEX pointwise product
    of two frequency-domain tensors; bilinear ⇒ dY = dXf·Hf + Xf·dHf.

    AD-LAW-1k finding (2026-08-19): this rule previously differentiated a
    *different function* — rfft(x)·f → irfft of a real time-domain signal
    — and cast complex inputs to float64, silently discarding the
    imaginary part (`vjp_spectral_filter` was always the conj-adjoint of
    the canonical product). The tri_solve vocabulary class. Pinned by
    ``test_spectral_filter_jvp_is_the_complex_product_rule``.
    """
    xf = np.asarray(primals[0], dtype=np.complex128)
    hf = np.asarray(primals[1], dtype=np.complex128)
    dxf = (np.asarray(tangents[0], dtype=np.complex128)
           if tangents[0] is not None else np.zeros_like(xf))
    dhf = (np.asarray(tangents[1], dtype=np.complex128)
           if len(tangents) > 1 and tangents[1] is not None
           else np.zeros_like(hf))
    return xf * hf, dxf * hf + xf * dhf



# ── Sparse matmul — linear in the dense operand ────────────────────────────


@_jvp("spmm_coo")
def jvp_spmm_coo(primals, tangents, **_):
    sparse_a, dense_b = primals[:2]
    dB = np.asarray(tangents[1], dtype=np.float64)
    A_dense = sparse_a.todense() if hasattr(sparse_a, "todense") else np.asarray(sparse_a)
    return A_dense @ np.asarray(dense_b, dtype=np.float64), A_dense @ dB


@_jvp("spmm_csr")
def jvp_spmm_csr(primals, tangents, **_):
    return jvp_spmm_coo(primals, tangents)


@_jvp("sddmm")
def jvp_sddmm(primals, tangents, **_):
    """y = (A @ B) * mask — the canonical ``sddmm(A, B, mask)``; bilinear
    in (A, B), mask non-differentiable.

    AD-LAW-1l finding (2026-08-19): both rules previously assumed a
    ``(mask, A, B)`` operand order AND a transposed product ``A @ Bᵀ`` —
    neither matches the canonical forward, so tape replay bound A to the
    mask slot and differentiated a different function silently. Pinned by
    ``test_sddmm_rules_match_the_canonical_operand_order``.
    """
    A = np.asarray(primals[0], dtype=np.float64)
    B = np.asarray(primals[1], dtype=np.float64)
    mask = np.asarray(primals[2], dtype=np.float64)
    dA = _t(0, tangents, A)
    dB = _t(1, tangents, B)
    out = (A @ B) * mask
    dout = (dA @ B + A @ dB) * mask
    return out, dout


@_jvp("bsmm")
def jvp_bsmm(primals, tangents, **_):
    blocks, dense_b = primals[:2]
    A_dense = np.asarray(blocks) if not hasattr(blocks, "todense") else blocks.todense()
    if A_dense.ndim > 2:
        A_dense = A_dense.reshape(-1, A_dense.shape[-1])
    B = np.asarray(dense_b, dtype=np.float64)
    dB = np.asarray(tangents[1], dtype=np.float64)
    return A_dense @ B, A_dense @ dB


# ── Linalg — closed-form JVPs (forward-mode duals of the VJPs above) ───────


@_jvp("tri_solve")
def jvp_tri_solve(primals, tangents, *, lower=True, **_):
    """T x = b for T = tril(L) (or triu(L)). dx = T^{-1} (dT - dT x).

    Paired with ``vjp_tri_solve``: ``lower`` is the canonical forward key
    (the old ``upper`` was declared here but never read, and never produced by
    any caller — Decision #29), and the tangent must be projected onto the
    same triangle the forward selects.
    """
    L = np.asarray(primals[0], dtype=np.float64)
    b = np.asarray(primals[1], dtype=np.float64)
    dL = np.asarray(tangents[0], dtype=np.float64)
    db = np.asarray(tangents[1], dtype=np.float64)
    tri = np.tril(L) if lower else np.triu(L)
    check_factor_rank(np.diag(tri), op="tri_solve", factor="T",
                      mode="forward-mode")
    dtri = np.tril(dL) if lower else np.triu(dL)
    x = np.linalg.solve(tri, b)
    rhs = db - dtri @ x
    dx = np.linalg.solve(tri, rhs)
    return x, dx


@_jvp("cholesky")
def jvp_cholesky(primals, tangents, **_):
    """A = L L^T. dL = L · phi(L^{-1} dA L^{-T})_strictly_lower_plus_half_diag.

    Defined only while ``A`` is positive definite; a non-PD or numerically
    rank-deficient ``A`` fails closed (see ``degeneracy.py``).
    """
    A = np.asarray(primals[0], dtype=np.float64)
    dA = np.asarray(tangents[0], dtype=np.float64)
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc:
        raise TesseraDegeneracyError(
            f"{DEGENERACY_DIAGNOSTIC_CODE}: cholesky forward-mode is not "
            f"defined at this input — the factorization itself failed "
            f"({exc}). A = L·Lᵀ requires a positive-definite A."
        ) from exc
    check_factor_rank(np.diag(L), op="cholesky", factor="L",
                      mode="forward-mode")
    Linv = np.linalg.inv(L)
    M = Linv @ dA @ Linv.T
    n = L.shape[0]
    phi = np.tril(M).copy()
    phi[np.arange(n), np.arange(n)] *= 0.5
    dL = L @ phi
    return L, dL


@_jvp("qr")
def jvp_qr(primals, tangents, *, _output_index=None, **_):
    """A = Q R. Reference handles full-rank A (square or tall).

    With ``M = Qᵀ dA R⁻¹``, uniqueness of the decomposition ``M = QᵀdQ +
    dR R⁻¹`` (skew + upper) gives ``QᵀdQ = L(M) − L(M)ᵀ`` and ``dR R⁻¹ =
    triu(M,1) + diag(M) + L(M)ᵀ`` where L is the strictly-lower part.

    AD-LAW-1 finding (2026-08-19): the previous dR dropped the ``L(M)ᵀ``
    term (its ``±0.5·diag`` correction cancelled itself to exactly
    ``triu(M) @ R``), off by O(1) against central differences — pinned by
    ``test_qr_jvp_matches_finite_differences``.
    """
    A = np.asarray(primals[0], dtype=np.float64)
    dA = np.asarray(tangents[0], dtype=np.float64)
    Q, R = np.linalg.qr(A)
    check_factor_rank(np.diag(R), op="qr", factor="R", mode="forward-mode")
    Rinv = np.linalg.inv(R)
    M = Q.T @ dA @ Rinv
    low = np.tril(M, -1)
    dQ = Q @ (low - low.T) + (dA - Q @ (Q.T @ dA)) @ Rinv
    dR = (np.triu(M, 1) + np.diag(np.diag(M)) + low.T) @ R
    return (Q, R), (dQ, dR)


@_jvp("svd")
def jvp_svd(primals, tangents, *, _output_index=None, **_):
    """A = U diag(s) V^T (thin). Full tangent for distinct singular values.

    With ``dP = Uᵀ dA Vᵀᵀ`` and ``F_ij = 1/(s_j² − s_i²)`` off-diagonal:

        ds  = diag(dP)
        dU  = U (F ∘ (dP S + S dPᵀ)) + (I − UUᵀ) dA V S⁻¹
        dV  = V (F ∘ (S dP + dPᵀ S)) + (I − VVᵀ) dAᵀ U S⁻¹

    the projector terms carrying the out-of-range components for
    non-square A. AD-LAW-1 finding (2026-08-19): this rule previously
    returned **zero** dU/dVt while `vjp_svd` handles full (dU, ds, dVt)
    cotangents, so the pair failed the adjoint law on any probe touching
    the singular vectors — pinned by
    ``test_svd_jvp_matches_finite_differences``.

    Batch-aware over leading dims (PR #594 review): the canonical
    ``ops.svd`` forward accepts stacked matrices, so the rule pair must
    too — all transposes are last-two-axis swaps and the diagonal /
    S-scaling operations broadcast over the batch.

    ``_output_index`` is accepted and deliberately unused. Forward mode
    produces **every** component in one call, so there is nothing to select —
    unlike the VJP, which the tape replays once per component. It is named
    rather than left to ``**_`` because a kwarg a canonical caller emits must
    be visibly considered, not silently absorbed (the ``jvp_clamp`` bug class
    that ``test_swallowed_kwarg_findings_are_pinned`` guards).

    "Distinct singular values" is a contract, not an aside: at a repeated
    value ``F`` has no limit and no individual ``s_i``/``u_i``/``v_i`` is
    differentiable. Every output of this rule is per-component, so there is
    no restricted form to fall back on — `svd_coupling(admit_generalized=
    False)` refuses under both `fail_closed` and `generalized`, rather than
    returning a plausible-looking number (see ``degeneracy.py``).
    """
    A = np.asarray(primals[0], dtype=np.float64)
    dA = np.asarray(tangents[0], dtype=np.float64)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    mT = lambda x: np.swapaxes(x, -1, -2)  # noqa: E731 — local adjoint spelling
    dP = mT(U) @ dA @ mT(Vt)
    ds = np.einsum("...ii->...i", dP).copy()
    eye = np.eye(s.shape[-1])
    F = svd_coupling(s, op="svd", admit_generalized=False,
                     mode="forward-mode")
    m, n = A.shape[-2], A.shape[-1]
    dU = U @ (F * (dP * s[..., None, :] + s[..., :, None] * mT(dP)))
    dV = mT(Vt) @ (F * (s[..., :, None] * dP + mT(dP) * s[..., None, :]))
    if m > n:
        dAV = dA @ mT(Vt)
        dU = dU + (dAV - U @ (mT(U) @ dAV)) / s[..., None, :]
    elif n > m:
        dAtU = mT(dA) @ U
        dV = dV + (dAtU - mT(Vt) @ (Vt @ dAtU)) / s[..., None, :]
    return (U, s, Vt), (dU, ds, mT(dV))


# ── bidirectional_scan placeholder ─────────────────────────────────────────


@_jvp("bidirectional_scan")
def jvp_bidirectional_scan(primals, tangents, **_):
    """Forward-mode through a bidirectional scan is body-dependent; the
    reference returns the primal unchanged with a zero tangent on the
    outputs (placeholder — full BPTT lives in `tessera.control.scan`).
    """
    return np.zeros(1), np.zeros(1)


# ─────────────────────────────────────────────────────────────────────────────
# Sprint A — long-tail JVP closure (2026-05-11).
#
# Most of these primitives are *linear in their input* (tensor_algebra,
# indexing, layout_transform): JVP = same forward op applied to the
# tangent.  The handful that aren't linear get a closed-form rule that
# matches the corresponding VJP.
#
# When a primitive has multiple inputs but only some are differentiable,
# the JVP returns the primal output and a tangent computed from the
# differentiable inputs only; non-differentiable inputs' tangents are
# accepted and ignored (the dispatcher passes Nones for those).
# ─────────────────────────────────────────────────────────────────────────────


def _t(idx, tangents, like):
    """Fetch tangent[idx] if available, else a zero array shaped like `like`."""
    if tangents is None or idx >= len(tangents) or tangents[idx] is None:
        return np.zeros_like(np.asarray(like))
    return np.asarray(tangents[idx])


# ── tensor_algebra family — linear in primal input ─────────────────────────


@_jvp("reshape")
def jvp_reshape(primals, tangents, *, shape=None, **_):
    (x,) = primals
    (dx,) = tangents
    out_shape = shape if shape is not None else np.asarray(x).shape
    return np.reshape(x, out_shape), np.reshape(dx, out_shape)


@_jvp("view")
def jvp_view(primals, tangents, *, shape=None, **_):
    return jvp_reshape(primals, tangents, shape=shape)


@_jvp("flatten")
def jvp_flatten(primals, tangents, *, start_axis=0, end_axis=-1, **_):
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x)
    ndim = x_arr.ndim
    s = start_axis if start_axis >= 0 else ndim + start_axis
    e = end_axis if end_axis >= 0 else ndim + end_axis
    new_shape = x_arr.shape[:s] + (int(np.prod(x_arr.shape[s : e + 1])),) + x_arr.shape[e + 1 :]
    return x_arr.reshape(new_shape), np.asarray(dx).reshape(new_shape)


@_jvp("squeeze")
def jvp_squeeze(primals, tangents, *, axis=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.squeeze(x, axis=axis), np.squeeze(dx, axis=axis)


@_jvp("unsqueeze")
def jvp_unsqueeze(primals, tangents, *, axis=0, **_):
    (x,) = primals
    (dx,) = tangents
    return np.expand_dims(x, axis=axis), np.expand_dims(dx, axis=axis)


@_jvp("permute")
def jvp_permute(primals, tangents, *, axes=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.transpose(x, axes=axes), np.transpose(dx, axes=axes)


@_jvp("broadcast")
def jvp_broadcast(primals, tangents, *, shape=None, **_):
    (x,) = primals
    (dx,) = tangents
    out_shape = shape if shape is not None else np.asarray(x).shape
    return np.broadcast_to(x, out_shape), np.broadcast_to(dx, out_shape)


@_jvp("expand")
def jvp_expand(primals, tangents, *, shape=None, **_):
    return jvp_broadcast(primals, tangents, shape=shape)


@_jvp("cat")
def jvp_cat(primals, tangents, *, axis=0, **_):
    """Concat is linear in every input."""
    xs = primals[0] if len(primals) == 1 else primals
    dxs = tangents[0] if len(tangents) == 1 else tangents
    return (
        np.concatenate([np.asarray(x) for x in xs], axis=axis),
        np.concatenate([np.asarray(dx) for dx in dxs], axis=axis),
    )


@_jvp("stack")
def jvp_stack(primals, tangents, *, axis=0, **_):
    xs = primals[0] if len(primals) == 1 else primals
    dxs = tangents[0] if len(tangents) == 1 else tangents
    return (
        np.stack([np.asarray(x) for x in xs], axis=axis),
        np.stack([np.asarray(dx) for dx in dxs], axis=axis),
    )


@_jvp("split")
def jvp_split(primals, tangents, *, indices_or_sections=None, axis=0, **_):
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x)
    dx_arr = np.asarray(dx)
    return (
        tuple(np.split(x_arr, indices_or_sections, axis=axis)),
        tuple(np.split(dx_arr, indices_or_sections, axis=axis)),
    )


@_jvp("chunk")
def jvp_chunk(primals, tangents, *, chunks=None, axis=0, **_):
    (x,) = primals
    (dx,) = tangents
    return (
        tuple(np.array_split(np.asarray(x), chunks, axis=axis)),
        tuple(np.array_split(np.asarray(dx), chunks, axis=axis)),
    )


@_jvp("pad")
def jvp_pad(primals, tangents, *, pad_width=None, mode="constant", constant_values=0, **_):
    (x,) = primals
    (dx,) = tangents
    # numpy rejects `constant_values` for every mode except 'constant', so
    # passing it unconditionally raised for reflect/edge/symmetric/wrap — all
    # of which the canonical forward (`ops.pad`) accepts and guards the same
    # way. The tangent takes the same mode: for 'constant' the padding is a
    # constant and contributes no tangent, and for the copy modes the tangent
    # is copied exactly as the primal is.
    if mode == "constant":
        return (
            np.pad(np.asarray(x), pad_width, mode=mode,
                   constant_values=constant_values),
            np.pad(np.asarray(dx), pad_width, mode=mode, constant_values=0),
        )
    return (
        np.pad(np.asarray(x), pad_width, mode=mode),
        np.pad(np.asarray(dx), pad_width, mode=mode),
    )


@_jvp("tile")
def jvp_tile(primals, tangents, *, reps=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.tile(x, reps), np.tile(dx, reps)


@_jvp("repeat")
def jvp_repeat(primals, tangents, *, repeats=None, axis=None, **_):
    (x,) = primals
    (dx,) = tangents
    return (
        np.repeat(np.asarray(x), repeats, axis=axis),
        np.repeat(np.asarray(dx), repeats, axis=axis),
    )


@_jvp("roll")
def jvp_roll(primals, tangents, *, shift=None, axis=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.roll(x, shift=shift, axis=axis), np.roll(dx, shift=shift, axis=axis)


@_jvp("flip")
def jvp_flip(primals, tangents, *, axis=None, **_):
    (x,) = primals
    (dx,) = tangents
    return np.flip(x, axis=axis), np.flip(dx, axis=axis)


def _make_slice(start_indices, slice_sizes):
    return tuple(slice(int(s), int(s) + int(z)) for s, z in zip(start_indices, slice_sizes))


@_jvp("slice")
def jvp_slice(primals, tangents, *, start_indices=None, slice_sizes=None, **_):
    (x,) = primals
    (dx,) = tangents
    sl = _make_slice(start_indices, slice_sizes)
    return np.asarray(x)[sl], np.asarray(dx)[sl]


@_jvp("dynamic_slice")
def jvp_dynamic_slice(primals, tangents, *, start_indices=None, slice_sizes=None, **_):
    return jvp_slice(primals, tangents, start_indices=start_indices, slice_sizes=slice_sizes)


@_jvp("select")
def jvp_select(primals, tangents, *, index=None, axis=0, **_):
    (x,) = primals
    (dx,) = tangents
    ax = axis if axis >= 0 else np.asarray(x).ndim + axis
    return (
        np.take(np.asarray(x), int(index), axis=ax),
        np.take(np.asarray(dx), int(index), axis=ax),
    )


@_jvp("dynamic_update_slice")
def jvp_dynamic_update_slice(primals, tangents, *, start_indices=None, **_):
    x, update = primals
    dx, dupdate = tangents
    sl = _make_slice(start_indices, np.asarray(update).shape)
    primal = np.array(np.asarray(x), copy=True)
    primal[sl] = np.asarray(update)
    tan = np.array(np.asarray(dx), copy=True)
    tan[sl] = np.asarray(dupdate)
    return primal, tan


# ── indexing — linear in input/updates, non-diff in indices ────────────────


@_jvp("gather")
def jvp_gather(primals, tangents, *, axis=0, **_):
    x, indices = primals
    dx, _ = tangents
    idx = np.asarray(indices, dtype=np.int64)
    return (
        np.take(np.asarray(x), idx, axis=axis),
        np.take(np.asarray(dx), idx, axis=axis),
    )


@_jvp("take")
def jvp_take(primals, tangents, *, axis=None, **_):
    x, indices = primals
    dx, _ = tangents
    idx = np.asarray(indices, dtype=np.int64)
    return (
        np.take(np.asarray(x), idx, axis=axis),
        np.take(np.asarray(dx), idx, axis=axis),
    )


@_jvp("index_select")
def jvp_index_select(primals, tangents, *, axis=0, **_):
    return jvp_gather(primals, tangents, axis=axis)


@_jvp("scatter")
def jvp_scatter(primals, tangents, *, axis=0, **_):
    x, indices, updates = primals
    dx, _, dupdates = tangents
    idx = np.asarray(indices, dtype=np.int64)
    primal_out = np.array(np.asarray(x), copy=True)
    np.put_along_axis(np.moveaxis(primal_out, axis, 0), idx, np.asarray(updates), axis=0) if False else None
    # Fallback general path via index assignment:
    tan_out = np.array(np.asarray(dx), copy=True)
    ax = axis if axis >= 0 else primal_out.ndim + axis
    p_m = np.moveaxis(primal_out, ax, 0)
    t_m = np.moveaxis(tan_out, ax, 0)
    p_m[idx] = np.asarray(updates)
    t_m[idx] = np.asarray(dupdates) if dupdates is not None else np.zeros_like(np.asarray(updates))
    primal_out = np.moveaxis(p_m, 0, ax)
    tan_out = np.moveaxis(t_m, 0, ax)
    return primal_out, tan_out


@_jvp("index_update")
def jvp_index_update(primals, tangents, *, axis=0, **_):
    return jvp_scatter(primals, tangents, axis=axis)


@_jvp("scatter_add")
def jvp_scatter_add(primals, tangents, *, axis=0, **_):
    x, indices, updates = primals
    dx, _, dupdates = tangents
    idx = np.asarray(indices, dtype=np.int64)
    primal_out = np.array(np.asarray(x), copy=True)
    tan_out = np.array(np.asarray(dx), copy=True)
    ax = axis if axis >= 0 else primal_out.ndim + axis
    p_m = np.moveaxis(primal_out, ax, 0)
    t_m = np.moveaxis(tan_out, ax, 0)
    np.add.at(p_m, idx, np.asarray(updates))
    if dupdates is not None:
        np.add.at(t_m, idx, np.asarray(dupdates))
    primal_out = np.moveaxis(p_m, 0, ax)
    tan_out = np.moveaxis(t_m, 0, ax)
    return primal_out, tan_out


@_jvp("scatter_reduce")
def jvp_scatter_reduce(primals, tangents, *, axis=0, reduce="sum", **_):
    if reduce != "sum":
        raise NotImplementedError("scatter_reduce JVP implemented for reduce='sum' only")
    return jvp_scatter_add(primals, tangents, axis=axis)


# ── layout_transform — masked_fill is linear in x (where mask is False) ────


@_jvp("masked_fill")
def jvp_masked_fill(primals, tangents, *, value=0.0, **_):
    x, mask = primals
    dx, _ = tangents
    m = np.asarray(mask, dtype=bool)
    primal = np.where(m, value, np.asarray(x))
    # The fill value is non-differentiable; only `x` contributes when mask
    # is False.
    tan = np.where(m, 0.0, np.asarray(dx))
    return primal, tan


@_jvp("masked_scatter")
def jvp_masked_scatter(primals, tangents, **_):
    """masked_scatter is linear in both x (unmasked positions) and source
    (the consumed values), so the tangent follows the same splice."""
    x, mask, source = primals
    dx, _, dsource = tangents
    x = np.asarray(x)
    m = np.asarray(mask, dtype=bool)
    src = np.asarray(source)
    selected_shape = x[m].shape
    total = int(np.prod(selected_shape)) if selected_shape else 0

    def _splice(base, fill_flat):
        out = np.array(np.asarray(base), copy=True)
        out = out.astype(np.result_type(out, fill_flat))
        out[m] = fill_flat[:total].reshape(selected_shape)
        return out

    primal_out = _splice(x, src.reshape(-1))
    dsrc_flat = np.zeros(src.size, dtype=np.result_type(x, src)) if dsource is None else np.asarray(dsource).reshape(-1)
    dx_base = np.zeros_like(x) if dx is None else np.asarray(dx)
    tan_out = _splice(dx_base, dsrc_flat)
    return primal_out, tan_out


# ── VLM image preprocessing pack — all linear in x ───────────────────────────


def _jvp_resample(
    primals, tangents, *, mode="bilinear", align_corners=False, layout="nchw", size=None, scale_factor=None, **_
):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    nchw, restore = _img.img_canon(x, layout)
    _, _, h, w = nchw.shape
    if size is not None:
        out_hw = (int(size[0]), int(size[1]))
    elif scale_factor is not None:
        out_hw = (int(round(h * float(scale_factor))), int(round(w * float(scale_factor))))
    else:  # image_resize int/tuple `size` path arrives as size=...; handled above
        out_hw = (h, w)
    primal_out = restore(_img.resample_nchw(nchw, out_hw, mode, align_corners))
    dnchw, _ = _img.img_canon(np.zeros_like(x) if dx is None else np.asarray(dx), layout)
    tan_out = restore(_img.resample_nchw(dnchw, out_hw, mode, align_corners))
    return primal_out, tan_out


@_jvp("interpolate")
def jvp_interpolate(primals, tangents, **kw):
    return _jvp_resample(primals, tangents, **kw)


@_jvp("image_resize")
def jvp_image_resize(primals, tangents, *, size, mode="bilinear", align_corners=False, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    nchw, restore = _img.img_canon(x, layout)
    _, _, h, w = nchw.shape
    if isinstance(size, (tuple, list)):
        out_hw = (int(size[0]), int(size[1]))
    else:
        scale = float(size) / float(min(h, w))
        out_hw = (int(round(h * scale)), int(round(w * scale)))
    primal_out = restore(_img.resample_nchw(nchw, out_hw, mode, align_corners))
    dnchw, _ = _img.img_canon(np.zeros_like(x) if dx is None else np.asarray(dx), layout)
    tan_out = restore(_img.resample_nchw(dnchw, out_hw, mode, align_corners))
    return primal_out, tan_out


@_jvp("center_crop")
def jvp_center_crop(primals, tangents, *, size, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    nchw, restore = _img.img_canon(x, layout)
    _, _, h, w = nchw.shape
    ch, cw = (int(size), int(size)) if not isinstance(size, (tuple, list)) else (int(size[0]), int(size[1]))
    top, left = _img.center_crop_bounds(h, w, ch, cw)

    def _crop(arr):
        a, _ = _img.img_canon(arr, layout)
        return restore(a[:, :, top : top + ch, left : left + cw])

    primal_out = _crop(x)
    tan_out = _crop(np.zeros_like(x) if dx is None else np.asarray(dx))
    return primal_out, tan_out


@_jvp("image_normalize")
def jvp_image_normalize(primals, tangents, *, mean, std, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x, dtype=np.float64)
    nchw, restore = _img.img_canon(x, layout)
    c = nchw.shape[1]
    mean_a = np.asarray(mean, dtype=np.float64).reshape(-1)
    std_a = np.asarray(std, dtype=np.float64).reshape(-1)
    m = mean_a.reshape(1, -1, 1, 1) if mean_a.size == c else mean_a.reshape(1, 1, 1, 1)
    s = std_a.reshape(1, -1, 1, 1) if std_a.size == c else std_a.reshape(1, 1, 1, 1)
    primal_out = restore((nchw - m) / s)
    dnchw, _ = _img.img_canon(np.zeros_like(x) if dx is None else np.asarray(dx, dtype=np.float64), layout)
    tan_out = restore(dnchw / s)
    return primal_out, tan_out


# ── VLM patch embedder — both ops linear ─────────────────────────────────────


@_jvp("patchify")
def jvp_patchify(primals, tangents, *, patch_size, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    nchw, _ = _img.img_canon(x, layout)
    b, c, h, w = nchw.shape
    p = int(patch_size)
    nh, nw = h // p, w // p

    def _fwd(arr):
        a, _ = _img.img_canon(np.asarray(arr), layout)
        t = a.reshape(b, c, nh, p, nw, p)
        t = np.transpose(t, (0, 2, 4, 1, 3, 5))
        return t.reshape(b, nh * nw, c * p * p)

    primal_out = _fwd(x)
    tan_out = _fwd(np.zeros_like(x) if dx is None else np.asarray(dx))
    return primal_out, tan_out


@_jvp("factorized_pos_emb")
def jvp_factorized_pos_emb(primals, tangents, *, grid_h, grid_w, **_):
    row, col = primals
    drow, dcol = tangents
    row = np.asarray(row)
    col = np.asarray(col)
    gh, gw = int(grid_h), int(grid_w)
    dd = row.shape[-1]

    def _fwd(r, c):
        r = np.asarray(r)[:gh]
        c = np.asarray(c)[:gw]
        return (r[:, None, :] + c[None, :, :]).reshape(gh * gw, dd)

    primal_out = _fwd(row, col)
    drow = np.zeros_like(row) if drow is None else drow
    dcol = np.zeros_like(col) if dcol is None else dcol
    tan_out = _fwd(drow, dcol)
    return primal_out, tan_out


@_jvp("mrope_2d")
def jvp_mrope_2d(primals, tangents, *, sections, **_):
    """mrope_2d is linear in x: the tangent rotates the same way as the primal."""
    x, positions, inv_freq = primals
    dx = tangents[0]
    x = np.asarray(x)
    positions = np.asarray(positions)
    inv_freq = np.asarray(inv_freq).reshape(-1)
    hd2 = x.shape[-1] // 2
    axis_of_pair = np.concatenate([np.full(int(s), a, dtype=np.int64) for a, s in enumerate(sections)])
    angle = (positions[axis_of_pair] * inv_freq[:, None]).T  # (S, Hd2)
    cos = np.cos(angle)
    sin = np.sin(angle)

    def _rot(v):
        v = np.asarray(v)
        out = np.empty(v.shape, dtype=np.result_type(v, angle))
        e, o = v[..., 0::2], v[..., 1::2]
        out[..., 0::2] = e * cos - o * sin
        out[..., 1::2] = e * sin + o * cos
        return out

    primal_out = _rot(x)
    tan_out = _rot(np.zeros_like(x) if dx is None else np.asarray(dx))
    return primal_out, tan_out


# ── VLM token reduction + cross-attention (P2) ───────────────────────────────


@_jvp("pixel_unshuffle")
def jvp_pixel_unshuffle(primals, tangents, *, downscale_factor, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    r = int(downscale_factor)

    def _f(arr):
        nchw, restore = _img.img_canon(np.asarray(arr), layout)
        return restore(_img.pixel_unshuffle_nchw(nchw, r))

    return _f(x), _f(np.zeros_like(x) if dx is None else np.asarray(dx))


@_jvp("pixel_shuffle")
def jvp_pixel_shuffle(primals, tangents, *, upscale_factor, layout="nchw", **_):
    from tessera import _image_ops as _img

    (x,), (dx,) = primals, tangents
    x = np.asarray(x)
    r = int(upscale_factor)

    def _f(arr):
        nchw, restore = _img.img_canon(np.asarray(arr), layout)
        return restore(_img.pixel_shuffle_nchw(nchw, r))

    return _f(x), _f(np.zeros_like(x) if dx is None else np.asarray(dx))


@_jvp("cross_attention")
def jvp_cross_attention(primals, tangents, *, scale=None, mask=None, **_):
    """Forward-mode through scaled-dot-product attention (softmax is nonlinear,
    so the tangent threads through its Jacobian)."""
    q, k, v = (np.asarray(p, dtype=np.float64) for p in primals)
    dq, dk, dv = (None if t is None else np.asarray(t, dtype=np.float64) for t in tangents)
    dq = np.zeros_like(q) if dq is None else dq
    dk = np.zeros_like(k) if dk is None else dk
    dv = np.zeros_like(v) if dv is None else dv
    d = q.shape[-1]
    sc = (1.0 / np.sqrt(d)) if scale is None else float(scale)
    s = np.matmul(q, np.swapaxes(k, -1, -2)) * sc
    if mask is not None:
        s = s + np.asarray(mask)
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(s)
    p = e / np.sum(e, axis=-1, keepdims=True)
    primal_out = np.matmul(p, v)
    # tangent of scores
    ds = (np.matmul(dq, np.swapaxes(k, -1, -2)) + np.matmul(q, np.swapaxes(dk, -1, -2))) * sc
    # tangent of softmax: dp = p * (ds - sum(p*ds))
    dp = p * (ds - np.sum(p * ds, axis=-1, keepdims=True))
    tan_out = np.matmul(dp, v) + np.matmul(p, dv)
    return primal_out, tan_out


@_jvp("mor_partition")
def jvp_mor_partition(primals, tangents, *, step=None, **_):
    """The canonical forward returns the BOOL mask ``depth >= step`` —
    non-differentiable by declaration (`vjp_mor_partition` already says
    so and returns zeros).

    AD-LAW-1l finding (2026-08-19): this rule previously delegated to
    ``jvp_cat`` under a "partition is linear" comment — a different op
    with a different signature; the jvp_mor_scatter delegation class.
    Pinned by ``test_mor_partition_jvp_is_the_zero_mask_rule``.
    """
    x, depth = primals[0], primals[1]
    del x
    mask = np.asarray(depth) >= int(step if step is not None else 1)
    return mask, np.zeros(mask.shape, dtype=np.float64)


@_jvp("mor_router")
def jvp_mor_router(primals, tangents, **kwargs):
    """Router scores are produced by a softmax over a linear projection; the
    output is non-linear in the routing input — fall back to numeric JVP
    when the op is exercised through jacfwd, otherwise pass through."""
    from tessera import ops as _ops

    fn = getattr(_ops, "mor_router", None)
    if fn is None:
        # Pass-through reference: assume routing weights are linear in x.
        (x,) = primals
        (dx,) = tangents
        return np.asarray(x), np.asarray(dx)
    fn = getattr(fn, "__wrapped__", fn)
    return _numeric_jvp_rule(lambda *a: fn(*a, **kwargs), primals, tangents)


@_jvp("mor_scatter")
def jvp_mor_scatter(primals, tangents, **kwargs):
    """y = where(mask, updated, full) over (B, S, D) with a (B, S) mask —
    linear in both `full` and `updated`; `mask` is non-differentiable.

    AD-LAW-1 finding (2026-08-19): this rule previously delegated to
    ``jvp_scatter``, whose signature is ``(x, indices, updates)`` — the
    MoR ``updated`` tensor landed in the *indices* slot and the mask in
    the *updates* slot, so forward mode either crashed or gathered
    garbage. `vjp_mor_scatter` (the where-mask rule below it) was always
    correct; the pair now matches. Pinned by
    ``test_mor_scatter_jvp_is_the_where_rule``.
    """
    full, updated, mask = primals
    d_full = _t(0, tangents, full)
    d_updated = _t(1, tangents, updated)
    full_arr = np.asarray(full, dtype=np.float64)
    m = np.broadcast_to(np.asarray(mask, dtype=bool)[..., None],
                        full_arr.shape)
    out = np.where(m, np.asarray(updated, dtype=np.float64), full_arr)
    dout = np.where(m, np.asarray(d_updated, dtype=np.float64),
                    np.asarray(d_full, dtype=np.float64))
    return out, dout


# ── elementwise long-tail ──────────────────────────────────────────────────


@_jvp("clip")
def jvp_clip(primals, tangents, *, min_val=None, max_val=None,
             min=None, max=None, **_):
    # `ops.clip` accepts `min`/`max` as documented aliases for the canonical
    # `min_val`/`max_val`, and `vjp_clip` coalesces both spellings — this JVP
    # was deaf to the aliases, so alias callers got an UNclipped primal and an
    # ungated tangent (AD-LAW-1 swallow triage, jvp_clamp class). Coalesce
    # identically to vjp_clip.
    if min_val is None:
        min_val = min
    if max_val is None:
        max_val = max
    (x,) = primals
    (dx,) = tangents
    y = np.clip(np.asarray(x), -np.inf if min_val is None else min_val, np.inf if max_val is None else max_val)
    mask = np.ones_like(np.asarray(x), dtype=np.asarray(x).dtype)
    if min_val is not None:
        mask = mask * (np.asarray(x) > min_val)
    if max_val is not None:
        mask = mask * (np.asarray(x) < max_val)
    return y, np.asarray(dx) * mask


@_jvp("floor_div")
def jvp_floor_div(primals, tangents, **_):
    """Floor division is piecewise-constant — JVP = 0 (STE)."""
    a, b = primals
    return np.floor_divide(np.asarray(a), np.asarray(b)), np.zeros_like(np.asarray(a), dtype=np.float64)


@_jvp("mod")
def jvp_mod(primals, tangents, **_):
    """y = a mod b.  dy/da = 1 a.e. (STE), dy/db = -floor(a/b) (sub-grad)."""
    a, b = primals
    da, db = tangents[0], tangents[1] if len(tangents) > 1 else None
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    primal = np.mod(a_arr, b_arr)
    tan = np.asarray(da, dtype=np.float64)
    if db is not None:
        tan = tan - np.floor_divide(a_arr, b_arr) * np.asarray(db, dtype=np.float64)
    return primal, tan


@_jvp("silu_mul")
def jvp_silu_mul(primals, tangents, **_):
    a, b = primals
    da, db = tangents
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    s = 1.0 / (1.0 + np.exp(-a_arr))
    silu_a = a_arr * s
    primal = silu_a * b_arr
    da_arr = np.asarray(da, dtype=np.float64) if da is not None else np.zeros_like(a_arr)
    db_arr = np.asarray(db, dtype=np.float64) if db is not None else np.zeros_like(b_arr)
    tan = da_arr * b_arr * (s + a_arr * s * (1.0 - s)) + db_arr * silu_a
    return primal, tan


@_jvp("abs")
def jvp_abs(primals, tangents, **_):
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x, dtype=np.float64)
    sign = np.where(x_arr > 0, 1.0, np.where(x_arr < 0, -1.0, 0.0))
    return np.abs(x_arr), np.asarray(dx, dtype=np.float64) * sign


# ── normalization — closed-form Jacobian-vector products ───────────────────


@_jvp("layer_norm")
def jvp_layer_norm(primals, tangents, *, eps=1e-5, gamma=None, beta=None, **_):
    """y = xhat * gamma + beta, xhat = (x - μ) / σ over the trailing axis.

    ``primals`` is ``(x,)``, ``(x, gamma)`` or ``(x, gamma, beta)`` — the
    operand slots of ``vjp_layer_norm``, which is the operand-naming
    authority for both modes. A ``None`` gamma (the placeholder kept for
    ``beta=`` without ``gamma``) means no scale. Tangents propagate from all
    three:  dy = dxhat * gamma + xhat * dgamma + dbeta.

    ``gamma`` / ``beta`` keywords are a fallback for an affine operand the
    trace did not promote to a primal: it is applied as a constant (zero
    tangent) rather than dropped. ``**_`` used to swallow it, so the primal
    itself silently lost the scale or shift.
    """
    if not 1 <= len(primals) <= 3 or len(tangents) != len(primals):
        raise ValueError(
            "layer_norm JVP takes (x[, gamma[, beta]]) primals with one "
            f"tangent each; got {len(primals)} primals, {len(tangents)} tangents"
        )
    x, p_gamma, p_beta = (tuple(primals) + (None, None))[:3]
    dx, dgamma, dbeta = (tuple(tangents) + (None, None))[:3]
    if len(primals) >= 2:
        gamma = p_gamma
    if len(primals) >= 3:
        beta = p_beta
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    mean = x_arr.mean(axis=-1, keepdims=True)
    var = x_arr.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x_arr - mean) * inv
    dmean = dx_arr.mean(axis=-1, keepdims=True)
    # Standard layer-norm JVP:
    #   dxhat = inv * (dx - mean(dx)) - xhat * mean((x-mean)*dx) * inv^2
    dxhat = inv * (dx_arr - dmean) - xhat * (((x_arr - mean) * dx_arr).mean(axis=-1, keepdims=True)) * inv * inv
    y, dy = xhat, dxhat
    if gamma is not None:
        g = np.asarray(gamma, dtype=np.float64)
        y = xhat * g
        dy = dxhat * g
        if dgamma is not None:
            dy = dy + xhat * np.asarray(dgamma, dtype=np.float64)
    if beta is not None:
        y = y + np.asarray(beta, dtype=np.float64)
        if dbeta is not None:
            dy = dy + np.asarray(dbeta, dtype=np.float64)
    return y, dy


@_jvp("rmsnorm")
def jvp_rmsnorm(primals, tangents, *, eps=1e-5, **_):
    """y = x / sqrt(mean(x²) + eps).  Closed-form JVP.

    The ``eps`` default must equal the forward's and ``vjp_rmsnorm``'s
    (both 1e-5) — AD-LAW-1's adjoint sweep caught this pair disagreeing
    (jvp at 1e-6, the ``rmsnorm_safe`` value), which made J and Jᵀ
    derivatives of two *different* functions at default arguments.
    Pinned by ``test_autodiff_laws.py::test_paired_rule_defaults_agree``.
    """
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    ms = (x_arr**2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + eps)
    y = x_arr * inv
    dms = 2.0 * (x_arr * dx_arr).mean(axis=-1, keepdims=True)
    dy = dx_arr * inv - 0.5 * x_arr * inv * inv * inv * dms
    return y, dy


@_jvp("rmsnorm_safe")
def jvp_rmsnorm_safe(primals, tangents, *, eps=1e-6, **_):
    return jvp_rmsnorm(primals, tangents, eps=eps)


@_jvp("weight_norm")
def jvp_weight_norm(primals, tangents, *, axis=-1, eps=1e-12, **_):
    """w = v / ||v|| where the norm reduces over ALL axes except `axis`.

    ``axis`` names the **kept** axis (the canonical
    ``nn.functional.weight_norm`` / torch semantics), and eps sits inside
    the sqrt: ``n = sqrt(Σ_reduce v² + eps)``. AD-LAW-1 finding
    (2026-08-19): the closed-form fallback here (and `vjp_weight_norm`)
    read ``axis`` as the *reduced* axis with eps outside the norm — the
    tri_solve vocabulary class: differentiating a different function than
    the canonical forward. Pinned by
    ``test_weight_norm_rules_match_the_kept_axis_semantics``.
    """
    (v,) = primals
    (dv,) = tangents
    v_arr = np.asarray(v, dtype=np.float64)
    dv_arr = np.asarray(dv, dtype=np.float64)
    kept = axis if axis >= 0 else v_arr.ndim + axis
    reduce_axes = tuple(i for i in range(v_arr.ndim) if i != kept)
    n = np.sqrt(np.sum(v_arr * v_arr, axis=reduce_axes, keepdims=True) + eps)
    primal = v_arr / n
    dn = np.sum(v_arr * dv_arr, axis=reduce_axes, keepdims=True) / n
    return primal, dv_arr / n - v_arr * dn / (n * n)


@_jvp("spectral_norm")
def jvp_spectral_norm(primals, tangents, *, n_iter=1, eps=1e-12, **_):
    """Spectral norm via power iteration — non-differentiable through the
    iteration update (stop-gradient).  We treat the iteration as fixed and
    differentiate ``w / σ`` w.r.t. the input; matches the standard
    `torch.nn.utils.spectral_norm` semantics."""
    (w,) = primals
    (dw,) = tangents
    w_arr = np.asarray(w, dtype=np.float64)
    dw_arr = np.asarray(dw, dtype=np.float64)
    M = w_arr.reshape(w_arr.shape[0], -1)
    u = np.random.RandomState(0).randn(M.shape[0])
    u = u / (np.linalg.norm(u) + eps)
    for _i in range(int(n_iter)):
        v = M.T @ u
        v = v / (np.linalg.norm(v) + eps)
        u = M @ v
        u = u / (np.linalg.norm(u) + eps)
    sigma = float(u @ M @ v)
    primal = w_arr / (sigma + eps)
    # Treat sigma as a stop-gradient constant.
    tan = dw_arr / (sigma + eps)
    return primal, tan


# ── stable_reduction softmax family ────────────────────────────────────────


@_jvp("softmax")
def jvp_softmax(primals, tangents, *, axis=-1, **_):
    """y = softmax(x).  JVP: dy = y * (dx - Σ_axis(y * dx))."""
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    x_shifted = x_arr - np.max(x_arr, axis=axis, keepdims=True)
    e = np.exp(x_shifted)
    y = e / e.sum(axis=axis, keepdims=True)
    dy = y * (dx_arr - (y * dx_arr).sum(axis=axis, keepdims=True))
    return y, dy


@_jvp("softmax_safe")
def jvp_softmax_safe(primals, tangents, *, axis=-1, **_):
    return jvp_softmax(primals, tangents, axis=axis)


@_jvp("online_softmax")
def jvp_online_softmax(primals, tangents, *, axis=-1, state=None, **_):
    """Single-chunk online_softmax is equivalent to softmax."""
    (x, *_rest) = primals
    (dx, *_) = tangents
    return jvp_softmax((x,), (dx,), axis=axis)


@_jvp("online_softmax_state")
def jvp_online_softmax_state(primals, tangents, **_):
    """Returns (running_max, running_sum) — non-differentiable (stats);
    tangent is zero."""
    primal = primals[0]
    return primal, np.zeros_like(np.asarray(primal), dtype=np.float64)


# ── stencil convolutions — linear in input + kernel ────────────────────────


def _conv_via_op(op_name, primals, tangents, **kwargs):
    from tessera import ops as _ops

    fn = getattr(_ops, op_name, None)
    if fn is None:
        raise TesseraAutodiffError(f"JVP for {op_name} requires tessera.ops.{op_name}")
    fn = getattr(fn, "__wrapped__", fn)
    return _numeric_jvp_rule(lambda *a: fn(*a, **kwargs), primals, tangents)


@_jvp("conv2d")
def jvp_conv2d(primals, tangents, **kwargs):
    return _conv_via_op("conv2d", primals, tangents, **kwargs)


@_jvp("conv3d")
def jvp_conv3d(primals, tangents, **kwargs):
    return _conv_via_op("conv3d", primals, tangents, **kwargs)


@_jvp("conv_transpose")
def jvp_conv_transpose(primals, tangents, **kwargs):
    return _conv_via_op("conv_transpose", primals, tangents, **kwargs)


@_jvp("depthwise_conv1d")
def jvp_depthwise_conv1d(primals, tangents, **kwargs):
    return _conv_via_op("depthwise_conv1d", primals, tangents, **kwargs)


# ── pooling — STE on argmax/argmin selection ───────────────────────────────


@_jvp("min_pool")
def jvp_min_pool(primals, tangents, **kwargs):
    return _conv_via_op("min_pool", primals, tangents, **kwargs)


@_jvp("adaptive_pool")
def jvp_adaptive_pool(primals, tangents, **kwargs):
    return _conv_via_op("adaptive_pool", primals, tangents, **kwargs)


# ── quantization STE — fp variants already covered; int variants below ─────


@_jvp("quantize_int8")
def jvp_quantize_int8(primals, tangents, **_):
    """Quantize is fake-quantized for autodiff (STE): tangent flows straight
    through.  Returns the (q_int8, scale) tuple with the tangent on the
    fake-quant primal value."""
    x = primals[0]
    dx = tangents[0]
    # Reference path mirrors `tessera.quantization.quantize_int8` shape;
    # for autodiff purposes the scale tangent is 0.
    return np.asarray(x, dtype=np.float32), np.asarray(dx, dtype=np.float32)


@_jvp("quantize_int4")
def jvp_quantize_int4(primals, tangents, **_):
    x = primals[0]
    dx = tangents[0]
    return np.asarray(x, dtype=np.float32), np.asarray(dx, dtype=np.float32)


@_jvp("dequantize_int8")
def jvp_dequantize_int8(primals, tangents, **_):
    x_q = primals[0]
    dx_q = tangents[0]
    return np.asarray(x_q, dtype=np.float32), np.asarray(dx_q, dtype=np.float32)


@_jvp("calibration_observer")
def jvp_calibration_observer(primals, tangents, **_):
    """Calibration is a stat-only stop-gradient pass-through."""
    (x,) = primals
    (dx,) = tangents
    return np.asarray(x), np.asarray(dx)


# ── reductions / contractions / loops ──────────────────────────────────────


@_jvp("cumprod")
def jvp_cumprod(primals, tangents, *, axis=-1, **_):
    """y_i = ∏_{k≤i} x_k.  JVP: dy_i = y_i * Σ_{k≤i} dx_k / x_k."""
    (x,) = primals
    (dx,) = tangents
    x_arr = np.asarray(x, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    y = np.cumprod(x_arr, axis=axis)
    # Use ratio trick; clamp zeros to avoid div-by-zero, matching VJP.
    eps = 1e-30
    ratios = dx_arr / np.where(x_arr == 0, eps, x_arr)
    dy = y * np.cumsum(ratios, axis=axis)
    return y, dy


@_jvp("einsum")
def jvp_einsum(primals, tangents, *, equation=None, **_):
    """y = einsum(eq, *xs).  Multilinear → JVP = Σ einsum(eq, *xs with one
    arg replaced by its tangent)."""
    if equation is None:
        raise TesseraAutodiffError("jvp_einsum requires `equation` kwarg")
    xs = [np.asarray(x, dtype=np.float64) for x in primals]
    primal = np.einsum(equation, *xs)
    tan = np.zeros_like(primal)
    for i, dx in enumerate(tangents):
        if dx is None:
            continue
        ops_list = list(xs)
        ops_list[i] = np.asarray(dx, dtype=np.float64)
        tan = tan + np.einsum(equation, *ops_list)
    return primal, tan


@_jvp("batched_gemm")
def jvp_batched_gemm(primals, tangents, **_):
    """y = a @ b across leading batch dims.  Bilinear: dy = da@b + a@db."""
    a, b = primals
    da, db = tangents
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    primal = a_arr @ b_arr
    tan = np.zeros_like(primal)
    if da is not None:
        tan = tan + np.asarray(da, dtype=np.float64) @ b_arr
    if db is not None:
        tan = tan + a_arr @ np.asarray(db, dtype=np.float64)
    return primal, tan


@_jvp("grouped_gemm")
def jvp_grouped_gemm(primals, tangents, **_):
    # Per group e: y = x@W;  dy = dx@W + x@dW (bilinear). group_sizes (3rd
    # primal) is integer metadata — its tangent is ignored.
    x, w, group_sizes = primals[0], primals[1], primals[2]
    dx, dw = tangents[0], tangents[1]
    xa = np.asarray(x, dtype=np.float64)
    wa = np.asarray(w, dtype=np.float64)
    gs = np.asarray(group_sizes).astype(np.int64).reshape(-1)
    primal = np.zeros((xa.shape[0], wa.shape[2]), dtype=np.float64)
    tan = np.zeros_like(primal)
    off = 0
    for e in range(wa.shape[0]):
        n = int(gs[e])
        if n:
            primal[off : off + n] = xa[off : off + n] @ wa[e]
            if dx is not None:
                tan[off : off + n] += np.asarray(dx, dtype=np.float64)[off : off + n] @ wa[e]
            if dw is not None:
                tan[off : off + n] += xa[off : off + n] @ np.asarray(dw, dtype=np.float64)[e]
        off += n
    return primal, tan


@_jvp("factorized_matmul")
def jvp_factorized_matmul(primals, tangents, *, rank=None, **_):
    """y = rank-r SVD truncation of (a @ b) — the canonical forward
    recompresses the product, so the derivative must pass through the
    truncation, not just the bilinear product.

    AD-LAW-1 finding (2026-08-19): this rule (and its VJP) previously
    differentiated the plain gemm, ignoring the truncation — the chain
    law's primal-consistency gate caught the JVP producing a different
    function's output. Both rules now compose the bilinear product rule
    with the svd rules and reconstruct the truncated triple. Pinned by
    ``test_factorized_matmul_differentiates_the_truncation``.
    """
    a, b = primals
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    da = _t(0, tangents, a_arr)
    db = _t(1, tangents, b_arr)
    m_prod = a_arr @ b_arr
    dm = da @ b_arr + a_arr @ db
    (u, s, vt), (du, ds, dvt) = jvp_svd((m_prod,), (dm,))
    if rank is None:
        r = s.shape[-1]
    else:
        r = max(1, min(int(rank), s.shape[-1]))
    s_r = s[..., None, :r]  # explicit row axis so batch dims broadcast
    y = (u[..., :r] * s_r) @ vt[..., :r, :]
    dy = ((du[..., :r] * s_r) @ vt[..., :r, :]
          + (u[..., :r] * ds[..., None, :r]) @ vt[..., :r, :]
          + (u[..., :r] * s_r) @ dvt[..., :r, :])
    return y, dy


@_jvp("qkv_projection")
def jvp_qkv_projection(primals, tangents, **kwargs):
    """y = stacked Q/K/V proj.  Pure linear projections; JVP via numeric rule
    so this picks up whatever signature the underlying op uses."""
    return _conv_via_op("qkv_projection", primals, tangents, **kwargs)


@_jvp("segment_reduce")
def jvp_segment_reduce(primals, tangents, *, op=None, reduce="sum", **_):
    """y[segment_id] = ⊕_{i: seg[i]=segment_id} x[i].  Linear when the reduction
    is 'sum'; other modes (mean/max) require segment-aware handling.  We
    implement 'sum' analytically and route the rest via numeric jvp.

    ``op`` is the canonical forward key, coalesced with this rule's older
    ``reduce`` alias — see ``vjp_segment_reduce`` for why the alias alone made
    the non-sum branch unreachable.
    """
    reduce = op if op is not None else reduce
    x, seg = primals
    dx, _ = tangents
    x_arr = np.asarray(x, dtype=np.float64)
    seg_arr = np.asarray(seg, dtype=np.int64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    groups = np.unique(seg_arr)
    primal = np.zeros((groups.shape[0],) + x_arr.shape[1:], dtype=np.float64)
    tan = np.zeros_like(primal)
    for pos, gid in enumerate(groups):
        mask = seg_arr == gid
        values, tangent_values = x_arr[mask], dx_arr[mask]
        if reduce == "sum":
            primal[pos] = values.sum(axis=0)
            tan[pos] = tangent_values.sum(axis=0)
        elif reduce == "mean":
            primal[pos] = values.mean(axis=0)
            tan[pos] = tangent_values.mean(axis=0)
        elif reduce in ("max", "min"):
            pick = np.argmax(values, axis=0) if reduce == "max" else np.argmin(values, axis=0)
            primal[pos] = values.max(axis=0) if reduce == "max" else values.min(axis=0)
            if values.ndim == 1:
                tan[pos] = tangent_values[int(pick)]
            else:
                for idx in np.ndindex(values.shape[1:]):
                    tan[(pos,) + idx] = tangent_values[(int(pick[idx]),) + idx]
        elif reduce == "prod":
            primal[pos] = np.prod(values, axis=0)
            others = np.stack(
                [np.prod(np.delete(values, i, axis=0), axis=0) for i in range(values.shape[0])]
            )
            tan[pos] = (others * tangent_values).sum(axis=0)
        else:
            raise ValueError(
                f"segment_reduce JVP: unknown reduction {reduce!r}; "
                "expected one of sum, mean, max, min, prod"
            )
    return primal, tan


# ── fused & optimizer stubs ────────────────────────────────────────────────


@_jvp("fused_epilogue")
def jvp_fused_epilogue(primals, tangents, **kwargs):
    """Bias-add + activation.  Numeric rule routes through the op."""
    return _conv_via_op("fused_epilogue", primals, tangents, **kwargs)


@_jvp("grad_scaler_step")
def jvp_grad_scaler_step(primals, tangents, **_):
    """Loss-scaling step is non-differentiable (control-flow on inf/nan)."""
    primal = primals[0]
    return np.asarray(primal), np.zeros_like(np.asarray(primal), dtype=np.float64)


@_jvp("lamb")
def jvp_lamb(primals, tangents, **kwargs):
    """LAMB optimizer step — same structure as adam JVP via numeric rule."""
    return _conv_via_op("lamb", primals, tangents, **kwargs)


@_jvp("muon")
def jvp_muon(primals, tangents, **kwargs):
    """Muon optimizer step — Newton-Schulz orthogonalization; numeric rule."""
    return _conv_via_op("muon", primals, tangents, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# selective_ssm (Mamba2) closed-form JVP — Sprint A follow-up (2026-05-11).
#
# Forward (per batch, dropping `b`):
#     z[t,d,n]      = delta[t,d] * A[d,n]
#     A_bar[t,d,n]  = exp(z[t,d,n])
#     B_bar[t,d,n]  = delta[t,d] * B[t,n]
#     h[t,d,n]      = A_bar[t,d,n] * h[t-1,d,n] + B_bar[t,d,n] * x[t,d]
#     y[t,d]        = Σ_n C[t,n] * h[t,d,n]
#     y_gated       = y * gate    (if gate is not None)
#
# Forward-mode JVP threads tangents through the same recurrence:
#     dz       = ddelta * A + delta * dA
#     dA_bar   = A_bar * dz                  (since A_bar = exp(z))
#     dB_bar   = ddelta * B + delta * dB
#     dh[t]    = dA_bar[t]*h[t-1] + A_bar[t]*dh[t-1]
#              + dB_bar[t]*x[t]  + B_bar[t]*dx[t]
#     dy[t,d]  = Σ_n (dC[t,n]*h[t,d,n] + C[t,n]*dh[t,d,n])
#     dy_gated = dy * gate    (gate tangent treated as zero in v1, mirroring
#                              the VJP which omits gate from the gradient
#                              tuple; gate is keyword-only in both rules)
#
# This is the only JVP that was still `planned` after Sprint A; closing it
# brings the autodiff registry to 0 VJP + 0 JVP planned across the entire
# 374-primitive surface.
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("selective_ssm")
def jvp_selective_ssm(primals, tangents, *, gate=None, state=None, chunk_size=128, **_):
    x, A, B, C, delta = primals[:5]
    dx, dA, dB, dC, ddelta = tangents[:5]

    x_arr = np.asarray(x, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    delta_arr = np.asarray(delta, dtype=np.float64)

    dx_arr = np.zeros_like(x_arr) if dx is None else np.asarray(dx, dtype=np.float64)
    dB_arr = np.zeros_like(B_arr) if dB is None else np.asarray(dB, dtype=np.float64)
    dC_arr = np.zeros_like(C_arr) if dC is None else np.asarray(dC, dtype=np.float64)
    ddelta_arr = (
        np.zeros_like(delta_arr)
        if ddelta is None
        else np.asarray(delta_arr, dtype=np.float64) * 0 + np.asarray(ddelta, dtype=np.float64)
    )

    Bsz, S, D = x_arr.shape
    N = B_arr.shape[2]

    if A_arr.ndim == 1:
        A2d = np.broadcast_to(A_arr[:, None], (D, N)).copy()
        if dA is None:
            dA2d = np.zeros_like(A2d)
        else:
            dA_arr = np.asarray(dA, dtype=np.float64)
            # broadcast 1-D tangent across N to match A2d's shape
            dA2d = np.broadcast_to(dA_arr[:, None], (D, N)).copy()
    else:
        A2d = A_arr
        dA2d = np.zeros_like(A2d) if dA is None else np.asarray(dA, dtype=np.float64)

    # Initial state + tangent.
    if state is not None:
        h_prev = np.asarray(state, dtype=np.float64)
    else:
        h_prev = np.zeros((Bsz, D, N), dtype=np.float64)
    # state tangent omitted in v1 (state is keyword-only, matches VJP).
    dh_prev = np.zeros_like(h_prev)

    # Primal output + tangent output buffers.
    y = np.zeros((Bsz, S, D), dtype=np.float64)
    dy = np.zeros_like(y)

    for t in range(S):
        # Forward-mode through the recurrence at step t.
        delta_t = delta_arr[:, t, :]  # (B, D)
        ddelta_t = ddelta_arr[:, t, :]  # (B, D)
        Bt = B_arr[:, t, :]  # (B, N)
        dBt = dB_arr[:, t, :]  # (B, N)
        Ct = C_arr[:, t, :]  # (B, N)
        dCt = dC_arr[:, t, :]  # (B, N)

        # z = delta_t * A2d  (B, D, N) — broadcast
        z = delta_t[:, :, None] * A2d[None, :, :]
        dz = ddelta_t[:, :, None] * A2d[None, :, :] + delta_t[:, :, None] * dA2d[None, :, :]

        A_bar = np.exp(z)  # (B, D, N)
        dA_bar = A_bar * dz  # (B, D, N)

        B_bar = delta_t[:, :, None] * Bt[:, None, :]  # (B, D, N)
        dB_bar = ddelta_t[:, :, None] * Bt[:, None, :] + delta_t[:, :, None] * dBt[:, None, :]

        # h_curr = A_bar * h_prev + B_bar * x_t   where x_t has shape (B, D)
        x_t = x_arr[:, t, :]  # (B, D)
        dx_t = dx_arr[:, t, :]  # (B, D)

        h_curr = A_bar * h_prev + B_bar * x_t[:, :, None]
        dh_curr = dA_bar * h_prev + A_bar * dh_prev + dB_bar * x_t[:, :, None] + B_bar * dx_t[:, :, None]

        # y[t,d] = sum_n C[t,n] * h_curr[d,n]
        y[:, t, :] = np.einsum("bn,bdn->bd", Ct, h_curr)
        dy[:, t, :] = np.einsum("bn,bdn->bd", dCt, h_curr) + np.einsum("bn,bdn->bd", Ct, dh_curr)

        h_prev = h_curr
        dh_prev = dh_curr

    # Gated path — gate tangent is treated as zero in v1 (gate is keyword-
    # only on both VJP and JVP, matching the VJP contract).  When gate is
    # provided, the output is y * gate and its tangent is dy * gate.
    if gate is not None:
        gate_arr = np.asarray(gate, dtype=np.float64)
        y = y * gate_arr
        dy = dy * gate_arr

    return y, dy


# ─────────────────────────────────────────────────────────────────────────
# Arch-7 (2026-05-22) — family-subpackage import hook (mirrors vjp.py).
# ─────────────────────────────────────────────────────────────────────────
from . import jvps  # noqa: F401, E402 — import-side-effect registration hook


__all__ = ["register_jvp", "get_jvp", "jvp"]


# ── Spectral transforms: derived from the forward, not hand-written ──────────
# AD-LAW-1f. These three had hand-written JVPs that reimplemented the transform
# from scratch and honored NONE of the forward's configuration: `jvp_stft`
# hardcoded n_fft=512/hop=128 and ignored the positional `win`/`hop` entirely
# (so it raised on any canonical call), and ignored axis/center/pad_mode/
# onesided/norm; `jvp_spectral_conv` and `jvp_istft` likewise pinned axis=-1
# and norm="backward". Their VJPs, by contrast, are faithful transposes that
# honor every key — so J and Jᵀ were derivatives of different functions.
#
# All three are (multi)linear, verified numerically: `stft` and
# `spectral_conv` are bilinear in (signal, window/kernel), `istft` is linear
# in the spectrum. So the rule IS the forward (Decision #30 — derive, don't
# ask), and every configuration key is honored by construction because the
# forward honors it. This also gives `MULTILINEAR_PRIMITIVES` a second
# consumer beyond the structural-view family.
def _register_derived_spectral_jvps() -> None:
    from .linear import MULTILINEAR_PRIMITIVES, _resolve_forward, make_linear_jvp

    # istft is NOT multilinear (its normalized overlap-add divides by a
    # window-energy term), so it keeps a hand-written JVP — see below.
    for name in ("stft", "spectral_conv"):
        forward = _resolve_forward(name)
        if forward is None:  # pragma: no cover - ops namespace always resolves
            continue
        _JVPS[name] = make_linear_jvp(forward, MULTILINEAR_PRIMITIVES[name])


_register_derived_spectral_jvps()


# AD-LAW-1f: `istft` was briefly derived from the forward alongside stft and
# spectral_conv; that was wrong. It is linear in the spectrum but NOT in the
# window — the normalized overlap-add divides by a window-energy denominator —
# so derivation silently zeroed the window tangent that this rule computes and
# `test_jax_transforms.py::test_istft_window_jvp_matches_centered_difference`
# pins. Restored. Its configuration-key swallows (axis/center/onesided/norm/
# length) remain OPEN findings in test_autodiff_laws.py: closing them needs a
# config-honoring rewrite that PRESERVES this window quotient, which is its
# own slice, not a mechanical derivation.
@_jvp("istft")
def jvp_istft(primals, tangents, **kwargs):
    """Exact ISTFT product that honors every configuration key (AD-LAW-1g/1h).

    The canonical forward is

        y = trim( A(X, w) / B(w) ),
        A(X, w) = OLA(irfft(X) * w_pad)      -- bilinear in (X, w)
        B(w)    = max(OLA(w_pad ** 2), 1e-12) -- quadratic in w
        trim    = the center and length crops

    so the tangent follows by the quotient rule:

        dy = trim( [ A(X, dw) - (A/B) * 2*OLA(w_pad*dw_pad) ] / B(w) )
             + forward(dX, w)                     # A is linear in X

    **Declared numerical contract at the denominator floor (#21a).** The
    forward divides by ``max(OLA(w_pad**2), 1e-12)``. That floor is a *kink in
    the window argument*: where the overlap-add weight is below it the forward
    divides by a constant, and the window derivative is one-sided. A window
    with exact zero endpoints — ``np.hanning(n)``, the canonical choice —
    puts the first and last output positions in exactly that region, where
    this rule returns a tangent of order ``1/1e-12``. Those values are
    *correct for the clamped function* (verified to ~1e-16 relative against a
    central difference in
    ``test_istft_window_tangent_at_the_denominator_floor``), but their
    magnitude is an artifact of the floor rather than of the mathematics, so a
    caller optimizing a window should mask or regularize the clamped
    positions rather than treat them as ordinary gradients. Stated here
    because a silent 1e10 gradient component is precisely the kind of
    semantic choice Decision #21a forbids leaving implicit.

    Every FFT-flavoured key (`axis`, `onesided`, `norm`, `n_fft`) is honored
    **by construction**, because each term is obtained from the canonical
    forward itself rather than from a reimplementation — the previous rule
    reimplemented the transform and silently ignored all of them (it pinned
    axis=-1, onesided=True, norm="backward" and dropped `center`/`length`).
    Only the window-only overlap-add sums are computed here, and they involve
    no FFT: `_window_overlap_sums` needs just the frame geometry.
    """
    from .linear import _resolve_forward

    forward = _resolve_forward("istft")
    if forward is None:  # pragma: no cover - ops always resolves in-tree
        raise TesseraAutodiffError("istft forward not resolvable")

    X = np.asarray(primals[0])
    win = np.asarray(primals[1], dtype=np.float64)
    dX = tangents[0]
    dwin = tangents[1] if len(tangents) > 1 and tangents[1] is not None else None

    hop = kwargs.get("hop")
    if hop is None:
        hop = kwargs.get("hop_length")
    if hop is None and len(primals) > 2:
        hop = primals[2]
    if hop is None:
        raise TesseraAutodiffError("istft JVP requires `hop`")
    cfg = {k: v for k, v in kwargs.items()
           if k in ("axis", "n_fft", "center", "length", "onesided", "norm")}
    call = dict(cfg)
    call["hop"] = int(hop)

    primal_out = forward(X, win, **call)

    # Term 1 — linear in the spectrum: the forward IS the derivative.
    tangent = np.zeros_like(np.asarray(primal_out, dtype=np.float64))
    if dX is not None and np.any(np.asarray(dX)):
        tangent = tangent + np.asarray(
            forward(np.asarray(dX), win, **call), dtype=np.float64)

    # Term 2 — the window quotient. Skipped entirely when the window carries
    # no perturbation, which is the common case and keeps this free.
    if dwin is not None and np.any(np.asarray(dwin)):
        dwin = np.asarray(dwin, dtype=np.float64)
        # Untrimmed evaluations: the crops are applied once, at the end.
        raw = dict(call)
        raw["center"] = False
        raw["length"] = None
        y_raw = np.moveaxis(
            np.asarray(forward(X, win, **raw), dtype=np.float64),
            _istft_time_axis(X, cfg), -1)

        fft_length = int(call.get("n_fft") or win.shape[0])
        b_w, b_dw, c_cross, unclamped = _window_overlap_sums(
            win, dwin, y_raw.shape[-1], int(hop), fft_length)

        # A(X, dw) = forward(X, dw) * B(dw), exact because the forward divides
        # by exactly that quantity.
        a_dw = np.moveaxis(
            np.asarray(forward(X, dwin, **raw), dtype=np.float64),
            _istft_time_axis(X, cfg), -1) * b_dw
        # Where the forward's denominator is CLAMPED it is a constant, so its
        # derivative is 0 there and the cross term must not contribute.
        # Exact-zero window endpoints hide this (the cross term vanishes on
        # its own); a small NONZERO endpoint does not.
        live = (unclamped >= 1e-12).astype(np.float64)
        window_term = (a_dw - y_raw * 2.0 * c_cross * live) / b_w
        tangent = tangent + np.moveaxis(
            _apply_istft_crops(window_term, cfg, fft_length),
            -1, _istft_time_axis(X, cfg))

    return primal_out, tangent


def _istft_time_axis(X, cfg) -> int:
    """Where the forward puts the time axis in its output.

    `ops.istft` consumes `(…, frames, freq, …)` and transposes the result so
    the time axis lands at the FRAME axis's position — `axis - 1` — not
    necessarily last. With `axis=1` on a `(13, 9, 4)` spectrum the output is
    `(64, 4)`: time first, batch second. Sizing the window sums by
    `shape[-1]` therefore applied time-domain weights to the batch axis and
    cropped the wrong dimension (review finding on PR #588).
    """
    ndim = np.asarray(X).ndim
    axis = cfg.get("axis", -1)
    axis_idx = axis if axis >= 0 else ndim + axis
    return axis_idx - 1


def _window_overlap_sums(win, dwin, out_len, hop, fft_length):
    """OLA(w**2), OLA(dw**2), OLA(w*dw), and the UNCLAMPED OLA(w**2).

    No FFT and no normalization: these are pure window sums, which is why
    computing them here does not reintroduce the reimplementation the rule
    above exists to avoid. The 1e-12 floor mirrors the forward's clamp, so
    the derivative is 0 exactly where the forward's denominator is clamped
    flat.
    """
    padded = np.zeros(fft_length, dtype=np.float64)
    offset = (fft_length - win.shape[0]) // 2
    padded[offset:offset + win.shape[0]] = win
    padded_d = np.zeros(fft_length, dtype=np.float64)
    padded_d[offset:offset + dwin.shape[0]] = dwin

    b_w = np.zeros(out_len)
    b_dw = np.zeros(out_len)
    cross = np.zeros(out_len)
    frames = 1 + max(0, (out_len - fft_length)) // hop
    for idx in range(frames):
        s = idx * hop
        e = min(s + fft_length, out_len)
        n = e - s
        b_w[s:e] += padded[:n] * padded[:n]
        b_dw[s:e] += padded_d[:n] * padded_d[:n]
        cross[s:e] += padded[:n] * padded_d[:n]
    return (np.maximum(b_w, 1e-12), np.maximum(b_dw, 1e-12), cross, b_w)


def _apply_istft_crops(value, cfg, fft_length):
    """The forward's center and length crops, applied to an untrimmed array."""
    out = value
    if cfg.get("center"):
        width = fft_length // 2
        out = out[..., width:out.shape[-1] - width]
    length = cfg.get("length")
    if length is not None:
        want = int(length)
        if out.shape[-1] < want:
            out = np.pad(out, [(0, 0)] * (out.ndim - 1)
                         + [(0, want - out.shape[-1])])
        else:
            out = out[..., :want]
    return out




# ─────────────────────────────────────────────────────────────────────────────
# AD-LAW-1n — vjp_only closure (2026-08-19).
#
# Every op below had a registered VJP and no JVP, so forward mode failed on
# contact. Three patterns close the set:
#   * symmetric-Jacobian projections (sparsemax family, softmax-style
#     routing): J = Jᵀ, so the JVP IS the registered VJP applied to the
#     tangent — one implementation per boundary (Decision #31), the
#     symmetry recorded here rather than duplicated math;
#   * seeded stochastic estimators (dropout, perturbed_argmax): the tangent
#     uses the SAME seed-derived draws as the forward/VJP, so the empirical
#     adjoint identity holds exactly;
#   * mechanical mirrors (embedding gather, LSTM step, tridiagonal solve,
#     bilinear depthwise conv, packed-int4 matmul with frozen weights).
# ─────────────────────────────────────────────────────────────────────────────


@_jvp("stop_gradient")
def jvp_stop_gradient(primals, tangents, **_):
    (x,) = primals
    return np.asarray(x), np.zeros_like(np.asarray(x, dtype=np.float64))


@_jvp("embedding")
def jvp_embedding(primals, tangents, **_):
    table, ids = primals
    idx = np.asarray(ids, dtype=np.int64)
    dtable = _t(0, tangents, table)
    return np.asarray(table)[idx], np.asarray(dtable)[idx]


@_jvp("lstm_state_h")
def jvp_lstm_state_h(primals, tangents, **_):
    (packed,) = primals
    dpacked = _t(0, tangents, packed)
    H = np.asarray(packed).shape[-1] // 2
    return np.asarray(packed)[..., :H], np.asarray(dpacked)[..., :H]


@_jvp("lstm_state_c")
def jvp_lstm_state_c(primals, tangents, **_):
    (packed,) = primals
    dpacked = _t(0, tangents, packed)
    H = np.asarray(packed).shape[-1] // 2
    return np.asarray(packed)[..., H:], np.asarray(dpacked)[..., H:]


@_jvp("dropout")
def jvp_dropout(primals, tangents, *, p=0.1, training=True, seed=None,
                rng=None, **_):
    """Forward mode draws the mask ONCE and applies it to primal and
    tangent together, so — unlike reverse replay, which cannot recover a
    stateful generator's past draws — a caller-supplied ``rng=`` is a
    lawful mask source here (PR #594 review). The generator precedence
    mirrors the canonical forward exactly: ``rng`` wins when given
    (unwrapping a ``._generator()`` carrier), then ``seed``; with
    neither, forward mode fails closed the same way the VJP does."""
    (x,) = primals
    x_arr = np.asarray(x, dtype=np.float64)
    dx = _t(0, tangents, x_arr)
    if not training or p == 0.0:
        return x_arr, np.asarray(dx, dtype=np.float64)
    if rng is not None and hasattr(rng, "_generator"):
        generator = rng._generator()
    elif rng is not None:
        generator = rng
    elif seed is not None:
        generator = np.random.default_rng(int(seed))
    else:
        raise ValueError(
            "dropout is not differentiable without a reproducible mask "
            "source — the same contract as its VJP; pass seed=… or rng=… "
            "(nn.Dropout assigns a seed automatically while training)."
        )
    mask = generator.binomial(1, 1.0 - p, x_arr.shape) / (1.0 - p)
    return x_arr * mask, np.asarray(dx, dtype=np.float64) * mask


def _jvp_via_symmetric_vjp(name, extra_note):
    """JVP for an op whose Jacobian is symmetric (a projection of the form
    diag(s) − s sᵀ/⟨s,1⟩): J v = Jᵀ v, so the registered VJP applied to the
    tangent IS the pushforward. One implementation per boundary (#31)."""
    del extra_note

    @_jvp(name)
    def _impl(primals, tangents, **kwargs):
        from tessera import ops as _ops
        from .vjp import get_vjp

        fwd = getattr(_ops, name)
        fwd = getattr(fwd, "__wrapped__", fwd)
        out = np.asarray(fwd(*primals, **kwargs), dtype=np.float64)
        dz = _t(0, tangents, primals[0])
        vjp_fn = get_vjp(name)
        if vjp_fn is None:  # pragma: no cover — registration order guard
            raise RuntimeError(f"symmetric-Jacobian JVP for {name!r} "
                               f"requires its VJP to be registered")
        grads = vjp_fn(dz, *primals, **kwargs)
        return out, np.asarray(grads[0], dtype=np.float64)

    _impl.__name__ = f"jvp_{name}"
    return _impl


_jvp_via_symmetric_vjp("sparsemax", "J = diag(s) − s sᵀ/|S| on the support")
_jvp_via_symmetric_vjp("entmax15", "J = diag(s) − s sᵀ/⟨s,1⟩, s = √p")
_jvp_via_symmetric_vjp("soft_top_k", "J = diag(a) − a aᵀ/Σa (implicit thresh)")
_jvp_via_symmetric_vjp("top_k_routing",
                       "softmax Jacobian on the fixed top-k support")
_jvp_via_symmetric_vjp("gumbel_softmax",
                       "tempered softmax Jacobian at the drawn noise")


@_jvp("perturbed_argmax")
def jvp_perturbed_argmax(primals, tangents, *, sigma=1.0, n_samples=500,
                         seed=0, axis=-1, **_):
    """Score-function pushforward E[y (gᵀv)]/σ with the SAME seeded draws
    as the forward and the VJP, so ⟨Ĵv, u⟩ = ⟨v, Ĵᵀu⟩ holds exactly for
    the empirical Jacobian."""
    from tessera import ops as _ops

    fwd = getattr(_ops.perturbed_argmax, "__wrapped__", _ops.perturbed_argmax)
    (z,) = primals
    out = np.asarray(fwd(z, sigma=sigma, n_samples=n_samples, seed=seed,
                         axis=axis), dtype=np.float64)
    x = np.moveaxis(np.asarray(z, dtype=np.float64), axis, -1)
    v = np.moveaxis(np.asarray(_t(0, tangents, z), dtype=np.float64),
                    axis, -1)
    rng = np.random.default_rng(seed)
    n = x.shape[-1]
    acc = np.zeros_like(x)
    for _i in range(int(n_samples)):
        g = rng.standard_normal(x.shape)
        idx = np.argmax(x + float(sigma) * g, axis=-1)
        onehot = np.eye(n)[idx]
        weight = np.sum(g * v, axis=-1, keepdims=True)
        acc = acc + onehot * weight / float(sigma)
    dy = acc / int(n_samples)
    return out, np.moveaxis(dy, -1, axis)


@_jvp("memory_index_select_ste")
def jvp_memory_index_select_ste(primals, tangents, *, threshold=0.5,
                                scale=None, **_):
    """STE: the hard selection's tangent is the smooth score's tangent —
    the forward-mode mirror of `vjp_memory_index_select_ste`."""
    from tessera import ops as _ops

    fwd = getattr(_ops.memory_index_select_ste, "__wrapped__",
                  _ops.memory_index_select_ste)
    out = np.asarray(fwd(*primals, threshold=threshold, scale=scale))
    _, tan = jvp_memory_index_score(primals, tangents, scale=scale)
    return out, tan


@_jvp("quantized_matmul")
def jvp_quantized_matmul(primals, tangents, *, group_size=64, **_):
    """y = x @ dequant(w_packed)ᵀ with frozen quantized weights: linear in
    x, straight-through-constant in the packed codes/scales/biases —
    mirroring the VJP's declared coverage."""
    from ..quantization import dequantize_int4_packed

    x = np.asarray(primals[0], dtype=np.float64)
    w_packed, scales, biases = primals[1], primals[2], primals[3]
    K = int(x.shape[-1])
    Wdq = np.asarray(dequantize_int4_packed(
        w_packed, scales, biases, k=K, group_size=int(group_size)),
        dtype=np.float64)
    dx = np.asarray(_t(0, tangents, x), dtype=np.float64)
    return x @ Wdq.T, dx @ Wdq.T


@_jvp("tridiagonal_solve")
def jvp_tridiagonal_solve(primals, tangents, **_):
    """x = A⁻¹b ⇒ dx = A⁻¹(db − dA·x), dA·x assembled from the three
    diagonal tangents under the same (dl, d, du) storage the VJP uses."""
    from ..solvers_ops import _thomas

    dl, d, du, b = (np.asarray(p, dtype=np.float64) for p in primals[:4])
    ddl = np.asarray(_t(0, tangents, dl), dtype=np.float64)
    dd = np.asarray(_t(1, tangents, d), dtype=np.float64)
    ddu = np.asarray(_t(2, tangents, du), dtype=np.float64)
    db = np.asarray(_t(3, tangents, b), dtype=np.float64)
    x = _thomas(dl, d, du, b)
    da_x = dd * x
    da_x[..., 1:] = da_x[..., 1:] + ddl[1:] * x[..., :-1]
    da_x[..., :-1] = da_x[..., :-1] + ddu[:-1] * x[..., 1:]
    dx = _thomas(dl, d, du, db - da_x)
    return x, dx


@_jvp("depthwise_conv2d")
def jvp_depthwise_conv2d(primals, tangents, **kwargs):
    """Bilinear in (x, w): dy = f(dx, w) + f(x, dw) — two exact forward
    calls, no finite differences."""
    from tessera import ops as _ops

    fwd = getattr(_ops.depthwise_conv2d, "__wrapped__",
                  _ops.depthwise_conv2d)
    x, w = primals[0], primals[1]
    dx = _t(0, tangents, x)
    dw = _t(1, tangents, w)
    out = np.asarray(fwd(x, w, **kwargs), dtype=np.float64)
    tan = (np.asarray(fwd(dx, w, **kwargs), dtype=np.float64)
           + np.asarray(fwd(x, dw, **kwargs), dtype=np.float64))
    return out, tan


@_jvp("game_boltzmann_value")
def jvp_game_boltzmann_value(primals, tangents, *, temperature, **_):
    """Smooth Boltzmann value operator — numeric pushforward through the
    canonical forward (float64, smooth softmax composition)."""
    from tessera import ops as _ops

    fwd = getattr(_ops.game_boltzmann_value, "__wrapped__",
                  _ops.game_boltzmann_value)
    return _numeric_jvp_rule(
        lambda v: fwd(v, temperature=temperature), primals, tangents)


@_jvp("lstm_cell")
def jvp_lstm_cell(primals, tangents, **_):
    """Tangent of one LSTM step, mirroring `vjp_lstm_cell`'s conventions:
    gates = x@W_ihᵀ + h@W_hhᵀ (+biases), gate order i,f,g,o, output
    concat([h_t, c_t], axis=-1)."""
    x_t, h_prev, c_prev, W_ih, W_hh = (
        np.asarray(p, dtype=np.float64) for p in primals[:5])
    b_ih = primals[5] if len(primals) > 5 else None
    b_hh = primals[6] if len(primals) > 6 else None
    dx = np.asarray(_t(0, tangents, x_t), dtype=np.float64)
    dh = np.asarray(_t(1, tangents, h_prev), dtype=np.float64)
    dc = np.asarray(_t(2, tangents, c_prev), dtype=np.float64)
    dW_ih = np.asarray(_t(3, tangents, W_ih), dtype=np.float64)
    dW_hh = np.asarray(_t(4, tangents, W_hh), dtype=np.float64)

    H = h_prev.shape[-1]
    gates = x_t @ W_ih.T + h_prev @ W_hh.T
    dgates = dx @ W_ih.T + x_t @ dW_ih.T + dh @ W_hh.T + h_prev @ dW_hh.T
    if b_ih is not None:
        gates = gates + np.asarray(b_ih, dtype=np.float64)
        dgates = dgates + np.asarray(_t(5, tangents, b_ih),
                                     dtype=np.float64)
    if b_hh is not None:
        gates = gates + np.asarray(b_hh, dtype=np.float64)
        dgates = dgates + np.asarray(_t(6, tangents, b_hh),
                                     dtype=np.float64)

    i_g, f_g, g_g, o_g = (gates[..., :H], gates[..., H:2 * H],
                          gates[..., 2 * H:3 * H], gates[..., 3 * H:])
    di_g, df_g, dg_g, do_g = (dgates[..., :H], dgates[..., H:2 * H],
                              dgates[..., 2 * H:3 * H], dgates[..., 3 * H:])
    i = 1.0 / (1.0 + np.exp(-i_g))
    f = 1.0 / (1.0 + np.exp(-f_g))
    g_act = np.tanh(g_g)
    o = 1.0 / (1.0 + np.exp(-o_g))
    di = i * (1.0 - i) * di_g
    df = f * (1.0 - f) * df_g
    dg = (1.0 - g_act * g_act) * dg_g
    do = o * (1.0 - o) * do_g

    c_t = f * c_prev + i * g_act
    dc_t = df * c_prev + f * dc + di * g_act + i * dg
    tanh_c = np.tanh(c_t)
    h_t = o * tanh_c
    dh_t = do * tanh_c + o * (1.0 - tanh_c * tanh_c) * dc_t
    return (np.concatenate([h_t, c_t], axis=-1),
            np.concatenate([dh_t, dc_t], axis=-1))
