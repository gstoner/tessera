"""CliffordNet interaction block — reference prototype (CPU, ``tessera.ops``).

Source: Zhongping Ji, "CliffordNet: All You Need is Geometric Algebra",
arXiv 2601.06793 (v2, 2026-02-15). The block replaces the usual spatial-mixer
plus FFN pair with one "Clifford interaction": a feature map ``H`` and a
context map ``C`` are paired with cyclically shifted copies of each other
along the channel axis, and the paper calls the two resulting terms the inner
and wedge parts of a geometric product.

**It is not a multivector product.** Nothing here is a Cl(p, q, r) multivector
and there is no Cayley table, so this module does not use the
``tessera_clifford`` dialect or ``tessera.ga``: routing it there would give the
op a misleading name and attach grade metadata nothing consumes (Decision #29).
For a compiler it is a pointwise DAG whose operands are read at a channel
offset ``(c + s) mod D``.

What this prototype is for: a numerically checked Graph-level definition of
the block, built only from registered ``tessera.ops`` so the autodiff tape and
the frontend see every step, plus an independent numpy oracle. It is the
starting point for the fused shifted-read kernel; it is not that kernel, and
it makes no performance claim.

Paper points this module has to decide, because the paper leaves them open:

* **Roll axis and direction.** Eq. 11 indexes channels,
  ``T_s(C)[..., c] = C[..., (c + s) mod D]``, i.e. ``np.roll(C, -s, axis=-1)``.
* **Context path.** Eq. 4 stacks two depthwise 3x3 convolutions; the
  Algorithm 1 summary uses one ``SiLU(BN(DWConv(.)))``. ``context_layers``
  selects 1 or 2; a SiLU sits between stacked convolutions.
* **BatchNorm** uses batch statistics over (N, H, W) (training-mode forward,
  no running stats) or is omitted with ``context_norm="none"``.
* **DropPath** is omitted (identity, i.e. evaluation behaviour).
* The gate follows the Algorithm 1 summary:
  ``alpha = sigmoid(Linear_gate(cat[X_ln, G]))``,
  ``H_mix = SiLU(X_ln) + alpha * G``, ``out = X + gamma * H_mix``. Eq. 13 of
  the paper was not available in full when this was written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import ops

__all__ = [
    "CliffordBlockConfig",
    "CliffordBlockError",
    "CliffordBlockWeights",
    "clifford_block",
    "clifford_block_reference",
    "clifford_interaction",
    "init_clifford_block_weights",
]

_MODES = ("differential", "absolute")
_CLI_MODES = ("full", "inner", "wedge")
_CONTEXT_NORMS = ("batch", "none")


class CliffordBlockError(ValueError):
    """Raised for an invalid CliffordNet block configuration, weights or input."""


@dataclass(frozen=True)
class CliffordBlockConfig:
    """Shape and variant of one CliffordNet block.

    ``shifts`` are the channel offsets ``S``; each must satisfy
    ``0 < s < channels``. ``mode`` is the paper's Differential (``C - H``) or
    Absolute context; ``cli_mode`` keeps the inner term, the wedge term, or
    both.
    """

    channels: int
    shifts: tuple[int, ...] = (1, 2)
    mode: str = "differential"
    cli_mode: str = "full"
    context_kernel: int = 3
    context_layers: int = 1
    context_norm: str = "batch"
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if not isinstance(self.channels, int) or self.channels < 2:
            raise CliffordBlockError(
                f"channels must be an int >= 2, got {self.channels!r}"
            )
        shifts = tuple(self.shifts)
        if not shifts:
            raise CliffordBlockError("shifts must name at least one offset")
        for s in shifts:
            if not isinstance(s, int) or not 0 < s < self.channels:
                raise CliffordBlockError(
                    f"shift {s!r} must be an int with 0 < s < channels={self.channels}"
                )
        if len(set(shifts)) != len(shifts):
            raise CliffordBlockError(f"shifts must be distinct, got {shifts}")
        object.__setattr__(self, "shifts", shifts)
        if self.mode not in _MODES:
            raise CliffordBlockError(f"mode must be one of {_MODES}, got {self.mode!r}")
        if self.cli_mode not in _CLI_MODES:
            raise CliffordBlockError(
                f"cli_mode must be one of {_CLI_MODES}, got {self.cli_mode!r}"
            )
        if self.context_norm not in _CONTEXT_NORMS:
            raise CliffordBlockError(
                f"context_norm must be one of {_CONTEXT_NORMS}, got {self.context_norm!r}"
            )
        if self.context_kernel < 1 or self.context_kernel % 2 == 0:
            raise CliffordBlockError(
                f"context_kernel must be a positive odd int, got {self.context_kernel!r}"
            )
        if self.context_layers not in (1, 2):
            raise CliffordBlockError(
                f"context_layers must be 1 or 2, got {self.context_layers!r}"
            )
        if not self.eps > 0:
            raise CliffordBlockError(f"eps must be positive, got {self.eps!r}")

    @property
    def terms_per_shift(self) -> int:
        return 2 if self.cli_mode == "full" else 1

    @property
    def interaction_channels(self) -> int:
        """Channel width of the concatenated interaction, the projection's input."""
        return self.terms_per_shift * len(self.shifts) * self.channels


@dataclass(frozen=True)
class CliffordBlockWeights:
    """Parameters of one block. Linear weights are stored ``(in, out)``."""

    ln_gamma: Any          # (C,)
    ln_beta: Any           # (C,)
    w_det: Any             # (C, C)
    b_det: Any             # (C,)
    dw: tuple[Any, ...]    # context_layers x (k, k, C)
    bn_gamma: Any          # (C,)   unused when context_norm == "none"
    bn_beta: Any           # (C,)
    w_proj: Any            # (interaction_channels, C)
    b_proj: Any            # (C,)
    w_gate: Any            # (2C, C)
    b_gate: Any            # (C,)
    layer_scale: Any       # (C,)   the paper's LayerScale gamma / Euler step dt


def init_clifford_block_weights(
    config: CliffordBlockConfig,
    *,
    seed: int = 0,
    dtype: Any = np.float64,
    layer_scale_init: float = 1e-1,
) -> CliffordBlockWeights:
    """Random weights with the shapes ``config`` requires (uniform fan-in init)."""
    rng = np.random.default_rng(seed)
    C, k = config.channels, config.context_kernel

    def uniform(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
        bound = 1.0 / np.sqrt(fan_in)
        return rng.uniform(-bound, bound, size=shape).astype(dtype)

    return CliffordBlockWeights(
        ln_gamma=np.ones(C, dtype),
        ln_beta=np.zeros(C, dtype),
        w_det=uniform((C, C), C),
        b_det=np.zeros(C, dtype),
        dw=tuple(uniform((k, k, C), k * k) for _ in range(config.context_layers)),
        bn_gamma=np.ones(C, dtype),
        bn_beta=np.zeros(C, dtype),
        w_proj=uniform((config.interaction_channels, C), config.interaction_channels),
        b_proj=np.zeros(C, dtype),
        w_gate=uniform((2 * C, C), 2 * C),
        b_gate=np.zeros(C, dtype),
        layer_scale=np.full(C, layer_scale_init, dtype),
    )


def _check(config: CliffordBlockConfig, x: Any, w: CliffordBlockWeights) -> None:
    shape = tuple(np.shape(x))
    C = config.channels
    if len(shape) != 4 or shape[3] != C:
        raise CliffordBlockError(
            f"input must be NHWC with C={C}; got shape {shape}"
        )
    k = config.context_kernel
    expected = {
        "ln_gamma": (C,), "ln_beta": (C,), "w_det": (C, C), "b_det": (C,),
        "bn_gamma": (C,), "bn_beta": (C,),
        "w_proj": (config.interaction_channels, C), "b_proj": (C,),
        "w_gate": (2 * C, C), "b_gate": (C,), "layer_scale": (C,),
    }
    for name, want in expected.items():
        got = tuple(np.shape(getattr(w, name)))
        if got != want:
            raise CliffordBlockError(f"weight {name} has shape {got}, expected {want}")
    if len(w.dw) != config.context_layers:
        raise CliffordBlockError(
            f"expected {config.context_layers} depthwise filter(s), got {len(w.dw)}"
        )
    for i, f in enumerate(w.dw):
        if tuple(np.shape(f)) != (k, k, C):
            raise CliffordBlockError(
                f"depthwise filter {i} has shape {tuple(np.shape(f))}, expected {(k, k, C)}"
            )


def _linear(x: Any, weight: Any, bias: Any) -> Any:
    return ops.add(ops.matmul(x, weight), bias)


def _shift(t: Any, s: int) -> Any:
    """``T_s``: ``out[..., c] = t[..., (c + s) mod D]``."""
    return ops.roll(t, -s, axis=-1)


def clifford_interaction(
    z_det: Any, z_ctx: Any, shifts: tuple[int, ...], cli_mode: str = "full"
) -> Any:
    """Eqs. 9-11: the shifted inner and wedge terms, concatenated on channels.

    Per shift ``s`` the order is ``[inner_s, wedge_s]`` (``full``), or just the
    selected term. Shifts are concatenated in the order given.
    """
    if cli_mode not in _CLI_MODES:
        raise CliffordBlockError(f"cli_mode must be one of {_CLI_MODES}, got {cli_mode!r}")
    parts = []
    for s in shifts:
        det_ctx = ops.mul(z_det, _shift(z_ctx, s))
        if cli_mode in ("full", "inner"):
            parts.append(ops.silu(det_ctx))
        if cli_mode in ("full", "wedge"):
            parts.append(ops.sub(det_ctx, ops.mul(z_ctx, _shift(z_det, s))))
    return ops.cat(parts, axis=-1)


def _batch_norm(x: Any, gamma: Any, beta: Any, eps: float) -> Any:
    mu = ops.mean(x, axis=(0, 1, 2), keepdims=True)
    d = ops.sub(x, mu)
    var = ops.mean(ops.mul(d, d), axis=(0, 1, 2), keepdims=True)
    return ops.add(ops.mul(ops.mul(d, ops.rsqrt(ops.add(var, eps))), gamma), beta)


def clifford_block(
    x: Any, weights: CliffordBlockWeights, config: CliffordBlockConfig
) -> Any:
    """One CliffordNet block on NHWC input, built from ``tessera.ops`` only."""
    _check(config, x, weights)
    pad = config.context_kernel // 2
    # The affine is applied as separate ops, as nn.LayerNorm does: the
    # registered layer_norm VJP covers only the no-affine form, and the tape
    # raises TypeError when ops.layer_norm(x, gamma, beta) is on the gradient path.
    x_ln = ops.add(
        ops.mul(ops.layer_norm(x, eps=config.eps), weights.ln_gamma), weights.ln_beta
    )

    z_det = _linear(x_ln, weights.w_det, weights.b_det)
    ctx = x_ln
    for i, f in enumerate(weights.dw):
        if i:
            ctx = ops.silu(ctx)
        ctx = ops.depthwise_conv2d(
            ctx, f, kernel_size=config.context_kernel, padding=pad
        )
    if config.context_norm == "batch":
        ctx = _batch_norm(ctx, weights.bn_gamma, weights.bn_beta, config.eps)
    z_ctx = ops.silu(ctx)
    if config.mode == "differential":
        z_ctx = ops.sub(z_ctx, z_det)

    inter = clifford_interaction(z_det, z_ctx, config.shifts, config.cli_mode)
    g = _linear(inter, weights.w_proj, weights.b_proj)
    alpha = ops.sigmoid(_linear(ops.cat([x_ln, g], axis=-1), weights.w_gate, weights.b_gate))
    h_mix = ops.add(ops.silu(x_ln), ops.mul(alpha, g))
    return ops.add(x, ops.mul(weights.layer_scale, h_mix))


# --------------------------------------------------------------------------
# Independent numpy oracle. It shares no code with the path above: channel
# offsets are explicit index arithmetic rather than a roll, the depthwise
# convolution is a direct loop, and the norms are written out.
# --------------------------------------------------------------------------

def _ref_silu(a: np.ndarray) -> np.ndarray:
    return a / (1.0 + np.exp(-a))


def _ref_sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-a))


def _ref_depthwise(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    k = f.shape[0]
    p = k // 2
    N, H, W, C = x.shape
    xp = np.zeros((N, H + 2 * p, W + 2 * p, C), dtype=x.dtype)
    xp[:, p:p + H, p:p + W, :] = x
    out = np.zeros_like(x)
    for i in range(k):
        for j in range(k):
            out += xp[:, i:i + H, j:j + W, :] * f[i, j, :]
    return out


def clifford_block_reference(
    x: np.ndarray, weights: CliffordBlockWeights, config: CliffordBlockConfig
) -> np.ndarray:
    """The same block, written directly from the paper's element-wise Eq. 11."""
    _check(config, x, weights)
    w = weights
    x = np.asarray(x, dtype=np.float64)
    C = config.channels
    eps = config.eps

    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    x_ln = (x - mu) / np.sqrt(var + eps) * w.ln_gamma + w.ln_beta

    z_det = x_ln @ w.w_det + w.b_det
    ctx = x_ln
    for i, f in enumerate(w.dw):
        if i:
            ctx = _ref_silu(ctx)
        ctx = _ref_depthwise(ctx, np.asarray(f, np.float64))
    if config.context_norm == "batch":
        bm = ctx.mean(axis=(0, 1, 2))
        bv = ((ctx - bm) ** 2).mean(axis=(0, 1, 2))
        ctx = (ctx - bm) / np.sqrt(bv + eps) * w.bn_gamma + w.bn_beta
    z_ctx = _ref_silu(ctx)
    if config.mode == "differential":
        z_ctx = z_ctx - z_det

    idx = np.arange(C)
    parts = []
    for s in config.shifts:
        j = (idx + s) % C
        det_ctx = z_det * z_ctx[..., j]
        if config.cli_mode in ("full", "inner"):
            parts.append(_ref_silu(det_ctx))
        if config.cli_mode in ("full", "wedge"):
            parts.append(det_ctx - z_ctx * z_det[..., j])
    inter = np.concatenate(parts, axis=-1)

    g = inter @ w.w_proj + w.b_proj
    alpha = _ref_sigmoid(np.concatenate([x_ln, g], axis=-1) @ w.w_gate + w.b_gate)
    return x + w.layer_scale * (_ref_silu(x_ln) + alpha * g)
