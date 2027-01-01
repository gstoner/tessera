"""Reverse- and forward-mode rules for the affine ``ops.layer_norm``.

``ops.layer_norm(x, gamma=None, beta=None, eps=1e-5)`` takes an optional
scale and shift. The VJP used to accept only ``x``: the positional spelling
raised ``TypeError`` on the tape and the keyword spelling returned a silently
wrong gradient (dx computed as if gamma == 1, zero gamma/beta gradients).
The JVP unpacked ``(x,) = primals`` and failed the same way.

Every check here is against central finite differences in float64 of the
numpy reference forward, with an explicit nonzero-gradient assertion so a
rule returning zeros cannot pass by matching a zero-sensitivity probe.
"""

from __future__ import annotations

import numpy as np
import pytest

import tessera as ts
from tessera import ops

EPS = 1e-5
_H = 1e-6


def _ref(x, gamma=None, beta=None, eps=EPS):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def _fd_grad(f, args, i):
    """Central-difference gradient of scalar ``f(*args)`` w.r.t. ``args[i]``."""
    base = [np.array(a, dtype=np.float64, copy=True) for a in args]
    g = np.zeros_like(base[i])
    it = np.nditer(base[i], flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        plus = [a.copy() for a in base]
        minus = [a.copy() for a in base]
        plus[i][idx] += _H
        minus[i][idx] -= _H
        g[idx] = (f(*plus) - f(*minus)) / (2 * _H)
    return g


@pytest.fixture
def data():
    rng = np.random.default_rng(20261231)
    x = rng.standard_normal((3, 7))
    gamma = rng.standard_normal(7) + 1.5
    beta = rng.standard_normal(7)
    probe = rng.standard_normal((3, 7))
    return x, gamma, beta, probe


# (name, taped loss builder, reference forward over the differentiated args)
def _cases(probe):
    return {
        "affine_positional": (
            lambda x, g, b: ops.sum(ops.mul(ops.layer_norm(x, g, b, eps=EPS), probe)),
            lambda x, g, b: float((_ref(x, g, b) * probe).sum()),
            3,
        ),
        "affine_keyword": (
            lambda x, g, b: ops.sum(
                ops.mul(ops.layer_norm(x, gamma=g, beta=b, eps=EPS), probe)),
            lambda x, g, b: float((_ref(x, g, b) * probe).sum()),
            3,
        ),
        "gamma_only_positional": (
            lambda x, g: ops.sum(ops.mul(ops.layer_norm(x, g, eps=EPS), probe)),
            lambda x, g: float((_ref(x, g) * probe).sum()),
            2,
        ),
        "gamma_only_keyword": (
            lambda x, g: ops.sum(ops.mul(ops.layer_norm(x, gamma=g, eps=EPS), probe)),
            lambda x, g: float((_ref(x, g) * probe).sum()),
            2,
        ),
        "beta_only_keyword": (
            lambda x, b: ops.sum(ops.mul(ops.layer_norm(x, beta=b, eps=EPS), probe)),
            lambda x, b: float((_ref(x, None, b) * probe).sum()),
            2,
        ),
        "no_affine": (
            lambda x: ops.sum(ops.mul(ops.layer_norm(x, eps=EPS), probe)),
            lambda x: float((_ref(x) * probe).sum()),
            1,
        ),
    }


def _args_for(name, x, gamma, beta):
    if name.startswith("affine"):
        return (x, gamma, beta)
    if name.startswith("gamma_only"):
        return (x, gamma)
    if name.startswith("beta_only"):
        return (x, beta)
    return (x,)


@pytest.mark.parametrize("case", [
    "affine_positional", "affine_keyword", "gamma_only_positional",
    "gamma_only_keyword", "beta_only_keyword", "no_affine",
])
def test_vjp_matches_finite_differences(data, case):
    x, gamma, beta, probe = data
    taped, ref, nargs = _cases(probe)[case]
    args = _args_for(case, x, gamma, beta)
    assert len(args) == nargs
    grads = ts.autodiff.grad(taped, argnums=tuple(range(nargs)))(*args)
    if nargs == 1 and not isinstance(grads, tuple):
        grads = (grads,)
    assert len(grads) == nargs
    for i, g in enumerate(grads):
        g = np.asarray(g)
        assert g.shape == np.shape(args[i])
        fd = _fd_grad(ref, args, i)
        assert np.abs(fd).max() > 1e-3, "probe has no sensitivity to this arg"
        assert np.abs(g).max() > 1e-3, f"arg {i} gradient is zero"
        np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-7)


def test_gamma_changes_dx(data):
    """The keyword spelling used to compute dx as if gamma == 1."""
    x, gamma, beta, probe = data
    dx_affine = ts.autodiff.grad(
        lambda x: ops.sum(ops.mul(ops.layer_norm(x, gamma=gamma, beta=beta), probe))
    )(x)
    dx_plain = ts.autodiff.grad(
        lambda x: ops.sum(ops.mul(ops.layer_norm(x), probe)))(x)
    assert not np.allclose(np.asarray(dx_affine), np.asarray(dx_plain))


def test_vjp_rule_tuple_arity(data):
    """Direct rule calls: one cotangent per recorded operand."""
    from tessera.autodiff.vjp import get_vjp

    x, gamma, beta, probe = data
    rule = get_vjp("layer_norm")
    assert len(rule(probe, x)) == 1
    assert len(rule(probe, x, gamma)) == 2
    assert len(rule(probe, x, gamma, beta)) == 3
    dx, dgamma, dbeta = rule(probe, x, None, beta)
    assert dgamma is None
    np.testing.assert_allclose(dbeta, probe.sum(axis=0))


def test_vjp_broadcast_gamma_shape(data):
    """A (1, D) gamma gets a (1, D) cotangent, not a (B, D) one."""
    x, gamma, beta, probe = data
    g2 = gamma[None, :]
    b2 = beta[None, :]
    ref = lambda x, g, b: float((_ref(x, g, b) * probe).sum())  # noqa: E731
    grads = ts.autodiff.grad(
        lambda x, g, b: ops.sum(ops.mul(ops.layer_norm(x, g, b), probe)),
        argnums=(0, 1, 2),
    )(x, g2, b2)
    for i, g in enumerate(grads):
        assert np.shape(g) == np.shape((x, g2, b2)[i])
        np.testing.assert_allclose(
            g, _fd_grad(ref, (x, g2, b2), i), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("keyword", [False, True])
def test_jvp_matches_finite_differences(data, keyword):
    x, gamma, beta, _ = data
    rng = np.random.default_rng(7)
    tx, tg, tb = rng.standard_normal(x.shape), rng.standard_normal(7), rng.standard_normal(7)

    if keyword:
        def f(x, g, b):
            return ops.layer_norm(x, gamma=g, beta=b, eps=EPS)
    else:
        def f(x, g, b):
            return ops.layer_norm(x, g, b, eps=EPS)

    primal, tangent = ts.autodiff.jvp(f, (x, gamma, beta), (tx, tg, tb))
    np.testing.assert_allclose(np.asarray(primal), _ref(x, gamma, beta), rtol=1e-12)
    fd = (_ref(x + _H * tx, gamma + _H * tg, beta + _H * tb)
          - _ref(x - _H * tx, gamma - _H * tg, beta - _H * tb)) / (2 * _H)
    np.testing.assert_allclose(np.asarray(tangent), fd, rtol=1e-6, atol=1e-7)

    # Each input's tangent contributes on its own, and none is dropped.
    zeros = (np.zeros_like(x), np.zeros_like(gamma), np.zeros_like(beta))
    for i, t in enumerate((tx, tg, tb)):
        ts_i = list(zeros)
        ts_i[i] = t
        _, tan_i = ts.autodiff.jvp(f, (x, gamma, beta), tuple(ts_i))
        lo = [x, gamma, beta]
        hi = [x, gamma, beta]
        lo[i] = lo[i] - _H * t
        hi[i] = hi[i] + _H * t
        fd_i = (_ref(*hi) - _ref(*lo)) / (2 * _H)
        assert np.abs(np.asarray(tan_i)).max() > 1e-3
        np.testing.assert_allclose(np.asarray(tan_i), fd_i, rtol=1e-6, atol=1e-7)


def test_jvp_no_affine_unchanged(data):
    x, _, _, _ = data
    tx = np.random.default_rng(3).standard_normal(x.shape)
    primal, tangent = ts.autodiff.jvp(lambda x: ops.layer_norm(x, eps=EPS), (x,), (tx,))
    fd = (_ref(x + _H * tx) - _ref(x - _H * tx)) / (2 * _H)
    np.testing.assert_allclose(np.asarray(primal), _ref(x), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(tangent), fd, rtol=1e-6, atol=1e-7)


def test_jvp_gamma_without_beta(data):
    x, gamma, _, _ = data
    rng = np.random.default_rng(5)
    tx, tg = rng.standard_normal(x.shape), rng.standard_normal(7)
    _, tangent = ts.autodiff.jvp(
        lambda x, g: ops.layer_norm(x, gamma=g, eps=EPS), (x, gamma), (tx, tg))
    fd = (_ref(x + _H * tx, gamma + _H * tg) - _ref(x - _H * tx, gamma - _H * tg)) / (2 * _H)
    np.testing.assert_allclose(np.asarray(tangent), fd, rtol=1e-6, atol=1e-7)


# Explicit ``None`` keywords mean "omitted" (Codex review on PR #1118).
# ``gamma=None, beta=b`` used to stop keyword promotion at the None, so the
# tape recorded only x while the rule returned three cotangents ("returned 3
# cotangents, expected 1"), and forward mode silently dropped beta.
_EXPLICIT_NONE = {
    "gamma_none_beta": (
        lambda x, b: ops.layer_norm(x, gamma=None, beta=b, eps=EPS),
        lambda x, b: _ref(x, None, b),
        "beta",
    ),
    "gamma_beta_none": (
        lambda x, g: ops.layer_norm(x, gamma=g, beta=None, eps=EPS),
        lambda x, g: _ref(x, g, None),
        "gamma",
    ),
}


@pytest.mark.parametrize("case", sorted(_EXPLICIT_NONE))
def test_vjp_explicit_none_keyword(data, case):
    x, gamma, beta, probe = data
    fwd, ref, which = _EXPLICIT_NONE[case]
    p = beta if which == "beta" else gamma
    grads = ts.autodiff.grad(
        lambda x, p: ops.sum(ops.mul(fwd(x, p), probe)), argnums=(0, 1))(x, p)
    assert len(grads) == 2
    scalar = lambda x, p: float((ref(x, p) * probe).sum())  # noqa: E731
    for i, g in enumerate(grads):
        fd = _fd_grad(scalar, (x, p), i)
        assert np.abs(np.asarray(g)).max() > 1e-3
        np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-6, atol=1e-7)


def test_vjp_explicit_none_both(data):
    x, _, _, probe = data
    dx = ts.autodiff.grad(lambda x: ops.sum(ops.mul(
        ops.layer_norm(x, gamma=None, beta=None, eps=EPS), probe)))(x)
    fd = _fd_grad(lambda x: float((_ref(x) * probe).sum()), (x,), 0)
    np.testing.assert_allclose(np.asarray(dx), fd, rtol=1e-6, atol=1e-7)


def test_vjp_explicit_none_gamma_x_only(data):
    """The reviewer's exact spelling: grad w.r.t. x alone, beta a constant."""
    x, _, beta, probe = data
    dx = ts.autodiff.grad(lambda x: ops.sum(ops.mul(
        ops.layer_norm(x, gamma=None, beta=beta, eps=EPS), probe)))(x)
    fd = _fd_grad(lambda x: float((_ref(x, None, beta) * probe).sum()), (x,), 0)
    np.testing.assert_allclose(np.asarray(dx), fd, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("case", sorted(_EXPLICIT_NONE))
def test_jvp_explicit_none_keyword(data, case):
    x, gamma, beta, _ = data
    fwd, ref, which = _EXPLICIT_NONE[case]
    p = beta if which == "beta" else gamma
    rng = np.random.default_rng(11)
    tx, tp = rng.standard_normal(x.shape), rng.standard_normal(p.shape)
    primal, tangent = ts.autodiff.jvp(fwd, (x, p), (tx, tp))
    np.testing.assert_allclose(np.asarray(primal), ref(x, p), rtol=1e-12)
    fd = (ref(x + _H * tx, p + _H * tp) - ref(x - _H * tx, p - _H * tp)) / (2 * _H)
    np.testing.assert_allclose(np.asarray(tangent), fd, rtol=1e-6, atol=1e-7)
