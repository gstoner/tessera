"""CliffordNet block prototype: tessera.ops path vs an independent numpy oracle,
tape gradients vs finite differences, and configuration refusals.

Host-independent (CPU reference lane only); no device claim.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

import tessera as ts
from tessera.models.cliffordnet import (
    CliffordBlockConfig,
    CliffordBlockError,
    clifford_block,
    clifford_block_reference,
    clifford_interaction,
    init_clifford_block_weights,
)


def _input(shape=(2, 5, 4, 8), seed=1):
    return np.random.default_rng(seed).standard_normal(shape)


@pytest.mark.parametrize(
    "mode, cli_mode, context_norm, context_layers",
    list(itertools.product(("differential", "absolute"), ("full", "inner", "wedge"),
                           ("batch", "none"), (1, 2))),
)
def test_block_matches_numpy_oracle(mode, cli_mode, context_norm, context_layers):
    cfg = CliffordBlockConfig(channels=8, shifts=(1, 3, 7), mode=mode, cli_mode=cli_mode,
                              context_norm=context_norm, context_layers=context_layers)
    w = init_clifford_block_weights(cfg, seed=2, layer_scale_init=0.5)
    x = _input()
    got = np.asarray(clifford_block(x, w, cfg))
    want = clifford_block_reference(x, w, cfg)
    assert got.shape == x.shape
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_shift_direction_matches_eq11():
    # T_s(C)[..., c] = C[..., (c + s) mod D]: check on an index-valued tensor.
    D = 6
    h = np.ones((1, 1, 1, D))
    c = np.arange(D, dtype=np.float64).reshape(1, 1, 1, D)
    out = np.asarray(clifford_interaction(h, c, (2,), cli_mode="wedge"))
    # wedge = H*T_s(C) - C*T_s(H) = (c+2)%D - c
    np.testing.assert_array_equal(out.ravel(), (np.arange(D) + 2) % D - np.arange(D))


def test_wedge_vanishes_for_identical_operands():
    z = _input((1, 3, 3, 8))
    out = np.asarray(clifford_interaction(z, z, (1, 2, 5), cli_mode="wedge"))
    np.testing.assert_allclose(out, 0.0, atol=1e-15)


def test_interaction_width_and_order():
    cfg = CliffordBlockConfig(channels=4, shifts=(1, 2))
    assert cfg.interaction_channels == 2 * 2 * 4
    z_det, z_ctx = _input((1, 2, 2, 4), 3), _input((1, 2, 2, 4), 4)
    out = np.asarray(clifford_interaction(z_det, z_ctx, (1, 2)))
    assert out.shape[-1] == 16
    inner_1 = z_det * np.roll(z_ctx, -1, axis=-1)
    np.testing.assert_allclose(out[..., :4], inner_1 / (1 + np.exp(-inner_1)))


def _fd_check(f, arr, *, n_probe=6, h=1e-6, seed=0):
    g = np.asarray(ts.autodiff.grad(f)(arr))
    assert g.shape == np.shape(arr)
    assert np.any(g != 0.0), "gradient is identically zero"
    rng = np.random.default_rng(seed)
    flat = np.asarray(arr, np.float64).ravel()
    for i in rng.choice(flat.size, size=min(n_probe, flat.size), replace=False):
        e = np.zeros_like(flat)
        e[i] = h
        fd = (f((flat + e).reshape(np.shape(arr))) - f((flat - e).reshape(np.shape(arr)))) / (2 * h)
        np.testing.assert_allclose(g.ravel()[i], fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("cli_mode", ("full", "wedge"))
def test_input_gradient_matches_finite_differences(cli_mode):
    cfg = CliffordBlockConfig(channels=6, shifts=(1, 4), cli_mode=cli_mode)
    w = init_clifford_block_weights(cfg, seed=5, layer_scale_init=0.7)
    x = _input((2, 3, 3, 6), 6)
    probe = np.random.default_rng(7).standard_normal(x.shape)

    def loss(xx):
        return ts.ops.sum(ts.ops.mul(clifford_block(xx, w, cfg), probe))

    _fd_check(loss, x)


@pytest.mark.parametrize("field", ("ln_gamma", "w_det", "w_proj", "w_gate", "layer_scale", "bn_gamma"))
def test_weight_gradients_match_finite_differences(field):
    cfg = CliffordBlockConfig(channels=6, shifts=(1, 4))
    w = init_clifford_block_weights(cfg, seed=8, layer_scale_init=0.7)
    x = _input((2, 3, 3, 6), 9)
    probe = np.random.default_rng(10).standard_normal(x.shape)

    def loss(p):
        return ts.ops.sum(ts.ops.mul(clifford_block(x, dataclasses.replace(w, **{field: p}), cfg), probe))

    _fd_check(loss, getattr(w, field))


def test_depthwise_filter_gradient_matches_finite_differences():
    cfg = CliffordBlockConfig(channels=6, shifts=(2,), context_layers=2)
    w = init_clifford_block_weights(cfg, seed=11, layer_scale_init=0.7)
    x = _input((2, 4, 3, 6), 12)
    probe = np.random.default_rng(13).standard_normal(x.shape)

    def loss(f0):
        return ts.ops.sum(ts.ops.mul(clifford_block(x, dataclasses.replace(w, dw=(f0, w.dw[1])), cfg), probe))

    _fd_check(loss, w.dw[0])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"channels": 1}, "channels"),
        ({"channels": 8, "shifts": ()}, "at least one"),
        ({"channels": 8, "shifts": (0,)}, "0 < s"),
        ({"channels": 8, "shifts": (8,)}, "0 < s"),
        ({"channels": 8, "shifts": (1, 1)}, "distinct"),
        ({"channels": 8, "mode": "relative"}, "mode"),
        ({"channels": 8, "cli_mode": "outer"}, "cli_mode"),
        ({"channels": 8, "context_norm": "layer"}, "context_norm"),
        ({"channels": 8, "context_kernel": 4}, "odd"),
        ({"channels": 8, "context_layers": 3}, "context_layers"),
        ({"channels": 8, "eps": 0.0}, "eps"),
    ],
)
def test_config_refuses_invalid(kwargs, match):
    with pytest.raises(CliffordBlockError, match=match):
        CliffordBlockConfig(**kwargs)


def test_block_refuses_mismatched_input_and_weights():
    cfg = CliffordBlockConfig(channels=8)
    w = init_clifford_block_weights(cfg)
    with pytest.raises(CliffordBlockError, match="NHWC"):
        clifford_block(_input((2, 5, 4, 6)), w, cfg)
    bad = dataclasses.replace(w, w_proj=np.zeros((8, 8)))
    with pytest.raises(CliffordBlockError, match="w_proj"):
        clifford_block(_input(), bad, cfg)
    with pytest.raises(CliffordBlockError, match="depthwise"):
        clifford_block(_input(), dataclasses.replace(w, dw=()), cfg)
