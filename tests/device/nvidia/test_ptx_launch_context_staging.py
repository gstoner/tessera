"""The PTX launcher's host-buffer staging arena belongs to one CUDA context.

The launcher leaves a caller's own current context in place. A staging region
grown under a caller-created context is freed when that context is destroyed,
so a process-global arena kept the freed base and capacity, and the next
host-buffer GEMM in the primary context with an equal or smaller need reused
the freed pointers (Codex review on PR #1116). The arena is keyed by
``cuCtxGetId`` now; this replays that sequence on sm_120.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from tessera import runtime
from tests._support.nvidia import nvidia_cuda_host_ready, retire_created_cuda_context

pytestmark = [
    pytest.mark.hardware_nvidia,
    pytest.mark.skipif(not nvidia_cuda_host_ready(), reason="requires an NVIDIA GPU"),
]


def _operands(seed: int, m: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    # Small integers keep every product and sum exact in f16 inputs / f32 accumulate.
    rng = np.random.default_rng(seed)
    a = rng.integers(-2, 3, size=(m, k)).astype(np.float16)
    b = rng.integers(-2, 3, size=(k, n)).astype(np.float16)
    return a, b


def _gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return runtime._nvidia_ptx_gemm_2d(a, b, dtype="float16")


def test_staging_grown_in_a_destroyed_context_is_not_reused():
    if runtime._load_nvidia_ptx_launch() is None:
        pytest.skip("libtessera_nvidia_ptx_launch.so is not built")
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    assert cuda.cuInit(0) == 0
    original = ctypes.c_void_p()
    assert cuda.cuCtxGetCurrent(ctypes.byref(original)) == 0

    # Large enough to grow the arena inside the temporary context rather than
    # reuse one an earlier test sized in the primary context.
    large_a, large_b = _operands(0, 2048, 2048, 2048)
    created = ctypes.c_void_p()
    assert cuda.cuCtxCreate_v2(ctypes.byref(created), 0, 0) == 0
    try:
        got = _gemm(large_a, large_b)
    finally:
        retire_created_cuda_context(original.value, created.value)
    np.testing.assert_array_equal(got, large_a.astype(np.float32) @ large_b.astype(np.float32))

    # Back in the caller's original context (or none, which binds the primary):
    # a smaller need must not land in the region the destroyed context freed.
    small_a, small_b = _operands(1, 64, 64, 64)
    np.testing.assert_array_equal(
        _gemm(small_a, small_b), small_a.astype(np.float32) @ small_b.astype(np.float32)
    )
    same_a, same_b = _operands(2, 2048, 2048, 2048)
    np.testing.assert_array_equal(
        _gemm(same_a, same_b), same_a.astype(np.float32) @ same_b.astype(np.float32)
    )
