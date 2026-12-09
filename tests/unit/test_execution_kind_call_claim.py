"""``execution_kind`` must describe the call that ran, not what the host could run.

The ROCm compiled-GEMM, sparse-attention and grouped-GEMM lanes and the NVIDIA
``mma.sync`` lane are reached only through ``runtime.launch(runtime_artifact())``.
``JitFn.__call__`` never launches them: when every native route declines (int8
storage, an f16 product with f16 output, ...) the call runs the original Python
function. The host-capability predicates used to upgrade that call to
``native_gpu`` on any host whose lane probe succeeded -- found on gfx1201 and
gfx1151, where an int8 ``matmul`` computed by host NumPy reported
``native_gpu``. These tests force the probe on so the claim is checked on any
host.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import tessera as ts
import tessera.compiler.jit  # noqa: F401  (the package attribute is the decorator)

_JIT = sys.modules["tessera.compiler.jit"]

_PRODUCT = "def product(a,b):\n    return tessera.ops.matmul(a,b)\n"


@pytest.fixture
def rocm_lane_available(monkeypatch):
    monkeypatch.setattr(_JIT, "_rocm_compiled_lane_available", lambda: True)


def _int8_operands():
    return np.full((2, 32), 7, np.int8), np.full((32, 2), 7, np.int8)


@pytest.mark.parametrize("target", ["rocm", "rocm_gfx1151", "rocm_gfx1201"])
def test_python_executed_call_does_not_claim_native_gpu(rocm_lane_available, target):
    public = ts.from_text(_PRODUCT, target=target)
    a, b = _int8_operands()
    out = public(a, b)
    # 7 * 7 * 32 = 1568 wraps to 32 under the public int8 contract.
    np.testing.assert_array_equal(out, ts.ops.matmul(a, b))
    assert out.dtype == np.int8
    assert public._last_call_ended_in_python is True
    assert public.execution_kind != "native_gpu"
    assert not public.is_native_execution


def test_artifact_stamping_still_reports_the_launchable_lane(rocm_lane_available):
    # The runtime artifact describes what runtime.launch() would run on this
    # host; only the per-call claim changed.
    public = ts.from_text(_PRODUCT, target="rocm_gfx1201")
    a, b = _int8_operands()
    public(a, b)
    metadata = public.runtime_artifact().metadata
    assert metadata["compiler_path"] == "rocm_compiled"
    assert metadata["execution_kind"] == "native_gpu"


def test_capability_claim_still_applies_when_the_call_did_not_end_in_python(
        rocm_lane_available):
    # Control: the predicates are not disabled, only gated on the last call.
    public = ts.from_text(_PRODUCT, target="rocm_gfx1201")
    a, b = _int8_operands()
    public(a, b)
    assert public.execution_kind != "native_gpu"
    public._last_call_ended_in_python = False
    assert public.execution_kind == "native_gpu"
