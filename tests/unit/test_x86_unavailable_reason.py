"""X86-ISA-TIER-1 S1: an x86 skip names its real cause.

On a host without AVX-512 (Super-Bear, Zen 2) the AVX-512 image is built and
loads, yet the lane refuses it before ``ctypes.CDLL``. Skips used to say the
library was "not built/loadable", which on that host is false and on an
AVX-512 host would be a defect -- the two must read differently.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tessera import runtime as rt
from tessera.compiler import x86_native as xn

_FULL = frozenset(xn._AVX512_IMAGE_FEATURES | {"sse2", "avx2"})


@pytest.fixture(autouse=True)
def _x86_machine(monkeypatch):
    # Feature-set cases model an x86_64 host whatever box runs the test.
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")


def test_non_x86_host_names_its_architecture(monkeypatch):
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: None)
    reason = xn.unavailable_reason()
    assert reason is not None and "it is arm64, not x86_64" in reason


def test_host_without_avx512_names_the_missing_features(monkeypatch):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: frozenset({"sse2", "avx2", "fma"}))
    reason = xn.unavailable_reason()
    assert reason is not None
    assert "CPU lacks" in reason and "avx512f" in reason
    assert "not built" not in reason
    assert not xn.tools_available()
    assert not xn.host_supports_architecture(xn.X86_AVX512_ARCHITECTURE)


def test_partial_avx512_lists_only_what_is_missing(monkeypatch):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: _FULL - {"avx512_bf16"})
    reason = xn.unavailable_reason()
    assert reason is not None and reason.endswith(
        "CPU lacks avx512_bf16; evaluate on an AVX-512 x86 box")


def test_unreadable_cpuinfo_is_a_host_refusal(monkeypatch):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: None)
    reason = xn.unavailable_reason()
    assert reason is not None and "/proc/cpuinfo is unreadable" in reason


def test_capable_host_without_library_says_not_built(monkeypatch, tmp_path):
    driver = tmp_path / "tessera-opt"
    driver.write_text("")
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: _FULL)
    monkeypatch.setattr(xn, "_tessera_opt", lambda: driver)
    monkeypatch.setattr(xn, "_library_path", lambda architecture=None: None)
    reason = xn.unavailable_reason()
    assert reason is not None
    assert "libtessera_x86_elementwise.so is not built" in reason


def test_capable_host_with_everything_has_no_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: _FULL)
    monkeypatch.setattr(xn, "_tessera_opt", lambda: tmp_path / "tessera-opt")
    monkeypatch.setattr(xn, "_library_path", lambda architecture=None: tmp_path / "lib.so")
    assert xn.unavailable_reason() is None
    assert xn.tools_available()


def test_base_image_never_refused_by_host():
    assert xn._host_refusal(xn.X86_BASE_ARCHITECTURE) is None


def test_runtime_reason_prefers_the_host_refusal(monkeypatch):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: frozenset({"avx2"}))
    reason = rt._x86_elementwise_unavailable_reason()
    assert "CPU lacks" in reason and "not built" not in reason


def test_runtime_reason_reports_a_recorded_load_error(monkeypatch, tmp_path):
    monkeypatch.setattr(xn, "_host_cpu_features", lambda: _FULL)
    library = tmp_path / "libtessera_x86_elementwise.so"
    library.write_text("")
    monkeypatch.setattr(rt, "_x86_elementwise_lib_path", lambda: Path(library))
    monkeypatch.setattr(rt, "_x86_elementwise_load_error", f"{library}: invalid ELF header")
    assert "failed to load" in rt._x86_elementwise_unavailable_reason()
