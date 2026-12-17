"""Shared fixtures for the NVIDIA device suite."""
import pytest


@pytest.fixture
def legacy_native_lhs_dispatch(monkeypatch):
    """Preserve predecessor manifest/portable ABI coverage after ordinary migration.

    Since 2026-10-20 ordinary SM120 calls are admitted by the native tensor
    program route (``JitFn._try_native_tensor_program_call``) before the
    predecessor LHS/RHS producer routes. The unmodified dispatcher is covered by
    ``test_native_tensor_program_jit``. Only tests asserting the predecessor's
    ABI (``_nvidia_lhs_*`` / ``_nvidia_rhs_*`` state, its prepared owners, its
    portable manifests) select its dispatch here. Bounded dispatch passes
    ``shape_bounds`` / ``row_bound`` as keywords, so the stub accepts them.
    """
    from tessera.compiler.jit import JitFn, _JIT_FALLBACK
    monkeypatch.setattr(JitFn, "_try_native_tensor_program_call",
                        lambda self, args, kwargs, **_bounds: _JIT_FALLBACK)
