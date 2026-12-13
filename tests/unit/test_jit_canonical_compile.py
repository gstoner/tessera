"""C.3 — ``@tessera.jit`` carries the canonical CompileResult on JitFn.

After C.1 (canonical wrapper) and C.2 (runtime trusts the canonical
answer), C.3 retrofits the *decorator* so a ``@jit``-produced ``JitFn``
exposes the unified C answer (typed artifacts + seven gates + executable
| reason) on a single attribute: ``jit_fn.compile_result``.

Crucially, the retrofit doesn't run a second compile — ``@jit`` already
calls ``compile_graph_module``, and C.3 uses ``compile_result_from_bundle``
to synthesize the canonical answer from that same bundle (gate evaluation
is cheap; ladder isn't).

Tests pin:

1. Every ``JitFn`` has a non-None ``compile_result`` of the canonical
   typed shape — no caller has to thread through ``compile_bundle`` /
   ``execution_kind`` / gate evaluator separately.
2. The result's ``bundle`` is the same object as ``compile_bundle``
   (the legacy field) — no two-bundle confusion.
3. ``@jit(target="nvidia_sm90")`` returns at decoration time with
   ``compile_result.first_failing_gate.gate == "toolchain"`` — the
   audit-named answer is available before any call.
4. Existing ``cpu_plan`` / ``compile_bundle`` / ``execution_kind`` fields
   are unchanged — the retrofit is additive.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import tessera
from tessera.compiler.canonical_compile import CompileResult


# Annotated: the decoration-time compile_result exists for a declared
# signature; an unannotated one has none before a call
# (JIT_UNSPECIALIZED_SIGNATURE).
@tessera.jit
def _cpu_eager_demo(a: tessera.Tensor["M", "K", "fp32"], b: tessera.Tensor["K", "N", "fp32"]):  # noqa: D401 — fixture for tests
    return a @ b


def test_jit_fn_has_compile_result():
    """Every decorated function exposes the canonical answer."""
    assert _cpu_eager_demo.compile_result is not None
    assert isinstance(_cpu_eager_demo.compile_result, CompileResult)


def test_compile_result_bundle_is_compile_bundle():
    """No two-bundle confusion. The canonical result wraps the same bundle
    that lives on the legacy ``compile_bundle`` field."""
    r = _cpu_eager_demo.compile_result
    assert r.bundle is _cpu_eager_demo.compile_bundle


def test_compile_result_target_matches_jit_target():
    """The canonical target matches what @jit recorded."""
    r = _cpu_eager_demo.compile_result
    assert r.target == "cpu"


def test_compile_result_carries_seven_gates():
    """The canonical capability set on JitFn — every gate present."""
    from tessera.compiler import pipeline_gates as pg

    r = _cpu_eager_demo.compile_result
    assert len(r.gate_results) == len(pg.GATE_ORDER)
    assert tuple(g.gate for g in r.gate_results) == pg.GATE_ORDER


def test_jit_target_nvidia_surfaces_toolchain_gate_at_decoration_time(tmp_path):
    """The C.3 payoff: ``@jit(target="nvidia_sm90")`` resolves the
    audit-named gate at *decoration* time — no call needed. The diagnostic
    is available before the user discovers the missing toolchain at
    launch.

    Uses a temp-file module because @jit needs introspectable source.
    """
    src = (
        textwrap.dedent("""
        import tessera
        @tessera.jit(target="nvidia_sm90")
        def f(a: tessera.Tensor["M", "K", "fp32"], b: tessera.Tensor["K", "N", "fp32"]):
            return a @ b
    """).strip()
        + "\n"
    )
    mod_dir = tmp_path
    (mod_dir / "c3_mod.py").write_text(src)
    from tessera.compiler import pipeline_gates as pg

    import sys

    sys.path.insert(0, str(mod_dir))
    try:
        with pg.deterministic_host_for_dashboard():
            import c3_mod
        r = c3_mod.f.compile_result
        assert r is not None
        assert r.target == "nvidia_sm90"
        assert r.executable is False
        assert r.first_failing_gate is not None
        assert r.first_failing_gate.gate == "toolchain"
        assert "nvcc" in r.first_failing_gate.detail
        # The reason mirrors the gate.
        assert r.reason.startswith("first failing gate `toolchain`")
    finally:
        sys.path.remove(str(mod_dir))
        # Don't pollute future imports.
        sys.modules.pop("c3_mod", None)


def test_existing_legacy_fields_still_present():
    """The retrofit is additive — the cpu_plan / compile_bundle /
    execution_kind path callers depend on must keep working."""
    fn = _cpu_eager_demo
    # These existed pre-C.3 and must continue to exist.
    assert hasattr(fn, "compile_bundle")
    assert hasattr(fn, "cpu_plan")
    assert hasattr(fn, "execution_kind")


def test_compile_result_to_dict_round_trips_on_jit_fn():
    """A consumer can serialize the canonical answer directly from JitFn —
    proves the single typed surface is fully consumable."""
    r = _cpu_eager_demo.compile_result
    d = r.to_dict()
    assert "target" in d
    assert "gates" in d
    assert "executable" in d
    assert "first_failing_gate" in d


@pytest.mark.parametrize("storage", ["fp16", "bf16"])
@pytest.mark.parametrize("architectures", [("gfx1151", "gfx1201"), ("gfx1201", "gfx1151")])
def test_generic_rocm_cache_tracks_resolved_architecture(monkeypatch, storage, architectures):
    """Probe specialization selection before any native artifact or launch."""
    import numpy as np
    from tessera import runtime
    from tessera.compiler import canonical_compile as canonical
    from tessera.compiler.jit import _JIT_FALLBACK

    dtype = np.float16 if storage == "fp16" else pytest.importorskip("ml_dtypes").bfloat16
    public = tessera.from_text(
        # Annotated so the probe's pre-call module read is a declared
        # signature (JIT_UNSPECIALIZED_SIGNATURE otherwise).
        'def product(a: tessera.Tensor["M", "K", "fp32"], b: tessera.Tensor["K", "N", "fp32"]):\n    return tessera.ops.matmul(a, b, output_dtype="fp32")\n',
        target="rocm",
    )
    selected = {"arch": architectures[0]}
    compiled = []

    class DescriptorSelected(RuntimeError):
        pass

    class Compilation:
        executable = True

        def __init__(self, target):
            self.target = target

        @property
        def launch_descriptor(self):
            raise DescriptorSelected(self.target)

    def compile_for_target(module, *, target, **kwargs):
        compiled.append((target, module.to_mlir(target=target, canonical=True)))
        return Compilation(target)

    monkeypatch.setattr(runtime, "_rocm_live_arch", lambda: selected["arch"])
    monkeypatch.setattr(canonical, "canonical_compile", compile_for_target)
    args = (np.ones((3, 8), dtype), np.ones((8, 5), dtype))
    for architecture in (*architectures, *architectures):
        selected["arch"] = architecture
        with pytest.raises(DescriptorSelected) as probe:
            public._try_native_descriptor_call(args, {})
        assert str(probe.value) == "rocm_" + architecture
    assert [target for target, _ in compiled] == ["rocm_" + arch for arch in architectures]
    # The semantic IR deliberately has no physical target annotation: both
    # architectures need separate packages even when these bytes are identical.
    assert compiled[0][1] == compiled[1][1]
    assert len(public._native_descriptor_specializations) == 2
    selected["arch"] = "gfx1100"
    assert public._try_native_descriptor_call(args, {}) is _JIT_FALLBACK
    assert len(compiled) == 2
