"""Workstream C1 — x86 (Zen 5) codegen plugin contract + F4 gating.

Gates the portable-C fused-region candidate (`emit/x86_c.py`) under the
canonical x86 arbiter. Three layers match the handoff's definition of done:

1. **Registration + emit (host-free)** — the three seams register for target
   "x86_c"; `emit` produces C source and rejects unsupported regions/policies/dtypes
   (Decision #21).
2. **F4 gating (host-free-safe)** — the universal oracle gates the x86 runner:
   a wrong kernel is rejected, a correct one trusted. On a host without a C
   compiler the runner skip-cleans to the numpy reference (tag "reference"),
   which the oracle trusts — so the layer stays green everywhere and becomes a
   real silicon check on the Zen 5 box.
3. **Real execution (needs a C compiler)** — compile + `ctypes` launch on this
   box; assert the kernel ran ("x86_c_native") and matches numpy across the
   epilogue / reduction / prologue chains.
"""
from __future__ import annotations

import numpy as np
import pytest

import tessera.compiler.fusion as F
import tessera.compiler.emit.x86_c as x86  # noqa: F401 — self-registers
from tessera.compiler.emit.kernel_emitter import (
    EmitError, SpecPolicy, get_emitter, get_runner,
)

import platform
import shutil

#: Every gate below guards an `execution == "x86_c_native"` assertion, so the
#: host must implement the explicit x86-64-v4 artifact profile.
_IS_X86_HOST = (
    platform.machine().lower() in {"x86_64", "amd64", "i386", "i686"}
    and x86.host_supports_x86_64_v4()
)
_HAVE_CC = (
    _IS_X86_HOST
    and x86._cc() is not None
    and shutil.which(x86._cc()) is not None
)
#: The gate's real cause: a Zen 2 host has a C compiler but no x86-64-v4, and
#: must not read as a host missing its toolchain.
_NO_CC_REASON = (
    "needs an x86-64-v4 (AVX-512) host; this host is not one"
    if not _IS_X86_HOST
    else "needs a C compiler on this x86-64-v4 host (see backend/x86/todo.md X86-1)"
)


# ── 1. Registration + emit (host-free) ────────────────────────────────────────

def test_x86_seams_registered():
    from tessera.compiler.emit.kernel_cache import get_compiler
    assert get_emitter("x86_c").target == "x86_c"
    assert get_runner("x86_c").target == "x86_c"
    assert callable(get_compiler("x86_c"))


def test_legacy_x86_llvm_module_is_compatibility_only():
    import tessera.compiler.emit.x86_llvm as legacy

    assert legacy.X86CEmitter is x86.X86CEmitter
    assert legacy.X86CRunner is x86.X86CRunner
    assert legacy.X86GenericCCandidate is x86.X86GenericCCandidate
    assert get_emitter("x86_c").target == "x86_c"
    assert get_runner("x86_c").target == "x86_c"


def test_x86_does_not_hijack_active_runner():
    # Registered default=False, so Apple stays the active default runner.
    from tessera.compiler.emit.kernel_emitter import active_runner
    ar = active_runner()
    assert ar is None or ar.target != "x86_c"


def test_emit_produces_c_source():
    src = get_emitter("x86_c").emit(F.FusedRegion(epilogue=("bias", "gelu")), dtype="f32")
    assert src.lang == "c"
    assert src.entry == "tessera_x86_fused"
    assert "tessera-x86-c-architecture: x86-64-v4" in src.source
    assert "int tessera_x86_fused(" in src.source
    assert "bias[n]" in src.source and "tanhf" in src.source  # bias + gelu emitted


def test_emit_column_major_uses_physical_stride_contract():
    region = F.FusedRegion(
        epilogue=("relu",), a_layout="col_major", b_layout="col_major"
    )
    src = get_emitter("x86_c").emit(region, dtype="f32")
    assert "A[(long)k*M + m]" in src.source
    assert "B[(long)n*K + k]" in src.source
    assert tuple(layout.order.value for layout in src.layouts) == (
        "col_major",
        "col_major",
    )


def test_emit_rejects_non_fused_region():
    with pytest.raises(EmitError, match="cannot emit"):
        get_emitter("x86_c").emit(F.AttentionRegion())


def test_emit_accepts_dynamic_spec():
    # DYNAMIC is supported (Workstream G / W2): the runtime-arg kernel is
    # dims-invariant, so DYNAMIC emits the same source as BUCKET — one compiled
    # kernel serves every shape (see test_dynamic_shape_emit.py for the full proof).
    e = get_emitter("x86_c")
    region = F.FusedRegion(epilogue=("relu",))
    dyn = e.emit(region, spec=SpecPolicy.DYNAMIC)
    assert dyn.spec is SpecPolicy.DYNAMIC
    assert dyn.source == e.emit(region, spec=SpecPolicy.BUCKET).source


def test_emit_rejects_non_f32_dtype():
    with pytest.raises(EmitError, match="f32"):
        get_emitter("x86_c").emit(F.FusedRegion(epilogue=("relu",)), dtype="f16")


# ── 2. F4 gating (host-free-safe) ─────────────────────────────────────────────

def test_oracle_trusts_correct_or_fallback_x86():
    # A correct kernel (or a reference fallback on a compiler-less host) is trusted.
    F.clear_verification_cache()
    for r in (F.FusedRegion(epilogue=("relu",)),
              F.FusedRegion(epilogue=("bias", "gelu")),
              F.FusedRegion(epilogue=(), reduction="softmax")):
        assert F.verify_synthesized_region(r, runner=get_runner("x86_c"), force=True) is True


def test_oracle_rejects_wrong_x86_kernel():
    # Prove the gate BITES for x86: a runner that returns a wrong result under the
    # real-execution tag must be rejected (not silently trusted).
    F.clear_verification_cache()

    class _WrongX86(x86.X86CRunner):
        def run_fused_region(self, region, A, B, bias=None, *a, **k):
            return np.full((A.shape[0], B.shape[1]), 999.0, np.float32), "x86_c_native"

    assert F.verify_synthesized_region(
        F.FusedRegion(epilogue=("relu",)), runner=_WrongX86(), force=True) is False


# ── 3. Real execution (needs a C compiler; runs on the Zen 5 box) ─────────────

_CHAINS = [
    F.FusedRegion(epilogue=("relu",)),
    F.FusedRegion(epilogue=("bias", "gelu")),
    F.FusedRegion(epilogue=("silu",)),
    F.FusedRegion(epilogue=("sigmoid",)),
    F.FusedRegion(epilogue=("tanh",)),
    F.FusedRegion(epilogue=("bias",), reduction="softmax"),
    F.FusedRegion(epilogue=(), reduction="rmsnorm"),
    F.FusedRegion(epilogue=("relu",), reduction="layer_norm"),
    F.FusedRegion(epilogue=("gelu",), prologue=("relu",)),
    F.FusedRegion(epilogue=("bias", "relu"), prologue=("gelu",)),
]


@pytest.mark.skipif(not _HAVE_CC, reason=_NO_CC_REASON)
@pytest.mark.parametrize("region", _CHAINS, ids=lambda r: f"{r.epilogue}/{r.reduction}/{r.prologue}")
def test_x86_kernel_runs_and_matches_numpy(region):
    runner = get_runner("x86_c")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 12)).astype(np.float32)
    B = rng.standard_normal((12, 16)).astype(np.float32)
    bias = rng.standard_normal((16,)).astype(np.float32) if region.has_bias else None
    out, execution = runner.run_fused_region(region, A, B, bias)
    assert execution == "x86_c_native"  # the portable-C candidate ran
    assert np.allclose(out, region.reference(A, B, bias), atol=1e-3)


@pytest.mark.integration
def test_x86_missing_required_buffer_declines_not_segfault(
    python_subprocess_env,
):
    # A residual/bias region invoked WITHOUT the required buffer must NOT launch
    # the kernel — the emitted C dereferences residual[...] / bias[n], so a null
    # would SIGSEGV past Python's except. The runner routes through the reference,
    # which raises a clean ValueError. Run in a CHILD process so a regression
    # (segfault) surfaces as a failed assert, not a crashed test session.
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(
        """
        import numpy as np
        import tessera.compiler.fusion as F
        import tessera.compiler.emit.x86_c as x86
        r = x86.X86CRunner()
        A = np.zeros((8, 12), np.float32)
        B = np.zeros((12, 16), np.float32)
        for region in (F.FusedRegion(epilogue=("relu",), residual=True),
                       F.FusedRegion(epilogue=("bias", "relu"))):
            try:
                r.run_fused_region(region, A, B, None)
                raise SystemExit("expected ValueError, got a result")
            except ValueError:
                pass
        print("ok")
        """
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=python_subprocess_env,
    )
    assert p.returncode == 0, (
        f"missing-buffer guard failed (rc={p.returncode}, -11=SIGSEGV): "
        f"{p.stderr[-300:]}")
    assert "ok" in p.stdout


@pytest.mark.skipif(not _HAVE_CC, reason=_NO_CC_REASON)
def test_x86_residual_path_matches_numpy():
    region = F.FusedRegion(epilogue=("gelu",), residual=True)
    rng = np.random.default_rng(1)
    A = rng.standard_normal((8, 12)).astype(np.float32)
    B = rng.standard_normal((12, 16)).astype(np.float32)
    R = rng.standard_normal((8, 16)).astype(np.float32)
    out, execution = get_runner("x86_c").run_fused_region(region, A, B, None, residual=R)
    assert execution == "x86_c_native"
    assert np.allclose(out, region.reference(A, B, None, R), atol=1e-3)


@pytest.mark.skipif(not _HAVE_CC, reason=_NO_CC_REASON)
def test_x86_dynamic_route_materializes_strided_layout_and_records_guards():
    runner = x86.X86CRunner()
    region = F.FusedRegion(epilogue=("relu",))
    rng = np.random.default_rng(7)
    # Both logical inputs are deliberately non-contiguous views. The executable
    # layout contract must materialize row-major buffers before native launch.
    A = rng.standard_normal((13, 14)).astype(np.float32)[:, ::2]
    B = rng.standard_normal((14, 11)).astype(np.float32)[::2, :]
    assert not A.flags.c_contiguous and not B.flags.c_contiguous
    out, execution = runner.run_fused_region(region, A, B)
    assert execution == "x86_c_native"
    np.testing.assert_allclose(out, region.reference(A, B), rtol=1e-4, atol=1e-4)
    assert runner.last_launch_contract == {
        "spec": "dynamic",
        "dims": (13, 11, 7),
        "layouts": (("A", "row_major"), ("B", "row_major")),
        "a_contiguous": True,
        "b_contiguous": True,
    }


@pytest.mark.skipif(not _HAVE_CC, reason=_NO_CC_REASON)
@pytest.mark.parametrize(
    ("a_layout", "b_layout"),
    [
        ("col_major", "row_major"),
        ("row_major", "col_major"),
        ("col_major", "col_major"),
    ],
)
def test_x86_column_major_physical_abi_matches_numpy(a_layout, b_layout):
    runner = x86.X86CRunner()
    region = F.FusedRegion(
        epilogue=("silu",), a_layout=a_layout, b_layout=b_layout
    )
    rng = np.random.default_rng(19)
    a = rng.standard_normal((17, 13)).astype(np.float32)
    b = rng.standard_normal((13, 11)).astype(np.float32)
    out, execution = runner.run_fused_region(region, a, b)
    assert execution == "x86_c_native"
    np.testing.assert_allclose(
        out, region.reference(a, b), rtol=2e-4, atol=2e-4
    )
    assert runner.last_launch_contract["layouts"] == (
        ("A", a_layout),
        ("B", b_layout),
    )


# ── D1 candidates + C1b AOCL-DLP (host-free) ──────────────────────────────────
#
# The generic C lane is the x86 Tier-1 candidate; AOCL-DLP (C1b) is the opt-in
# Tier-3 candidate the arbiter measures. On a host without a wired aocl-dlp
# install the Tier-3 lane is arbiter-visible but unavailable, so it never
# mis-selects — arbitration falls to the generic lane.

def test_x86_candidates_registered_with_tiers():
    from tessera.compiler.emit.candidate import (
        OP_FUSED_REGION, Tier, candidates_for,
    )
    cands = {c.name: c for c in candidates_for("x86", OP_FUSED_REGION)}
    assert cands["x86_generic_c"].tier is Tier.SYNTHESIZED
    assert cands["x86_aocl_dlp"].tier is Tier.HAND_TUNED


def test_aocl_dlp_unavailable_without_wired_install(monkeypatch):
    # No env → library absent → candidate declines out of arbitration.
    from tessera.compiler.emit.candidate import (
        OP_FUSED_REGION, candidates_for,
    )
    monkeypatch.delenv("TESSERA_AOCL_DLP_LIB", raising=False)
    monkeypatch.delenv("TESSERA_AOCL_DLP_SGEMM", raising=False)
    aocl = {c.name: c for c in
            candidates_for("x86", OP_FUSED_REGION)}["x86_aocl_dlp"]
    assert aocl.available() is False
    # applies_to is independent of availability (matmul-bound epilogue envelope):
    assert aocl.applies_to(F.FusedRegion(epilogue=("bias", "gelu")))
    assert not aocl.applies_to(F.FusedRegion(epilogue=("bias",),
                                             reduction="softmax"))


def test_aocl_dlp_declines_honestly_when_unwired():
    # Even if forced to run(), an unwired AOCL-DLP lane returns the reference —
    # never a mislabeled kernel (Decision #21).
    from tessera.compiler.emit.candidate import (
        OP_FUSED_REGION, candidates_for,
    )
    aocl = {c.name: c for c in
            candidates_for("x86", OP_FUSED_REGION)}["x86_aocl_dlp"]
    region = F.FusedRegion(epilogue=("bias", "relu"))
    A = np.zeros((8, 12), np.float32)
    B = np.zeros((12, 16), np.float32)
    bias = np.zeros((16,), np.float32)
    _, tag = aocl.run(region, A, B, bias)
    assert tag == "reference"


def test_force_aocl_dlp_raises_when_unavailable():
    from tessera.compiler.emit.candidate import ArbiterError, OP_FUSED_REGION, arbitrate
    with pytest.raises(ArbiterError, match="x86_aocl_dlp"):
        arbitrate(F.FusedRegion(epilogue=("bias", "gelu")),
                  OP_FUSED_REGION, "x86", force="x86_aocl_dlp")


@pytest.mark.skipif(not _HAVE_CC, reason=_NO_CC_REASON)
def test_x86_arbiter_falls_to_generic_when_aocl_absent():
    # With AOCL-DLP unavailable, the arbiter runs the generic C lane on Zen — the
    # crown-jewel slot is empty, the floor still executes and F4-gates.
    from tessera.compiler.emit.candidate import OP_FUSED_REGION, run_arbitrated
    region = F.FusedRegion(epilogue=("bias", "gelu"))
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 12)).astype(np.float32)
    B = rng.standard_normal((12, 16)).astype(np.float32)
    bias = rng.standard_normal((16,)).astype(np.float32)
    out, tag = run_arbitrated(region, OP_FUSED_REGION, "x86", A, B, bias)
    assert tag == "x86_c_native"
    assert np.allclose(out, region.reference(A, B, bias), atol=1e-3)


# ── shared scalar body: the prologue runs once per A element ─────────────────
#
# `_fused_scalar_body.row_compute_body` is emitted verbatim by the x86 C, ROCm
# HIP and NVIDIA CUDA fused lanes, so this contract is all three backends'. With
# `n` outermost the prologue activation sits at the A-load site inside `k` and is
# evaluated N*K times per row instead of K -- redundancy the C compiler cannot
# remove, since it spans the OUTER loop and neither A nor `row` is `restrict`
# (stores to row[] may alias A). k outermost evaluates it once per element and
# keeps the per-output accumulation over k ascending, so the sum is unchanged.


def test_prologue_activation_is_evaluated_once_per_a_element():
    from tessera.compiler.emit._fused_scalar_body import row_compute_body
    body = row_compute_body(F.FusedRegion(epilogue=(), prologue=("gelu",)))
    k_loop = body.index("for (int k = 0; k < K; ++k)")
    activation = body.index("tanhf")
    accumulate = body.index("for (int n = 0; n < N; ++n) row[n] += a *")
    assert k_loop < activation < accumulate
    assert body.count("tanhf") == 1


def test_epilogue_only_body_keeps_the_register_accumulator_form():
    # No prologue, no interchange: the n-outer/register-accumulator shape is
    # unchanged, so the epilogue-only lanes emit exactly what they emitted before.
    from tessera.compiler.emit._fused_scalar_body import row_compute_body
    body = row_compute_body(F.FusedRegion(epilogue=("gelu",)))
    assert body.index("for (int n") < body.index("for (int k")
    assert "v += a * B[" in body


def test_prologue_body_still_carries_epilogue_residual_and_reduction():
    from tessera.compiler.emit._fused_scalar_body import row_compute_body
    body = row_compute_body(
        F.FusedRegion(epilogue=("bias", "relu"), bias_name="b",
                      prologue=("silu",), residual=True))
    assert "v = v + bias[n];" in body
    assert "v = v + residual[(long)m*N + n];" in body
    reduction = row_compute_body(
        F.FusedRegion(epilogue=(), prologue=("silu",), reduction="softmax"))
    assert "_sm" in reduction
