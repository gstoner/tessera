"""Phase 4 — the tessera_jit MLIR→LLVM lane is the executed CPU path.

`@jit(target="cpu")` now runs the whole graph through tessera_jit (tessera-to-
linalg → bufferize → loops → LLVM, optLevel=2) for the covered f32 op set,
instead of the numpy reference interpreter. This is the keystone that makes the
real compiler the executed path — so C++ IR optimizations reach execution.

The proof-of-execution counter (`_jit_boundary.invocation_count`) distinguishes
"the JIT actually ran" from a silent numpy fallback. Correctness is proven by
equivalence to numpy across the covered ops — a fallback handles "couldn't run",
never "ran wrong". See docs/audit/compiler/COMPILER_AUDIT.md (Phase 4).

NB: the functions below are real ``def``s, not lambdas — ``@jit`` source-inspects
the body to build the graph, and a lambda would fall through to eager Python.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import tessera as ts
from tessera import _jit_boundary as jb

# The CPU JIT lane is the *executed* path here, so every test needs the compiled
# `libtessera_jit` dylib. CI's unit lane is Python-only (no C++ build), so skip
# the whole module when the lib isn't built rather than hard-failing — exactly
# the pattern the Apple/lit suites use when their backend is unavailable. Locally
# (where `ninja -C build tessera_jit` has run) every test stays live.
pytestmark = pytest.mark.skipif(
    not jb.is_available(),
    reason="libtessera_jit not built; run `ninja -C build tessera_jit` "
           "(or set TESSERA_JIT_LIB)")

_RNG = np.random.default_rng(20260615)


def _f32(*shape):
    return _RNG.standard_normal(shape).astype(np.float32)


def _ran_through_jit(fn, *arrays):
    n0 = jb.invocation_count()
    out = np.asarray(fn(*arrays))
    return out, (jb.invocation_count() - n0) == 1


# ── numpy references ────────────────────────────────────────────────────────
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _gelu(x):  # tanh approximation, matching the linalg/MSL kernel
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _rmsnorm(x, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def _layer_norm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps)


# ── jitted ops (real defs) ──────────────────────────────────────────────────
def _relu(x):
    return ts.ops.relu(x)


def _sig(x):
    return ts.ops.sigmoid(x)


def _tanh(x):
    return ts.ops.tanh(x)


def _silu(x):
    return ts.ops.silu(x)


def _gel(x):
    return ts.ops.gelu(x)


def _sm(x):
    return ts.ops.softmax(x)


def _rms(x):
    return ts.ops.rmsnorm(x)


def _ln(x):
    return ts.ops.layer_norm(x)


_UNARY_CASES = {
    "relu": (_relu, lambda x: np.maximum(0.0, x)),
    "sigmoid": (_sig, _sigmoid),
    "tanh": (_tanh, np.tanh),
    "silu": (_silu, lambda x: x * _sigmoid(x)),
    "gelu": (_gel, _gelu),
    "softmax": (_sm, _softmax),
    "rmsnorm": (_rms, _rmsnorm),
    "layer_norm": (_ln, _layer_norm),
}


@pytest.mark.parametrize("name", list(_UNARY_CASES))
def test_unary_op_runs_through_jit_and_matches_numpy(name):
    build, ref = _UNARY_CASES[name]
    fn = ts.jit(target="cpu")(build)
    x = _f32(4, 16)
    got, used_jit = _ran_through_jit(fn, x)
    assert used_jit, f"{name}: did not route through the tessera_jit lane"
    np.testing.assert_allclose(got, ref(x), rtol=1e-4, atol=1e-5)


def _add(a, b):
    return ts.ops.add(a, b)


def _sub(a, b):
    return ts.ops.sub(a, b)


def _mul(a, b):
    return ts.ops.mul(a, b)


def _div(a, b):
    return ts.ops.div(a, b)


_BINARY_CASES = {
    "add": (_add, lambda a, b: a + b),
    "sub": (_sub, lambda a, b: a - b),
    "mul": (_mul, lambda a, b: a * b),
    "div": (_div, lambda a, b: a / b),
}


@pytest.mark.parametrize("name", list(_BINARY_CASES))
def test_binary_op_runs_through_jit_and_matches_numpy(name):
    build, ref = _BINARY_CASES[name]
    fn = ts.jit(target="cpu")(build)
    a, b = _f32(4, 16), _f32(4, 16)
    if name == "div":
        b = b + 2.0
    got, used_jit = _ran_through_jit(fn, a, b)
    assert used_jit, f"{name}: did not route through the tessera_jit lane"
    np.testing.assert_allclose(got, ref(a, b), rtol=1e-5, atol=1e-5)


def _trans(x):
    return ts.ops.transpose(x)


def test_transpose_runs_through_jit():
    fn = ts.jit(target="cpu")(_trans)
    x = _f32(4, 7)
    got, used_jit = _ran_through_jit(fn, x)
    assert used_jit
    np.testing.assert_allclose(got, x.T, rtol=1e-6, atol=1e-6)


def _attn(a, b, c):
    return ts.ops.matmul(ts.ops.softmax(ts.ops.matmul(a, b)), c)


def test_multi_op_attention_block_matches_numpy():
    fn = ts.jit(target="cpu")(_attn)
    a, b, c = _f32(4, 8), _f32(8, 6), _f32(6, 5)
    got, used_jit = _ran_through_jit(fn, a, b, c)
    assert used_jit
    np.testing.assert_allclose(got, _softmax(a @ b) @ c, rtol=1e-4, atol=1e-5)


def _mlp(x, w, b):
    return ts.ops.gelu(ts.ops.add(ts.ops.matmul(x, w), b))


def test_multi_op_mlp_chain_matches_numpy():
    fn = ts.jit(target="cpu")(_mlp)
    x, w, b = _f32(4, 8), _f32(8, 6), _f32(4, 6)
    got, used_jit = _ran_through_jit(fn, x, w, b)
    assert used_jit
    np.testing.assert_allclose(got, _gelu(x @ w + b), rtol=1e-4, atol=1e-5)


def test_f64_runs_through_jit_at_exact_precision():
    # f64 is wired into the GraphFn boundary table (2026-06-16): it accumulates
    # in f64 throughout (the matmul/reduce low-precision-→f32 rule never fires),
    # so it is the exact-precision lane for gradient-checking / validation.
    fn = ts.jit(target="cpu")(_gel)
    x = _f32(4, 8).astype(np.float64)
    got, used_jit = _ran_through_jit(fn, x)
    assert used_jit, "f64 must route through the jit lane"
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, _gelu(x), rtol=1e-6, atol=1e-12)


def test_f64_gemm_is_exact_over_k():
    # The f64 lane's K-reduction accumulates in f64 (not f32), so a GEMM matches
    # numpy to ~machine epsilon — far tighter than the f32 lane's ~1e-6. A 2-op
    # program (matmul + add) routes through the general tessera_jit lane (a lone
    # rank-2 GEMM takes the f32-only Accelerate fast path, so we pair it with an
    # add). If the K-reduction were f32-emulated the error would be ~1e-6 even
    # after the f64 add — this distinguishes real f64 codegen from emulation.
    def prog(a, b, c):
        return ts.ops.add(ts.ops.matmul(a, b), c)

    fn = ts.jit(target="cpu")(prog)
    rng = np.random.default_rng(7)
    a = rng.standard_normal((6, 32)).astype(np.float64)
    b = rng.standard_normal((32, 5)).astype(np.float64)
    c = rng.standard_normal((6, 5)).astype(np.float64)
    got, used_jit = _ran_through_jit(fn, a, b, c)
    assert used_jit and got.dtype == np.float64
    np.testing.assert_allclose(got, a @ b + c, rtol=0, atol=1e-12)


# Apple M1 Max native NEON dtypes for the lane: f32 + f16 (ARMv8.2-A FP16).
# bf16 is correct but emulated via f32 in-kernel (M1 predates ARMv8.6 BF16).
_DTYPE_TOL = {"f16": (3e-2, 3e-2), "bf16": (2e-1, 2e-1)}


def _as_elem(arr, elem):
    if elem == "f16":
        return arr.astype(np.float16)
    if elem == "bf16":
        ml = pytest.importorskip("ml_dtypes")
        return arr.astype(ml.bfloat16)
    return arr


@pytest.mark.parametrize("elem", ["f16", "bf16"])
def test_low_precision_attention_runs_through_jit(elem):
    rtol, atol = _DTYPE_TOL[elem]
    fn = ts.jit(target="cpu")(_attn)
    a, b, c = _f32(4, 8), _f32(8, 6), _f32(6, 5)
    aa, bb, cc = (_as_elem(a, elem), _as_elem(b, elem), _as_elem(c, elem))
    got, used_jit = _ran_through_jit(fn, aa, bb, cc)
    assert used_jit, f"{elem}: did not route through the tessera_jit lane"
    # f32 reference (the kernel accumulates matmul in f32, ABI §12.5).
    ref = _softmax(a @ b) @ c
    np.testing.assert_allclose(np.asarray(got).astype(np.float32), ref,
                               rtol=rtol, atol=atol)


def test_mixed_dtype_falls_back_to_numpy():
    fn = ts.jit(target="cpu")(_mlp)
    x, w = _f32(4, 8).astype(np.float16), _f32(8, 6)  # f16 + f32 mix
    b = _f32(4, 6)
    n0 = jb.invocation_count()
    np.asarray(fn(x, w, b))
    assert jb.invocation_count() == n0, "mixed dtypes must not route through jit"


# ── Phase 1: Graph-IR folders/canonicalizers, observable end-to-end ─────────
def _transpose_sq(x):
    return ts.ops.transpose(ts.ops.transpose(x))


def test_transpose_of_transpose_folds_and_is_identity():
    # The tessera_jit pipeline runs createCanonicalizerPass before lowering, so
    # transpose(transpose(x)) folds to x (TransposeOp::getCanonicalizationPatterns)
    # on the executed CPU path. It must run through the jit and return x exactly.
    fn = ts.jit(target="cpu")(_transpose_sq)
    x = _f32(4, 7)
    got, used_jit = _ran_through_jit(fn, x)
    assert used_jit
    np.testing.assert_array_equal(got, x)


def _matmul_transposed_a(a, b):
    return ts.ops.matmul(ts.ops.transpose(a), b)


def test_transpose_into_matmul_folds_on_executed_path():
    # MatmulOp::getCanonicalizationPatterns (the per-op-hook twin of
    # CanonicalizeTesseraIR's TransposeIntoMatmul) now fires under the generic
    # --canonicalize the tessera_jit CPU lane runs, so matmul(transpose(A), B)
    # folds the transpose into the transposeA flag on the executed path and
    # equals A.T @ B numerically.
    fn = ts.jit(target="cpu")(_matmul_transposed_a)
    a = _f32(8, 4)
    b = _f32(8, 16)
    got, used_jit = _ran_through_jit(fn, a, b)
    assert used_jit
    np.testing.assert_allclose(got, a.T @ b, rtol=1e-5, atol=1e-5)


# ── Phase 2: the executed GEMM uses the linalg K-reduction loop ─────────────
def test_gemm_multi_op_is_exact_over_k():
    # A multi-op graph routes matmul through tessera_jit (tessera.matmul →
    # linalg.matmul → ConvertLinalgToLoops M×N×K nest). Exactly-representable
    # integer values prove the K-reduction accumulates every term.
    def chain(a, b):
        return ts.ops.relu(ts.ops.matmul(a, b))

    fn = ts.jit(target="cpu")(chain)
    a = np.arange(4 * 8, dtype=np.float32).reshape(4, 8) / 64.0
    b = np.arange(8 * 6, dtype=np.float32).reshape(8, 6) / 64.0
    got, used_jit = _ran_through_jit(fn, a, b)
    assert used_jit
    np.testing.assert_allclose(got, np.maximum(0.0, a @ b), rtol=1e-5, atol=1e-5)


def test_disable_env_forces_numpy_fallback(monkeypatch):
    monkeypatch.setenv("TESSERA_DISABLE_CPU_JIT", "1")
    fn = ts.jit(target="cpu")(_gel)
    x = _f32(4, 8)
    got, used_jit = _ran_through_jit(fn, x)
    assert not used_jit, "TESSERA_DISABLE_CPU_JIT must disable the jit lane"
    np.testing.assert_allclose(got, _gelu(x), rtol=1e-4, atol=1e-5)


def _mean_last(x):
    return ts.ops.mean(x, axis=-1)


def test_unsupported_op_falls_back_without_jit():
    # A reduction (mean) is not in the GraphFn lane today → numpy fallback.
    fn = ts.jit(target="cpu")(_mean_last)
    x = _f32(4, 8)
    n0 = jb.invocation_count()
    got = np.asarray(fn(x))
    assert jb.invocation_count() == n0, "unsupported op must not invoke the jit"
    np.testing.assert_allclose(got, x.mean(-1), rtol=1e-5, atol=1e-5)


# ── opt-in linalg→vector GEMM lane (TESSERA_JIT_VECTORIZE) ────────────────────
@pytest.mark.integration
@pytest.mark.compiler_tool
@pytest.mark.compiler_cpu
def test_vectorize_lane_correct_in_and_out_of_envelope(monkeypatch):
    # The opt-in transform-interpreter tile+vectorize lane. Host-agnostic
    # since 2026-08-23: the LLVM-23 scalar carve-out was removed (the
    # recorded bufferization abort no longer reproduces and had never been
    # re-checked against a real vectorized run — every fleet box is LLVM 23,
    # so the gate kept the vectorized path unexercised everywhere), and the
    # lane no longer dlopens libmlir_c_runner_utils (memrefCopy is
    # registered in-process; the dlopen pulled a second, dynamic libLLVM
    # into the process and made a later libamdhip64 load segfault). The
    # lane engages only for modules containing a matmul, transforms a clone,
    # and falls back to the scalar pipeline on any transform failure — so
    # in- and out-of-envelope requests must be correct and crash-free, and
    # non-matmul modules are unaffected. Measured on the AVX-512 host:
    # ~3.4 -> ~107 GFLOP/s at 256; see x86 todo JIT-MATH-AUDIT-2026-08-23.
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "1")

    def prog(a, b, c):
        return ts.ops.add(ts.ops.matmul(a, b), c)

    fn = ts.jit(target="cpu")(prog)
    rng = np.random.default_rng(0)
    # In-envelope (vectorized): a spread of sizes incl. non-square / remainder peel.
    for S in (64, 96, 384):
        a = rng.standard_normal((S, S)).astype(np.float32)
        b = rng.standard_normal((S, S)).astype(np.float32)
        c = rng.standard_normal((S, S)).astype(np.float32)
        n0 = jb.invocation_count()
        out = np.asarray(fn(a, b, c))
        assert jb.invocation_count() == n0 + 1, f"S={S} must run through the jit"
        np.testing.assert_allclose(out, a @ b + c, rtol=1e-3, atol=1e-3)

    # Out-of-envelope (scalar JIT fallback): pin MAXDIM=128 and run a 256 program.
    # Still routes through the jit, still correct — just no vectorize transform.
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE_MAXDIM", "128")
    fn2 = ts.jit(target="cpu")(prog)
    S = 256
    a = rng.standard_normal((S, S)).astype(np.float32)
    b = rng.standard_normal((S, S)).astype(np.float32)
    c = rng.standard_normal((S, S)).astype(np.float32)
    n0 = jb.invocation_count()
    out = np.asarray(fn2(a, b, c))
    assert jb.invocation_count() == n0 + 1, "out-of-envelope must still run the jit"
    np.testing.assert_allclose(out, a @ b + c, rtol=1e-3, atol=1e-3)


def _host_vector_model() -> tuple[int, int] | None:
    """(vector bits, register count) as tessera_jit models this host."""
    import platform

    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return 128, 32
    if machine in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                flags = next((ln.split(":", 1)[1].split() for ln in fh
                              if ln.startswith("flags")), [])
        except OSError:
            return None
        if "avx512f" in flags:
            return 512, 32
        if "avx" in flags:
            return 256, 16
        return 128, 16
    return None


def test_register_tile_fits_the_host_register_file(monkeypatch):
    """X86-ISA-TIER-1 S3: the vectorize lane's matmul register tile keeps
    its accumulators, the B vectors and one broadcast inside the register
    file, with M a power of two (a non-dividing M makes dynamic slices and
    drops the lane to scalar loops). AVX-512 keeps the old [8, 16, 16];
    AVX2 and NEON shrink M to 4."""
    monkeypatch.delenv("TESSERA_JIT_REG_TILES", raising=False)
    model = _host_vector_model()
    if model is None:
        pytest.skip("this host's vector model is not one tessera_jit derives")
    vbits, regs = model
    expected = {(512, 32): (8, 16, 16), (256, 16): (4, 16, 16),
                (128, 32): (4, 16, 16), (128, 16): (2, 16, 16)}[model]
    assert jb.register_tile(32) == expected
    m, n, _k = jb.register_tile(32)
    b_vectors = -(-n // (vbits // 32))
    assert m * b_vectors + b_vectors + 1 <= regs
    assert m & (m - 1) == 0


def test_register_tile_override_runs_correctly(monkeypatch):
    """``TESSERA_JIT_REG_TILES`` pins the tile (the paired A/B timing uses
    it); every pinned tile must still give the numpy result."""
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "1")
    # The compile cache keys on the tile setting too, so each tile must get a
    # fresh compile with the cache left on (before the key carried the
    # setting, every tile after the first reused the first tile's engine).
    rng = np.random.default_rng(1)
    S = 128
    a = rng.standard_normal((S, S)).astype(np.float32)
    b = rng.standard_normal((S, S)).astype(np.float32)
    c = rng.standard_normal((S, S)).astype(np.float32)
    for tile in ("8,16,16", "4,16,16", "8,8,16"):
        monkeypatch.setenv("TESSERA_JIT_REG_TILES", tile)
        assert jb.register_tile(32) == tuple(int(x) for x in tile.split(","))
        def prog(x, y, z):
            return ts.ops.add(ts.ops.matmul(x, y), z)

        fn = ts.jit(target="cpu")(prog)
        n0, c0 = jb.invocation_count(), jb.compile_count()
        out = np.asarray(fn(a, b, c))
        assert jb.invocation_count() == n0 + 1, tile
        assert jb.compile_count() > c0, f"{tile}: no fresh compile"
        np.testing.assert_allclose(out, a @ b + c, rtol=1e-3, atol=1e-3)


def test_compile_cache_keys_on_codegen_env(monkeypatch):
    """Changing a codegen setting inside a process recompiles; returning to
    an earlier setting reuses that setting's engine. Before the key carried
    the settings, the second compile below was a cache hit on code built
    under the first tile."""
    monkeypatch.setattr(jb, "_CACHE_ENABLED", True)
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "1")
    # An odd shape so no earlier test left this module in the cache.
    a = _f32(13, 17)
    b = _f32(13, 17)

    def run(tile):
        monkeypatch.setenv("TESSERA_JIT_REG_TILES", tile)
        c0 = jb.compile_count()
        np.testing.assert_array_equal(jb.jit_add(a, b), a + b)
        return jb.compile_count() - c0

    first = run("8,16,16")
    assert run("8,16,16") == 0, "same setting must hit the cache"
    assert run("4,16,16") == 1, "a changed setting must recompile"
    assert run("8,16,16") == 0, "the first setting's engine must still be cached"
    assert first in (0, 1)
    monkeypatch.delenv("TESSERA_JIT_VECTORIZE")
    assert run("8,16,16") == 1, "unsetting the vectorize lane must recompile"


def test_vectorize_env_does_not_break_non_matmul_modules(monkeypatch):
    """With the lane opt-in set, a module with no matmul must compile and run
    through the scalar pipeline (the transform's empty matmul match used to
    fail the whole compile — measured 114 packet failures)."""
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "1")
    a = _f32(3, 5)
    b = _f32(3, 5)
    n0 = jb.invocation_count()
    out = jb.jit_add(a, b)
    assert jb.invocation_count() == n0 + 1
    np.testing.assert_array_equal(out, a + b)


# ── explicit codegen target (X86-ISA-TIER-1 V1) ─────────────────────────────
#
# TESSERA_JIT_TARGET=x86-64[-v2|-v3|-v4] compiles for that level instead of
# the host. A v4 (Zen 5) host runs v3 code, so each level a host supports must
# give the numpy result there; a level it lacks must be refused with the
# missing features named. Only a host WITHOUT AVX-512 (Super-Bear) can show
# that v3 code runs where v4 is absent, and only the generated object can show
# a v3 build on a v4 host carries no AVX-512 (Decision #19's standing lesson).

_LEVELS = ("x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4")
_LEVEL_TILE = {"x86-64": (2, 16, 16), "x86-64-v2": (2, 16, 16),
               "x86-64-v3": (4, 16, 16), "x86-64-v4": (8, 16, 16)}


def _host_x86_level():
    """This host's x86-64 level, or None off x86_64."""
    import platform

    from tessera.compiler import toolchain_identity as TI

    components = TI.cpu_identity_components(platform.machine(), TI._host_cpu_facts())
    if components["cpu_machine"] != "x86_64":
        return None
    level = components["cpu_level"]
    return level if level in _LEVELS else None


def _objdump():
    import shutil

    for name in ("llvm-objdump", "llvm-objdump-23", "objdump"):
        if path := shutil.which(name):
            return path
    for path in ("/usr/lib/llvm-23/bin/llvm-objdump",
                 "/opt/homebrew/opt/llvm/bin/llvm-objdump"):
        if os.path.exists(path):
            return path
    return None


def _vectorized_matmul(monkeypatch, level, dump=None):
    """Compile and run a vectorized f32 matmul+add at *level*; returns the
    compile-count delta. Asserts the numpy result."""
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "1")
    monkeypatch.delenv("TESSERA_JIT_REG_TILES", raising=False)
    monkeypatch.setenv("TESSERA_JIT_TARGET", level)
    if dump is not None:
        monkeypatch.setenv("TESSERA_JIT_OBJECT_DUMP", str(dump))
    rng = np.random.default_rng(7)
    a = rng.standard_normal((64, 64)).astype(np.float32)
    b = rng.standard_normal((64, 64)).astype(np.float32)
    c = rng.standard_normal((64, 64)).astype(np.float32)

    def prog(x, y, z):
        return ts.ops.add(ts.ops.matmul(x, y), z)

    fn = ts.jit(target="cpu")(prog)
    n0, c0 = jb.invocation_count(), jb.compile_count()
    out = np.asarray(fn(a, b, c))
    assert jb.invocation_count() == n0 + 1, f"{level}: did not run through the JIT"
    np.testing.assert_allclose(out, a @ b + c, rtol=1e-3, atol=1e-3)
    return jb.compile_count() - c0


def test_jit_target_defaults_to_the_host(monkeypatch):
    monkeypatch.delenv("TESSERA_JIT_TARGET", raising=False)
    target = jb.jit_target()
    assert (target.name, target.cpu, target.error) == ("host", "", "")
    monkeypatch.setenv("TESSERA_JIT_TARGET", "host")
    assert jb.jit_target() == target


def test_unknown_jit_target_is_refused(monkeypatch):
    monkeypatch.setenv("TESSERA_JIT_TARGET", "x86-64-v9")
    assert "not a known target" in jb.jit_target().error
    with pytest.raises(jb.TesseraJitError, match="not a known target"):
        jb.jit_add(_f32(2, 3), _f32(2, 3))


@pytest.mark.parametrize("level", _LEVELS)
def test_each_x86_level_runs_or_is_refused_by_name(monkeypatch, level):
    host = _host_x86_level()
    monkeypatch.setenv("TESSERA_JIT_TARGET", level)
    target = jb.jit_target()
    if host is None:
        assert "needs an x86_64 host" in target.error
        with pytest.raises(jb.TesseraJitError, match="needs an x86_64 host"):
            jb.jit_add(_f32(2, 3), _f32(2, 3))
        return
    if _LEVELS.index(level) > _LEVELS.index(host):
        assert "lacks" in target.error, target
        with pytest.raises(jb.TesseraJitError, match="lacks"):
            jb.jit_add(_f32(2, 3), _f32(2, 3))
        return
    assert (target.name, target.cpu, target.error) == (level, level, "")
    assert jb.register_tile(32) == _LEVEL_TILE[level]
    _vectorized_matmul(monkeypatch, level)


def test_v3_build_carries_no_avx512(monkeypatch, tmp_path):
    """On a v4 host a v3 build must contain no zmm register, while the v4
    build of the same module does (which shows the check can see AVX-512)."""
    host = _host_x86_level()
    if host is None or _LEVELS.index(host) < _LEVELS.index("x86-64-v3"):
        pytest.skip(f"this host ({host or 'not x86_64'}) cannot run x86-64-v3 code")
    objdump = _objdump()
    if objdump is None:
        pytest.skip("no objdump/llvm-objdump to read the generated object")
    import subprocess

    def zmm_in(level):
        dump = tmp_path / f"{level}.o"
        assert _vectorized_matmul(monkeypatch, level, dump) == 1, "expected a fresh compile"
        assert dump.is_file() and dump.stat().st_size > 0, "no object was written"
        text = subprocess.run([objdump, "-d", str(dump)], capture_output=True,
                              text=True, check=True).stdout
        assert "vfmadd" in text or "vmul" in text, "object holds no vector math"
        return "zmm" in text

    assert not zmm_in("x86-64-v3"), "x86-64-v3 build contains AVX-512 (zmm)"
    if host == "x86-64-v4":
        assert zmm_in("x86-64-v4"), "x86-64-v4 build has no zmm: the check sees nothing"


def test_jit_target_splits_the_compile_cache(monkeypatch):
    monkeypatch.setattr(jb, "_CACHE_ENABLED", True)
    a = _f32(11, 19)
    b = _f32(11, 19)

    def run(target):
        if target is None:
            monkeypatch.delenv("TESSERA_JIT_TARGET", raising=False)
        else:
            monkeypatch.setenv("TESSERA_JIT_TARGET", target)
        c0 = jb.compile_count()
        np.testing.assert_array_equal(jb.jit_add(a, b), a + b)
        return jb.compile_count() - c0

    run(None)
    assert run(None) == 0
    assert run("host") == 1, "an explicit target is a different cache entry"
    host = _host_x86_level()
    if host is not None:
        assert run(host) == 1


@pytest.mark.parametrize("elem", ["f16", "bf16"])
@pytest.mark.parametrize("level", _LEVELS)
def test_low_precision_runs_at_each_supported_level(monkeypatch, level, elem):
    """No named level includes AVX512-BF16, so an explicit level lowers
    f32 -> bf16 to the `__truncsfbf2` libcall; the engine must resolve it
    (Codex review on PR #1110). Same check as
    test_low_precision_attention_runs_through_jit, at each level."""
    host = _host_x86_level()
    if host is None or _LEVELS.index(level) > _LEVELS.index(host):
        pytest.skip(f"this host ({host or 'not x86_64'}) cannot run {level} code")
    monkeypatch.setenv("TESSERA_JIT_TARGET", level)
    rtol, atol = _DTYPE_TOL[elem]
    fn = ts.jit(target="cpu")(_attn)
    a, b, c = _f32(4, 8), _f32(8, 6), _f32(6, 5)
    got, used_jit = _ran_through_jit(fn, *(_as_elem(x, elem) for x in (a, b, c)))
    assert used_jit, f"{level}/{elem}: did not route through the tessera_jit lane"
    np.testing.assert_allclose(np.asarray(got).astype(np.float32),
                               _softmax(a @ b) @ c, rtol=rtol, atol=atol)
