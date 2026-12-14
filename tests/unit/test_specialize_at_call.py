"""E2E-REAL-6F specialize-at-call: an undeclared signature has no compiled
form before a call.

A ``@jit`` program with an unannotated parameter defers its AST emission. The
only module a read outside a call could get is a second, AST-only lowering
typed over opaque tensors, which no call executes once the trace owns the
program. Such a read now refuses with ``JIT_UNSPECIALIZED_SIGNATURE``;
``specialize`` / ``for_signature`` give the compiled form of one concrete
signature, and reads inside a call are unchanged.
"""
from __future__ import annotations

import numpy as np
import pytest

import tessera as ts
from tessera.compiler.diagnostic_codes import code_lookup as lookup
from tessera.compiler.diagnostics import JitDiagnosticCode
from tessera.compiler.graph_ir import _annotation_to_ir_type
from tessera.compiler.jit import (
    TesseraJitError,
    _undeclared_parameter_reasons,
    _undeclared_parameters,
)

CODE = JitDiagnosticCode.UNSPECIALIZED_SIGNATURE.value


def _mm_relu(x, y):
    return ts.ops.relu(ts.ops.matmul(x, y))


def _mm_relu_declared(x: ts.f32["M", "K"], y: ts.f32["K", "N"]):
    return ts.ops.relu(ts.ops.matmul(x, y))


def _inputs():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((4, 8)).astype(np.float32),
            rng.standard_normal((8, 3)).astype(np.float32))


def _ref(a, b):
    return np.maximum(a @ b, 0.0)


def test_code_is_registered():
    entry = lookup(CODE)
    assert entry is not None and entry.severity == "error"


@pytest.mark.parametrize("read", [
    lambda f: f.graph_ir,
    lambda f: f.compile_bundle,
    lambda f: f.cpu_plan,
    lambda f: f.compile_result,
    lambda f: f.lowering_diagnostics,
    lambda f: f.runtime_artifact(),
    lambda f: f.ir_text(),
])
def test_a_pre_call_read_of_an_undeclared_signature_refuses(read):
    fn = ts.jit(_mm_relu)
    assert fn.ast_emission_pending
    with pytest.raises(TesseraJitError, match=CODE) as info:
        read(fn)
    # The message names the parameters and the remedies.
    assert "'x' (no annotation), 'y' (no annotation)" in str(info.value)
    assert "specialize" in str(info.value)
    # A refusal is not the emission's error: the program still runs.
    a, b = _inputs()
    np.testing.assert_allclose(fn(a, b), _ref(a, b), rtol=1e-5, atol=1e-6)


def test_a_declared_signature_reads_before_a_call():
    fn = ts.jit(_mm_relu_declared)
    assert fn.graph_ir.functions
    assert fn.compile_bundle is not None


def test_a_non_tensor_annotation_declares_a_parameter():
    def mixed(cache: object, start: int, scale: float,
              handle: "!tessera.kv_cache", x):
        return x

    assert _undeclared_parameters(mixed) == ("x",)
    assert _undeclared_parameters(_mm_relu_declared) == ()


def _rank_or_dtype_less(a: ts.Tensor["M", "K"], b: ts.Tensor, c: ts.f32,
                        d: "tensor<*xf32>", e: ts.f32["M", "K"],
                        f: ts.bf16[16, 32], g: "tensor<4x?xf32>", h):
    return a


def test_a_tensor_annotation_without_rank_or_dtype_is_undeclared():
    # The trace needs a rank and a dtype for every tensor argument, so an
    # annotation that gives neither types nothing a call would not supply.
    assert _undeclared_parameter_reasons(_rank_or_dtype_less) == (
        ("a", "no dtype"), ("b", "no rank"), ("c", "no rank"),
        ("d", "no rank"), ("h", "no annotation"))


def _rank_zero(a: ts.f32[()], b: ts.Tensor["fp32"], c: "tensor<f32>",
               d: "tensor<?>"):
    return a


def test_a_rank_zero_tensor_annotation_is_declared():
    # ``()`` is a known rank of zero, not a missing rank: only the unranked
    # ``*`` form leaves the rank to a call. An MLIR rank-0 string parses to
    # its element type; one without a known element type still has no dtype.
    assert _undeclared_parameter_reasons(_rank_zero) == (("d", "no dtype"),)
    ir = _annotation_to_ir_type("tensor<f32>")
    assert (ir.shape, ir.dtype, str(ir)) == ((), "fp32", "tensor<f32>")


def _relu_rank_zero(x: ts.f32[()]):
    return ts.ops.relu(x)


def test_a_rank_zero_signature_reads_before_a_call():
    fn = ts.jit(_relu_rank_zero)
    assert [str(arg.ir_type) for arg in fn.graph_ir.functions[0].args] == ["tensor<f32>"]


def test_a_laid_out_fully_typed_tensor_is_declared():
    laid_out = ts._DtypeAnnotation("fp32", ("M", "K"), layout="row_major")

    def fn(x):
        return x

    fn.__annotations__ = {"x": laid_out}
    assert _undeclared_parameters(fn) == ()


def _mm_relu_dtype_less(x: ts.Tensor["M", "K"], y: ts.Tensor["K", "N"]):
    return ts.ops.relu(ts.ops.matmul(x, y))


def test_a_dtype_less_signature_refuses_a_pre_call_read_and_names_why():
    fn = ts.jit(_mm_relu_dtype_less)
    with pytest.raises(TesseraJitError, match=CODE) as info:
        fn.graph_ir
    assert "'x' (no dtype)" in str(info.value)
    assert "'y' (no dtype)" in str(info.value)


def test_a_dtype_less_signature_specializes_and_executes():
    a, b = _inputs()
    fn = ts.jit(_mm_relu_dtype_less)
    spec = fn.specialize(a, b)
    args = spec.graph_ir.functions[0].args
    assert [str(arg.ir_type) for arg in args] == ["tensor<4x8xf32>", "tensor<8x3xf32>"]
    np.testing.assert_allclose(spec(a, b), _ref(a, b), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(fn(a, b), _ref(a, b), rtol=1e-5, atol=1e-6)
    assert fn.graph_ir.functions  # a read after the traced call answers


def test_specialize_compiles_the_signature_and_executes_it():
    fn = ts.jit(_mm_relu)
    a, b = _inputs()
    spec = fn.specialize(a, b)
    function = spec.graph_ir.functions[0]
    # The trace names the arguments after the source parameters.
    assert [arg.name for arg in function.args] == ["x", "y"]
    assert [str(arg.ir_type) for arg in function.args] == [
        "tensor<4x8xf32>", "tensor<8x3xf32>"]
    assert spec.graph_ir.module_attrs.get("tessera.frontend.authority") == '"tracer"'
    assert spec.compile_bundle is not None and spec.cpu_plan is not None
    np.testing.assert_allclose(spec(a, b), _ref(a, b), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(spec(x=a, y=b), _ref(a, b), rtol=1e-5, atol=1e-6)
    # Specializing builds no AST module on the parent.
    assert fn.ast_emission_pending


def test_specialize_is_cached_per_signature():
    fn = ts.jit(_mm_relu)
    a, b = _inputs()
    assert fn.specialize(a, b) is fn.specialize(a, b)
    other = fn.specialize(a[:2], b)
    assert other is not fn.specialize(a, b)
    assert str(other.graph_ir.functions[0].args[0].ir_type) == "tensor<2x8xf32>"


def test_for_signature_keeps_a_declared_program_unchanged():
    a, b = _inputs()
    declared = ts.jit(_mm_relu_declared)
    assert declared.for_signature(a, b) is declared
    undeclared = ts.jit(_mm_relu)
    assert undeclared.for_signature(a, b) is undeclared.specialize(a, b)


def test_a_read_after_a_traced_call_uses_the_trace():
    fn = ts.jit(_mm_relu)
    a, b = _inputs()
    fn(a, b)
    assert fn.frontend_authority == "tracer"
    assert fn.graph_ir.module_attrs.get("tessera.frontend.authority") == '"tracer"'


def test_one_programs_call_does_not_license_anothers_pre_call_read():
    other = ts.jit(_mm_relu)

    def reads_other(x, y):
        # Touches another program's compiled form from inside this one.
        _ = other.graph_ir
        return x

    outer = ts.jit(reads_other)
    a, b = _inputs()
    with pytest.raises(TesseraJitError, match=CODE):
        outer(a, b)


def test_specialize_refuses_a_differentiation_request():
    fn = ts.jit(autodiff="reverse")(_mm_relu)
    a, b = _inputs()
    with pytest.raises(TesseraJitError, match="differentiation request"):
        fn.specialize(a, b)


def test_a_read_after_a_traced_call_describes_that_call():
    fn = ts.jit(_mm_relu)
    a, b = _inputs()
    fn(a, b)
    # Fields the traced call never set answer from its specialization.
    diagnostics = fn.lowering_diagnostics
    assert diagnostics == fn.specialize(a, b).lowering_diagnostics
    assert fn.explain_lowering()
    # ...without building the AST module or rewriting the decoration's plan.
    assert fn.ast_emission_pending


def test_a_later_call_of_another_shape_runs_its_own_program():
    fn = ts.jit(_mm_relu)
    a, b = _inputs()
    fn(a, b)
    _ = fn.compile_bundle  # answered from the (4, 8) x (8, 3) specialization
    small_a, small_b = a[:2, :5].copy(), b[:5, :].copy()
    np.testing.assert_allclose(fn(small_a, small_b), _ref(small_a, small_b),
                               rtol=1e-5, atol=1e-6)
    assert str(fn.graph_ir.functions[0].args[0].ir_type) == "tensor<2x5xf32>"


def _scaled_relu(x):
    # ``Tracer * float`` is outside the tracer's vocabulary: a call runs the
    # decoration's AST candidate for this body.
    return ts.ops.relu(x) * 2.0


def test_for_signature_answers_with_what_a_call_runs_when_the_trace_declines():
    fn = ts.jit(_scaled_relu)
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    with pytest.raises(TesseraJitError, match="tracer frontend failed"):
        fn.specialize(x)
    compiled = fn.for_signature(x)
    assert compiled is fn and not fn.ast_emission_pending
    assert fn.graph_ir.functions


def test_an_unresolvable_string_annotation_declares_nothing():
    def local_type(x: "NoSuchType", y: "int"):  # noqa: F821
        return x

    assert _undeclared_parameters(local_type) == ("x",)


def _host_call_dropped(x):
    y = ts.ops.relu(x)
    np.random.seed(0)
    return y


def test_specialize_refuses_a_body_with_unresolved_calls():
    # The host call touches no traced value, so a trace would drop it (or,
    # had it chosen an attribute, freeze its result).
    fn = ts.jit(_host_call_dropped)
    x = np.ones((3, 4), np.float32)
    with pytest.raises(TesseraJitError, match="tracer frontend failed: .*effect top"):
        fn.specialize(x)
    # for_signature answers with what a call runs: the decoration's candidate.
    assert fn.for_signature(x) is fn
    assert fn.frontend_authority != "tracer"
