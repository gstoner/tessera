"""A zero-function AST candidate module must not crash ``JitFn.__call__``.

``_jit_emit_graph_ir`` has two non-emitting paths that hand ``JitFn`` an empty
``GraphIRModule()``: the ``apple_gpu`` emission-failure trace-defer and the
``auto_batch`` skip. ``_establish_tracer_authority`` read
``legacy.functions[0].body`` unguarded, so either one turned an ordinary call
into a bare ``IndexError: list index out of range`` -- an unhandled interpreter
error escaping the compiler's front door.

The reachable producer is an unlowerable intermediate statement. ``_OpExtractor``
drops a statement it cannot emit (``visit_Assign`` falls through to
``generic_visit`` when ``_emit_expr`` returns ``None``), which leaves a later op
referencing a dangling operand; the function then fails verification with
``GRAPH_IR_UNDEFINED_OPERAND``. ``apple_gpu`` defers to the tracer and keeps
an empty module once that module is built; every target whose capability
admits each op the body calls -- ``cpu``, the native targets and, since
2026-11-12, ``apple_cpu`` and an ``apple_gpu`` body with no reader of the
module at decoration -- defers the AST emission itself (E2E-REAL-6F), so the
error is raised by the first call that needs the AST plan, and a tensor call
the tracer captures never builds it.

What is pinned here, per target:

* No target ever surfaces a raw ``IndexError`` (the regression).
* ``cpu``, ``apple_cpu``, ``rocm`` and ``x86`` raise ``TesseraJitError``
  from a call that needs the AST plan, and ``cpu`` runs a tensor call through
  the tracer.
* ``apple_gpu`` decorates and routes to the tracer. The tracer runs the body,
  so a construct the AST front end could not lower may well execute correctly
  there -- and when it cannot, the failure is a stable Tessera diagnostic
  naming the construct, never a raw Python exception (Decision #21).
* The Python call ABI survives the empty module. ``arg_names`` and
  ``_constraint_ir_args`` come from the signature rather than defaulting to
  empty, so keyword calls still bind and constraints are still re-checked.
* The two explicit differential gates materialize the AST oracle rather than
  rejecting the empty module, so they return a real verdict on the candidate.

Only the test that executes a kernel needs a Metal device; the error paths all
raise inside symbolic tracing, before any dispatch.
"""

import numpy as np
import pytest

import tessera as ts
from tessera import ops
from tessera.compiler.diagnostics import JitDiagnosticCode
from tessera.compiler.jit import TesseraJitError, _concrete_signature
from tessera.compiler.trace import TesseraTraceError

gpu = pytest.mark.hardware_apple_gpu

# Targets that depend on the AST Graph IR. Each defers the emission to the
# first reader of the AST plan when its capability admits the body's ops.
_IR_DEPENDENT_TARGETS = [None, "apple_cpu", "rocm"]
_DEFERRED_TARGETS = [None, "cpu", "apple_cpu", "rocm", "x86"]


def _not_a_graph_op(v):
    """A plain Python callable -- not a registered Graph operation."""
    return v


def _decorate(target, fn):
    return ts.jit(fn) if target is None else ts.jit(target=target)(fn)


def _unlowerable_intermediate(x):
    y = _not_a_graph_op(x)   # dropped by _OpExtractor -> %y is never defined
    return ops.relu(y)       # -> dangling operand -> function fails verify


# The same body, for the tests that inspect the AST candidate module before
# any call. A signature without a rank and dtype has no compiled form outside a
# call (JIT_UNSPECIALIZED_SIGNATURE), and a typed one is traced at decoration
# and never builds the candidate, so these tests read it as a call does: under
# ``_concrete_signature``, the context ``__call__`` holds.
def _unlowerable_intermediate_declared(x: ts.Tensor["N"]):
    y = _not_a_graph_op(x)
    return ops.relu(y)


# --- the regression ---------------------------------------------------------- #

def test_apple_gpu_candidate_module_has_zero_functions():
    """The state that used to crash is reachable, and is what we think it is."""
    fn = _decorate("apple_gpu", _unlowerable_intermediate_declared)
    with _concrete_signature(fn):
        assert fn._legacy_graph_ir is not None
        assert fn._legacy_graph_ir.functions == []
        assert fn._needs_trace is True


def test_zero_function_candidate_does_not_raise_indexerror():
    """``_establish_tracer_authority`` survives an empty candidate module.

    Called directly so the assertion is about the guard itself and does not
    depend on whether the tracer can then execute the body (or on a device).
    """
    fn = _decorate("apple_gpu", _unlowerable_intermediate_declared)
    # The deferred decoration builds the empty candidate on first read.
    with _concrete_signature(fn):
        assert fn._legacy_graph_ir.functions == []
        fn._establish_tracer_authority((np.zeros(3, np.float32),), {})
    # The decoration-time effect stands in for the body we could not read, and
    # routing records that the AST candidate was not superseded.
    assert fn.frontend_authority.startswith("legacy_candidate")


@pytest.mark.parametrize("target", _DEFERRED_TARGETS)
def test_deferred_targets_raise_the_same_error_where_the_ast_is_needed(target):
    fn = _decorate(target, _unlowerable_intermediate)
    assert fn.ast_emission_pending
    # A non-tensor signature is a legacy candidate: it needs the AST plan.
    for _ in range(2):  # every reader gets the error, not a half-built JitFn
        with pytest.raises(TesseraJitError) as excinfo:
            fn([1.0, -2.0, 4.0])
        assert "GRAPH_IR_UNDEFINED_OPERAND" in str(excinfo.value)


def test_a_deferred_tensor_call_runs_the_traced_program():
    fn = _decorate(None, _unlowerable_intermediate)
    x = np.array([1.0, -2.0, 4.0], np.float32)
    np.testing.assert_array_equal(fn(x), np.maximum(x, 0.0))
    assert fn.executed_plan_frontend == "tracer"
    assert fn.ast_emission_pending


@pytest.mark.parametrize("target", _IR_DEPENDENT_TARGETS + ["apple_gpu"])
def test_no_target_leaks_an_indexerror(target):
    """The end-to-end shape of the fix, decoration through call, per target."""
    try:
        fn = _decorate(target, _unlowerable_intermediate)
        fn(np.array([1.0, -2.0, 4.0], np.float32))
    except (TesseraJitError, TesseraTraceError):
        pass          # a stable Tessera diagnostic is the acceptable failure
    except IndexError as exc:                                # pragma: no cover
        pytest.fail(f"{target!r} leaked a raw IndexError: {exc}")


# --- Decision #21: the apple_gpu tracer lane reports, never crashes ---------- #

def test_tracer_failure_is_a_tessera_diagnostic_naming_the_construct():
    """A body the tracer cannot run raises a coded Tessera error, not
    ``AttributeError``, and quotes why the AST lane deferred."""

    def uses_an_unmodelled_tracer_method(x):
        y = _not_a_graph_op(x)      # unlowerable -> AST defers to the tracer
        if y.sum() > 0:             # Tracer models no `.sum()` -> AttributeError
            return ops.relu(y)
        return y

    fn = _decorate("apple_gpu", uses_an_unmodelled_tracer_method)
    with pytest.raises(TesseraJitError) as excinfo:
        fn(np.array([1.0, -2.0, 4.0], np.float32))
    message = str(excinfo.value)
    assert JitDiagnosticCode.APPLE_GPU_TRACE_FAILED.value in message
    # The construct the AST front end could not lower is named, not just the
    # dangling operand its removal left behind.
    assert "PY_FRONTEND_UNSUPPORTED" in message
    assert "not a registered Graph operation" in message
    # The underlying interpreter error is preserved, not swallowed.
    assert isinstance(excinfo.value.__cause__, AttributeError)


def test_trace_error_is_not_rewrapped():
    """``TesseraTraceError`` already names the construct and the remedy; the
    Decision #21 lift must not bury it behind a second layer."""

    @ts.jit(target="apple_gpu")
    def raw_if_on_traced_value(flag, x):
        if flag:
            return ops.silu(x)
        return ops.relu(x)

    with pytest.raises(TesseraTraceError, match="cannot branch on a traced"):
        raw_if_on_traced_value(
            np.array([1.0], np.float32), np.ones((1, 8), np.float32))


@gpu
def test_apple_gpu_tracer_executes_the_unlowerable_body_correctly():
    """The tracer RUNS the body, so a call the AST front end could not lower is
    not itself an error -- it computes the right answer."""
    fn = _decorate("apple_gpu", _unlowerable_intermediate)
    x = np.array([1.0, -2.0, 4.0], np.float32)
    np.testing.assert_allclose(fn(x), np.maximum(x, 0.0), rtol=1e-6, atol=1e-6)


# --- the call ABI survives an empty candidate module ------------------------ #

def test_call_abi_is_recovered_from_the_signature():
    """``arg_names`` is how keyword arguments are ordered and how constraints
    are re-checked; defaulting it to empty broke both silently."""
    deferred = _decorate("apple_gpu", _unlowerable_intermediate)
    ordinary = _decorate("apple_gpu", lambda x: ops.relu(x))
    assert deferred.arg_names == ["x"]
    assert deferred.arg_names == ordinary.arg_names
    assert len(deferred._constraint_ir_args) == 1


@gpu
def test_keyword_call_binds_on_a_trace_deferred_function():
    """The empty ABI made ``run_jit_traced`` collect zero arrays from a
    keyword call, so the body was invoked with no arguments at all."""
    fn = _decorate("apple_gpu", _unlowerable_intermediate)
    x = np.array([1.0, -2.0, 4.0], np.float32)
    np.testing.assert_allclose(
        fn(x=x), np.maximum(x, 0.0), rtol=1e-6, atol=1e-6)


# --- the explicit differential gates ----------------------------------------- #

def test_differential_gate_materializes_the_oracle_and_reports_a_verdict():
    """The gates read the AST candidate through ``_ensure_legacy_graph_ir``.
    An empty module is 'not materialized', not 'nothing to compare': rebuild
    it, then report what the comparison actually found.

    Here the AST front end really did drop a statement, so the honest verdict
    is a MISMATCH -- which must surface as a refusal to certify, never as a
    certificate and never as an ``IndexError``.
    """
    fn = _decorate("apple_gpu", _unlowerable_intermediate_declared)
    with _concrete_signature(fn):
        assert fn._legacy_graph_ir.functions == []
    with pytest.raises(TesseraJitError, match="lacks differential parity"):
        fn.frontend_differential(np.array([1.0, -2.0, 4.0], np.float32))
    # The oracle was materialized on demand, exactly as for a tracer-authored
    # module whose candidate was never stored.
    with _concrete_signature(fn):
        assert len(fn._legacy_graph_ir.functions) == 1


def test_nonreexecuting_gate_materializes_the_oracle_and_reports_a_verdict():
    fn = _decorate("apple_gpu", _unlowerable_intermediate)
    with pytest.raises(TesseraJitError, match="lacks structural parity"):
        fn._frontend_nonreexecuting_certificate(
            (np.array([1.0, -2.0, 4.0], np.float32),), {},
            graph_consumers=("tessera.relu",))


def test_differential_gate_still_certifies_a_lowerable_function():
    """The recovery must not weaken the gate: a body both front ends agree on
    still produces a certificate that validates."""

    def lowerable(x):
        return ops.relu(x)

    fn = _decorate("apple_gpu", lowerable)
    certificate = fn.frontend_differential(np.array([1.0, -2.0, 4.0], np.float32))
    certificate.validate()
    contract = dict(certificate.contract)
    assert contract["structural_match"] and contract["numerical_match"]


# --- the second producer of an empty module ---------------------------------- #

def test_auto_batch_skip_is_the_other_empty_module_producer():
    """``auto_batch`` skips emission on purpose, so it reaches ``JitFn`` with
    the same empty module -- and must get the same intact call ABI. Unlike the
    trace-defer, nothing failed here, so this path had no diagnostic to hint
    that the ABI had quietly gone missing.
    """

    @ts.jit(target="apple_gpu", auto_batch=True)
    def batched(x):
        return ops.relu(x)

    assert batched._legacy_graph_ir.functions == []
    assert batched.arg_names == ["x"]
    assert len(batched._constraint_ir_args) == 1
    batched._establish_tracer_authority((np.zeros(3, np.float32),), {})


@gpu
def test_auto_batch_keyword_call_binds():
    @ts.jit(target="apple_gpu", auto_batch=True)
    def batched(x):
        return ops.relu(x)

    x = np.array([1.0, -2.0, 4.0], np.float32)
    np.testing.assert_allclose(
        batched(x=x), np.maximum(x, 0.0), rtol=1e-6, atol=1e-6)


def test_call_time_constraints_are_re_checked_on_a_trace_deferred_function():
    """Decision #4's call-time solver reads ``_constraint_ir_args``. An empty
    tuple made it return immediately, so a symbolic-dim violation on a
    trace-deferred function was never checked -- it fell through to whatever
    the tracer happened to say about the shapes downstream, if anything.
    """
    from tessera.compiler.constraints import TesseraConstraintError

    MK = ts.Tensor["M", "K"]
    KN = ts.Tensor["K", "N"]

    @ts.jit(target="apple_gpu")
    def deferred(a: MK, b: KN):
        y = _not_a_graph_op(a)
        return ops.matmul(y, b)

    with _concrete_signature(deferred):
        assert deferred._legacy_graph_ir.functions == []
        assert [arg.dim_names for arg in deferred._constraint_ir_args] == [
            ("M", "K"), ("K", "N")]
    with pytest.raises(TesseraConstraintError, match="Inconsistent binding for dim 'K'"):
        deferred(np.ones((4, 8), np.float32), np.ones((16, 4), np.float32))


def test_authority_probe_does_not_trace_when_there_is_nothing_to_supersede():
    """``_establish_tracer_authority`` must not run the tracer on an empty
    module -- guarding the index alone is not enough.

    ``_trace_frontend_capture`` traces by RUNNING the body. On the auto_batch
    route that is a second GPU execution of the decode chain before the real
    call, which aborted inside MPSGraph rather than failing. There is also
    nothing to decide: the probe exists to let the tracer supersede an emitted
    module, and there is no emitted function here.
    """
    calls = []

    @ts.jit(target="apple_gpu", auto_batch=True)
    def batched(x):
        return ops.relu(x)

    original = type(batched)._trace_frontend_capture

    def counting(self, *args, **kwargs):                     # pragma: no cover
        calls.append(1)
        return original(self, *args, **kwargs)

    type(batched)._trace_frontend_capture = counting
    try:
        batched._establish_tracer_authority((np.zeros(3, np.float32),), {})
    finally:
        type(batched)._trace_frontend_capture = original

    assert calls == [], "the authority probe traced an empty-module function"
    assert batched.frontend_authority == "legacy_candidate_no_emitted_function"


class TestRecoveredABIPreservesPythonCallSemantics:
    """Codex review on PR #591 (P2), confirmed and fixed here.

    Recovering the call ABI made keyword calls work, but `run_jit_traced`
    rebuilds the tracer's positional inputs by matching keyword NAMES against
    that ABI — so a keyword matching no parameter was simply never appended and
    the trace silently ran against the parameter's default. Measured before the
    fix: `f(x=X, bogus=9)` on `def f(x, iters=2)` returned `[4, 8, 16]`, the
    `iters=2` answer, where plain Python raises `TypeError`.

    That is a regression this PR introduced, not a pre-existing one: on `main`
    the same call raised `TypeError: f() missing 1 required positional argument`
    — the right outcome for the wrong reason, because the empty ABI dropped
    every keyword. Trading a spurious error for a silently wrong number is not
    an improvement, so the binding is now validated against the real signature.
    """

    @staticmethod
    def _fn():
        import tessera
        from tessera import control, ops

        @tessera.jit(target="apple_gpu")
        def f(x, iters=2):
            def body(i, carry):
                return ops.add(carry, carry)

            return control.fori_loop(0, iters, body, x)

        return f

    @pytest.mark.hardware_apple_gpu
    def test_valid_positional_and_keyword_calls_still_run(self):
        """Hardware-gated: this one actually EXECUTES the `fori_loop`, so it
        needs a real Apple control-flow lane. The invalid-call tests below are
        not gated — binding is rejected before execution, so they carry the
        regression protection on every host, which is where it matters."""
        f = self._fn()
        x = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        np.testing.assert_allclose(np.asarray(f(x)), x * 4.0)
        np.testing.assert_allclose(np.asarray(f(x=x)), x * 4.0)

    @pytest.mark.parametrize(
        "call,expected",
        [
            (lambda f, x: f(x=x, bogus=9), "unexpected keyword argument"),
            (lambda f, x: f(x=x, iterss=3), "unexpected keyword argument"),
            (lambda f, x: f(x, x=x), "multiple values"),
            (lambda f, x: f(), "missing a required argument"),
        ],
    )
    def test_invalid_calls_raise_typeerror_like_python(self, call, expected):
        f = self._fn()
        x = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        # A plain TypeError, so existing `except TypeError` handling is unchanged.
        with pytest.raises(TypeError, match=expected):
            call(f, x)

    def test_binding_error_is_not_reported_as_a_tracer_failure(self):
        """A misspelled keyword is a caller error. Reporting it as
        JIT_APPLE_GPU_TRACE_FAILED would name the wrong culprit, so the
        diagnostic wrapper must let it through unwrapped."""
        f = self._fn()
        x = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        with pytest.raises(TypeError) as excinfo:
            f(x=x, bogus=9)
        assert "JIT_APPLE_GPU_TRACE_FAILED" not in str(excinfo.value)

    def test_unintrospectable_callable_is_not_newly_rejected(self):
        """Fail-soft on introspection: a signature that cannot be read leaves
        the call exactly as permissive as before, rather than newly erroring."""
        from tessera.compiler.trace import _reject_invalid_call_binding

        # A C builtin with no introspectable signature.
        _reject_invalid_call_binding(len, ([1, 2],), {})
        # A *args/**kwargs wrapper accepts anything, as Python would.
        _reject_invalid_call_binding(lambda *a, **k: None, (1,), {"anything": 2})
