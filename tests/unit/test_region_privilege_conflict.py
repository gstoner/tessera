"""REGION_PRIVILEGE_CONFLICT: conflicting ``Region`` privileges on overlapping
storage raise ``TesseraPrivilegeError`` (PYTHON_API_SPEC §3).

Until 2026-12-09 the error was documented but undefined, and
``def f(A: Region['write'], B: Region['write'])`` called as ``f(x, x)`` ran.

Two parameters are two symbols, so aliasing is a property of what is bound to
them: defaults are checked at decoration, call arguments at call time before
any lowering. These tests cover both phases, every mode pair the rule names,
and the overlap kinds (identity, numpy views, interface exporters).
"""

# No ``from __future__ import annotations``: ``_make`` builds annotations
# from closure variables, which a stringified annotation cannot resolve.
import itertools

import numpy as np
import pytest

import tessera as ts
from tessera import Region
from tessera.compiler.constraints import TesseraConstraintError
from tessera.compiler.diagnostic_codes import REGISTERED_CODES
from tessera.distributed.region import (
    REGION_PRIVILEGE_CONFLICT,
    PrivilegeContract,
    TesseraPrivilegeError,
    modes_conflict,
    storage_overlap,
)

MODES = ("read", "write", "reduce_sum", "reduce_max", "reduce_min")


def _expected_conflict(a: str, b: str) -> bool:
    if "write" in (a, b):
        return True
    if a.startswith("reduce_") and b.startswith("reduce_"):
        return a != b
    return False


# ── the rule itself ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("a,b", list(itertools.product(MODES, MODES)))
def test_mode_conflict_table(a: str, b: str) -> None:
    assert modes_conflict(a, b) is _expected_conflict(a, b)
    assert modes_conflict(a, b) is modes_conflict(b, a)


def test_error_is_exported_and_is_a_constraint_error() -> None:
    assert ts.TesseraPrivilegeError is TesseraPrivilegeError
    assert ts.distributed.TesseraPrivilegeError is TesseraPrivilegeError
    assert issubclass(TesseraPrivilegeError, TesseraConstraintError)
    assert TesseraPrivilegeError.code == REGION_PRIVILEGE_CONFLICT


def test_diagnostic_code_is_registered() -> None:
    entry = [c for c in REGISTERED_CODES if c.code == REGION_PRIVILEGE_CONFLICT]
    assert len(entry) == 1
    assert entry[0].language == "python"
    assert entry[0].status == "implemented"
    assert entry[0].pass_origin == "tessera.distributed.region"


# ── call time, through @jit ─────────────────────────────────────────────────


def _make(a: str, b: str):
    @ts.jit
    def f(A: Region[a], B: Region[b]):  # type: ignore[valid-type]
        return A

    return f


@pytest.mark.parametrize("a,b", list(itertools.product(MODES, MODES)))
def test_same_array_for_both_arguments(a: str, b: str) -> None:
    f = _make(a, b)
    x = np.arange(8, dtype=np.float32)
    if _expected_conflict(a, b):
        with pytest.raises(TesseraPrivilegeError, match=REGION_PRIVILEGE_CONFLICT) as info:
            f(x, x)
        assert info.value.params == ("A", "B")
        assert info.value.modes == (a, b)
        assert info.value.phase == "call"
    else:
        f(x, x)


@pytest.mark.parametrize("a,b", list(itertools.product(MODES, MODES)))
def test_distinct_arrays_never_conflict(a: str, b: str) -> None:
    f = _make(a, b)
    f(np.zeros(8, np.float32), np.zeros(8, np.float32))


def test_the_motivating_case() -> None:
    @ts.jit
    def f(A: Region["write"], B: Region["write"]):
        return A

    x = np.ones((4, 4), np.float32)
    f(x, np.ones((4, 4), np.float32))
    with pytest.raises(TesseraPrivilegeError):
        f(x, x)
    with pytest.raises(TesseraPrivilegeError):
        f(A=x, B=x)
    with pytest.raises(TesseraConstraintError):  # LANGUAGE_SPEC's named type
        f(x, B=x)


def test_read_read_and_reduce_read_are_allowed() -> None:
    @ts.jit
    def rr(X: Region["read"], Y: Region["read"]):
        return X

    @ts.jit
    def rs(X: Region["read"], G: Region["reduce_sum"]):
        return X

    x = np.ones(4, np.float32)
    np.testing.assert_array_equal(rr(x, x), x)
    np.testing.assert_array_equal(rs(x, x), x)


def test_overlapping_views_conflict_disjoint_views_do_not() -> None:
    f = _make("write", "read")
    base = np.arange(16, dtype=np.float32)
    with pytest.raises(TesseraPrivilegeError, match="overlap"):
        f(base[:10], base[5:])
    f(base[:8], base[8:])            # adjacent halves
    f(base[0::2], base[1::2])        # interleaved, bounds overlap, elements do not
    with pytest.raises(TesseraPrivilegeError):
        f(base.reshape(4, 4), base)  # a reshape view is the same memory


def test_unannotated_arguments_do_not_participate() -> None:
    @ts.jit
    def f(A: Region["write"], B):
        return A

    x = np.ones(4, np.float32)
    f(x, x)


def test_scalars_are_not_storage() -> None:
    contract = PrivilegeContract(lambda A, B: A, {"A": "write", "B": "write"})
    contract.check_call((1, 1), {})          # small ints are shared objects
    contract.check_call(("s", "s"), {})


def test_default_fills_a_call_argument() -> None:
    shared = np.ones(4, np.float32)

    def body(A, B=shared):
        return A

    contract = PrivilegeContract(body, {"A": "write", "B": "read"})
    contract.check_defaults()                # only one default: no pair yet
    contract.check_call((np.ones(4, np.float32),), {})
    with pytest.raises(TesseraPrivilegeError) as info:
        contract.check_call((shared,), {})
    assert info.value.phase == "call"


# ── decoration time ─────────────────────────────────────────────────────────


def test_aliasing_defaults_are_rejected_at_decoration() -> None:
    shared = np.zeros(4, np.float32)
    with pytest.raises(TesseraPrivilegeError) as info:

        @ts.jit
        def f(A: Region["write"] = shared, B: Region["reduce_sum"] = shared):
            return A

    assert info.value.phase == "decoration"
    assert info.value.params == ("A", "B")


def test_aliasing_defaults_with_compatible_modes_decorate() -> None:
    shared = np.zeros(4, np.float32)

    @ts.jit
    def f(A: Region["read"] = shared, B: Region["reduce_sum"] = shared):
        return A

    np.testing.assert_array_equal(f(), shared)


def test_no_annotations_is_inactive() -> None:
    contract = PrivilegeContract(lambda A, B: A, {"A": None, "B": None})
    assert not contract.active
    contract = PrivilegeContract(lambda A, B: A, {"A": "read", "B": "reduce_sum"})
    assert not contract.active


# ── *args / **kwargs elements ───────────────────────────────────────────────


def test_varargs_elements_are_checked_against_each_other() -> None:
    def body(*xs):
        return xs

    contract = PrivilegeContract(body, {"xs": "write"})
    assert contract.active
    a, b = np.ones(2), np.ones(2)
    contract.check_call((a, b), {})
    with pytest.raises(TesseraPrivilegeError) as info:
        contract.check_call((a, b, a), {})
    assert info.value.params == ("xs[0]", "xs[2]")


def test_kwargs_elements_are_checked() -> None:
    def body(**kw):
        return kw

    contract = PrivilegeContract(body, {"kw": "reduce_max"})
    assert not contract.active               # same op reductions never conflict
    contract = PrivilegeContract(body, {"kw": "write"})
    a = np.ones(2)
    with pytest.raises(TesseraPrivilegeError):
        contract.check_call((), {"p": a, "q": a})


# ── storage_overlap kinds ───────────────────────────────────────────────────


class _HostExporter:
    def __init__(self, array: np.ndarray) -> None:
        self._keep = array
        self.__array_interface__ = array.__array_interface__


class _DeviceExporter:
    def __init__(self, ptr: int, shape, typestr: str = "<f4", strides=None) -> None:
        self.__cuda_array_interface__ = {
            "data": (ptr, False), "shape": shape, "typestr": typestr,
            "strides": strides, "version": 3,
        }


def test_array_interface_exporters_are_inspected() -> None:
    base = np.arange(8, dtype=np.float32)
    assert storage_overlap(_HostExporter(base[:4]), base[2:]) is not None
    assert storage_overlap(_HostExporter(base[:4]), base[4:]) is None


def test_distributed_array_local_storage_is_inspected() -> None:
    D = ts.domain.Rect((4, 4))
    X = ts.array.from_domain(D, dtype="fp32", distribution=ts.dist.Replicated())
    assert storage_overlap(X, X._data) is not None
    assert storage_overlap(X, np.zeros((4, 4), np.float32)) is None


def test_device_exporters_compare_address_ranges() -> None:
    a = _DeviceExporter(0x1000, (16,))                  # [0x1000, 0x1040)
    assert storage_overlap(a, _DeviceExporter(0x1020, (16,))) is not None
    assert storage_overlap(a, _DeviceExporter(0x1040, (16,))) is None
    # Negative stride: extent runs below the base pointer.
    rev = _DeviceExporter(0x1100, (16,), strides=(-4,))  # [0x10c4, 0x1104)
    assert storage_overlap(rev, _DeviceExporter(0x10c0, (2,))) is not None
    assert storage_overlap(rev, _DeviceExporter(0x1000, (16,))) is None


def test_empty_arrays_never_overlap() -> None:
    base = np.arange(4, dtype=np.float32)
    assert storage_overlap(base[2:2], base) is None


def test_non_region_mode_attributes_are_ignored() -> None:
    # IRArg.effect is read off any annotation with a ``.mode`` attribute.
    contract = PrivilegeContract(
        lambda A, B: A, {"A": {"not": "hashable"}, "B": "rw"}  # type: ignore[dict-item]
    )
    assert not contract.active


def test_undecidable_overlap_fails_closed(monkeypatch) -> None:
    import tessera.distributed.region as region

    base = np.arange(64, dtype=np.float32)
    error = region._too_hard_error()
    assert issubclass(error, Exception)

    def too_hard(*_a, **_k):
        raise error("exceeded max_work")

    monkeypatch.setattr(np, "shares_memory", too_hard)
    assert "could not be ruled out" in storage_overlap(base[0::2], base[1::2])


def test_too_hard_error_resolves_without_np_exceptions() -> None:
    import tessera.distributed.region as region

    import types

    sentinel = type("TooHardError", (RuntimeError,), {})
    numpy_1_21 = types.SimpleNamespace(TooHardError=sentinel)  # no ``exceptions``
    assert region._too_hard_error(numpy_1_21) is sentinel
    numpy_2 = types.SimpleNamespace(exceptions=types.SimpleNamespace(TooHardError=sentinel))
    assert region._too_hard_error(numpy_2) is sentinel


def test_native_hvp_enforces_privileges() -> None:
    @ts.jit(target="cpu", autodiff="reverse")
    def f(A: Region["write"], B: Region["read"]):
        return ts.ops.mul(A, B)

    x = np.ones(4, np.float32)
    with pytest.raises(TesseraPrivilegeError):
        f.native_hvp(x, x, tangents=(x,), out_cotangents=np.ones(4, np.float32))
