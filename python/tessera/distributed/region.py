"""
Region privilege type annotations.

Region[mode] is a TYPE ANNOTATION, not a runtime wrapper. It participates in
Python's annotation system via __class_getitem__ and lowers to a
`tessera.effect` attribute on Graph IR function arguments.

Valid modes:
    "read"        — read-only; safe to alias and overlap with other reads
    "write"       — exclusive write; conflicts with any other access on same data
    "reduce_sum"  — parallel reduction by sum; safe to overlap across ranks
    "reduce_max"  — parallel reduction by max
    "reduce_min"  — parallel reduction by min

Design note (do not change):
  Region is a type annotation, not a runtime wrapper (Decision #2).

Conflict rule (REGION_PRIVILEGE_CONFLICT, PYTHON_API_SPEC §3):
  Two Region-annotated arguments of one @jit function conflict when they are
  bound to overlapping storage and
    * either one is "write" (``exclusive``: no other region may overlap it), or
    * both are reductions with different ops ("reduce_sum" + "reduce_max":
      the result depends on the order the two reductions are applied).
  "read" + "read", "read" + "reduce_*", and two reductions with the same op
  never conflict. Arguments without a Region annotation declare no privilege
  and do not participate.

  Two parameters are two symbols, so whether they alias is a property of the
  values bound to them. The check therefore runs at the earliest point each
  binding is known:
    * decoration time, for bindings that are already fixed: parameter
      defaults that are the same object or views of one buffer;
    * call time, before any lowering, tracing or launch, for the arguments of
      each call: the same object, or numpy views (incl. DistributedArray local
      storage and ``__array_interface__`` / ``__cuda_array_interface__``
      exporters) whose memory overlaps.
  Overlap that cannot be decided within a bounded amount of work is treated
  as overlap (fail closed). Both raise TesseraPrivilegeError, a subclass of
  TesseraConstraintError.

IR lowering:
  @jit
  def step(W: Region["read"], Y: Region["write"]):
      ...

  lowers to:
    func.func @step(%W: tensor<...> {tessera.effect = "read"},
                    %Y: tensor<...> {tessera.effect = "write"}) { ... }

Usage:
    from tessera.distributed import Region

    @tessera.jit
    def norm(X: Region["read"], Y: Region["write"]):
        Y[:] = ops.layer_norm(X)

    @tessera.jit
    def grad_step(X: Region["read"], G: Region["reduce_sum"]):
        G += ops.gemm(X, X.T)
"""

from __future__ import annotations

import inspect
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..compiler.constraints import TesseraConstraintError

#: Stable diagnostic code (registered in ``compiler/diagnostic_codes.py``).
REGION_PRIVILEGE_CONFLICT = "REGION_PRIVILEGE_CONFLICT"


# Valid privilege modes and their properties
_VALID_MODES: dict[str, dict[str, Any]] = {
    "read":       {"exclusive": False, "reduces": False, "op": None},
    "write":      {"exclusive": True,  "reduces": False, "op": None},
    "reduce_sum": {"exclusive": False, "reduces": True,  "op": "sum"},
    "reduce_max": {"exclusive": False, "reduces": True,  "op": "max"},
    "reduce_min": {"exclusive": False, "reduces": True,  "op": "min"},
}


class RegionType:
    """
    Concrete region privilege annotation object.

    Created via Region["mode"] — do not instantiate directly.

    Attributes:
        mode       : str  — the privilege mode ("read", "write", etc.)
        exclusive  : bool — True if this mode forbids aliasing
        reduces    : bool — True if this mode participates in a reduction
        op         : str | None — reduction op name ("sum", "max", "min") or None
    """

    __slots__ = ("mode", "exclusive", "reduces", "op")

    def __init__(self, mode: str) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown region mode {mode!r}. "
                f"Valid modes: {list(_VALID_MODES)}"
            )
        props = _VALID_MODES[mode]
        self.mode: str = mode
        self.exclusive: bool = props["exclusive"]
        self.reduces: bool = props["reduces"]
        self.op: str | None = props["op"]

    def __repr__(self) -> str:
        return f"Region[{self.mode!r}]"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RegionType) and self.mode == other.mode

    def __hash__(self) -> int:
        return hash(("RegionType", self.mode))

    def to_ir_attr(self) -> str:
        """Return the tessera.effect attribute string for Graph IR emission."""
        return self.mode


class RegionMeta(type):
    """
    Metaclass enabling Region["read"] subscript syntax.

    This makes Region behave like a generic alias without requiring
    actual generic machinery — it is always parameterized by a string.
    """

    _cache: ClassVar[dict[str, RegionType]] = {}

    def __getitem__(cls, mode: str) -> RegionType:
        if mode not in cls._cache:
            cls._cache[mode] = RegionType(mode)
        return cls._cache[mode]

    def __repr__(cls) -> str:
        return "Region"


class Region(metaclass=RegionMeta):
    """
    Privilege annotation for @jit function parameters.

    Usage:
        Region["read"]        — read-only input
        Region["write"]       — exclusive-write output
        Region["reduce_sum"]  — parallel summation (safe across ranks)
        Region["reduce_max"]  — parallel max reduction
        Region["reduce_min"]  — parallel min reduction

    Example:
        @tessera.jit
        def fwd(W: Region["read"], X: Region["read"], Y: Region["write"]):
            Y[:] = ops.gemm(X, W)

    Region is a type annotation, not a runtime wrapper.
    """
    # Instances are never created — all access goes through __getitem__
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Privilege conflict checking
# ─────────────────────────────────────────────────────────────────────────────


class TesseraPrivilegeError(TesseraConstraintError):
    """Two ``Region``-annotated arguments that conflict are bound to
    overlapping storage.

    Subclasses :class:`TesseraConstraintError` (LANGUAGE_SPEC §"Conflict rule"
    names that type), so existing ``except TesseraConstraintError`` handlers
    still catch it.

    Attributes:
        code      : ``"REGION_PRIVILEGE_CONFLICT"``
        params    : the two conflicting parameter names (with ``[i]`` /
                    ``[key]`` suffixes for ``*args`` / ``**kwargs`` elements)
        modes     : their Region modes, in the same order
        phase     : ``"decoration"`` (aliasing defaults) or ``"call"``
        function  : qualified name of the decorated function
    """

    code = REGION_PRIVILEGE_CONFLICT

    def __init__(
        self,
        function: str,
        params: Tuple[str, str],
        modes: Tuple[str, str],
        phase: str,
        reason: str,
    ) -> None:
        self.function = function
        self.params = params
        self.modes = modes
        self.phase = phase
        message = (
            f"{REGION_PRIVILEGE_CONFLICT}: {function}: argument "
            f"{params[0]!r} (Region[{modes[0]!r}]) and argument {params[1]!r} "
            f"(Region[{modes[1]!r}]) are bound to overlapping storage "
            f"({reason}; detected at {phase} time). "
            + _conflict_explanation(modes[0], modes[1])
            + " Pass non-overlapping buffers, or declare one argument and use "
            "it for both roles."
        )
        super().__init__(None, f"{params[0]},{params[1]}", message=message)  # type: ignore[arg-type]


def _conflict_explanation(a: str, b: str) -> str:
    if "write" in (a, b):
        return "Region['write'] is exclusive: no other region may overlap it."
    return (
        "Two reductions with different ops on one buffer depend on the order "
        "they are applied."
    )


def modes_conflict(a: str, b: str) -> bool:
    """True when Region modes ``a`` and ``b`` may not overlap (see module doc)."""
    ra, rb = Region[a], Region[b]
    if ra.exclusive or rb.exclusive:
        return True
    return ra.reduces and rb.reduces and ra.op != rb.op


#: Upper bound on ``np.shares_memory`` work; beyond it overlap is assumed.
_SHARES_MEMORY_MAX_WORK = 1 << 16

_SCALAR_TYPES = (bool, int, float, complex, str, bytes, type(None))


def _host_array(value: Any) -> Optional[Any]:
    """A numpy view of ``value``'s storage without copying, or None."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        return None
    if isinstance(value, np.ndarray):
        return value
    data = getattr(value, "_data", None)  # DistributedArray local storage
    if isinstance(data, np.ndarray):
        return data
    if hasattr(value, "__array_interface__"):
        try:
            return np.asarray(value)
        except Exception:
            return None
    return None


def _device_extent(value: Any) -> Optional[Tuple[int, int]]:
    """``[lo, hi)`` byte range of a ``__cuda_array_interface__`` exporter."""
    iface = getattr(value, "__cuda_array_interface__", None)
    if not isinstance(iface, Mapping):
        return None
    try:
        ptr = int(iface["data"][0])
        shape = tuple(int(d) for d in iface["shape"])
        itemsize = int(str(iface["typestr"])[2:])
        strides = iface.get("strides")
        if any(d == 0 for d in shape):
            return (ptr, ptr)
        if strides is None:
            count = 1
            for d in shape:
                count *= d
            return (ptr, ptr + count * itemsize)
        lo = hi = ptr
        for d, st in zip(shape, strides):
            span = (d - 1) * int(st)
            if span < 0:
                lo += span
            else:
                hi += span
        return (lo, hi + itemsize)
    except Exception:
        return None


def _too_hard_error(np: Any = None) -> "type[BaseException]":
    """``TooHardError`` across the supported NumPy range (``numpy>=1.21``):
    ``np.exceptions`` exists from 1.25; earlier releases expose it top-level.
    ``np`` is injectable for tests."""
    if np is None:
        import numpy

        np = numpy

    exceptions = getattr(np, "exceptions", None)
    error = getattr(exceptions, "TooHardError", None) or getattr(np, "TooHardError", None)
    if isinstance(error, type) and issubclass(error, BaseException):
        return error
    return Exception


def storage_overlap(a: Any, b: Any) -> Optional[str]:
    """Why ``a`` and ``b`` share storage, or None when they provably do not.

    Immutable scalars never overlap (small ints and interned strings are
    shared objects without being shared storage). Objects whose storage
    cannot be inspected are compared by identity only.
    """
    if isinstance(a, _SCALAR_TYPES) or isinstance(b, _SCALAR_TYPES):
        return None
    if a is b:
        return "the same object"
    ha, hb = _host_array(a), _host_array(b)
    if ha is not None and hb is not None:
        import numpy as np

        if ha.size == 0 or hb.size == 0:
            return None
        if not np.may_share_memory(ha, hb):
            return None
        try:
            if np.shares_memory(ha, hb, max_work=_SHARES_MEMORY_MAX_WORK):
                return "views of one buffer whose elements overlap"
            return None
        except _too_hard_error():
            return "views of one buffer whose overlap could not be ruled out"
    ea, eb = _device_extent(a), _device_extent(b)
    if ea is not None and eb is not None:
        if ea[0] < eb[1] and eb[0] < ea[1]:
            return "device buffers whose address ranges overlap"
    return None


class PrivilegeContract:
    """The Region privileges of one function's parameters, ready to check.

    Built once at decoration from the parameter effects the Graph IR front end
    already read off the annotations (``IRArg.effect``), so annotation reading
    has one owner (Decision #30).
    """

    __slots__ = ("function", "signature", "modes", "_active")

    def __init__(self, fn: Any, effects: Mapping[str, Optional[str]]) -> None:
        self.function = getattr(fn, "__qualname__", getattr(fn, "__name__", repr(fn)))
        try:
            self.signature: Optional[inspect.Signature] = inspect.signature(fn)
        except (TypeError, ValueError):
            self.signature = None
        self.modes: Dict[str, str] = {
            name: mode for name, mode in effects.items()
            if isinstance(mode, str) and mode in _VALID_MODES
        }
        # The check is live only if some pair of declared modes could
        # conflict; varargs parameters can conflict with themselves.
        names = list(self.modes)
        varargs = set()
        if self.signature is not None:
            varargs = {
                n for n, p in self.signature.parameters.items()
                if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            }
        self._active = self.signature is not None and (
            any(
                modes_conflict(self.modes[a], self.modes[b])
                for i, a in enumerate(names) for b in names[i + 1:]
            )
            or any(n in varargs and modes_conflict(self.modes[n], self.modes[n]) for n in names)
        )

    @property
    def active(self) -> bool:
        return self._active

    def _participants(self, bound: Mapping[str, Any]) -> List[Tuple[str, str, Any]]:
        assert self.signature is not None
        out: List[Tuple[str, str, Any]] = []
        for name, mode in self.modes.items():
            if name not in bound:
                continue
            param = self.signature.parameters.get(name)
            value = bound[name]
            if param is not None and param.kind is param.VAR_POSITIONAL:
                out.extend((f"{name}[{i}]", mode, v) for i, v in enumerate(value))
            elif param is not None and param.kind is param.VAR_KEYWORD:
                out.extend((f"{name}[{k!r}]", mode, v) for k, v in value.items())
            else:
                out.append((name, mode, value))
        return out

    def _check(self, participants: Sequence[Tuple[str, str, Any]], phase: str) -> None:
        for i, (na, ma, va) in enumerate(participants):
            for nb, mb, vb in participants[i + 1:]:
                if not modes_conflict(ma, mb):
                    continue
                reason = storage_overlap(va, vb)
                if reason is not None:
                    raise TesseraPrivilegeError(
                        self.function, (na, nb), (ma, mb), phase, reason
                    )

    def check_defaults(self) -> None:
        """Decoration-time half: parameter defaults are bound already."""
        if not self._active:
            return
        assert self.signature is not None
        defaults = {
            n: p.default for n, p in self.signature.parameters.items()
            if p.default is not inspect.Parameter.empty
        }
        self._check(self._participants(defaults), "decoration")

    def check_call(self, args: Iterable[Any], kwargs: Mapping[str, Any]) -> None:
        """Call-time half: the arguments of one call, defaults applied."""
        if not self._active:
            return
        assert self.signature is not None
        try:
            bound = self.signature.bind(*args, **kwargs)
        except TypeError:
            # An arity error is reported by the call path itself, with the
            # Python message users expect; it is not a privilege question.
            return
        bound.apply_defaults()
        self._check(self._participants(bound.arguments), "call")
