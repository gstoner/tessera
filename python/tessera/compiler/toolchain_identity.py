"""Toolchain and delegate identity for measurement caches (Decision #11).

Decision #11 (amended 2026-08-30): an autotune cache entry is a *measurement*,
and a measurement is only valid for the code that produced it. A key built from
``{op, shape, dtype, arch, layout, numeric_policy, movement}`` alone survives a
CUDA/ROCm toolkit upgrade, an LLVM bump, or a rebuilt delegate library, and
then returns a number that no longer describes anything that can run. This
module is the one place that says *which toolchain a measurement was made
under*, so every cache can put it in its key and a stale entry **misses rather
than lies**.

Nothing here probes a toolchain afresh. Each component is read from an existing
source of truth:

* LLVM/MLIR — the exact pin in ``cmake/TesseraToolchainPins.cmake``, read
  through :func:`runtime_abi_audit.cmake_toolchain_pins` (the file's one
  reader, and the one ``runtime_abi_audit`` drift-gates against the Python
  pins).
* NVIDIA — the ``gpu_target.py`` pins: toolkit, PTX ISA, driver floor, the
  driver API release and the PTX ISA the pinned driver's JIT accepts.
* ROCm — the ``rocm_target.py`` pins: ROCm release and HIP version.
* Apple — there is no declared Apple pin, so the family identity is read from
  the machine, from facts that do not depend on the caller's shell: the macOS
  version, and via the system ``/usr/bin/xcrun`` (which resolves through
  xcode-select, never ``PATH``) the SDK version, the Metal compiler version and
  the Xcode version, plus the Apple runtime source fingerprint (the
  hand-written MSL that is what actually gets timed on Apple) and the device
  family tag. The first ``clang`` on ``PATH`` is deliberately *not* an input.
* CPU — the host CPU, read from the machine the same shell-independent way
  (``/proc/cpuinfo``, or the absolute ``/usr/sbin/sysctl`` on macOS): its
  architecture, model name, x86-64 psABI level, and which of a fixed list of
  codegen-relevant ISA features it has (:data:`CPU_ISA_FEATURES`). The CPU JIT
  compiles for the host (``tessera-jit`` derives its register tile from these
  features), and the x86 kernels' speed is a property of the core, so a CPU
  measurement only describes the CPU that made it (X86_ISA_TIER_PLAN §4). The
  feature list is fixed rather than every reported flag so that a kernel or
  OS update that merely reports a new, irrelevant flag does not discard every
  CPU measurement.
* A per-candidate artifact — :func:`delegate_library_identity`: the content
  digest of a delegate's loaded shared library (its ABI hash) plus, when it sits
  in a configured build tree, its ``runtime_library_build`` optimization record;
  and, for kernels ``tessera-opt`` generates, the digest of the normalized
  instruction stream of the image the candidate would run for the workload
  (:mod:`kernel_code_identity`; 2026-09-26, replacing :func:`tessera_opt_identity`,
  whose binary digest differed on every build); and, for every other
  synthesized or emitted lane, the digest of the code it runs -- emitted
  source plus the flags the pin does not fix, PTX, a checked-in source and the
  host compiler's version, or a Python lane's source
  (:mod:`emitted_code_identity`, 2026-09-27: every candidate of every tier now
  carries one). These are stamped per candidate by the arbiter
  (``Candidate.artifact_identity``) and checked against the live candidate
  before a verdict is reused.

**The family identity is pin-based.** The NVIDIA/ROCm/LLVM components are the
pins the fleet is held to (``runtime_abi_audit`` drift-gates them, and the LLVM
pin is exact), so a toolkit upgrade that is *adopted* — the pin moves —
invalidates every entry measured under the old pin. A box that drifts off its
pin without the pin moving is **not** caught by the family identity. What does
catch a changed artifact is the per-candidate identity above: a rebuilt
delegate library changes its content digest, and a generated kernel whose
instructions change changes its instruction-stream digest, and the verdict for
that candidate misses. A rebuilt ``tessera-opt`` that generates the *same*
kernel keeps the verdict -- the point of keying on the code that was timed.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "tessera.toolchain_identity.v1"

#: Value recorded for a component whose source of truth is absent (e.g. the
#: CMake pin file in an installed package). Recorded, never guessed.
UNDECLARED = "undeclared"
#: Value recorded for a live Apple fact that could not be read on this host.
UNAVAILABLE = "unavailable"

FAMILIES = ("nvidia", "rocm", "apple", "cpu", "generic")


def target_family(arch_or_target: str) -> str:
    """The toolchain family an arch or target string belongs to.

    Mirrors :meth:`autotune_v2.BayesianAutotuner.target_features` and accepts
    the arbiter's target/device spellings (``nvidia``, ``nvidia:sm_120``,
    ``rocm:gfx1151``, ``apple_gpu`` …)."""
    a = (arch_or_target or "").lower().split(":", 1)[0]
    if a.startswith(("sm", "nvidia", "cuda", "ptx")):
        return "nvidia"
    if a.startswith(("gfx", "rocm", "hip", "amd")):
        return "rocm"
    if a.startswith(("apple", "metal", "mps")):
        return "apple"
    if a in {"cpu", "x86", "x86_64", "avx512", "reference_cpu"} or a.startswith("x86"):
        return "cpu"
    return "generic"


@dataclass(frozen=True)
class ToolchainIdentity:
    """Which toolchain (and, for a delegate, which library build) produced a
    measurement.

    ``toolchain`` holds the family components; ``delegate`` the delegate's
    library identity when the measured candidate was a Tier-3 delegate, else
    empty. :attr:`digest` covers both, so either changing is a cache miss."""

    family: str
    toolchain: Mapping[str, str] = field(default_factory=dict)
    delegate: Mapping[str, str] = field(default_factory=dict)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "family": self.family,
            "toolchain": {str(k): str(v) for k, v in sorted(self.toolchain.items())},
            "delegate": {str(k): str(v) for k, v in sorted(self.delegate.items())},
        }

    @property
    def digest(self) -> str:
        raw = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable form: the components plus their digest."""
        return {**self._payload(), "digest": self.digest}

    def with_delegate(self, delegate: Mapping[str, str] | None) -> "ToolchainIdentity":
        return ToolchainIdentity(self.family, dict(self.toolchain), dict(delegate or {}))


def _llvm_pin() -> str:
    from .runtime_abi_audit import cmake_toolchain_pins

    return cmake_toolchain_pins().get("llvm_version", UNDECLARED)


def _family_components(family: str) -> dict[str, str]:
    return dict(_family_components_cached(family))


@cache
def _family_components_cached(family: str) -> tuple[tuple[str, str], ...]:
    """Pins do not move under a running process; cache per family so a corpus
    load that checks every row does not re-read the pin file per row."""
    components = {"llvm_mlir": _llvm_pin()}
    if family == "nvidia":
        from . import gpu_target as g

        components.update({
            "cuda_toolkit": g.TESSERA_TARGET_CUDA_TOOLKIT,
            "ptx_isa": g.TESSERA_TARGET_PTX_ISA,
            "cuda_driver_min": g.TESSERA_TARGET_CUDA_DRIVER_MIN,
            "cuda_driver_api": g.TESSERA_TARGET_CUDA_DRIVER_API,
            "driver_jit_ptx_isa": g.TESSERA_TARGET_DRIVER_JIT_PTX_ISA,
        })
    elif family == "rocm":
        from . import rocm_target as r

        components.update({"rocm": r.TESSERA_TARGET_ROCM, "hip": r.TESSERA_TARGET_HIP})
    elif family == "apple":
        components.update(_apple_components())
    elif family == "cpu":
        components.update(_cpu_components())
    return tuple(sorted(components.items()))


#: ISA features that change what the CPU lanes generate or how fast it runs,
#: keyed by canonical name; each maps to the spellings the OS reports it under
#: (Linux ``/proc/cpuinfo`` flags or ``Features``, macOS
#: ``hw.optional.arm.FEAT_*``). Anything not listed is ignored on purpose.
CPU_ISA_FEATURES: Mapping[str, tuple[str, ...]] = {
    # x86
    "sse4_2": ("sse4_2",),
    "popcnt": ("popcnt",),
    "avx": ("avx",),
    "avx2": ("avx2",),
    "bmi1": ("bmi1",),
    "bmi2": ("bmi2",),
    "f16c": ("f16c",),
    "fma": ("fma",),
    "movbe": ("movbe",),
    "avx512f": ("avx512f",),
    "avx512bw": ("avx512bw",),
    "avx512cd": ("avx512cd",),
    "avx512dq": ("avx512dq",),
    "avx512vl": ("avx512vl",),
    "avx512ifma": ("avx512ifma",),
    "avx512vbmi": ("avx512vbmi",),
    "avx512vbmi2": ("avx512_vbmi2",),
    "avx512vnni": ("avx512_vnni",),
    "avx512bf16": ("avx512_bf16",),
    "avx512fp16": ("avx512_fp16",),
    "avx512bitalg": ("avx512_bitalg",),
    "avx512vpopcntdq": ("avx512_vpopcntdq",),
    "avxvnni": ("avx_vnni",),
    "amx_tile": ("amx_tile",),
    "amx_bf16": ("amx_bf16",),
    "amx_int8": ("amx_int8",),
    # AArch64 (Linux Features / macOS FEAT_*)
    "neon": ("asimd", "AdvSIMD", "neon"),
    "fp16": ("fphp", "FEAT_FP16"),
    "dotprod": ("asimddp", "FEAT_DotProd"),
    "bf16": ("bf16", "FEAT_BF16"),
    "i8mm": ("i8mm", "FEAT_I8MM"),
    "sve": ("sve",),
    "sve2": ("sve2",),
    "sme": ("sme", "FEAT_SME"),
    "sme2": ("sme2", "FEAT_SME2"),
}

#: x86-64 psABI levels, each adding to the one before (v1 is the base ISA).
_X86_64_LEVELS: tuple[tuple[str, frozenset[str]], ...] = (
    ("x86-64-v2", frozenset({"cx16", "lahf_lm", "popcnt", "sse4_1", "sse4_2", "ssse3"})),
    ("x86-64-v3", frozenset({"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"})),
    ("x86-64-v4", frozenset({"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"})),
)

_SYSCTL = "/usr/sbin/sysctl"


def _normalized_machine(machine: str) -> str:
    m = machine.lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(m, m) or UNAVAILABLE


def _x86_64_level(flags: frozenset[str]) -> str:
    level = "x86-64"
    required: frozenset[str] = frozenset()
    for name, adds in _X86_64_LEVELS:
        required |= adds
        if not required <= flags:
            break
        level = name
    return level


def parse_sysctl_cpu_features(listing: str) -> frozenset[str]:
    """Feature names macOS reports as present in ``sysctl hw.optional``."""
    reported: set[str] = set()
    for line in listing.splitlines():
        name, sep, value = line.partition(":")
        if sep and value.strip() == "1":
            leaf = name.strip().rsplit(".", 1)[-1]
            reported.add(leaf)
            # x86 Macs report e.g. hw.optional.avx2_0; normalize to "avx2".
            reported.add(leaf.lower().removesuffix("_0"))
    return frozenset(reported)


def parse_proc_cpuinfo(text: str) -> tuple[str, frozenset[str]]:
    """``(model name, feature flags)`` from Linux ``/proc/cpuinfo`` text.

    Reads the first processor's entries; WSL and bare metal report one
    identical set per logical CPU."""
    model = UNAVAILABLE
    flags: frozenset[str] = frozenset()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        if key in {"model name", "Model"} and model == UNAVAILABLE:
            model = " ".join(value.split()) or UNAVAILABLE
        elif key in {"flags", "Features"} and not flags:
            flags = frozenset(value.split())
    return model, flags


def _host_cpu_facts() -> tuple[str, frozenset[str]] | None:
    """``(model name, reported feature flags)`` for this host, or None when
    neither ``/proc/cpuinfo`` nor ``sysctl`` can be read."""
    import platform
    import subprocess

    if platform.system() == "Darwin":
        try:
            model = subprocess.run(
                [_SYSCTL, "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout.strip()
            listing = subprocess.run(
                [_SYSCTL, "hw.optional"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return model or UNAVAILABLE, parse_sysctl_cpu_features(listing)
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            return parse_proc_cpuinfo(cpuinfo.read())
    except OSError:
        return None


def cpu_identity_components(
    machine: str, facts: tuple[str, frozenset[str]] | None
) -> dict[str, str]:
    """The ``cpu`` family components for a host with *machine* and *facts*
    (``(model, reported flags)``, or None when unreadable).

    A fact that cannot be read is recorded as :data:`UNAVAILABLE`, never
    guessed."""
    machine = _normalized_machine(machine)
    if facts is None:
        return {
            "cpu_machine": machine,
            "cpu_model": UNAVAILABLE,
            "cpu_level": UNAVAILABLE,
            "cpu_isa_features": UNAVAILABLE,
        }
    model, flags = facts
    present = sorted(
        canonical
        for canonical, spellings in CPU_ISA_FEATURES.items()
        if any(spelling in flags for spelling in spellings)
    )
    return {
        "cpu_machine": machine,
        "cpu_model": model,
        "cpu_level": _x86_64_level(flags) if machine == "x86_64" else machine,
        "cpu_isa_features": ",".join(present) or "none",
    }


def _cpu_components() -> dict[str, str]:
    """This host's ``cpu`` family components (module docstring)."""
    import platform

    return cpu_identity_components(platform.machine(), _host_cpu_facts())


def _apple_components() -> dict[str, str]:
    """Shell-independent Apple toolchain facts (see the module docstring)."""
    import platform

    from .apple_route_selector import (
        _XCRUN,
        _command_text,
        _runtime_source_fingerprint,
        live_apple_device_tag,
    )

    def first_line(text: str) -> str:
        return text.splitlines()[0].strip() if text else UNAVAILABLE

    return {
        "macos": platform.mac_ver()[0] or UNAVAILABLE,
        "macos_sdk": _command_text(_XCRUN, "--sdk", "macosx", "--show-sdk-version") or UNAVAILABLE,
        "metal_compiler": first_line(_command_text(_XCRUN, "metal", "--version")),
        "xcode": " ".join(_command_text(_XCRUN, "xcodebuild", "-version").split()) or UNAVAILABLE,
        "apple_runtime_source": _runtime_source_fingerprint(),
        "device": live_apple_device_tag(),
    }


def clear_identity_cache() -> None:
    """Forget cached family components (tests that patch a pin call this)."""
    _family_components_cached.cache_clear()


def toolchain_identity(
    arch_or_target: str,
    *,
    delegate: Mapping[str, str] | None = None,
) -> ToolchainIdentity:
    """The (pin-based) toolchain identity a measurement on ``arch_or_target``
    carries. ``delegate`` — :func:`delegate_library_identity` of the delegate
    library measured, or the ``kernel_code_identity`` of a compiler-generated
    kernel, when the cache keys one measurement per artifact (``autotune_v2``).
    Not :func:`tessera_opt_identity`: a compiler binary's digest differs on
    every build and is only a cache key now. The arbiter corpus keeps
    per-candidate identities separately (``evidence.delegate_identities``)."""
    family = target_family(arch_or_target)
    return ToolchainIdentity(family, _family_components(family), dict(delegate or {}))


_FILE_DIGESTS: dict[tuple, str] = {}
_FILE_DIGEST_LOCK = threading.Lock()


def _file_digest(path: Path) -> str:
    path = path.resolve()
    def signature(st):
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    with path.open("rb") as fh:
        before = os.fstat(fh.fileno())
        key = (str(path), *signature(before))
        with _FILE_DIGEST_LOCK:
            cached = _FILE_DIGESTS.get(key)
        if cached is None:
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
            cached = "sha256:" + h.hexdigest()
        if signature(os.fstat(fh.fileno())) != signature(before) or signature(path.stat()) != signature(before):
            raise RuntimeError("toolchain binary changed while computing its content identity")
    with _FILE_DIGEST_LOCK:
        if key not in _FILE_DIGESTS and len(_FILE_DIGESTS) >= 128:
            # Bounded identities; eviction affects only recomputation cost.
            _FILE_DIGESTS.pop(next(iter(_FILE_DIGESTS)))
        _FILE_DIGESTS[key] = cached
    return cached


def binary_content_digest(path: Path) -> str:
    """Exact SHA-256 with per-process reuse only for the same stable file.

    Atomic replacement, same-size edits with restored mtime, and symlink
    retargeting invalidate the identity. An in-flight rebuild is rejected.
    """
    return _file_digest(Path(path)).removeprefix("sha256:")


_IDENTITIES: dict[tuple[str, int, int, str | None], dict[str, str]] = {}


# ── libraries pinned at load (sync AUTOTUNE-EMITTED-IDENTITY-2026-09-27) ──────
#
# A library identity is a digest of the file on disk, but a process runs the
# image it dlopened. Once a name is loaded, `dlopen` of the same name returns
# that image for the life of the process, so a library rebuilt in place after
# the load would be stamped with the NEW bytes while the OLD ones are timed --
# and after a restart the genuinely new library would match a latency measured
# for different code (Codex review P2 on PR #861). `load_library` records the
# file's stat signature at the load; `delegate_library_identity` of a loaded
# library then answers only while the file still carries that signature, and
# raises -- a miss -- once it does not. Nothing is digested at load time, so a
# process that never asks for an identity pays two `stat` calls per load.

#: `stat` fields that change when a file is rewritten or replaced.
_StatSig = tuple[int, int, int, int]
#: Sentinel: the file changed while it was being loaded (or could not be
#: stat'ed), so which bytes the process runs is unknown.
_CHANGED_DURING_LOAD: _StatSig = (-1, -1, -1, -1)
#: abspath / realpath of a loaded library -> (realpath, signature at load).
_LOADED: dict[str, tuple[str, _StatSig]] = {}


class LibraryChangedSinceLoad(RuntimeError):
    """The library file is no longer the image this process loaded from it, so
    no identity names the code that runs (fail closed: a miss)."""


def _stat_sig(path: str) -> _StatSig:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def load_library(path: str | os.PathLike[str], *, mode: int | None = None) -> Any:
    """``ctypes.CDLL(path, mode)`` that pins the loaded file for
    :func:`delegate_library_identity`. Raises ``OSError`` exactly as
    ``ctypes.CDLL`` does. The first load of a name pins it: a later ``dlopen``
    of the same name returns the image already mapped."""
    import ctypes

    text = os.fspath(path)
    real = os.path.realpath(text)
    try:
        before: _StatSig | None = _stat_sig(real)
    except OSError:
        before = None
    lib = ctypes.CDLL(text) if mode is None else ctypes.CDLL(text, mode=mode)
    try:
        after: _StatSig | None = _stat_sig(real)
    except OSError:
        after = None
    sig = before if (before is not None and before == after) else _CHANGED_DURING_LOAD
    for name in {os.path.abspath(text), real}:
        _LOADED.setdefault(name, (real, sig))
    return lib


def loaded_pin(path: str | os.PathLike[str]) -> tuple[str, _StatSig] | None:
    """``(realpath, stat signature)`` recorded when ``path`` was loaded through
    :func:`load_library` in this process, else ``None``."""
    text = os.fspath(path)
    return _LOADED.get(os.path.abspath(text)) or _LOADED.get(os.path.realpath(text))


def _check_pin(pin: tuple[str, _StatSig]) -> None:
    real, sig = pin
    if sig == _CHANGED_DURING_LOAD:
        raise LibraryChangedSinceLoad(
            f"{real} changed while it was being loaded; the loaded bytes are unknown")
    try:
        now = _stat_sig(real)
    except OSError as exc:
        raise LibraryChangedSinceLoad(
            f"{real} was loaded but can no longer be read: {exc}") from exc
    if now != sig:
        raise LibraryChangedSinceLoad(
            f"{real} was rebuilt or replaced after this process loaded it; the "
            "file on disk is not the code that runs")


def delegate_library_identity(
    library: str | os.PathLike[str], *, cmake_target: str | None = None,
) -> dict[str, str]:
    """ABI identity of a loaded delegate library.

    The content digest is the ABI hash: any rebuild, version bump or different
    vendor drop changes it, so a measurement of the old library misses. When
    ``cmake_target`` is given and the library lives in a configured build tree,
    the ``runtime_library_build`` record (RUNTIME-LIB-OPT-1) adds the
    optimization level it was built at; a library outside a build tree records
    ``build_record=unrecorded`` rather than failing, because its digest still
    identifies it — only its optimization level is unknown.

    A library this process loaded through :func:`load_library` is identified
    as the image that was loaded, and only while the file still is that image:
    a rebuild or replacement after the load raises
    :class:`LibraryChangedSinceLoad` (checked before and after digesting), so
    a verdict can never be stamped with bytes the process is not running.
    """
    pin = loaded_pin(library)
    if pin is not None:
        _check_pin(pin)
        path = Path(pin[0])
    else:
        path = Path(library).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"delegate library {path} does not exist")
    # Per-process cache keyed on the file's (mtime, size): the arbiter asks on
    # every cache hit, and walking the build tree for the record each time is
    # the cost a hit exists to avoid. A rebuilt library changes mtime/size and
    # is re-identified.
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, cmake_target)
    cached = _IDENTITIES.get(key)
    if cached is not None:
        if pin is not None:
            _check_pin(pin)
        return dict(cached)
    identity = {"library": path.name, "abi_digest": _file_digest(path)}
    if cmake_target is not None:
        from .runtime_library_build import RuntimeLibraryBuildError, record_for_library

        identity["cmake_target"] = cmake_target
        try:
            record = record_for_library(path, cmake_target)
        except RuntimeLibraryBuildError:
            identity["build_record"] = "unrecorded"
        else:
            identity["optimization"] = str(record["level"])
            identity["cmake_build_type"] = str(record.get("cmake_build_type", ""))
    _IDENTITIES[key] = dict(identity)
    if pin is not None:
        _check_pin(pin)
    return identity


def loaded_library_identity(library: Any, *, cmake_target: str | None = None,
                            entry: str | None = None) -> dict[str, str] | None:
    """:func:`delegate_library_identity` of a loaded ``ctypes.CDLL`` (its
    ``_name`` is the path it was loaded from), plus the bound ``entry`` symbol.
    ``None`` when there is no library -- a candidate that cannot load its
    library is not available, so it is never timed."""
    path = getattr(library, "_name", None) if library is not None else None
    if not path:
        return None
    identity = delegate_library_identity(path, cmake_target=cmake_target)
    if entry:
        identity["entry"] = entry
    return identity


def tessera_opt_identity() -> dict[str, str] | None:
    """Identity of the ``tessera-opt`` binary (its content digest). ``None``
    when no ``tessera-opt`` is found.

    No longer a verdict key (2026-09-26): the binary's bytes differ between any
    two builds, so keying on it served a committed row only in the tree that
    recorded it. It is now a *cache* key: ``kernel_code_identity`` folds it into
    its per-process identity cache so a rebuilt compiler is re-identified
    rather than served a cached digest."""
    from tessera import runtime as rt

    path = rt._tessera_opt_path()
    if path is None:
        return None
    return {"generator": "tessera-opt", **delegate_library_identity(path)}


__all__ = [
    "CPU_ISA_FEATURES",
    "FAMILIES",
    "cpu_identity_components",
    "parse_proc_cpuinfo",
    "parse_sysctl_cpu_features",
    "SCHEMA",
    "UNDECLARED",
    "ToolchainIdentity",
    "UNAVAILABLE",
    "clear_identity_cache",
    "LibraryChangedSinceLoad",
    "delegate_library_identity",
    "load_library",
    "loaded_library_identity",
    "loaded_pin",
    "target_family",
    "tessera_opt_identity",
    "toolchain_identity",
]
