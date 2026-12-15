"""The CPU JIT compile cache keys on every env setting that changes codegen.

`tools/tessera-jit/tessera_jit.cpp` reads ``TESSERA_JIT_*`` variables while
compiling. A variable that changes the generated code must be in
``_jit_boundary._CODEGEN_ENV_VARS`` (part of the compile-cache key); one that
only prints IR goes in ``_DIAGNOSTIC_ENV_VARS``. This module needs no built
``libtessera_jit``, so it runs in the Python-only CI lane too.
"""

from __future__ import annotations

import re
from pathlib import Path

from tessera import _jit_boundary as jb

_JIT_SOURCE = Path(__file__).resolve().parents[2] / "tools" / "tessera-jit" / "tessera_jit.cpp"


def test_every_jit_env_read_is_classified():
    source = _JIT_SOURCE.read_text(encoding="utf-8")
    read = set(re.findall(r'getenv\(\s*"(TESSERA_JIT_[A-Z0-9_]+)"', source))
    assert read, f"no TESSERA_JIT_* getenv found in {_JIT_SOURCE}; the scan is broken"
    codegen = set(jb._CODEGEN_ENV_VARS)
    diagnostic = set(jb._DIAGNOSTIC_ENV_VARS)
    assert not codegen & diagnostic
    unclassified = read - codegen - diagnostic
    assert not unclassified, (
        f"tessera_jit.cpp reads {sorted(unclassified)}: add each to "
        "_CODEGEN_ENV_VARS if it changes generated code (it then keys the "
        "compile cache) or to _DIAGNOSTIC_ENV_VARS if it only prints")
    stale = (codegen | diagnostic) - read
    assert not stale, f"classified but no longer read by tessera_jit.cpp: {sorted(stale)}"


def test_cache_key_distinguishes_unset_empty_and_values(monkeypatch):
    for name in jb._CODEGEN_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    unset = jb._cache_key("module {}")
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "")
    empty = jb._cache_key("module {}")
    monkeypatch.setenv("TESSERA_JIT_VECTORIZE", "0")
    zero = jb._cache_key("module {}")
    # The C++ side tests presence, so "" and "0" both enable the lane and
    # must not share the unset key.
    assert len({unset, empty, zero}) == 3
    monkeypatch.setenv("TESSERA_JIT_REG_TILES", "4,16,16")
    assert jb._cache_key("module {}") != zero
    assert jb._cache_key("module {}")[0] == "module {}"


def test_diagnostic_env_does_not_split_the_cache(monkeypatch):
    monkeypatch.delenv("TESSERA_JIT_DUMP", raising=False)
    before = jb._cache_key("module {}")
    monkeypatch.setenv("TESSERA_JIT_DUMP", "1")
    assert jb._cache_key("module {}") == before
