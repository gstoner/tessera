"""AR-DECODE-PROGRAM-1 S2a: paged KV append + dependent read as one sm_120 program.

The Graph function is compiled once by the native passes into a schema-4
frame: the write updates the pages root in place (no copy), the read is the
device-checked member variant, and each member owns a status word the frame
checks after completion. Results are compared bitwise against the S0 oracle's
paged layout (:func:`tessera.models.ar_decode.paged_kv_pages`).
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._support.nvidia import nvidia_cuda_host_ready


@pytest.fixture(autouse=True)
def _sm120():
    if not nvidia_cuda_host_ready():
        pytest.skip("host WSL CUDA device/toolchain unavailable")
    from tessera import runtime as rt
    assert rt._nvidia_device_name() == "sm_120"


@pytest.fixture(scope="module")
def oracle():
    from tessera.models import ar_decode as A
    weights = A.tiny_fixture_weights()
    contract = A.tiny_fixture_contract()
    trace = A.reference_decode(A.AR_DECODE_TINY, weights, contract, A.TINY_PROMPT, 20)
    # Layer-0 keys in logical page order: [pages, page_size, Hkv, D].
    k_pages, _ = A.paged_kv_pages(A.AR_DECODE_TINY, contract, trace.state)[0]
    return trace.state.position, k_pages.astype(np.float32)


def _source(P, PS, H, D, LP, T, start, end):
    pages = f"tensor<{P}x{PS}x{H}x{D}xf32>"
    table, values = f"tensor<{LP}xi32>", f"tensor<{T}x{H}x{D}xf32>"
    keys = f"tensor<{end - start}x{H}x{D}xf32>"
    return f"""module attributes {{tessera.target = "nvidia_sm120", tessera.arch = "sm_120"}} {{
  func.func @append_read(%pages: {pages}, %table: {table}, %values: {values}, %position: tensor<1xi32>)
      -> ({keys}, {pages}) {{
    %updated = tessera.paged_kv_write %pages, %table, %values, %position
      : ({pages}, {table}, {values}, tensor<1xi32>) -> {pages}
    %keys = tessera.paged_kv_read %updated, %table {{start = {start} : i64, end = {end} : i64}}
      : ({pages}, {table}) -> {keys}
    return %keys, %updated : {keys}, {pages}
  }}
}}
"""


_PROGRAMS: dict = {}


def _program(*dims):
    from tessera.compiler.native_tensor_program import compile_native_tensor_program
    if dims not in _PROGRAMS:
        program = compile_native_tensor_program(_source(*dims))
        assert program is not None, "the native compiler declined the paged program"
        _PROGRAMS[dims] = program
    return _PROGRAMS[dims]


def _physical(logical_pages, table):
    out = np.zeros_like(logical_pages)
    for lp, phys in enumerate(table):
        out[phys] = logical_pages[lp]
    return out


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint32)


def _run(program, pages, table, values, position, outputs=None):
    with program.prepare() as owner:
        return owner((pages, table, values, np.array([position], np.int32)), outputs=outputs)


@pytest.mark.parametrize("position,tokens", [(0, 1), (15, 2), (16, 3), (20, 4)])
def test_append_then_read_matches_the_oracle(oracle, position, tokens):
    """One frame appends T oracle keys at `position` and reads back 0..position+T.

    (15, 2) crosses a page boundary inside the append, (16, 3) starts a fresh
    page, and every read spans pages; the table is a permutation so logical !=
    physical. The oracle holds 24 live tokens, so (20, 4) ends at its tail.
    """
    live, k_logical = oracle
    assert position + tokens <= live
    P, PS, H, D = k_logical.shape
    table = np.array([2, 0, 3, 1], np.int32)
    flat = k_logical.reshape(-1, H, D)
    before = np.zeros_like(k_logical)
    before.reshape(-1, H, D)[:position] = flat[:position]
    pages = _physical(before, table)
    caller_pages = pages.copy()
    values = np.ascontiguousarray(flat[position:position + tokens])
    end = position + tokens
    program = _program(P, PS, H, D, table.size, tokens, 0, end)
    keys, updated = _run(program, pages, table, values, position)
    after = np.zeros_like(k_logical)
    after.reshape(-1, H, D)[:end] = flat[:end]
    np.testing.assert_array_equal(_bits(keys), _bits(flat[:end]))
    np.testing.assert_array_equal(_bits(updated), _bits(_physical(after, table)))
    # Host-copy ABI: the caller's root is never written; the update is a result.
    np.testing.assert_array_equal(_bits(pages), _bits(caller_pages))


def test_frame_is_schema_4_with_in_place_pages_and_no_cache_copy(oracle):
    _, k_logical = oracle
    P, PS, H, D = k_logical.shape
    program = _program(P, PS, H, D, 4, 2, 0, 17)
    frame = program.frame
    assert frame["schema"] == "tessera.native.tensor_program_frame.v4"
    page_bytes = P * PS * H * D * 4
    pages_sized = [b for b in frame["buffers"] if b["bytes"] == page_bytes]
    # Risk §6 negative test: the only cache-sized buffer is the in-place root.
    assert [b["role"] for b in pages_sized] == ["inout"]
    assert [b["role"] for b in frame["buffers"]].count("status") == 2
    assert [s["entry"] for s in frame["stages"]] == [
        "tessera_tile_paged_kv_write_f32_direct", "tessera_tile_paged_kv_read_f32_checked"]
    assert frame["outputs"] == [6, 0]


def test_replay_reproduces_identical_bytes(oracle):
    from tessera.compiler.native_tensor_program import compile_native_tensor_program
    _, k_logical = oracle
    P, PS, H, D = k_logical.shape
    program = _program(P, PS, H, D, 4, 2, 0, 17)
    program.validate()  # original-Graph replay of Schedule, Tile, Target and every image
    again = compile_native_tensor_program(_source(P, PS, H, D, 4, 2, 0, 17))
    assert again.target_ir == program.target_ir
    assert again.members == program.members
    assert again.images == program.images


@pytest.mark.parametrize("position", [64, -1, 2**31 - 1])
def test_out_of_range_position_is_refused_with_outputs_untouched(oracle, position):
    from tessera.compiler.prepared_native_tensor_frame import NativeMemberRefused
    _, k_logical = oracle
    P, PS, H, D = k_logical.shape
    table = np.array([0, 1, 2, 3], np.int32)
    program = _program(P, PS, H, D, 4, 1, 0, 1)
    sentinel = (np.full((1, H, D), 7.0, np.float32), np.full(k_logical.shape, 9.0, np.float32))
    with pytest.raises(NativeMemberRefused) as refused:
        _run(program, np.zeros_like(k_logical), table, np.ones((1, H, D), np.float32), position,
             outputs=sentinel)
    assert refused.value.status == (1, 0)
    assert (sentinel[0] == 7.0).all() and (sentinel[1] == 9.0).all()


@pytest.mark.parametrize("entry", [-1, 4, -(2**31)])
def test_bad_table_entry_on_the_read_is_refused_on_device(oracle, entry):
    """The write touches logical page 0 only; the read spans page 3 whose entry is bad.

    The direct read trusted its table (a host check in runtime.py); inside a
    frame no host step runs, so the member read must refuse on the device.
    """
    from tessera.compiler.prepared_native_tensor_frame import NativeMemberRefused
    _, k_logical = oracle
    P, PS, H, D = k_logical.shape
    table = np.array([0, 1, 2, entry], np.int32)
    program = _program(P, PS, H, D, 4, 1, 0, 64)
    sentinel = (np.full((64, H, D), 7.0, np.float32), np.full(k_logical.shape, 9.0, np.float32))
    with pytest.raises(NativeMemberRefused) as refused:
        _run(program, np.zeros_like(k_logical), table, np.ones((1, H, D), np.float32), 0,
             outputs=sentinel)
    assert refused.value.status == (0, 1)
    assert (sentinel[0] == 7.0).all() and (sentinel[1] == 9.0).all()


def test_root_shape_and_dtype_are_checked_before_launch(oracle):
    _, k_logical = oracle
    P, PS, H, D = k_logical.shape
    program = _program(P, PS, H, D, 4, 1, 0, 1)
    table = np.array([0, 1, 2, 3], np.int32)
    with program.prepare() as owner:
        with pytest.raises(ValueError, match="root shape/storage"):
            owner((np.zeros_like(k_logical), table.astype(np.int64),
                   np.ones((1, H, D), np.float32), np.array([0], np.int32)))
        with pytest.raises(ValueError, match="root shape/storage"):
            owner((np.zeros(k_logical.shape, np.float64), table,
                   np.ones((1, H, D), np.float32), np.array([0], np.int32)))
