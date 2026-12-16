"""AR-DECODE-PROGRAM-1 S2a: schema-4 paged-KV program frame (no GPU).

Lowers an append + dependent read through Graph -> Schedule -> Tile with a
production ``tessera-opt`` and checks the compiler-projected frame record and
its Python transport validation. A host without the compiler cannot evaluate
this lane and skips, naming why.
"""

import base64
import copy
import json
import re

import pytest

from tessera.compiler.prepared_native_tensor_frame import _physical, validate_frame
from tessera.compiler.scheduled_matmul import find_tessera_opt, run_tessera_opt

SOURCE = """module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  func.func @append_read(%p: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %v: tensor<2x2x16xf32>, %pos: tensor<1xi32>)
      -> (tensor<17x2x16xf32>, tensor<4x16x2x16xf32>) {
    %u = tessera.paged_kv_write %p, %t, %v, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<2x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    %k = tessera.paged_kv_read %u, %t {start = 0 : i64, end = 17 : i64} : (tensor<4x16x2x16xf32>, tensor<2xi32>) -> tensor<17x2x16xf32>
    return %k, %u : tensor<17x2x16xf32>, tensor<4x16x2x16xf32>
  }
}
"""


@pytest.fixture(scope="module")
def tile():
    tool = find_tessera_opt()
    if tool is None:
        pytest.skip("no production tessera-opt on this host; the paged program cannot be lowered")
    schedule = run_tessera_opt(tool, SOURCE, "--tessera-graph-to-schedule")
    return tool, run_tessera_opt(tool, schedule, "--tessera-schedule-to-tile")


@pytest.fixture
def frame(tile):
    _, ir = tile
    (record,) = re.findall(r'tessera.native.tensor_program_frame_json = "([^"]+)"', ir)
    return json.loads(base64.b64decode(record, validate=True))


def test_the_frame_declares_in_place_pages_status_words_and_two_results(frame):
    validate_frame(frame)
    assert frame["schema"] == "tessera.native.tensor_program_frame.v4"
    roles = [buffer["role"] for buffer in frame["buffers"]]
    assert roles == ["inout", "input", "input", "input", "status", "status", "output"]
    assert frame["roots"] == [0, 1, 2, 3]
    assert frame["outputs"] == [6, 0]
    # The logical rank survives in the record; the C descriptor folds it.
    assert frame["buffers"][0]["shape"] == [4, 16, 2, 16]
    assert _physical(frame["buffers"][0]["shape"]) == (128, 16)
    write, read = frame["stages"]
    assert [o["access"] for o in write["operands"]] == ["readwrite", "read", "read", "read", "status"]
    assert [o["access"] for o in read["operands"]] == ["read", "read", "write", "status"]
    assert write["operands"][0]["buffer"] == read["operands"][0]["buffer"] == 0
    assert write["scalars"] == [4, 2, 16, 2, 16, 2]
    assert read["scalars"] == [4, 2, 16, 2, 16, 0, 17]  # start = 0 is a legal scalar here
    assert read["entry"] == "tessera_tile_paged_kv_read_f32_checked"


def test_admission_query_reports_the_program(tile):
    tool, _ = tile
    queried = run_tessera_opt(tool, SOURCE, "--tessera-graph-to-schedule=tensor-program-query")
    assert "tessera.native.tensor_program_admission = true" in queried


SINGLE = """module attributes {tessera.target = "nvidia_sm120", tessera.arch = "sm_120"} {
  func.func @append(%p: tensor<4x16x2x16xf32>, %t: tensor<2xi32>, %v: tensor<2x2x16xf32>, %pos: tensor<1xi32>)
      -> tensor<4x16x2x16xf32> attributes {tessera.bindings = ["pages", "page_table", "values", "position"]} {
    %u = tessera.paged_kv_write %p, %t, %v, %pos : (tensor<4x16x2x16xf32>, tensor<2xi32>, tensor<2x2x16xf32>, tensor<1xi32>) -> tensor<4x16x2x16xf32>
    return %u : tensor<4x16x2x16xf32>
  }
}
"""


def test_a_single_paged_op_keeps_its_standalone_route(tile):
    tool, _ = tile
    queried = run_tessera_opt(tool, SINGLE, "--tessera-graph-to-schedule=tensor-program-query")
    assert "tessera.native.tensor_program_admission = false" in queried
    scheduled = run_tessera_opt(tool, SINGLE, "--tessera-graph-to-schedule")
    assert "tessera.native.tensor_program" not in scheduled
    assert "schedule.paged_kv_write" in scheduled


@pytest.mark.parametrize("mutate,message", [
    (lambda f: f["buffers"][4].update(role="private"), "access differs from its buffer role"),
    (lambda f: f["buffers"][4].update(storage="f32"), "status word"),
    (lambda f: f["stages"][0]["operands"].pop(), "trailing status"),
    (lambda f: f["stages"][1]["operands"][2].update(access="append"), "operand differs"),
    (lambda f: f.update(outputs=[6]), "outputs differ"),
    (lambda f: f["buffers"][0].update(shape=[4, 16, 2, 16, 1]), "rank differs"),
    (lambda f: f["buffers"][1].update(bytes=4), "bytes differ"),
    (lambda f: f.update(schema="tessera.native.tensor_program_frame.v5"), "schema"),
])
def test_forged_records_are_refused(frame, mutate, message):
    forged = copy.deepcopy(frame)
    mutate(forged)
    with pytest.raises(ValueError, match=message):
        validate_frame(forged)
