"""Compare scheduled native kernels with retained Graph packages on SM120."""
import copy

import numpy as np
import pytest

from tessera import runtime as rt
from tessera.compiler import nvidia_native
from tessera.compiler.driver import compile_graph_module
from tessera.compiler.graph_ir import tensor_ir_type
from tessera.compiler.scheduled_matmul import find_tessera_opt
from tests._support.nvidia import nvidia_cuda_host_ready
from tests._support.nvidia_unary_baseline import baseline_reduction, baseline_softmax
from tests.unit.test_scheduled_kernel_consumers import _module


def _serial_package(module):
    """The same program with the reduction schedule pinned to serial."""
    serial_module = copy.deepcopy(module)
    serial_module.functions[0].body[0].kwargs["schedule"] = "serial"
    package = nvidia_native.package_native(serial_module, pipeline_name="tessera-nvidia-pipeline-sm120")
    assert package.descriptor.provenance["schedule"] == "serial"
    return package

pytestmark = [pytest.mark.hardware_nvidia, pytest.mark.skipif(
    not nvidia_cuda_host_ready() or not nvidia_native.tools_available() or find_tessera_opt() is None,
    reason="requires SM120 GPU, compiler and native scheduling tool",
)]


@pytest.mark.parametrize("kind", ["softmax", "softmax_safe", "sum", "mean", "max"])
@pytest.mark.parametrize("shape", [(2, 3, 5), (7, 19, 257), (2, 3, 1)])
def test_scheduled_unary_matches_legacy_and_oracle(kind, shape):
    softmax = kind in {"softmax", "softmax_safe"}
    module = _module(family="softmax" if softmax else "reduce", target="nvidia_sm120")
    if kind == "softmax_safe":
        module.functions[0].body[0].op_name = "tessera.softmax_safe"
    elif not softmax:
        module.functions[0].body[0].op_name = "tessera.reduce"
        module.functions[0].body[0].kwargs["kind"] = kind
    fn = module.functions[0]
    fn.args[0].ir_type = tensor_ir_type(shape, "fp32")
    fn.result_types[0] = tensor_ir_type(shape if softmax else (shape[0], shape[2]), "fp32")
    fn.body[0].operand_types = [str(fn.args[0].ir_type)]
    fn.body[0].result_type = str(fn.result_types[0])
    fn.body[0].inferred_type = fn.result_types[0]
    baseline = baseline_softmax if softmax else baseline_reduction
    legacy = baseline(module, pipeline_name="tessera-nvidia-pipeline-sm120")
    direct = nvidia_native.package_native(module, pipeline_name="tessera-nvidia-pipeline-sm120")
    assert direct.descriptor.provenance["route"] == "canonical_scheduled_tile_consumer"
    bundle = compile_graph_module(module, source_origin="F2-native-unary", target="nvidia_sm120",
                                  options={"package_native": True}, enable_tool_validation=False)
    assert bundle.schedule is not None and bundle.tile is not None
    assert bundle.tile.input_digest == bundle.schedule.output_digest
    x = np.random.default_rng(725).normal(size=shape).astype(np.float32)
    if softmax:
        exp = np.exp(x - x.max(axis=-1, keepdims=True))
        expected = exp / exp.sum(axis=-1, keepdims=True)
        scalars = {"Rows": shape[0] * shape[1], "K": shape[2]}
    else:
        expected = getattr(np, kind)(x, axis=1)
        scalars = {"Outer": shape[0], "AxisExtent": shape[1], "Inner": shape[2]}
    packages = [
        (legacy.image, legacy.descriptor, legacy.tile_ir, legacy.target_ir),
        (direct.image, direct.descriptor, direct.tile_ir, direct.target_ir),
        (bundle.native_image, bundle.launch_descriptor, bundle.tile.text, bundle.target_ir.text),
    ]
    # Softmax rows of >= 256 columns select cooperative_128 (11a71ac3d); the
    # retained baseline is serial, so bitwise parity is held against an
    # explicit serial native package and the selected schedule is checked
    # against the oracle only.
    cooperative = softmax and shape[-1] >= 256
    if cooperative:
        assert direct.descriptor.provenance["schedule"] == "cooperative_128"
        serial = _serial_package(module)
        packages.append((serial.image, serial.descriptor, serial.tile_ir, serial.target_ir))
    results = []
    for image, descriptor, tile, target in packages:
        output = np.empty_like(expected)
        result = rt.launch(rt.RuntimeArtifact(metadata={"target": "nvidia_sm120"}, native_image=image,
                                              launch_descriptor=descriptor, tile_ir=tile, target_ir=target), {"x": x, "o": output, **scalars})
        assert result["ok"], result
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-6)
        results.append(output)
    for output in (results[3:] if cooperative else results[1:]):
        np.testing.assert_array_equal(results[0], output)
    if cooperative:
        np.testing.assert_array_equal(results[1], results[2])
    assert legacy.descriptor.abi_id == bundle.launch_descriptor.abi_id


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", [(3, 17), (129, 257)])
@pytest.mark.parametrize("op_name", ["tessera.softmax", "tessera.softmax_safe"])
def test_narrow_softmax_native_parity(dtype, shape, op_name):
    storage = np.float16 if dtype == "fp16" else pytest.importorskip("ml_dtypes").bfloat16
    module = _module(family="softmax", target="nvidia_sm120")
    fn = module.functions[0]
    fn.body[0].op_name = op_name
    fn.args[0].ir_type = tensor_ir_type(shape, dtype)
    fn.result_types[0] = fn.args[0].ir_type
    fn.body[0].operand_types = [str(fn.args[0].ir_type)]
    fn.body[0].result_type = str(fn.result_types[0])
    fn.body[0].inferred_type = fn.result_types[0]
    legacy = baseline_softmax(module, pipeline_name="tessera-nvidia-pipeline-sm120")
    direct = nvidia_native.package_native(module, pipeline_name="tessera-nvidia-pipeline-sm120")
    assert direct.descriptor.provenance["route"] == "canonical_scheduled_tile_consumer"
    x = np.random.default_rng(726).normal(size=shape).astype(storage)
    ex = np.exp(x.astype(np.float32) - x.astype(np.float32).max(axis=-1, keepdims=True))
    expected = ex / ex.sum(axis=-1, keepdims=True)
    # Rows of >= 256 columns select cooperative_128 (11a71ac3d); the retained
    # baseline is serial. Bitwise parity is held against an explicit serial
    # native package, and the selected schedule against the oracle.
    serial = _serial_package(module)
    outputs = []
    for package in (legacy, direct, serial):
        output = np.empty_like(x)
        result = rt.launch(rt.RuntimeArtifact(metadata={"target": "nvidia_sm120"}, native_image=package.image,
            launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir),
            {"x": x, "o": output, "Rows": shape[0], "K": shape[1]})
        assert result["ok"], result
        np.testing.assert_allclose(output.astype(np.float32), expected, rtol=0.01, atol=2e-4)
        outputs.append(output.astype(np.float32))
    np.testing.assert_array_equal(outputs[0], outputs[2])
    if shape[-1] < 256:
        np.testing.assert_array_equal(outputs[0], outputs[1])


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("kind", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mode", ["serial", "cooperative_128"])
def test_reduction_breadth_native_parity(dtype, kind, axis, keepdims, mode, shape=(2, 3, 5)):
    storage = {"fp32": np.float32, "fp16": np.float16}.get(dtype)
    if storage is None:
        storage = pytest.importorskip("ml_dtypes").bfloat16
    output_shape = shape[:axis] + ((1,) if keepdims else ()) + shape[axis + 1:]
    module = _module(family="reduce", target="nvidia_sm120")
    fn = module.functions[0]
    fn.args[0].ir_type = tensor_ir_type(shape, dtype)
    fn.result_types[0] = tensor_ir_type(output_shape, "fp32")
    op = fn.body[0]
    op.op_name = "tessera.reduce"
    op.kwargs = {"kind": kind, "axis": axis, "keepdims": keepdims}
    op.operand_types = [str(fn.args[0].ir_type)]
    op.result_type = str(fn.result_types[0])
    op.inferred_type = fn.result_types[0]
    old = baseline_reduction(module, pipeline_name="tessera-nvidia-pipeline-sm120", schedule=mode)
    new = nvidia_native.package_native(module, pipeline_name="tessera-nvidia-pipeline-sm120", options={"nvidia_reduction_schedule": mode})
    assert new.descriptor.provenance["route"] == "canonical_scheduled_tile_consumer"
    assert new.descriptor.provenance["schedule"] == mode
    x = np.random.default_rng(727).normal(size=shape).astype(storage)
    expected = getattr(np, kind)(x.astype(np.float32), axis=axis, keepdims=keepdims)
    scalars = {"Outer": int(np.prod(shape[:axis])), "AxisExtent": shape[axis], "Inner": int(np.prod(shape[axis+1:]))}
    outputs = []
    for package in (old, new):
        output = np.empty(output_shape, dtype=np.float32)
        result = rt.launch(rt.RuntimeArtifact(metadata={"target": "nvidia_sm120"}, native_image=package.image,
            launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir),
            {"x": x, "o": output, **scalars})
        assert result["ok"], result
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-6)
        outputs.append(output)
    np.testing.assert_array_equal(*outputs)
    assert old.descriptor.abi_id == new.descriptor.abi_id


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("kind", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("shape,axis", [((2, 257), 1), ((2, 257, 3), 1)])
def test_cooperative_reduction_multi_iteration_parity(dtype, kind, shape, axis):
    test_reduction_breadth_native_parity(dtype, kind, axis, True, "cooperative_128", shape)


import tessera as ts

@ts.jit(target="nvidia_sm120")
def public_softmax_safe(x):
    return ts.ops.softmax_safe(x, axis=-1)


@ts.jit(target="nvidia_sm120")
def public_softmax(x):
    return ts.ops.softmax(x, axis=-1)


@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(3, 1), (3, 17), (2, 3, 257)])
def test_public_row_softmax_native_warm_replay(safe, dtype, shape, monkeypatch):
    import subprocess
    function = public_softmax_safe if safe else public_softmax
    storage = {"fp32": np.float32, "fp16": np.float16}.get(dtype)
    if storage is None:
        storage = pytest.importorskip("ml_dtypes").bfloat16
    x = np.random.default_rng(731).uniform(-20, 20, shape).astype(storage)
    x.reshape(-1, shape[-1])[0] = storage(1000)
    xf = x.astype(np.float64)
    ex = np.exp(xf - xf.max(axis=-1, keepdims=True))
    expected = ex / ex.sum(axis=-1, keepdims=True)
    actual = function(x)
    assert function.execution_kind == "native_gpu"
    np.testing.assert_allclose(actual.astype(np.float64), expected, rtol=.01, atol=2e-4)
    artifact = rt.RuntimeArtifact.from_json(function.runtime_artifact().to_json())
    assert artifact.native_image is not None and artifact.launch_descriptor is not None
    assert artifact.launch_descriptor.provenance["route"] == "canonical_scheduled_tile_consumer"
    def forbidden(*args, **kwargs):
        raise AssertionError("warm native alias called compiler or eager frontend")
    monkeypatch.setattr(function, "_fn", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    np.testing.assert_array_equal(function(x), actual)
    bindings = sorted(artifact.launch_descriptor.buffers, key=lambda item: item.ordinal)
    output = np.empty_like(x)
    receipt = rt.launch(artifact, {
        "buffers": {bindings[0].name: x, bindings[1].name: output},
        "scalars": {"Rows": int(np.prod(shape[:-1])), "K": shape[-1]},
    })
    assert receipt["ok"] and receipt["execution_kind"] == "native_gpu", receipt
    np.testing.assert_array_equal(output, actual)
    changed = -x
    ex = np.exp(changed.astype(np.float64) - changed.astype(np.float64).max(axis=-1, keepdims=True))
    wanted = ex / ex.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(function(changed).astype(np.float64), wanted, rtol=.01, atol=2e-4)
