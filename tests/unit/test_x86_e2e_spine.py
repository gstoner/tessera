"""X86-E2E-1 typed softmax/reduction artifact and launch contracts."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from tessera.compiler.x86_native import unavailable_reason as _x86_unavailable_reason

from tessera import runtime as rt
from tessera.compiler.driver import compile_graph_module
from tessera.compiler.canonical_compile import canonical_compile
from tessera.compiler.graph_ir import GraphIRFunction, GraphIRModule, IRArg, IROp, IRType
from tessera.compiler.x86_native import (
    X86_BASE_ARCHITECTURE,
    X86_AVX512_ARCHITECTURE,
    X86_ATTENTION_EXT_F32_ABI,
    X86_ATTENTION_F32_ABI,
    X86_MATMUL_F32_ABI,
    X86_REDUCE_F32_ABI,
    X86_SOFTMAX_F32_ABI,
    emit_attention_tile_ir,
    emit_matmul_tile_ir,
    host_supports_architecture,
    package_attention,
    package_attention_backward_semantics,
    package_matmul,
    package_reduction,
    package_softmax,
    supports_attention,
    supports_matmul,
    supports_native_package,
    supports_reduction,
    supports_softmax,
    tools_available,
    tools_available_for_architecture,
)


def test_x86_host_architecture_admission_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert host_supports_architecture(X86_BASE_ARCHITECTURE)
    assert not host_supports_architecture("x86_64_unknown")

    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: io.StringIO("flags : avx2\n")
    )
    assert not host_supports_architecture(X86_AVX512_ARCHITECTURE)


def test_x86_avx512_host_architecture_admits_complete_feature_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = (
        "avx512f avx512bw avx512cd avx512dq avx512vl avx512_vnni "
        "avx512_bf16 avx512_vpopcntdq"
    )
    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: io.StringIO(f"flags : {features}\n")
    )
    assert host_supports_architecture(X86_AVX512_ARCHITECTURE)


def test_x86_elementwise_loader_rejects_before_dlopen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rt, "_x86_elementwise_loaded", False)
    monkeypatch.setattr(rt, "_x86_elementwise_runtime", None)

    def reject(architecture: str) -> bool:
        assert architecture == X86_AVX512_ARCHITECTURE
        return False

    monkeypatch.setattr(
        "tessera.compiler.x86_native.host_supports_architecture",
        reject,
    )

    def unexpected_dlopen(path: str) -> None:
        pytest.fail(f"incompatible x86 image reached dlopen: {path}")

    monkeypatch.setattr(rt.ctypes, "CDLL", unexpected_dlopen)
    assert rt._load_x86_elementwise() is None
    assert rt._x86_elementwise_loaded


def test_x86_elementwise_loader_admits_complete_feature_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubSymbol:
        argtypes: list[object] | None = None
        restype: object | None = None

    class StubLibrary:
        def __init__(self) -> None:
            self.symbols: dict[str, StubSymbol] = {}

        def __getattr__(self, name: str) -> StubSymbol:
            return self.symbols.setdefault(name, StubSymbol())

    admitted: list[str] = []
    library = StubLibrary()
    monkeypatch.setattr(rt, "_x86_elementwise_loaded", False)
    monkeypatch.setattr(rt, "_x86_elementwise_runtime", None)

    def admit(architecture: str) -> bool:
        admitted.append(architecture)
        return True

    monkeypatch.setattr(
        "tessera.compiler.x86_native.host_supports_architecture",
        admit,
    )
    monkeypatch.setattr(
        rt, "_x86_elementwise_lib_path", lambda: Path("/admitted/x86-image.so")
    )
    monkeypatch.setattr(rt.ctypes, "CDLL", lambda path: library)

    assert rt._load_x86_elementwise() is library
    assert admitted == [X86_AVX512_ARCHITECTURE]


def test_x86_fft_permutation_tables_are_constant_initialized() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "src/compiler/codegen/tessera_x86_backend/src/kernels/avx512_fft_f32.cpp"
    ).read_text(encoding="utf-8")
    assert "const __m512i kEven" not in source
    assert "const __m512i kOdd" not in source
    assert "alignas(64) constexpr int32_t kEvenIndices[16]" in source
    assert "alignas(64) constexpr int32_t kInterleaveHighIndices[16]" in source


def _softmax_module(shape: tuple[int, ...] = (3, 17)) -> GraphIRModule:
    extents = "x".join(map(str, shape))
    tensor = IRType(f"tensor<{extents}xf32>", tuple(map(str, shape)), "fp32")
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_softmax", args=[IRArg("x", tensor)], result_types=[tensor],
        body=[IROp(
            result="o", op_name="tessera.softmax", operands=["%x"],
            operand_types=[str(tensor)], result_type=str(tensor), kwargs={"axis": -1},
        )], return_values=["%o"],
    )])


def _reduction_module(
    *, shape: tuple[int, ...] = (3, 17), kind: str = "sum", keepdims: bool = False,
) -> GraphIRModule:
    extents = "x".join(map(str, shape))
    source = IRType(f"tensor<{extents}xf32>", tuple(map(str, shape)), "fp32")
    output_shape = shape[:-1] + ((1,) if keepdims else ())
    output_extents = "x".join(map(str, output_shape))
    output = IRType(f"tensor<{output_extents}xf32>", tuple(map(str, output_shape)), "fp32")
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_reduce", args=[IRArg("x", source)], result_types=[output],
        body=[IROp(
            result="o", op_name=f"tessera.{kind}", operands=["%x"],
            operand_types=[str(source)], result_type=str(output),
            kwargs={"axis": -1, "keepdims": keepdims},
        )], return_values=["%o"],
    )])


def _matmul_module(shape: tuple[int, int, int] = (5, 17, 9)) -> GraphIRModule:
    m, k, n = shape
    a = IRType(f"tensor<{m}x{k}xf32>", (str(m), str(k)), "fp32")
    b = IRType(f"tensor<{k}x{n}xf32>", (str(k), str(n)), "fp32")
    output = IRType(f"tensor<{m}x{n}xf32>", (str(m), str(n)), "fp32")
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_matmul", args=[IRArg("a", a), IRArg("b", b)], result_types=[output],
        body=[IROp(
            result="o", op_name="tessera.matmul", operands=["%a", "%b"],
            operand_types=[str(a), str(b)], result_type=str(output), kwargs={},
        )], return_values=["%o"],
    )])


def _attention_module(*, extended: bool = False) -> GraphIRModule:
    b, h, sq, sk, d, dv = 1, 2, 5, 7, 4, 3
    q = IRType(f"tensor<{b}x{h}x{sq}x{d}xf32>", tuple(map(str, (b, h, sq, d))), "fp32")
    key = IRType(f"tensor<{b}x{h}x{sk}x{d}xf32>", tuple(map(str, (b, h, sk, d))), "fp32")
    value = IRType(f"tensor<{b}x{h}x{sk}x{dv}xf32>", tuple(map(str, (b, h, sk, dv))), "fp32")
    output = IRType(f"tensor<{b}x{h}x{sq}x{dv}xf32>", tuple(map(str, (b, h, sq, dv))), "fp32")
    args = [IRArg("q", q), IRArg("k", key), IRArg("v", value)]
    operands = ["%q", "%k", "%v"]
    operand_types = [str(q), str(key), str(value)]
    kwargs = {"scale": 0.5, "causal": False}
    if extended:
        bias = IRType(f"tensor<{b}x{h}x{sq}x{sk}xf32>", tuple(map(str, (b, h, sq, sk))), "fp32")
        args.append(IRArg("bias", bias))
        operands.append("%bias")
        operand_types.append(str(bias))
        kwargs.update({"window": 3, "softcap": 4.0})
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_attention", args=args, result_types=[output],
        body=[IROp(
            result="o", op_name="tessera.flash_attn", operands=operands,
            operand_types=operand_types, result_type=str(output), kwargs=kwargs,
        )], return_values=["%o"],
    )])


def _fake_lower(tile_ir: str, symbol: str, family: str):
    assert "tile." in tile_ir
    assert family in {
        "attention", "attention_backward", "matmul", "reduction", "softmax"
    }
    return f"module {{ func.call @{symbol}() : () -> () }}", b"\x7fELF-x86", "compiler", "toolchain"


def _fake_attention_semantics(graph_ir: str, *, tile_q: int, tile_kv: int) -> str:
    assert '"tessera.flash_attn"' in graph_ir
    assert tile_q > 0 and tile_kv > 0
    return (
        'module { "tessera.streaming_attention"() ({ '
        '"tessera_attn.streaming_update"() : () -> () '
        '}) : () -> () }'
    )


def test_x86_emitters_use_shared_typed_envelopes() -> None:
    # The softmax/reduction constructors are the retired E2E-REAL-6 baseline.
    from tests._support.x86_unary_baseline import emit_reduce_tile_ir, emit_softmax_tile_ir

    softmax = emit_softmax_tile_ir(entry="softmax")
    reduction = emit_reduce_tile_ir(entry="reduce", kind="mean", axis=1, keepdims=True)
    assert "tile.softmax_kernel" in softmax
    assert 'storage = "f32", accum = "f32", axis = -1' in softmax
    assert "tile.reduce_kernel" in reduction
    assert 'kind = "mean"' in reduction and "inner_is_one = true" in reduction
    assert "tessera_x86_avx512" not in softmax + reduction

    matmul = emit_matmul_tile_ir(entry="matmul")
    attention = emit_attention_tile_ir(
        entry="attention", scale=0.5, causal=False, bias=True, window=3, softcap=4.0,
    )
    assert "tile.matmul_kernel" in matmul and 'a = "f32"' in matmul
    assert "tile.attention_kernel" in attention and "dropout_p = 0.0" in attention
    assert "tessera_x86_" not in matmul + attention


def test_x86_contracts_reject_dtype_axis_and_result_drift() -> None:
    assert supports_softmax(_softmax_module())
    assert supports_reduction(_reduction_module())
    wrong_axis = _reduction_module()
    wrong_axis.functions[0].body[0].kwargs["axis"] = 0
    assert not supports_reduction(wrong_axis)
    wrong_dtype = _softmax_module()
    wrong_dtype.functions[0].args[0].ir_type = IRType("tensor<3x17xf16>", ("3", "17"), "fp16")
    assert not supports_softmax(wrong_dtype)
    assert supports_matmul(_matmul_module())
    assert supports_attention(_attention_module())
    assert supports_attention(_attention_module(extended=True))
    gqa = _attention_module()
    gqa.functions[0].args[1].ir_type = IRType("tensor<1x1x7x4xf32>", ("1", "1", "7", "4"), "fp32")
    assert not supports_attention(gqa)
    assert supports_native_package(_softmax_module())
    assert not supports_native_package(wrong_dtype)


@pytest.mark.parametrize(
    "module,abi",
    [
        (_softmax_module(), X86_SOFTMAX_F32_ABI),
        (_reduction_module(), X86_REDUCE_F32_ABI),
        (_matmul_module(), X86_MATMUL_F32_ABI),
        (_attention_module(), X86_ATTENTION_F32_ABI),
        (_attention_module(extended=True), X86_ATTENTION_EXT_F32_ABI),
    ],
)
def test_canonical_x86_selector_defaults_to_descriptor(
    monkeypatch, module, abi,
) -> None:
    # Isolate selector/descriptor joining from native compilation, even on a
    # developer host with tessera-opt installed. Direct unary/matmul entries
    # now cross the Schedule boundary despite the selector overrides below.
    _stub_unary_schedule_boundary(monkeypatch)
    _stub_matmul_schedule_boundary(monkeypatch)
    monkeypatch.setattr("tessera.compiler.scheduled_matmul.find_tessera_opt", lambda: None)
    monkeypatch.setattr(
        "tessera.compiler.scheduled_matmul.supports_scheduled_matmul",
        lambda module, *, target: False,
    )
    monkeypatch.setattr(
        "tessera.compiler.scheduled_attention.supports_scheduled_attention",
        lambda module, *, target: False,
    )
    # Softmax/reduction admission *is* the scheduled contract since the
    # E2E-REAL-6 x86 unary cut, so it is not overridden here; the stubbed
    # lowering above keeps the unary rows host-free.
    monkeypatch.setattr("tessera.compiler.x86_native._lower", _fake_lower)
    _stub_attention_schedule_boundary(monkeypatch)
    monkeypatch.setattr(
        "tessera.compiler.x86_native._lower_attention_semantics",
        _fake_attention_semantics,
    )
    monkeypatch.setattr("tessera.compiler.x86_native.tools_available", lambda: True)
    result = canonical_compile(
        module, target="x86", enable_tool_validation=False,
    )
    assert result.bundle.execution_mode == "native_descriptor"
    assert result.bundle.execution_kind == "native_cpu"
    assert result.launch_descriptor is not None
    assert result.launch_descriptor.abi_id == abi


def test_canonical_x86_selector_preserves_opt_out_and_unsupported_route(
    monkeypatch,
) -> None:
    monkeypatch.setattr("tessera.compiler.x86_native._lower", _fake_lower)
    monkeypatch.setattr("tessera.compiler.x86_native.tools_available", lambda: True)
    opted_out = canonical_compile(
        _softmax_module(), target="x86", options={"package_native": False},
        enable_tool_validation=False,
    )
    assert opted_out.launch_descriptor is None

    unsupported = _softmax_module()
    # Axis 0 is legal for the retained x86 softmax route, but deliberately
    # outside the current stable descriptor ABI (last axis only).
    unsupported.functions[0].body[0].kwargs["axis"] = 0
    fallback = canonical_compile(
        unsupported, target="x86", enable_tool_validation=False,
    )
    assert fallback.launch_descriptor is None


def _stub_attention_schedule_boundary(monkeypatch):
    from dataclasses import replace
    from tests.unit.test_scheduled_attention_consumers import _artifact
    def lower(module, *, target):
        from tessera.compiler.x86_native import _attention_contract
        names, bias, output, dims, scale, causal, window, softcap = _attention_contract(module)
        value = _artifact(target='x86')
        semantic = value.semantic_ir
        if bias is not None:
            semantic += ' tessera_attn.score_bias'
        if softcap:
            semantic += ' tessera_attn.softcap'
        return replace(value, q_name=names[0], k_name=names[1], v_name=names[2],
                       bias_name=bias, output_name=output, dims=dims, scale=scale,
                       causal=causal, window_left=window, window_right=window,
                       softcap=softcap, semantic_ir=semantic)
    monkeypatch.setattr('tessera.compiler.scheduled_attention.lower_scheduled_attention', lower)
    monkeypatch.setattr('tessera.compiler.native_attention_contract.verify_attention_ancestry', lambda *a, **kw: None)


def _stub_matmul_schedule_boundary(monkeypatch):
    # Native replay/forgery checks live in test_x86_unary_migration; these
    # selector and ABI tests consume a deterministic compiler-result fixture.
    from tests.unit.test_scheduled_matmul_consumers import _artifact
    monkeypatch.setattr(
        "tessera.compiler.scheduled_matmul.lower_scheduled_matmul",
        lambda *args, **kwargs: _artifact(target="x86"),
    )
    monkeypatch.setattr(
        "tessera.compiler.scheduled_matmul.verify_matmul_projection", lambda _: None,
    )


def _stub_unary_schedule_boundary(monkeypatch):
    # These tests isolate image/descriptor joining. Native replay and execution
    # are exercised separately in test_x86_unary_migration.
    from dataclasses import replace
    from tests.unit.test_scheduled_kernel_consumers import _artifact
    from tessera.compiler import native_unary_contract
    def lower(module, *, target, architecture=None):
        family = 'softmax' if module.functions[0].body[0].op_name == 'tessera.softmax' else 'reduce'
        artifact = _artifact(family=family, target='x86')
        return replace(artifact, axis=-1 if family == 'softmax' else 2)
    monkeypatch.setattr('tessera.compiler.scheduled_kernel.lower_scheduled_kernel', lower)
    monkeypatch.setattr(native_unary_contract, 'verify_unary_ancestry', lambda *args, **kwargs: None)


@pytest.mark.parametrize("family,abi", [("softmax", X86_SOFTMAX_F32_ABI), ("reduction", X86_REDUCE_F32_ABI)])
def test_x86_packages_own_shared_object_and_typed_descriptor(monkeypatch, family, abi) -> None:
    _stub_unary_schedule_boundary(monkeypatch)
    monkeypatch.setattr("tessera.compiler.x86_native._lower", _fake_lower)
    package = (
        package_softmax(_softmax_module(), pipeline_name="tessera-lower-to-x86")
        if family == "softmax"
        else package_reduction(_reduction_module(), pipeline_name="tessera-lower-to-x86")
    )
    assert package.image.target == "x86"
    assert package.image.architecture == "x86_64_avx512"
    assert package.image.binary_format == "shared_object"
    assert package.descriptor.abi_id == abi
    assert package.descriptor.provenance["work_item"] == "E2E-REAL-5"


@pytest.mark.skipif(
    not tools_available_for_architecture(X86_BASE_ARCHITECTURE),
    reason="base x86 compiler/shared library unavailable",
)
@pytest.mark.parametrize("family", ["softmax", "reduction"])
def test_x86_base_descriptor_executes_without_avx512(family) -> None:
    module = _softmax_module((2, 2)) if family == "softmax" else _reduction_module(
        shape=(2, 3), kind="sum", keepdims=False,
    )
    package = (
        package_softmax(
            module, pipeline_name="tessera-lower-to-x86",
            architecture=X86_BASE_ARCHITECTURE,
        )
        if family == "softmax"
        else package_reduction(
            module, pipeline_name="tessera-lower-to-x86",
            architecture=X86_BASE_ARCHITECTURE,
        )
    )
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, native_image=package.image,
        launch_descriptor=package.descriptor, tile_ir=package.tile_ir,
        target_ir=package.target_ir,
    )
    if family == "softmax":
        x = np.array([[0.0, 0.0], [1000.0, 1000.0]], dtype=np.float32)
        output = np.zeros_like(x)
        scalars = {"Rows": 2, "K": 2}
        expected = np.full((2, 2), 0.5, dtype=np.float32)
    else:
        x = np.array([[1.0, -2.0, 3.0], [4.0, 0.5, -1.0]], dtype=np.float32)
        output = np.zeros((2,), dtype=np.float32)
        scalars = {"Outer": 2, "AxisExtent": 3, "Inner": 1}
        expected = np.array([2.0, 3.5], dtype=np.float32)
    result = rt.launch(artifact, {"x": x, "o": output, **scalars})
    assert result["ok"] is True, result.get("reason")
    assert package.image.architecture == X86_BASE_ARCHITECTURE
    assert "avx512" not in package.descriptor.entry_symbol
    np.testing.assert_allclose(output, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(
    not (
        tools_available_for_architecture(X86_BASE_ARCHITECTURE)
        and tools_available()
    ),
    reason="base and AVX-512 x86 images unavailable",
)
def test_x86_loader_keeps_base_and_avx512_images_distinct() -> None:
    base = package_softmax(
        _softmax_module((2, 2)),
        pipeline_name="tessera-lower-to-x86",
        architecture=X86_BASE_ARCHITECTURE,
    )
    avx512 = package_softmax(
        _softmax_module((2, 2)),
        pipeline_name="tessera-lower-to-x86",
    )
    base_library = rt._load_x86_native_image(base.image)
    avx512_library = rt._load_x86_native_image(avx512.image)

    assert base_library._handle != avx512_library._handle
    assert getattr(base_library, base.descriptor.entry_symbol, None) is not None
    assert getattr(avx512_library, avx512.descriptor.entry_symbol, None) is not None


@pytest.mark.skipif(not tools_available(), reason="AVX-512 x86 image unavailable")
def test_x86_loader_uses_unique_temporary_image_without_memfd(monkeypatch) -> None:
    package = package_softmax(
        _softmax_module((2, 2)), pipeline_name="tessera-lower-to-x86",
    )
    # Fresh load caches: both the per-image fast path and the per-payload map
    # would otherwise hand back an already-loaded object.
    monkeypatch.setattr(rt, "_x86_native_image_libraries", {})
    monkeypatch.setattr(rt, "_x86_native_payload_libraries", {})
    monkeypatch.delattr(rt.os, "memfd_create", raising=False)

    library = rt._load_x86_native_image(package.image)

    assert getattr(library, package.descriptor.entry_symbol, None) is not None


def test_driver_joins_x86_native_package(monkeypatch) -> None:
    _stub_unary_schedule_boundary(monkeypatch)
    monkeypatch.setattr(
        "tessera.compiler.scheduled_kernel.supports_scheduled_kernel",
        lambda module, *, target: False,
    )
    monkeypatch.setattr("tessera.compiler.x86_native._lower", _fake_lower)
    bundle = compile_graph_module(
        _softmax_module(), source_origin="unit", target="x86",
        options={"package_native": True}, enable_tool_validation=False,
    )
    assert bundle.orchestration_state == "launchable"
    assert bundle.execution_kind == "native_cpu"
    assert bundle.launch_descriptor is not None
    assert bundle.launch_descriptor.abi_id == X86_SOFTMAX_F32_ABI


@pytest.mark.parametrize("abi", [
    X86_SOFTMAX_F32_ABI, X86_REDUCE_F32_ABI, X86_MATMUL_F32_ABI,
    X86_ATTENTION_F32_ABI, X86_ATTENTION_EXT_F32_ABI,
])
def test_x86_builtin_launcher_registers_each_pilot_abi_in_isolation(abi) -> None:
    rt.unregister_native_launcher("x86")
    try:
        rt._ensure_builtin_native_launcher("x86", abi)
        assert "x86" in rt._native_launchers
        registration = rt._native_launchers["x86"]
        assert registration.binary_formats == ("shared_object",)
        assert registration.submit is rt._submit_x86_native
    finally:
        rt.unregister_native_launcher("x86")


@pytest.mark.parametrize(
    "module,packager,abi",
    [
        (_matmul_module(), package_matmul, X86_MATMUL_F32_ABI),
        (_attention_module(), package_attention, X86_ATTENTION_F32_ABI),
        (_attention_module(extended=True), package_attention, X86_ATTENTION_EXT_F32_ABI),
    ],
)
def test_x86_next_slices_package_typed_descriptors(monkeypatch, module, packager, abi) -> None:
    if abi == X86_MATMUL_F32_ABI:
        _stub_matmul_schedule_boundary(monkeypatch)
    monkeypatch.setattr("tessera.compiler.x86_native._lower", _fake_lower)
    _stub_attention_schedule_boundary(monkeypatch)
    monkeypatch.setattr(
        "tessera.compiler.x86_native._lower_attention_semantics",
        _fake_attention_semantics,
    )
    package = packager(module, pipeline_name="tessera-lower-to-x86")
    assert package.descriptor.abi_id == abi
    assert package.image.entry_points[0].abi_id == abi
    expected_item = (
        "E2E-REAL-5A"
        if abi in {X86_ATTENTION_F32_ABI, X86_ATTENTION_EXT_F32_ABI}
        else "E2E-REAL-3"
    )
    assert package.descriptor.provenance["work_item"] == expected_item
    if expected_item == "X86-ATTN-CANON-1":
        assert package.descriptor.provenance["semantic_route"] == (
            "canonical_rank4_kv_scf_for"
        )
        assert '"tessera.flash_attn"' in package.tile_ir
        assert "tile.attention_kernel" not in package.tile_ir
        assert "tessera.streaming_attention" in package.backend_ir
        assert "tessera_attn.streaming_update" in package.backend_ir


@pytest.mark.skipif(not tools_available(), reason=_x86_unavailable_reason() or "")
def test_x86_attention_backward_consumes_shared_tensor_loops() -> None:
    graph_ir, semantic_ir = package_attention_backward_semantics(
        dims=(1, 4, 2, 8, 8, 16, 16),
        scale=0.25,
        causal=True,
        bias=True,
        window=5,
        softcap=3.0,
        lse_checkpoint="recompute",
    )
    assert '"tessera_attn.backward"' in graph_ir
    assert 'tessera.lse_checkpoint = "recompute"' in graph_ir
    assert 'tessera.attention_backward_phase = "dq.key_block"' in semantic_ir
    assert 'tessera.attention_backward_phase = "dkdv.key_block"' in semantic_ir
    assert (
        'tessera.attention_backward_phase = "reduce.fixed_order_split"'
        in semantic_ir
    )


@pytest.mark.skipif(not tools_available(), reason=_x86_unavailable_reason() or "")
@pytest.mark.parametrize("shape", [(1, 1), (3, 17), (4, 256)])
def test_x86_softmax_descriptor_matches_oracle(shape) -> None:
    package = package_softmax(_softmax_module(shape), pipeline_name="tessera-lower-to-x86")
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, native_image=package.image,
        launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir,
    )
    rng = np.random.default_rng(8601)
    x = np.ascontiguousarray(rng.standard_normal(shape), dtype=np.float32)
    output = np.zeros_like(x)
    result = rt.launch(artifact, {"x": x, "o": output, "Rows": int(np.prod(shape[:-1])), "K": shape[-1]})
    expected = np.exp(x - np.max(x, axis=-1, keepdims=True))
    expected /= np.sum(expected, axis=-1, keepdims=True)
    assert result["ok"] is True, result.get("reason")
    assert result["execution_kind"] == "native_cpu"
    np.testing.assert_allclose(output, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(not tools_available(), reason=_x86_unavailable_reason() or "")
@pytest.mark.parametrize("kind", ["sum", "mean", "max"])
def test_x86_reduction_descriptor_matches_oracle(kind) -> None:
    module = _reduction_module(shape=(5, 257), kind=kind, keepdims=True)
    package = package_reduction(module, pipeline_name="tessera-lower-to-x86")
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, native_image=package.image,
        launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir,
    )
    rng = np.random.default_rng(8602)
    x = np.ascontiguousarray(rng.standard_normal((5, 257)), dtype=np.float32)
    output = np.zeros((5, 1), dtype=np.float32)
    result = rt.launch(artifact, {"x": x, "o": output, "Outer": 5, "AxisExtent": 257, "Inner": 1})
    expected = getattr(np, kind)(x, axis=-1, keepdims=True)
    assert result["ok"] is True, result.get("reason")
    assert result["execution_kind"] == "native_cpu"
    np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not tools_available(), reason=_x86_unavailable_reason() or "")
@pytest.mark.parametrize("shape", [(1, 1, 1), (5, 17, 9), (16, 31, 19)])
def test_x86_matmul_descriptor_matches_oracle(shape) -> None:
    package = package_matmul(_matmul_module(shape), pipeline_name="tessera-lower-to-x86")
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, native_image=package.image,
        launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir,
    )
    m, k, n = shape
    rng = np.random.default_rng(8604)
    a = np.ascontiguousarray(rng.standard_normal((m, k)), dtype=np.float32)
    b = np.ascontiguousarray(rng.standard_normal((k, n)), dtype=np.float32)
    output = np.zeros((m, n), dtype=np.float32)
    result = rt.launch(artifact, {"a": a, "b": b, "o": output, "M": m, "N": n, "K": k})
    assert result["ok"] is True, result.get("reason")
    assert result["execution_kind"] == "native_cpu"
    np.testing.assert_allclose(output, a @ b, rtol=3e-5, atol=3e-5)


def _attention_oracle(q, key, value, *, scale, bias=None, window=-1, softcap=0.0):
    scores = np.einsum("bhqd,bhkd->bhqk", q, key) * scale
    if softcap:
        scores = softcap * np.tanh(scores / softcap)
    if bias is not None:
        scores += bias
    if window >= 0:
        sq, sk = q.shape[-2], key.shape[-2]
        offset = max(sk - sq, 0)
        for i in range(sq):
            lo, hi = i + offset - window // 2, i + offset + window // 2
            scores[..., i, :max(0, lo)] = -np.inf
            scores[..., i, min(sk, hi + 1):] = -np.inf
    weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    weights /= np.sum(weights, axis=-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", weights, value)


@pytest.mark.skipif(not tools_available(), reason=_x86_unavailable_reason() or "")
@pytest.mark.parametrize("extended", [False, True])
def test_x86_attention_descriptor_matches_oracle(extended) -> None:
    module = _attention_module(extended=extended)
    package = package_attention(module, pipeline_name="tessera-lower-to-x86")
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, native_image=package.image,
        launch_descriptor=package.descriptor, tile_ir=package.tile_ir, target_ir=package.target_ir,
    )
    rng = np.random.default_rng(8605)
    q = np.ascontiguousarray(rng.standard_normal((1, 2, 5, 4)), dtype=np.float32)
    key = np.ascontiguousarray(rng.standard_normal((1, 2, 7, 4)), dtype=np.float32)
    value = np.ascontiguousarray(rng.standard_normal((1, 2, 7, 3)), dtype=np.float32)
    output = np.zeros((1, 2, 5, 3), dtype=np.float32)
    args = {
        "q": q, "k": key, "v": value, "o": output,
        "B": 1, "Hq": 2, "Hkv": 2, "Sq": 5, "Sk": 7, "D": 4, "Dv": 3,
    }
    bias = None
    if extended:
        bias = np.ascontiguousarray(rng.standard_normal((1, 2, 5, 7)) * 0.1, dtype=np.float32)
        args["bias"] = bias
    result = rt.launch(artifact, args)
    expected = _attention_oracle(
        q, key, value, scale=0.5, bias=bias,
        window=3 if extended else -1, softcap=4.0 if extended else 0.0,
    )
    assert result["ok"] is True, result.get("reason")
    assert result["execution_kind"] == "native_cpu"
    np.testing.assert_allclose(output, expected, rtol=3e-5, atol=3e-5)


def test_no_avx512_test_gates_on_the_isa_family_instead_of_the_feature() -> None:
    """`x86_64` is the ISA family; AVX-512 is a feature some x86_64 hosts lack.

    A test that packages an `x86_64_avx512` image and gates only on
    `platform.machine()` runs on any x86_64 box and then dies inside the
    runtime's fail-closed admission check -- which is the runtime doing its
    job, but reads as a code defect. That is what happened on The-Super-Bear, a
    Zen 2 Threadripper with AVX2 and no AVX-512.

    Absent hardware must skip. `tools_available()` and
    `tools_available_for_architecture()` already fold in
    `host_supports_architecture`, so gating on either is sufficient; so is the
    `hardware_avx512` marker. Gating on the family alone is not, and this fails
    if it comes back.
    """
    import ast
    from pathlib import Path

    family_check = "platform.machine"
    capability = (
        "hardware_avx512", "tools_available", "tools_available_for_architecture",
        "host_supports_architecture", "avx512_is_plausibly_present",
        "unavailable_reason_for_architecture",
    )
    offenders: list[str] = []
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        source = path.read_text(encoding="utf-8")
        if family_check not in source:
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            body = ast.get_source_segment(source, node) or ""
            decorators = " ".join(ast.unparse(d) for d in node.decorator_list)
            packages_avx512 = "package_x86(" in body or "x86_64_avx512" in body
            if not packages_avx512 or family_check not in body:
                continue
            if any(name in body or name in decorators for name in capability):
                continue
            offenders.append(f"{path.name}::{node.name}")
    assert offenders == [], (
        "test(s) gate an AVX-512 image on the x86_64 family rather than the "
        "feature, so they fail instead of skipping on an x86 host without "
        "AVX-512: " + ", ".join(offenders)
    )
