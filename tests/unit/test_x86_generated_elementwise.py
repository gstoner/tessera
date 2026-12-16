"""X86-ISA-TIER-1 V2: x86 elementwise kernels generated at a declared level.

Families: unary and binary f32 (2026-12-15); predicate, compare, logical,
bitwise and where (2026-12-16) -- every exact elementwise C kernel.

The x86 Target IR calls hand-written AVX-512 C kernels. With a declared
x86-64 level, ``tessera-x86-executable{level=...}`` gives the call a
compiler-generated definition with the same C ABI, and LLVM compiles it for
that level -- so the same Tile kernel runs where AVX-512 is absent.

Differential (Decision #31(a) -- the C kernel is the declared oracle):

* every unary and binary kind, at every level this host can run, equals an
  IEEE reference written the way the C kernel's scalar code is (bit-exact,
  NaN compared as NaN) -- this half runs on Super-Bear, which has no AVX-512;
* on an AVX-512 host the generated kernel also equals the C kernel launched
  through the same runtime path, bit for bit.

``mod`` is the documented exception: the C kernel fuses ``a - floor(a/b)*b``
in its 16-lane body and not in its scalar tail; the generated kernel fuses
everywhere. It is compared to the C kernel on lengths that are a multiple of
16 (no tail) and to the reference with a tolerance.

Each claim is the host's own: a v4 host cannot show by running that a v3
image has no AVX-512, so the image is also disassembled.
"""

from __future__ import annotations

import platform
import shutil
import subprocess

import numpy as np
import pytest

from tessera import runtime as rt
from tessera.compiler import x86_native
from tessera.compiler.graph_ir import GraphIRFunction, GraphIRModule, IRArg, IROp, IRType
from tessera.compiler.llvm_tools import find_llvm_tool
from tessera.compiler.scheduled_matmul import find_tessera_opt

PIPELINE = "tessera-lower-to-x86"
LEVELS = x86_native.X86_GENERATED_LEVELS
UNARY = {
    "tessera.sqrt": "sqrt", "tessera.rsqrt": "rsqrt", "tessera.reciprocal": "reciprocal",
    "tessera.abs": "abs", "tessera.sign": "sign", "tessera.floor": "floor",
    "tessera.ceil": "ceil", "tessera.trunc": "trunc", "tessera.round": "round",
}
BINARY = {
    "tessera.sub": "sub", "tessera.div": "div", "tessera.maximum": "maximum",
    "tessera.minimum": "minimum", "tessera.add": "add", "tessera.mul": "mul",
    "tessera.mod": "mod", "tessera.floor_div": "floor_div",
}
# Lengths with and without a tail at every vector width (4, 8, 16).
LENGTHS = (1, 7, 33, 1000)


def _compiler_reason() -> str | None:
    if find_tessera_opt() is None:
        return "requires production tessera-opt"
    return x86_native._generated_tools_missing()


def _host_levels() -> list[str]:
    return [level for level in LEVELS if x86_native.host_supports_architecture(level)]


def _type(n: int) -> IRType:
    return IRType(f"tensor<{n}xf32>", (str(n),), "fp32")


def _module(op_name: str, n: int) -> GraphIRModule:
    arity = 2 if op_name in BINARY else 1
    names = "ab"[:arity] if arity == 2 else "x"
    t = _type(n)
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_generated", args=[IRArg(name, t) for name in names], result_types=[t],
        body=[IROp(result="o", op_name=op_name, operands=[f"%{name}" for name in names],
                   operand_types=[str(t)] * arity, result_type=str(t), kwargs={})],
        return_values=["%o"],
    )])


def _inputs(op_name: str, n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(n)
    specials = np.array([0.0, -0.0, 1.5, -1.5, 2.5, -2.5, np.inf, -np.inf, np.nan, 1e-40, 3.0],
                        dtype=np.float32)
    def draw() -> np.ndarray:
        values = (rng.standard_normal(n) * 8).astype(np.float32)
        take = min(n, specials.size)
        values[rng.choice(n, take, replace=False)] = rng.permutation(specials)[:take]
        return values
    return [draw() for _ in range(2 if op_name in BINARY else 1)]


def _launch(package: x86_native.X86NativePackage, inputs: list[np.ndarray]) -> np.ndarray:
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, tile_ir=package.tile_ir, target_ir=package.target_ir,
        native_image=package.image, launch_descriptor=package.descriptor,
    )
    output = np.full(inputs[0].shape, np.float32(12345.0))
    names = [binding.name for binding in package.descriptor.buffers]
    values: dict[str, object] = dict(zip(names[:-1], inputs))
    values[names[-1]] = output
    values["N"] = output.size
    result = rt.launch(artifact, values)
    assert result["ok"] is True, result.get("reason")
    assert result["execution_kind"] == "native_cpu"
    return output


def _ieee_max(a: np.ndarray, b: np.ndarray, maximum: bool) -> np.ndarray:
    """IEEE-754-2019 maximum/minimum: NaN propagates, -0.0 < +0.0."""
    pick = np.where(a > b, a, b) if maximum else np.where(a < b, a, b)
    tie = a == b
    signed = np.where(np.signbit(a), b, a) if maximum else np.where(np.signbit(a), a, b)
    out = np.where(tie, signed, pick)
    return np.where(np.isnan(a) | np.isnan(b), np.float32(np.nan), out).astype(np.float32)


def _reference(kind: str, inputs: list[np.ndarray]) -> np.ndarray:
    with np.errstate(all="ignore"):
        x = inputs[0]
        y = inputs[1] if len(inputs) > 1 else None
        one = np.float32(1.0)
        table = {
            "sqrt": lambda: np.sqrt(x), "rsqrt": lambda: one / np.sqrt(x),
            "reciprocal": lambda: one / x, "abs": lambda: np.abs(x),
            "sign": lambda: np.where(x > 0, one, np.where(x < 0, -one, np.float32(0))),
            "floor": lambda: np.floor(x), "ceil": lambda: np.ceil(x),
            "trunc": lambda: np.trunc(x), "round": lambda: np.rint(x),
            "sub": lambda: x - y, "div": lambda: x / y, "add": lambda: x + y,
            "mul": lambda: x * y, "floor_div": lambda: np.floor(x / y),
            "maximum": lambda: _ieee_max(x, y, True), "minimum": lambda: _ieee_max(x, y, False),
            "mod": lambda: (x.astype(np.float64)
                            - np.floor(x / y).astype(np.float64) * y.astype(np.float64)),
        }
        return np.asarray(table[kind](), dtype=np.float32)


def _same_bits(got: np.ndarray, want: np.ndarray) -> bool:
    nan = np.isnan(got) & np.isnan(want)
    return bool(np.all(nan | (got.view(np.uint32) == want.view(np.uint32))))


_CASES = [(op, n) for op in (*UNARY, *BINARY) for n in LENGTHS]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("op_name,n", _CASES)
def test_generated_kernel_matches_the_ieee_reference(level: str, op_name: str, n: int) -> None:
    if reason := _compiler_reason():
        pytest.skip(reason)
    if not x86_native.host_supports_architecture(level):
        pytest.skip(x86_native.unavailable_reason_for_architecture(level) or level)
    package = x86_native.package_elementwise(_module(op_name, n), pipeline_name=PIPELINE, level=level)
    descriptor = package.descriptor
    assert package.image.architecture == level
    assert descriptor.entry_symbol.startswith(f"tessera_x86_gen_{level.replace('-', '_')}_")
    assert descriptor.provenance["codegen"] == "generated_llvm"
    assert descriptor.provenance["x86_level"] == level
    assert descriptor.abi_id in (x86_native.X86_UNARY_F32_ABI, x86_native.X86_BINARY_F32_ABI)
    inputs = _inputs(op_name, n)
    got = _launch(package, inputs)
    kind = {**UNARY, **BINARY}[op_name]
    want = _reference(kind, inputs)
    if kind == "mod":
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6, equal_nan=True)
    else:
        assert _same_bits(got, want), (got, want)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("op_name", [*UNARY, *BINARY])
def test_generated_kernel_equals_the_avx512_c_kernel(level: str, op_name: str) -> None:
    if reason := _compiler_reason():
        pytest.skip(reason)
    if not x86_native.host_supports_architecture(level):
        pytest.skip(x86_native.unavailable_reason_for_architecture(level) or level)
    if reason := x86_native.unavailable_reason():
        pytest.skip(f"no C kernel to compare against: {reason}")
    kind = {**UNARY, **BINARY}[op_name]
    # mod: lengths with no 16-lane tail, where the C kernel is fused too.
    lengths = (16, 1024) if kind == "mod" else LENGTHS
    for n in lengths:
        module = _module(op_name, n)
        inputs = _inputs(op_name, n)
        generated = _launch(
            x86_native.package_elementwise(module, pipeline_name=PIPELINE, level=level), inputs)
        shim = _launch(x86_native.package_elementwise(module, pipeline_name=PIPELINE), inputs)
        assert _same_bits(generated, shim), (n, generated, shim)


def _disassemble(payload: bytes, tmp_path) -> str:
    objdump = find_llvm_tool("llvm-objdump") or shutil.which("objdump")
    if objdump is None:
        pytest.skip("needs llvm-objdump or objdump")
    image = tmp_path / "kernel.so"
    image.write_bytes(payload)
    return subprocess.run([str(objdump), "-d", str(image)], capture_output=True,
                          text=True, check=True).stdout


@pytest.mark.parametrize("op_name", ["tessera.add", "tessera.maximum", "tessera.sqrt"])
def test_generated_images_use_the_level_registers(op_name: str, tmp_path) -> None:
    """Compiling needs no device, only an x86_64 llc: the v3 image carries ymm
    and no zmm, the v4 image carries zmm, x86-64 neither."""
    if reason := _compiler_reason():
        pytest.skip(reason)
    module = _module(op_name, 1000)
    text = {
        level: _disassemble(
            x86_native.package_elementwise(module, pipeline_name=PIPELINE, level=level).image.payload,
            tmp_path)
        for level in ("x86-64", "x86-64-v3", "x86-64-v4")
    }
    assert "zmm" not in text["x86-64"] and "ymm" not in text["x86-64"]
    assert "ymm" in text["x86-64-v3"] and "zmm" not in text["x86-64-v3"]
    assert "zmm" in text["x86-64-v4"]


def test_a_level_is_refused_for_an_approximated_family() -> None:
    """transcendental's C kernels are polynomial approximations: an error
    budget, not bit equality, so no generated kernel claims to match them."""
    if reason := _compiler_reason():
        pytest.skip(reason)
    with pytest.raises(ValueError, match="not elementwise/transcendental"):
        x86_native.package_elementwise(_module("tessera.exp", 8), pipeline_name=PIPELINE,
                                       level="x86-64-v3")


def test_unknown_level_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown x86-64 level"):
        x86_native._lower_generated("module {}", "x86-64-v5")


def test_host_refusal_names_the_missing_features() -> None:
    reason = x86_native.unavailable_reason_for_architecture("x86-64-v4")
    machine = platform.machine().lower()
    if machine not in {"x86_64", "amd64"}:
        assert reason is not None and "not x86_64" in reason
    elif reason is not None and "CPU lacks" in reason:
        assert "avx512f" in reason


# ---------------------------------------------------------------------------
# The canonical x86 selector at a declared level (canonical_compile x86_level).
# ---------------------------------------------------------------------------


def _softmax_module() -> GraphIRModule:
    t = IRType("tensor<4x8xf32>", ("4", "8"), "fp32")
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_generated_softmax", args=[IRArg("x", t)], result_types=[t],
        body=[IROp(result="o", op_name="tessera.softmax", operands=["%x"],
                   operand_types=[str(t)], result_type=str(t), kwargs={"axis": -1})],
        return_values=["%o"],
    )])


def test_selector_refuses_a_family_without_generated_kernels() -> None:
    from tessera.compiler.canonical_compile import canonical_compile

    with pytest.raises(ValueError, match="bitwise and where, not softmax"):
        canonical_compile(_softmax_module(), target="x86", options={"x86_level": "x86-64-v3"},
                          enable_tool_validation=False)


def test_selector_refuses_an_unknown_level_and_a_conflicting_request() -> None:
    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.driver import compile_graph_module

    with pytest.raises(ValueError, match="unknown x86 level 'x86-64-v5'"):
        canonical_compile(_module("tessera.add", 8), target="x86",
                          options={"x86_level": "x86-64-v5"}, enable_tool_validation=False)
    with pytest.raises(ValueError, match="package_native=False conflicts"):
        canonical_compile(_module("tessera.add", 8), target="x86",
                          options={"x86_level": "x86-64-v3", "package_native": False},
                          enable_tool_validation=False)
    with pytest.raises(ValueError, match="applies only to target='x86'"):
        compile_graph_module(_module("tessera.add", 8), source_origin="test", target="cpu",
                             options={"x86_level": "x86-64-v3"})


def test_selector_refuses_a_level_this_host_cannot_run() -> None:
    from tessera.compiler.canonical_compile import canonical_compile

    beyond = [level for level in LEVELS if not x86_native.host_supports_architecture(level)]
    if not beyond:
        pytest.skip("this host runs every x86-64 level; no refusal to observe")
    level = beyond[0]
    with pytest.raises(ValueError, match=f"cannot run {level} code"):
        canonical_compile(_module("tessera.sqrt", 8), target="x86",
                          options={"x86_level": level}, enable_tool_validation=False)


@pytest.mark.parametrize("op_name,n", [
    ("tessera.sqrt", 1000),
    # 33 elements: the measured binary threshold (16K elements) would retain
    # this on the AVX-512 route; a declared level does not apply it.
    ("tessera.maximum", 33),
    ("tessera.mod", 1024),
])
def test_selector_packages_and_runs_generated_code_at_each_host_level(op_name: str, n: int) -> None:
    from tessera.compiler.canonical_compile import canonical_compile

    if reason := _compiler_reason():
        pytest.skip(reason)
    levels = _host_levels()
    if not levels:
        pytest.skip(x86_native._level_host_refusal(LEVELS[0]) or "no runnable x86-64 level")
    inputs = _inputs(op_name, n)
    kind = (UNARY | BINARY)[op_name]
    want = _reference(kind, inputs)
    for level in levels:
        result = canonical_compile(_module(op_name, n), target="x86",
                                   options={"x86_level": level}, enable_tool_validation=False)
        assert result.executable, result.reason
        image, descriptor = result.native_image, result.launch_descriptor
        assert image is not None and descriptor is not None
        assert image.architecture == level
        assert descriptor.entry_symbol.startswith("tessera_x86_gen_")
        events = [event for event in result.bundle.trace_events
                  if event.pass_name == "x86-native-package"]
        assert events and events[-1].metadata.get("x86_level") == level
        artifact = result.to_runtime_artifact()
        assert artifact.metadata["compiler_path"] == "x86_native_descriptor"
        output = np.full(inputs[0].shape, np.float32(12345.0))
        names = [binding.name for binding in descriptor.buffers]
        values: dict[str, object] = dict(zip(names[:-1], inputs))
        values[names[-1]] = output
        values["N"] = output.size
        launched = rt.launch(artifact, values)
        assert launched["ok"] is True, launched.get("reason")
        assert launched["execution_kind"] == "native_cpu"
        if kind == "mod":
            np.testing.assert_allclose(output, want, rtol=1e-6, atol=1e-6, equal_nan=True)
        else:
            assert _same_bits(output, want), f"{level} {kind} differs from the IEEE reference"


# ---------------------------------------------------------------------------
# The exact families beyond unary/binary: predicate, compare, logical,
# bitwise, where. Their C kernels are exact (no approximation), so the
# generated kernel must equal both a numpy reference and the C kernel bit for
# bit, at every level the host runs.
# ---------------------------------------------------------------------------

PREDICATE = {"tessera.isnan": "isnan", "tessera.isinf": "isinf", "tessera.isfinite": "isfinite"}
COMPARE = {"tessera.eq": "eq", "tessera.ne": "ne", "tessera.lt": "lt",
           "tessera.le": "le", "tessera.gt": "gt", "tessera.ge": "ge"}
LOGICAL = {"tessera.logical_and": "and", "tessera.logical_or": "or",
           "tessera.logical_xor": "xor", "tessera.logical_not": "not"}
BITWISE = {"tessera.bitwise_and": "and", "tessera.bitwise_or": "or",
           "tessera.bitwise_xor": "xor", "tessera.bitwise_not": "not",
           "tessera.popcount": "popcount"}
WHERE = {"tessera.where": "where"}
EXACT = {**PREDICATE, **COMPARE, **LOGICAL, **BITWISE, **WHERE}
# 1..1000 covers a tail at every lane count (4..64; logical i8 reaches 64).
EXACT_LENGTHS = (1, 7, 33, 100, 1000)


def _signature(op_name: str) -> tuple[list[str], str]:
    """(operand dtypes, result dtype) in Graph IR dtype names."""
    if op_name in PREDICATE:
        return ["fp32"], "bool"
    if op_name in COMPARE:
        return ["fp32", "fp32"], "bool"
    if op_name in LOGICAL:
        return (["bool"] if op_name == "tessera.logical_not" else ["bool", "bool"]), "bool"
    if op_name in BITWISE:
        unary = op_name in {"tessera.bitwise_not", "tessera.popcount"}
        return (["int32"] if unary else ["int32", "int32"]), "int32"
    return ["bool", "fp32", "fp32"], "fp32"


_MLIR = {"fp32": "f32", "bool": "i1", "int32": "i32"}
_NUMPY = {"fp32": np.float32, "bool": np.bool_, "int32": np.int32}


def _exact_module(op_name: str, n: int) -> GraphIRModule:
    operands, result = _signature(op_name)
    types = [IRType(f"tensor<{n}x{_MLIR[d]}>", (str(n),), d) for d in operands]
    out = IRType(f"tensor<{n}x{_MLIR[result]}>", (str(n),), result)
    names = "cab"[:3] if len(operands) == 3 else "ab"[:len(operands)]
    return GraphIRModule(functions=[GraphIRFunction(
        name="x86_generated_exact", args=[IRArg(name, t) for name, t in zip(names, types)],
        result_types=[out],
        body=[IROp(result="o", op_name=op_name, operands=[f"%{name}" for name in names],
                   operand_types=[str(t) for t in types], result_type=str(out), kwargs={})],
        return_values=["%o"],
    )])


def _exact_inputs(op_name: str, n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(1000 + n)
    operands, _ = _signature(op_name)
    specials = np.array([0.0, -0.0, 1.5, -1.5, np.inf, -np.inf, np.nan, 1e-40, 3.4e38],
                        dtype=np.float32)
    drawn: list[np.ndarray] = []
    for dtype in operands:
        if dtype == "fp32":
            values = np.round(rng.standard_normal(n) * 2).astype(np.float32)  # ties for eq
            take = min(n, specials.size)
            values[rng.choice(n, take, replace=False)] = rng.permutation(specials)[:take]
        elif dtype == "bool":
            values = (rng.random(n) < 0.5)
        else:
            values = rng.integers(-(1 << 31), (1 << 31) - 1, n, dtype=np.int64).astype(np.int32)
        drawn.append(np.ascontiguousarray(values))
    if op_name in COMPARE and n > 4:
        drawn[1][: n // 4] = drawn[0][: n // 4]  # equal pairs
    return drawn


def _exact_reference(op_name: str, inputs: list[np.ndarray]) -> np.ndarray:
    kind = EXACT[op_name]
    with np.errstate(all="ignore"):
        if op_name in PREDICATE:
            return {"isnan": np.isnan, "isinf": np.isinf, "isfinite": np.isfinite}[kind](inputs[0])
        if op_name in COMPARE:
            return {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
                    "gt": np.greater, "ge": np.greater_equal}[kind](*inputs)
        if op_name in LOGICAL:
            return {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor,
                    "not": np.logical_not}[kind](*inputs)
        if op_name in BITWISE:
            if kind == "popcount":
                bits = np.unpackbits(inputs[0].view(np.uint8)).reshape(-1, 32)
                return bits.sum(axis=1).astype(np.int32)
            return {"and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor,
                    "not": np.bitwise_not}[kind](*inputs).astype(np.int32)
        return np.where(inputs[0], inputs[1], inputs[2]).astype(np.float32)


def _exact_launch(package: x86_native.X86NativePackage, op_name: str,
                  inputs: list[np.ndarray]) -> np.ndarray:
    artifact = rt.RuntimeArtifact(
        metadata={"target": "x86"}, tile_ir=package.tile_ir, target_ir=package.target_ir,
        native_image=package.image, launch_descriptor=package.descriptor,
    )
    return _exact_run(artifact, package.descriptor, op_name, inputs)


def _exact_run(artifact, descriptor, op_name: str, inputs: list[np.ndarray]) -> np.ndarray:
    _, result = _signature(op_name)
    sentinel = {"fp32": np.float32(12345.0), "bool": True, "int32": np.int32(0x5A5A5A5A)}[result]
    output = np.full(inputs[0].shape, sentinel, dtype=_NUMPY[result])
    names = [binding.name for binding in descriptor.buffers]
    values: dict[str, object] = dict(zip(names[:-1], inputs))
    values[names[-1]] = output
    values["N"] = output.size
    launched = rt.launch(artifact, values)
    assert launched["ok"] is True, launched.get("reason")
    assert launched["execution_kind"] == "native_cpu"
    return output


def _exact_equal(got: np.ndarray, want: np.ndarray) -> bool:
    if got.dtype == np.float32:
        return _same_bits(got, want.astype(np.float32))
    return bool(np.array_equal(got, want))


_EXACT_CASES = [(op, n) for op in EXACT for n in EXACT_LENGTHS]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("op_name,n", _EXACT_CASES)
def test_generated_exact_family_matches_numpy(level: str, op_name: str, n: int) -> None:
    if reason := _compiler_reason():
        pytest.skip(reason)
    if not x86_native.host_supports_architecture(level):
        pytest.skip(x86_native.unavailable_reason_for_architecture(level) or level)
    package = x86_native.package_elementwise(_exact_module(op_name, n), pipeline_name=PIPELINE,
                                             level=level)
    assert package.image.architecture == level
    assert package.descriptor.entry_symbol.startswith(f"tessera_x86_gen_{level.replace('-', '_')}_")
    assert package.descriptor.provenance["codegen"] == "generated_llvm"
    inputs = _exact_inputs(op_name, n)
    got = _exact_launch(package, op_name, inputs)
    want = _exact_reference(op_name, inputs)
    assert _exact_equal(got, want), (level, op_name, n, got, want)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("op_name", list(EXACT))
def test_generated_exact_family_equals_the_avx512_c_kernel(level: str, op_name: str) -> None:
    if reason := _compiler_reason():
        pytest.skip(reason)
    if not x86_native.host_supports_architecture(level):
        pytest.skip(x86_native.unavailable_reason_for_architecture(level) or level)
    if reason := x86_native.unavailable_reason():
        pytest.skip(f"no C kernel to compare against: {reason}")
    for n in EXACT_LENGTHS:
        module = _exact_module(op_name, n)
        inputs = _exact_inputs(op_name, n)
        generated = _exact_launch(
            x86_native.package_elementwise(module, pipeline_name=PIPELINE, level=level),
            op_name, inputs)
        shim = _exact_launch(x86_native.package_elementwise(module, pipeline_name=PIPELINE),
                             op_name, inputs)
        assert _exact_equal(generated, shim), (n, generated, shim)


@pytest.mark.parametrize("op_name", ["tessera.lt", "tessera.logical_xor", "tessera.popcount",
                                     "tessera.where"])
def test_generated_exact_images_use_the_level_registers(op_name: str, tmp_path) -> None:
    if reason := _compiler_reason():
        pytest.skip(reason)
    module = _exact_module(op_name, 1000)
    text = {
        level: _disassemble(
            x86_native.package_elementwise(module, pipeline_name=PIPELINE, level=level).image.payload,
            tmp_path)
        for level in ("x86-64", "x86-64-v3", "x86-64-v4")
    }
    assert "zmm" not in text["x86-64"] and "ymm" not in text["x86-64"]
    assert "ymm" in text["x86-64-v3"] and "zmm" not in text["x86-64-v3"]
    assert "zmm" in text["x86-64-v4"]


def test_selector_packages_an_exact_family_at_each_host_level() -> None:
    from tessera.compiler.canonical_compile import canonical_compile

    if reason := _compiler_reason():
        pytest.skip(reason)
    levels = _host_levels()
    if not levels:
        pytest.skip(x86_native._level_host_refusal(LEVELS[0]) or "no runnable x86-64 level")
    # 33 compares: the measured threshold (32K) would retain this on the
    # AVX-512 route; a declared level does not apply it.
    op_name, n = "tessera.le", 33
    inputs = _exact_inputs(op_name, n)
    want = _exact_reference(op_name, inputs)
    for level in levels:
        result = canonical_compile(_exact_module(op_name, n), target="x86",
                                   options={"x86_level": level}, enable_tool_validation=False)
        assert result.executable, result.reason
        assert result.native_image is not None and result.native_image.architecture == level
        assert result.launch_descriptor is not None
        got = _exact_run(result.to_runtime_artifact(), result.launch_descriptor, op_name, inputs)
        assert _exact_equal(got, want), level
