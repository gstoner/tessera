"""Typed native-image packaging for compiler-owned x86 architecture images."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import cast

from .graph_ir import GraphIRModule
from .native_artifact import (
    BufferBinding,
    LaunchDescriptor,
    LaunchGeometry,
    NativeEntryPoint,
    NativeImageArtifact,
    OrderingSemantics,
    ScalarArgument,
    ShapeGuard,
)
from .scheduled_matmul import ScheduledMatmulArtifact
from .scheduled_kernel import ScheduledKernelArtifact
from .scheduled_attention import ScheduledAttentionArtifact
from .scheduled_attention_backward import ScheduledAttentionBackwardArtifact
from .x86_pipeline import X86_GENERATED_LEVELS, X86ExecutablePipeline


X86_SOFTMAX_F32_ABI = "tessera.x86.softmax.x_o_rows_k.f32.v1"
X86_REDUCE_F32_ABI = "tessera.x86.reduce.x_o_outer_axis_inner.f32.v1"
X86_MATMUL_F32_ABI = "tessera.x86.matmul.a_b_o_m_n_k.f32.v1"
X86_MATMUL_BF16_F32_ABI = "tessera.x86.matmul.a_b_o_m_n_k.bf16_f32.v1"
X86_MATMUL_U8S8_S32_ABI = "tessera.x86.matmul.a_b_o_m_n_k.u8s8_s32.v1"
X86_MATMUL_F64_ABI = "tessera.x86.matmul.a_b_o_m_n_k.f64.v1"
X86_ATTENTION_F32_ABI = "tessera.x86.attention.q_k_v_o_dims.f32.v1"
X86_ATTENTION_EXT_F32_ABI = "tessera.x86.attention_ext.q_k_v_bias_o_dims.f32.v1"
X86_ATTENTION_BACKWARD_LSE_F32_ABI = (
    "tessera.x86.attention_backward.do_q_k_v_bias_lse_dq_dk_dv_dims.f32.v1"
)
X86_UNARY_F32_ABI = "tessera.x86.elementwise.unary.x_o_n_kind.f32.v1"
X86_BINARY_F32_ABI = "tessera.x86.elementwise.binary.a_b_o_n_kind.f32.v1"
X86_PREDICATE_F32_ABI = "tessera.x86.elementwise.predicate.x_o_n_kind.f32_i8.v1"
X86_COMPARE_F32_ABI = "tessera.x86.elementwise.compare.a_b_o_n_kind.f32_i8.v1"
X86_LOGICAL_I8_ABI = "tessera.x86.elementwise.logical.a_b_o_n_kind.i8.v1"
X86_BITWISE_I32_ABI = "tessera.x86.elementwise.bitwise.a_b_o_n_kind.i32.v1"
X86_WHERE_F32_ABI = "tessera.x86.elementwise.where.c_a_b_o_n.i8_f32.v1"
X86_TRANSCENDENTAL_F32_ABI = "tessera.x86.elementwise.transcendental.x_o_n_kind.f32.v1"
X86_BINARY_MATH_F32_ABI = "tessera.x86.elementwise.binary_math.a_b_o_n.f32.v1"
X86_ARGREDUCE_F32_ABI = "tessera.x86.argreduce.x_o_rows_cols.f32_i32.v1"
X86_SCAN_F32_ABI = "tessera.x86.scan.x_o_rows_cols.f32.v1"
X86_NORM_F32_ABI = "tessera.x86.norm.x_o_rows_cols_eps.f32.v1"
X86_ROPE_F32_ABI = "tessera.x86.rope.x_theta_o_rows_cols.f32.v1"
X86_ALIBI_F32_ABI = "tessera.x86.alibi.slopes_o_h_s.f32.v1"
X86_BASE_ARCHITECTURE = "x86_64_base"
X86_AVX512_ARCHITECTURE = "x86_64_avx512"
_AVX512_IMAGE_FEATURES = frozenset({
    "avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl",
    "avx512_vnni", "avx512_bf16", "avx512_vpopcntdq",
})

X86_ARGREDUCE_KINDS = {"tessera.argmax": "argmax", "tessera.argmin": "argmin"}
X86_SCAN_KINDS = {
    "tessera.cumsum": "sum", "tessera.cumprod": "product",
    "tessera.cummax": "max", "tessera.cummin": "min",
}
X86_NORM_KINDS = {
    "tessera.rmsnorm": "rmsnorm", "tessera.rmsnorm_safe": "rmsnorm",
    "tessera.layer_norm": "layernorm",
}

X86_UNARY_KINDS = {
    "tessera.sqrt": "sqrt", "tessera.rsqrt": "rsqrt",
    "tessera.reciprocal": "reciprocal", "tessera.absolute": "abs",
    "tessera.abs": "abs", "tessera.sign": "sign",
    "tessera.floor": "floor", "tessera.ceil": "ceil",
    "tessera.trunc": "trunc", "tessera.round": "round",
}
X86_BINARY_KINDS = {
    "tessera.sub": "sub", "tessera.subtract": "sub",
    "tessera.div": "div", "tessera.divide": "div",
    "tessera.maximum": "maximum", "tessera.minimum": "minimum",
    "tessera.add": "add", "tessera.mul": "mul",
    "tessera.multiply": "mul", "tessera.mod": "mod",
    "tessera.floor_div": "floor_div", "tessera.floor_divide": "floor_div",
}
X86_PREDICATE_KINDS = {
    "tessera.isnan": "isnan", "tessera.isinf": "isinf",
    "tessera.isfinite": "isfinite",
}
X86_COMPARE_KINDS = {
    "tessera.eq": "eq", "tessera.equal": "eq",
    "tessera.ne": "ne", "tessera.not_equal": "ne",
    "tessera.lt": "lt", "tessera.less": "lt",
    "tessera.le": "le", "tessera.less_equal": "le",
    "tessera.gt": "gt", "tessera.greater": "gt",
    "tessera.ge": "ge", "tessera.greater_equal": "ge",
}
X86_LOGICAL_KINDS = {
    "tessera.logical_and": "and", "tessera.logical_or": "or",
    "tessera.logical_xor": "xor", "tessera.logical_not": "not",
}
X86_BITWISE_KINDS = {
    "tessera.bitwise_and": "and", "tessera.bitwise_or": "or",
    "tessera.bitwise_xor": "xor", "tessera.bitwise_not": "not",
    "tessera.popcount": "popcount",
}
X86_WHERE_KINDS = {"tessera.where": "where"}
X86_TRANSCENDENTAL_KINDS = {
    "tessera.exp": "exp", "tessera.log": "log", "tessera.tanh": "tanh",
    "tessera.sigmoid": "sigmoid", "tessera.silu": "silu",
    "tessera.gelu": "gelu", "tessera.erf": "erf",
    "tessera.softplus": "softplus", "tessera.expm1": "expm1",
    "tessera.log1p": "log1p", "tessera.cos": "cos", "tessera.tan": "tan",
    "tessera.sinh": "sinh", "tessera.cosh": "cosh", "tessera.asin": "asin",
    "tessera.acos": "acos", "tessera.atan": "atan", "tessera.erfc": "erfc",
    "tessera.sin": "sin", "tessera.lgamma": "lgamma",
    "tessera.digamma": "digamma",
}
X86_BINARY_MATH_KINDS = {
    "tessera.pow": "pow", "tessera.power": "pow",
    "tessera.silu_mul": "silu_mul", "tessera.swiglu": "silu_mul",
}


@dataclass(frozen=True)
class X86NativePackage:
    tile_ir: str
    target_ir: str
    backend_ir: str
    image: NativeImageArtifact
    descriptor: LaunchDescriptor


_UNARY_PACKAGE_CACHE_LIMIT = 64
_UNARY_PACKAGE_CACHE_LOCK = RLock()
_SCHEDULED_UNARY_PACKAGE_CACHE: OrderedDict[tuple[object, ...], X86NativePackage] = OrderedDict()


def _file_identity(path: Path | None) -> tuple[object, ...] | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _tessera_opt() -> Path | None:
    if configured := os.environ.get("TESSERA_OPT"):
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    root = _repo_root()
    if selected_build := os.environ.get("TESSERA_BUILD_DIR"):
        build = Path(selected_build).expanduser()
        if not build.is_absolute():
            build = root / build
        path = build / "tools/tessera-opt/tessera-opt"
        return path if path.is_file() else None
    for path in (
        root / "build/tools/tessera-opt/tessera-opt",
        root / "build-rocm-7.14-llvm23-clean/tools/tessera-opt/tessera-opt",
    ):
        if path.is_file():
            return path
    found = shutil.which("tessera-opt")
    return Path(found) if found else None


def _library_path(architecture: str = X86_AVX512_ARCHITECTURE) -> Path | None:
    if architecture not in {X86_BASE_ARCHITECTURE, X86_AVX512_ARCHITECTURE}:
        raise ValueError(f"unsupported x86 native architecture {architecture!r}")
    environment = (
        "TESSERA_X86_BASE_LIB"
        if architecture == X86_BASE_ARCHITECTURE
        else "TESSERA_X86_ELEMENTWISE_LIB"
    )
    library_name = (
        "libtessera_x86_base.so"
        if architecture == X86_BASE_ARCHITECTURE
        else "libtessera_x86_elementwise.so"
    )
    if configured := os.environ.get(environment):
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    root = _repo_root()
    if selected_build := os.environ.get("TESSERA_BUILD_DIR"):
        build = Path(selected_build).expanduser()
        if not build.is_absolute():
            build = root / build
        path = build / "src/compiler/codegen/tessera_x86_backend" / library_name
        return path if path.is_file() else None
    for path in (
        root / "build/src/compiler/codegen/tessera_x86_backend" / library_name,
        root / "build-rocm-7.14-llvm23-clean/src/compiler/codegen/tessera_x86_backend" / library_name,
        root / "build-nvidia-cuda/src/compiler/codegen/tessera_x86_backend" / library_name,
    ):
        if path.is_file():
            return path
    return None


def _host_cpu_features() -> frozenset[str] | None:
    """The CPU feature flags /proc/cpuinfo reports, or None when it is unreadable."""

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            return frozenset(
                feature
                for line in cpuinfo
                if line.startswith(("flags", "Features"))
                for feature in line.partition(":")[2].split()
            )
    except OSError:
        return None


def _level_host_refusal(level: str) -> str | None:
    """Why this host cannot run code generated for x86-64 *level*, or None."""
    import platform

    from .toolchain_identity import _X86_64_LEVELS, _normalized_machine

    machine = _normalized_machine(platform.machine())
    if machine != "x86_64":
        return f"this host cannot run {level} code: it is {machine}, not x86_64"
    required: frozenset[str] = frozenset()
    for name, adds in _X86_64_LEVELS:
        if X86_GENERATED_LEVELS.index(name) > X86_GENERATED_LEVELS.index(level):
            break
        required |= adds
    if not required:
        return None
    features = _host_cpu_features()
    if features is None:
        return f"this host cannot run {level} code: /proc/cpuinfo is unreadable"
    missing = sorted(required - features)
    if missing:
        return f"this host cannot run {level} code: CPU lacks {', '.join(missing)}"
    return None


def _host_refusal(architecture: str) -> str | None:
    """Why this host cannot load an *architecture* image, or None if it can."""

    if architecture == X86_BASE_ARCHITECTURE:
        return None
    if architecture in X86_GENERATED_LEVELS:
        return _level_host_refusal(architecture)
    if architecture != X86_AVX512_ARCHITECTURE:
        return f"unsupported x86 native architecture {architecture!r}"
    features = _host_cpu_features()
    if features is None:
        # The gate is the feature set; the machine only words the message.
        import platform

        machine = platform.machine().lower() or "unknown"
        cause = (
            "/proc/cpuinfo is unreadable"
            if machine in {"x86_64", "amd64"}
            else f"it is {machine}, not x86_64"
        )
        return (
            f"this host cannot run the {architecture} image: {cause}; "
            "evaluate on an AVX-512 x86 box"
        )
    missing = sorted(_AVX512_IMAGE_FEATURES - features)
    if missing:
        return (
            f"this host cannot run the {architecture} image: CPU lacks "
            f"{', '.join(missing)}; evaluate on an AVX-512 x86 box"
        )
    return None


def host_supports_architecture(architecture: str) -> bool:
    """Whether loading an image for *architecture* is safe on this host."""

    return _host_refusal(architecture) is None


def unavailable_reason_for_architecture(architecture: str) -> str | None:
    """The first reason the *architecture* native route is unavailable, or None.

    Skip messages quote this so a lane that cannot run says *why*: a host
    without AVX-512 (an honest "cannot evaluate here") must never read as a
    build that forgot the library, which is a defect on a host that has it.
    The host is checked first because on such a host the build state is moot.
    """

    if refusal := _host_refusal(architecture):
        return refusal
    if architecture in X86_GENERATED_LEVELS:
        return _generated_tools_missing()
    if _tessera_opt() is None:
        return "tessera-opt is not built (no build/tools/tessera-opt/tessera-opt, TESSERA_OPT or TESSERA_BUILD_DIR)"
    if _library_path(architecture) is None:
        library = (
            "libtessera_x86_base.so"
            if architecture == X86_BASE_ARCHITECTURE
            else "libtessera_x86_elementwise.so"
        )
        return f"{library} is not built (configure with -DTESSERA_BUILD_X86_BACKEND=ON)"
    return None


def tools_available_for_architecture(architecture: str) -> bool:
    return unavailable_reason_for_architecture(architecture) is None


def tools_available() -> bool:
    """Whether the default AVX-512 native packaging route is available."""

    return tools_available_for_architecture(X86_AVX512_ARCHITECTURE)


def unavailable_reason() -> str | None:
    """Why the default AVX-512 native packaging route is unavailable, or None."""

    return unavailable_reason_for_architecture(X86_AVX512_ARCHITECTURE)


def supports_native_package(module: GraphIRModule) -> bool:
    """Whether *module* has one complete X86-E2E-1 stable-ABI contract.

    This is intentionally stricter than the operation-name predicates used by
    the explicit packaging path: automatic canonical selection must not turn a
    dynamic shape, unsupported dtype, or unsupported attention variant into a
    packaging error.  Those cases remain on their retained x86 route.
    """

    from .x86_breadth import supports_promoted_graph_breadth
    from .scheduled_attention_backward import supports_scheduled_attention_backward

    return any((
        supports_softmax(module),
        supports_reduction(module),
        supports_promoted_matmul(module),
        supports_attention(module),
        supports_scheduled_attention_backward(module, target="x86"),
        supports_promoted_elementwise(module),
        supports_promoted_graph_breadth(module),
    ))


def native_package_kind(module: GraphIRModule) -> str | None:
    """Classify one explicit x86 native-package request.

    Vendor-family dispatch belongs beside the Tile-to-x86 package producers,
    not in the shared canonical driver.
    """

    from .x86_breadth import requests_graph_breadth

    if requests_softmax(module):
        return "softmax"
    if requests_reduction(module):
        return "reduction"
    if requests_matmul(module):
        return "matmul"
    if requests_attention(module):
        return "attention"
    if requests_attention_backward(module):
        return "attention_backward"
    if requests_cohort2(module):
        return "cohort2"
    if requests_graph_breadth(module):
        return "breadth"
    if requests_elementwise(module):
        return "elementwise"
    return None


def generated_level_refusal(module: GraphIRModule, level: str) -> str | None:
    """Why ``module`` cannot be packaged as generated code at x86-64 *level*.

    X86-ISA-TIER-1 V2: the canonical selector consults this when a caller
    declares ``x86_level``. It admits the elementwise subfamilies with a
    generated kernel (``_GENERATED_ELEMENTWISE``), and then requires this host to run that
    level and the LLVM tools to build it. None means the request is admitted.
    """
    from . import native_x86_kernel

    if level not in X86_GENERATED_LEVELS:
        return f"unknown x86 level {level!r}; expected one of {', '.join(X86_GENERATED_LEVELS)}"
    kind = native_package_kind(module)
    covered = _GENERATED_COVERAGE
    if kind != "elementwise":
        return f"{covered}, not {kind or 'a module with no x86 native contract'}"
    if not supports_elementwise(module):
        return f"{covered}; this elementwise request has no static Schedule/Tile contract"
    try:
        request = native_x86_kernel.admit(module)
    except ValueError as exc:
        return f"{covered}: {exc}"
    subfamily = request.subfamily
    if subfamily not in _GENERATED_ELEMENTWISE:
        return f"{covered}, not elementwise/{subfamily}"
    if (subfamily, request.kind) in _GENERATED_REFUSED_KINDS:
        return f"{covered}, not {subfamily}/{request.kind}"
    return unavailable_reason_for_architecture(level)


def package_native(
    module: GraphIRModule,
    *,
    pipeline_name: str,
    level: str | None = None,
) -> X86NativePackage:
    """Compile the canonical typed x86 package selected for ``module``.

    *level* generates the kernel for that x86-64 level (X86-ISA-TIER-1 V2);
    only the elementwise family accepts one.
    """

    kind = native_package_kind(module)
    if level is not None:
        if kind != "elementwise":
            raise ValueError(f"{_GENERATED_COVERAGE}, not {kind}")
        return package_elementwise(module, pipeline_name=pipeline_name, level=level)
    if kind == "softmax":
        return package_softmax(module, pipeline_name=pipeline_name)
    if kind == "reduction":
        return package_reduction(module, pipeline_name=pipeline_name)
    if kind == "matmul":
        return package_matmul(module, pipeline_name=pipeline_name)
    if kind == "attention":
        return package_attention(module, pipeline_name=pipeline_name)
    if kind == "attention_backward":
        from .scheduled_attention_backward import lower_scheduled_attention_backward
        return package_scheduled_attention_backward(
            lower_scheduled_attention_backward(module, target="x86"),
            pipeline_name=pipeline_name,
        )
    if kind == "cohort2":
        return package_cohort2(module, pipeline_name=pipeline_name)
    if kind == "breadth":
        from .x86_breadth import package_graph_breadth
        return package_graph_breadth(module, pipeline_name=pipeline_name)
    if kind == "elementwise":
        return package_elementwise(module, pipeline_name=pipeline_name)
    raise ValueError(
        "x86 native packaging requires one supported static Graph contract"
    )


def _lower(
    tile_ir: str, symbol: str, family: str,
    architecture: str = X86_AVX512_ARCHITECTURE,
) -> tuple[str, bytes, str, str]:
    tool, library = _tessera_opt(), _library_path(architecture)
    if tool is None or library is None:
        raise RuntimeError(
            f"X86 native packaging requires tessera-opt and the {architecture} shared image"
        )
    from . import x86_compile_cache

    pipeline = X86ExecutablePipeline(
        family=family,
        architecture=architecture,
    )
    # Every step below is memoized on exactly its inputs (compiler binary
    # digest + pass option + Tile text; library stat signature), so a repeat
    # package call reruns no subprocess -- see x86_compile_cache.
    try:
        target_ir = x86_compile_cache.run(tool, tile_ir, f"--pass-pipeline={pipeline.pass_pipeline()}")
    except RuntimeError as exc:
        raise RuntimeError("x86 typed lowering failed: " + str(exc)) from exc
    if f"call @{symbol}" not in target_ir:
        raise RuntimeError(f"x86 typed lowering did not emit {symbol}")
    payload, payload_digest = x86_compile_cache.payload(library)
    compiler = x86_compile_cache.version_fingerprint(tool)
    toolchain = hashlib.sha256(
        f"{compiler}|{payload_digest}|{architecture}".encode()
    ).hexdigest()
    return target_ir, payload, compiler, toolchain


def emit_matmul_tile_ir(
    *, entry: str, a_storage: str = "f32", b_storage: str = "f32",
    accum: str = "f32", output: str = "f32",
) -> str:
    return f'''module {{
  llvm.func @{entry}(%a: !llvm.ptr, %b: !llvm.ptr, %o: !llvm.ptr,
                     %m: i64, %n: i64, %k: i64) {{
    tile.matmul_kernel %a, %b, %o, %m, %n, %k {{
      mma = #tile.mma_desc<family = "auto", m = 16, n = 16, k = 16, a = "{a_storage}", b = "{b_storage}", acc = "{accum}", a_layout = "row_major", b_layout = "col_major", k_blocks = 1>,
      epilogue = #tile.epilogue<bias = false, activation = "none", output = "{output}">,
      warps = 1 : i64, staging = "global"
    }} : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64
    llvm.return
  }}
}}
'''


def emit_attention_tile_ir(
    *, entry: str, scale: float, causal: bool, bias: bool,
    window: int, softcap: float,
) -> str:
    optional_arg = "%bias: !llvm.ptr, " if bias else ""
    optional_operand = "%bias, " if bias else ""
    return f'''module {{
  llvm.func @{entry}(%q: !llvm.ptr, %key: !llvm.ptr, %v: !llvm.ptr,
                     {optional_arg}%o: !llvm.ptr, %b: i64, %hq: i64, %hkv: i64,
                     %sq: i64, %sk: i64, %d: i64, %dv: i64) {{
    tile.attention_kernel %q, %key, %v, {optional_operand}%o,
        %b, %hq, %hkv, %sq, %sk, %d, %dv {{
      storage = "f32", accum = "f32", scale = {float(scale)!r} : f32,
      causal = {str(causal).lower()}, bias = {str(bias).lower()},
      window_left = {window} : i64, window_right = {window} : i64,
      softcap = {float(softcap)!r} : f32, dropout_p = 0.0 : f32,
      dropout_seed = 0 : i64
    }} : !llvm.ptr, !llvm.ptr, !llvm.ptr, {"!llvm.ptr, " * (1 + int(bias))}i64, i64, i64, i64, i64, i64, i64
    llvm.return
  }}
}}
'''


def emit_attention_graph_ir(
    *,
    entry: str,
    dims: tuple[int, int, int, int, int, int, int],
    scale: float,
    causal: bool,
    bias: bool,
    window: int,
    softcap: float,
    tile_kv: int = 16,
) -> str:
    """Emit the shared rank-4 Graph attention consumed by x86 packaging."""
    b, hq, hkv, sq, sk, d, dv = dims
    bias_arg = f",\n      %bias: tensor<{b}x{hq}x{sq}x{sk}xf32>" if bias else ""
    bias_operand = ", %bias" if bias else ""
    bias_type = f", tensor<{b}x{hq}x{sq}x{sk}xf32>" if bias else ""
    return f'''module attributes {{
  tessera.ir.version = "1.0",
  tessera.target = {{sm = 90 : i32, warps = 1 : i32,
                    smem = 65536 : i64, pipeline_stages = 2 : i32}}
}} {{
  func.func @{entry}(
      %q: tensor<{b}x{hq}x{sq}x{d}xf32>,
      %key: tensor<{b}x{hkv}x{sk}x{d}xf32>,
      %v: tensor<{b}x{hkv}x{sk}x{dv}xf32>{bias_arg}
  ) -> tensor<{b}x{hq}x{sq}x{dv}xf32> {{
    %o = "tessera.flash_attn"(%q, %key, %v{bias_operand})
        <{{operandSegmentSizes = array<i32: 1, 1, 1, {int(bias)}>}}> {{
      causal = {str(causal).lower()}, dropout_p = 0.0 : f64,
      dropout_seed = 0 : i64, head_dim = {d} : i64,
      scale = {float(scale)!r} : f32, softcap = {float(softcap)!r} : f32,
      tessera.tile_q = {sq} : i32, tessera.tile_kv = {tile_kv} : i32,
      window_left = {window} : i64, window_right = {window} : i64
    }} : (tensor<{b}x{hq}x{sq}x{d}xf32>,
          tensor<{b}x{hkv}x{sk}x{d}xf32>,
          tensor<{b}x{hkv}x{sk}x{dv}xf32>{bias_type})
          -> tensor<{b}x{hq}x{sq}x{dv}xf32>
    return %o : tensor<{b}x{hq}x{sq}x{dv}xf32>
  }}
}}
'''


def _lower_attention_semantics(graph_ir: str, *, tile_q: int, tile_kv: int) -> str:
    tool = _tessera_opt()
    if tool is None:
        raise RuntimeError("x86 canonical attention packaging requires tessera-opt")
    result = subprocess.run(
        [
            str(tool),
            "-",
            (
                "--tessera-tile-ir-lowering="
                f"tile-q={tile_q} tile-kv={tile_kv} sm=90"
            ),
        ],
        input=graph_ir,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            "x86 shared attention lowering failed: "
            + (result.stderr.strip() or str(result.returncode))
        )
    semantic_ir = result.stdout
    required = (
        "tessera.streaming_attention",
        "tessera_attn.streaming_update",
        "scf.for",
    )
    if any(marker not in semantic_ir for marker in required):
        raise RuntimeError(
            "x86 attention packaging requires structural consumption of the "
            "shared rank-4 KV recurrence"
        )
    return semantic_ir


def package_attention_backward_semantics(
    *,
    dims: tuple[int, int, int, int, int, int, int],
    scale: float,
    causal: bool,
    bias: bool,
    window: int,
    softcap: float,
    lse_checkpoint: str,
) -> tuple[str, str]:
    """Materialize and verify the shared tensor-valued VJP consumed by x86."""
    from .rocm_native import emit_attention_backward_graph_ir

    if lse_checkpoint not in {"saved", "recompute"}:
        raise ValueError("x86 lse_checkpoint must be 'saved' or 'recompute'")
    graph_ir = emit_attention_backward_graph_ir(
        forward_entry="tessera_x86_attention_forward_contract",
        backward_entry="tessera_x86_attention_backward_contract",
        storage="f32",
        dims=dims,
        scale=scale,
        causal=causal,
        bias=bias,
        window_left=window,
        window_right=window,
        softcap=softcap,
        save_lse=lse_checkpoint == "saved",
    )
    semantic_ir = _lower_attention_semantics(
        graph_ir, tile_q=dims[3], tile_kv=16
    )
    required = (
        'tessera.attention_backward_phase = "dq.key_block"',
        'tessera.attention_backward_phase = "dkdv.key_block"',
        'tessera.attention_backward_phase = "reduce.fixed_order_split"',
        "tessera_attn.backward_dq_block",
        "tessera_attn.backward_dkdv_block",
        "tessera_attn.backward_reduce_split",
    )
    if any(marker not in semantic_ir for marker in required):
        raise RuntimeError(
            "x86 backward packaging requires canonical dQ, split-dK/dV, and "
            "ordered-reduction loop consumption"
        )
    return graph_ir, semantic_ir




def requests_softmax(module: GraphIRModule) -> bool:
    return (
        len(module.functions) == 1 and len(module.functions[0].body) == 1
        and module.functions[0].body[0].op_name in {"tessera.softmax", "tessera.softmax_safe"}
    )


def requests_reduction(module: GraphIRModule) -> bool:
    return (
        len(module.functions) == 1 and len(module.functions[0].body) == 1
        and module.functions[0].body[0].op_name
        in {"tessera.sum", "tessera.mean", "tessera.max", "tessera.amax"}
    )


def requests_matmul(module: GraphIRModule) -> bool:
    return (
        len(module.functions) == 1 and len(module.functions[0].body) == 1
        and module.functions[0].body[0].op_name in {"tessera.matmul", "tessera.gemm"}
    )


def requests_attention(module: GraphIRModule) -> bool:
    return (
        len(module.functions) == 1 and len(module.functions[0].body) == 1
        and module.functions[0].body[0].op_name == "tessera.flash_attn"
    )


def requests_attention_backward(module: GraphIRModule) -> bool:
    return (
        len(module.functions) == 1 and len(module.functions[0].body) == 1
        and module.functions[0].body[0].op_name
        in {"tessera.flash_attn_bwd", "tessera.flash_attn_vjp"}
    )


def requests_elementwise(module: GraphIRModule) -> bool:
    if len(module.functions) != 1 or len(module.functions[0].body) != 1:
        return False
    name = module.functions[0].body[0].op_name
    return any(name in kinds for kinds in (
        X86_UNARY_KINDS, X86_BINARY_KINDS, X86_PREDICATE_KINDS,
        X86_COMPARE_KINDS, X86_LOGICAL_KINDS, X86_BITWISE_KINDS,
        X86_WHERE_KINDS, X86_TRANSCENDENTAL_KINDS, X86_BINARY_MATH_KINDS,
    ))


def requests_cohort2(module: GraphIRModule) -> bool:
    if len(module.functions) != 1 or len(module.functions[0].body) != 1:
        return False
    return module.functions[0].body[0].op_name in {
        *X86_ARGREDUCE_KINDS, *X86_SCAN_KINDS, *X86_NORM_KINDS,
        "tessera.rope", "tessera.alibi",
    }


def _shape(module: GraphIRModule, name: str) -> tuple[int, ...] | None:
    arg = next((value for value in module.functions[0].args if value.name == name), None)
    if arg is None or arg.ir_type.rank is None or arg.ir_type.rank < 1:
        return None
    try:
        shape = tuple(int(value) for value in arg.ir_type.shape)
    except (TypeError, ValueError):
        return None
    return shape if all(value > 0 for value in shape) else None


def _matmul_contract(
    module: GraphIRModule,
) -> tuple[str, str, str, tuple[int, int, int], tuple[str, str, str]] | None:
    if not requests_matmul(module):
        return None
    function, op = module.functions[0], module.functions[0].body[0]
    if len(op.operands) != 2 or len(function.result_types) != 1:
        return None
    a_name, b_name = (value.removeprefix("%") for value in op.operands)
    args = {arg.name: arg for arg in function.args}
    a_shape, b_shape = _shape(module, a_name), _shape(module, b_name)
    if (
        a_name not in args or b_name not in args
        or a_shape is None or b_shape is None or len(a_shape) != 2 or len(b_shape) != 2
    ):
        return None
    m, k = a_shape
    kb, n = b_shape
    result = function.result_types[0]
    try:
        output_shape = tuple(int(value) for value in result.shape)
    except (TypeError, ValueError):
        return None
    dtype_contracts: dict[tuple[str, str], tuple[str, str, str, str]] = {
        ("fp32", "fp32"): ("fp32", "f32", "f32", "f32"),
        ("bf16", "bf16"): ("fp32", "bf16", "bf16", "f32"),
        ("uint8", "int8"): ("int32", "u8", "i8", "i32"),
        ("fp64", "fp64"): ("fp64", "f64", "f64", "f64"),
    }
    a_dtype = args[a_name].ir_type.dtype
    b_dtype = args[b_name].ir_type.dtype
    if not isinstance(a_dtype, str) or not isinstance(b_dtype, str):
        return None
    key = (a_dtype, b_dtype)
    dtype_contract = dtype_contracts.get(key)
    if dtype_contract is None:
        return None
    result_dtype, _, _, _ = dtype_contract
    if k != kb or result.dtype != result_dtype or output_shape != (m, n):
        return None
    return a_name, b_name, op.result or "output", (m, n, k), (
        a_dtype, b_dtype, result_dtype,
    )


def _attention_contract(
    module: GraphIRModule,
) -> tuple[tuple[str, str, str], str | None, str, tuple[int, ...], float, bool, int, float] | None:
    if not requests_attention(module):
        return None
    function, op = module.functions[0], module.functions[0].body[0]
    if len(op.operands) not in {3, 4} or len(function.result_types) != 1:
        return None
    names = cast(
        tuple[str, str, str],
        tuple(value.removeprefix("%") for value in op.operands[:3]),
    )
    args = {arg.name: arg for arg in function.args}
    shapes = tuple(_shape(module, name) for name in names)
    if (
        any(name not in args or args[name].ir_type.dtype != "fp32" for name in names)
        or any(shape is None or len(shape) != 4 for shape in shapes)
    ):
        return None
    q_shape, k_shape, v_shape = shapes
    assert q_shape is not None and k_shape is not None and v_shape is not None
    b, hq, sq, d = q_shape
    bk, hkv, sk, dk = k_shape
    bv, hv, sv, dv = v_shape
    if b != bk or b != bv or hq != hkv or hkv != hv or sk != sv or d != dk:
        return None
    output_name = op.result or "output"
    result = function.result_types[0]
    try:
        output_shape = tuple(int(value) for value in result.shape)
    except (TypeError, ValueError):
        return None
    if result.dtype != "fp32" or output_shape != (b, hq, sq, dv):
        return None
    bias_name = op.operands[3].removeprefix("%") if len(op.operands) == 4 else None
    if bias_name is not None:
        bias = args.get(bias_name)
        if bias is None or bias.ir_type.dtype != "fp32" or _shape(module, bias_name) != (b, hq, sq, sk):
            return None
    raw_window = op.kwargs.get("window", -1)
    if isinstance(raw_window, (tuple, list)):
        if len(raw_window) != 2 or raw_window[0] != raw_window[1]:
            return None
        raw_window = raw_window[0]
    if not isinstance(raw_window, int) or isinstance(raw_window, bool) or raw_window < -1:
        return None
    softcap = float(op.kwargs.get("softcap", op.kwargs.get("logit_softcap", 0.0)) or 0.0)
    dropout = float(op.kwargs.get("dropout_p", op.kwargs.get("dropout", 0.0)) or 0.0)
    scale = float(op.kwargs.get("scale", 1.0 / math.sqrt(float(d))))
    if not math.isfinite(scale) or scale <= 0.0 or not math.isfinite(softcap) or softcap < 0.0 or dropout != 0.0:
        return None
    return names, bias_name, output_name, (b, hq, hkv, sq, sk, d, dv), scale, bool(op.kwargs.get("causal", False)), raw_window, softcap




def supports_cohort2(module: GraphIRModule) -> bool:
    """An x86 cohort-2 op (argreduce/scan/norm/rope/alibi) with an admitted route.

    Admission is the native scheduled contract for every cohort-2 operation.
    """
    from . import scheduled_kernel

    if not requests_cohort2(module):
        return False
    return scheduled_kernel.supports_scheduled_kernel(module, target="x86")


def supports_softmax(module: GraphIRModule) -> bool:
    """An x86 softmax the compiled Graph -> Schedule -> Tile route admits.

    E2E-REAL-6 (x86 unary family, 2026-09-28): admission is the scheduled
    contract's, not a Graph-owned constructor's. The retired constructor
    survives only as the differential baseline
    ``tests/_support/x86_unary_baseline.py``.
    """
    from . import scheduled_kernel

    return requests_softmax(module) and scheduled_kernel.supports_scheduled_kernel(
        module, target="x86"
    )


def supports_reduction(module: GraphIRModule) -> bool:
    """An x86 reduction the compiled Schedule -> Tile route admits (E2E-REAL-6)."""
    from . import scheduled_kernel

    return requests_reduction(module) and scheduled_kernel.supports_scheduled_kernel(
        module, target="x86"
    )


def supports_matmul(module: GraphIRModule) -> bool:
    return _matmul_contract(module) is not None


def supports_promoted_matmul(module: GraphIRModule) -> bool:
    contract = _matmul_contract(module)
    return contract is not None and contract[-1] == ("fp32", "fp32", "fp32")


def supports_attention(module: GraphIRModule) -> bool:
    return _attention_contract(module) is not None


def supports_elementwise(module: GraphIRModule) -> bool:
    """An x86 elementwise op the compiled Schedule -> Tile route admits (E2E-REAL-6)."""
    from . import scheduled_kernel

    return requests_elementwise(module) and scheduled_kernel.supports_scheduled_kernel(
        module, target="x86"
    )


def supports_promoted_elementwise(module: GraphIRModule) -> bool:
    """Measured automatic-selection policy for the X86-E2E-2 first cohort.

    Unary and predicate descriptors meet the retained-route bound at every
    measured size.  Binary descriptors retain a small fixed validation cost,
    so the canonical selector promotes them only from the measured 16K-element
    crossover; explicit packaging remains available for every valid shape.
    The thresholds are a performance policy over the admitted request
    (E2E-REAL-6: admission is the scheduled contract's).
    """
    from . import native_x86_kernel

    if not supports_elementwise(module):
        return False
    request = native_x86_kernel.admit(module)
    family = request.subfamily
    elements = math.prod(request.shapes[-1])
    if family in {"unary", "predicate", "logical"}:
        return True
    if family == "compare":
        return elements >= 32_768
    if family in {"binary", "bitwise"}:
        return elements >= 16_384 if family == "binary" else elements >= 32_768
    if family == "transcendental":
        return True
    if family == "where":
        return elements >= 1_048_576
    if family == "binary_math":
        return elements >= 8_224
    return False


_GENERATED_LLVM_TOOLS = ("mlir-translate", "llc", "ld.lld")
# Elementwise subfamilies with a generated kernel (X86GenerateElementwisePass).
# The exact ones equal their C kernels bit for bit; transcendental and
# binary_math (pow, silu_mul) are approximated by MLIR's polynomial patterns
# and hold the C kernels' error budget (libm within atol/rtol 2e-5).
_GENERATED_ELEMENTWISE = frozenset({
    "unary", "binary", "predicate", "compare", "logical", "bitwise", "where",
    "transcendental", "binary_math",
})
# Kinds with no math op and no MLIR approximation.
_GENERATED_REFUSED_KINDS = frozenset({("transcendental", "lgamma"), ("transcendental", "digamma")})
_GENERATED_COVERAGE = (
    "x86 generated kernels at a declared level cover elementwise "
    "unary, binary, predicate, compare, logical, bitwise, where, "
    "transcendental (not lgamma or digamma), pow and silu_mul"
)
_GENERATED_PAYLOAD_CACHE: OrderedDict[tuple[object, ...], tuple[str, bytes, str, str, str]] = OrderedDict()
_GENERATED_PAYLOAD_CACHE_LIMIT = 64
_GENERATED_PAYLOAD_LOCK = RLock()


def _generated_tools() -> dict[str, Path | None]:
    from .llvm_tools import find_llvm_tool

    return {"tessera-opt": _tessera_opt(), **{name: find_llvm_tool(name) for name in _GENERATED_LLVM_TOOLS}}


def _generated_tools_missing() -> str | None:
    """Why the generated-kernel route cannot compile here, or None."""
    missing = [name for name, path in _generated_tools().items() if path is None]
    if missing:
        return (
            "the generated x86 kernel route needs "
            + ", ".join(missing)
            + " (tessera-opt from the build; the others from LLVM 23)"
        )
    return None


def _run_tool(argv: list[str], stdin: bytes | None = None) -> bytes:
    result = subprocess.run(argv, input=stdin, capture_output=True, check=False, timeout=300)
    if result.returncode:
        raise RuntimeError(
            f"{Path(argv[0]).name} failed: "
            + (result.stderr.decode(errors="replace").strip() or str(result.returncode))
        )
    return result.stdout


def _lower_generated(tile_ir: str, level: str) -> tuple[str, bytes, str, str, str]:
    """Tile IR -> generated Target IR -> a shared object compiled for *level*.

    X86-ISA-TIER-1 V2: ``tessera-x86-executable{level=...}`` gives the Target
    IR's kernel call a compiler-generated definition; ``tessera-x86-generated-
    to-llvm`` lowers it to the LLVM dialect; ``mlir-translate``, ``llc
    -mcpu=<level>`` and ``ld.lld -shared`` produce the image. Returns
    ``(target_ir, payload, compiler, toolchain, symbol)``.
    """
    if level not in X86_GENERATED_LEVELS:
        raise ValueError(f"unknown x86-64 level {level!r}")
    if missing := _generated_tools_missing():
        raise RuntimeError(missing)
    tools = cast(dict[str, Path], _generated_tools())
    identity = tuple(_file_identity(path) for path in tools.values())
    key = (tile_ir, level, identity)
    with _GENERATED_PAYLOAD_LOCK:
        if cached := _GENERATED_PAYLOAD_CACHE.get(key):
            _GENERATED_PAYLOAD_CACHE.move_to_end(key)
            return cached
    from . import x86_compile_cache
    import tempfile

    tool = tools["tessera-opt"]
    pipeline = X86ExecutablePipeline(family="elementwise", level=level)
    try:
        target_ir = x86_compile_cache.run(tool, tile_ir, f"--pass-pipeline={pipeline.pass_pipeline()}")
    except RuntimeError as exc:
        raise RuntimeError("x86 generated lowering failed: " + str(exc)) from exc
    symbols = sorted(set(re.findall(r"call @(tessera_x86_gen_\w+)\(", target_ir)))
    if len(symbols) != 1:
        raise RuntimeError(f"x86 generated lowering must call one generated kernel, found {symbols}")
    symbol = symbols[0]
    llvm_dialect = x86_compile_cache.run(
        tool, target_ir, "--pass-pipeline=builtin.module(tessera-x86-generated-to-llvm)"
    )
    llvm_ir = _run_tool([str(tools["mlir-translate"]), "--mlir-to-llvmir", "-"], llvm_dialect.encode())
    with tempfile.TemporaryDirectory(prefix="tessera-x86-gen-") as scratch:
        obj, shared = Path(scratch) / "kernel.o", Path(scratch) / "kernel.so"
        _run_tool([
            str(tools["llc"]), "-O3", "-mtriple=x86_64-unknown-linux-gnu", f"-mcpu={level}",
            "-relocation-model=pic", "-filetype=obj", "-o", str(obj), "-",
        ], llvm_ir)
        _run_tool([str(tools["ld.lld"]), "-shared", "-o", str(shared), str(obj)])
        payload_bytes = shared.read_bytes()
    compiler = x86_compile_cache.version_fingerprint(tool)
    llvm_versions = "|".join(
        _run_tool([str(tools[name]), "--version"]).decode(errors="replace").strip()
        for name in ("llc", "ld.lld")
    )
    toolchain = hashlib.sha256(f"{compiler}|{llvm_versions}|{level}".encode()).hexdigest()
    result = (target_ir, payload_bytes, compiler, toolchain, symbol)
    with _GENERATED_PAYLOAD_LOCK:
        _GENERATED_PAYLOAD_CACHE[key] = result
        _GENERATED_PAYLOAD_CACHE.move_to_end(key)
        while len(_GENERATED_PAYLOAD_CACHE) > _GENERATED_PAYLOAD_CACHE_LIMIT:
            _GENERATED_PAYLOAD_CACHE.popitem(last=False)
    return result


def _image(
    *, target_ir: str, payload: bytes, compiler: str, toolchain: str,
    pipeline_name: str, symbol: str, abi: str,
    architecture: str = X86_AVX512_ARCHITECTURE,
) -> NativeImageArtifact:
    return NativeImageArtifact(
        target="x86", architecture=architecture, pipeline_name=pipeline_name,
        compiler_fingerprint=compiler, toolchain_fingerprint=toolchain,
        target_ir_digest=hashlib.sha256(target_ir.encode()).hexdigest(),
        binary_format="shared_object", payload=payload,
        entry_points=(NativeEntryPoint(symbol, abi),), compile_state="prepackaged",
    )


def package_cohort2(module: GraphIRModule, *, pipeline_name: str) -> X86NativePackage:
    """Compile an x86 cohort-2 op through native Schedule/Tile.

    E2E-REAL-6 (x86 cohort-2 family, 2026-09-28): argmax/argmin, the scans and
    rope lower through ``NativeX86Kernel.h``, cumsum through
    ``NativeAbsolute.h`` and the norms through ``schedule.norm``; the package
    is projected from the replayed Tile IR by :func:`package_scheduled_kernel`.
    ALiBi keeps its retired constructor (``_alibi_contract``).
    """
    from . import scheduled_kernel

    if not requests_cohort2(module):
        raise ValueError("x86 native cohort 2 requires one supported static f32 operation")
    return package_scheduled_kernel(
        scheduled_kernel.lower_scheduled_kernel(module, target="x86"),
        pipeline_name=pipeline_name,
    )


def _scheduled_unary_architecture(architecture: str) -> str:
    """The native Schedule ``tessera.arch`` for one x86 image architecture."""
    if architecture == X86_BASE_ARCHITECTURE:
        return "x86_64_base"
    if architecture == X86_AVX512_ARCHITECTURE:
        return "zen5-avx512"
    raise ValueError(f"unsupported x86 unary architecture {architecture!r}")


def package_softmax(
    module: GraphIRModule, *, pipeline_name: str,
    architecture: str = X86_AVX512_ARCHITECTURE,
) -> X86NativePackage:
    """Compile an x86 softmax through native Schedule and Tile IR.

    E2E-REAL-6 (x86 unary family, 2026-09-28): no Python Tile construction and
    no Graph-owned admission. The Graph op is lowered by the native compiler
    (Graph -> Schedule -> Tile, ``scheduled_kernel``), replayed, and its
    descriptor projected from the serialized IR by
    :func:`package_scheduled_kernel`.
    """
    from . import scheduled_kernel

    if not requests_softmax(module):
        raise ValueError("x86 native softmax requires one static f32 last-axis operation")
    native_architecture = _scheduled_unary_architecture(architecture)
    artifact = scheduled_kernel.lower_scheduled_kernel(
        module, target="x86", architecture=native_architecture
    )
    return package_scheduled_kernel(artifact, pipeline_name=pipeline_name)


def package_reduction(
    module: GraphIRModule, *, pipeline_name: str,
    architecture: str = X86_AVX512_ARCHITECTURE,
) -> X86NativePackage:
    """Compile an x86 reduction through native Schedule and Tile IR (E2E-REAL-6)."""
    from . import scheduled_kernel

    if not requests_reduction(module):
        raise ValueError("x86 native reduction requires one static f32 last-axis operation")
    native_architecture = _scheduled_unary_architecture(architecture)
    artifact = scheduled_kernel.lower_scheduled_kernel(
        module, target="x86", architecture=native_architecture
    )
    return package_scheduled_kernel(artifact, pipeline_name=pipeline_name)


def package_matmul(module: GraphIRModule, *, pipeline_name: str) -> X86NativePackage:
    contract = _matmul_contract(module)
    if contract is None:
        raise ValueError("x86 native matmul requires one static rank-2 f32 matmul")
    from .scheduled_matmul import lower_scheduled_matmul
    return package_scheduled_matmul(lower_scheduled_matmul(module, target="x86"), pipeline_name=pipeline_name)


def package_scheduled_matmul(
    artifact: ScheduledMatmulArtifact,
    *,
    pipeline_name: str,
) -> X86NativePackage:
    """Package the exact Schedule-to-Tile artifact without re-entering Graph IR."""

    artifact.validate()
    from .scheduled_matmul import verify_matmul_projection
    verify_matmul_projection(artifact)
    if (
        artifact.target != "x86"
        or artifact.architecture != "zen5-avx512"
        or (artifact.a_dtype, artifact.b_dtype, artifact.output_dtype)
        not in (("fp32", "fp32", "fp32"), ("bf16", "bf16", "fp32"), ("fp64", "fp64", "fp64"), ("uint8", "int8", "int32"))
    ):
        raise ValueError("x86 scheduled matmul requires the f32/bf16/f64/u8s8 Zen 5 AVX-512 contract")
    mixed = artifact.a_dtype == "uint8"
    bf16 = artifact.a_dtype == "bf16"
    f64 = artifact.a_dtype == "fp64"
    symbol = "tessera_x86_avx512_vnni_gemm_u8s8_s32" if mixed else "tessera_x86_avx512_gemm_bf16" if bf16 else "tessera_x86_avx512_gemm_f64" if f64 else "tessera_x86_avx512_gemm_f32"
    abi = X86_MATMUL_U8S8_S32_ABI if mixed else X86_MATMUL_BF16_F32_ABI if bf16 else X86_MATMUL_F64_ABI if f64 else X86_MATMUL_F32_ABI
    target_ir, payload, compiler, toolchain = _lower(
        artifact.tile_ir, symbol, "matmul"
    )
    image = _image(
        target_ir=target_ir,
        payload=payload,
        compiler=compiler,
        toolchain=toolchain,
        pipeline_name=pipeline_name,
        symbol=symbol,
        abi=abi,
    )
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest,
        entry_symbol=symbol,
        abi_id=abi,
        buffers=(
            BufferBinding(0, artifact.a_name, "input", artifact.a_dtype, 2, "row_major", 1 if mixed else 2 if bf16 else 8 if f64 else 4),
            BufferBinding(1, artifact.b_name, "input", artifact.b_dtype, 2, "row_major", 1 if mixed else 2 if bf16 else 8 if f64 else 4),
            BufferBinding(2, artifact.output_name, "output", artifact.output_dtype, 2, "row_major", 8 if f64 else 4),
        ),
        scalars=(
            ScalarArgument(3, "M", "int64"),
            ScalarArgument(4, "N", "int64"),
            ScalarArgument(5, "K", "int64"),
        ),
        shape_guards=(
            ShapeGuard(artifact.a_name, 0, "eq", artifact.m),
            ShapeGuard(artifact.a_name, 1, "eq", artifact.k),
            ShapeGuard(artifact.b_name, 0, "eq", artifact.k),
            ShapeGuard(artifact.b_name, 1, "eq", artifact.n),
            ShapeGuard(artifact.output_name, 0, "eq", artifact.m),
            ShapeGuard(artifact.output_name, 1, "eq", artifact.n),
        ),
        geometry=LaunchGeometry(policy="x86_avx512_gemm_rows"),
        ordering=OrderingSemantics(
            ordered_submission=True,
            residency="all",
            synchronization=("return",),
        ),
        provenance={
            "work_item": "E2E-REAL-3",
            "route": "canonical_scheduled_tile_consumer",
            "shape": [artifact.m, artifact.n, artifact.k],
            "a_storage": "u8" if mixed else artifact.storage,
            "b_storage": "i8" if mixed else artifact.storage,
            "output_storage": artifact.accum,
            "accum": artifact.accum,
            "macro_tile": [artifact.macro_tile_m, artifact.macro_tile_n],
            "required_features": ["avx512bw", "avx512_vnni"] if mixed else ["avx512_bf16"] if bf16 else ["avx512f", "fma"],
            "schedule_digest": artifact.schedule_digest,
            "tile_ir_digest": artifact.tile_digest,
        },
    )
    return X86NativePackage(
        artifact.tile_ir,
        target_ir,
        target_ir,
        image,
        descriptor,
    )


def package_scheduled_kernel(
    artifact: ScheduledKernelArtifact,
    *,
    pipeline_name: str,
    level: str | None = None,
) -> X86NativePackage:
    """Package a replayed Schedule/Tile artifact with the verified unary cache.

    *level* (X86-ISA-TIER-1 V2) generates the kernel for that x86-64 level
    instead of calling the prebuilt AVX-512 image; only the elementwise
    subfamilies in ``_GENERATED_ELEMENTWISE`` accept one.
    """
    artifact.validate()
    if artifact.record:
        return _package_x86_kernel(artifact, pipeline_name=pipeline_name, level=level)
    if level is not None:
        raise ValueError(f"x86 generated kernels at a declared level do not cover {artifact.family}")
    from .native_unary_contract import verify_unary_ancestry

    architecture = (
        X86_BASE_ARCHITECTURE if artifact.architecture == "x86_64_base"
        else X86_AVX512_ARCHITECTURE
    )
    tool_identity = _file_identity(_tessera_opt())
    library_identity = _file_identity(_library_path(architecture))
    key = None
    if tool_identity is not None and library_identity is not None:
        key = (artifact, pipeline_name, tool_identity, library_identity,
               _lower, verify_unary_ancestry)
        with _UNARY_PACKAGE_CACHE_LOCK:
            if cached := _SCHEDULED_UNARY_PACKAGE_CACHE.get(key):
                _SCHEDULED_UNARY_PACKAGE_CACHE.move_to_end(key)
                return deepcopy(cached)
    package = _package_scheduled_kernel_uncached(artifact, pipeline_name=pipeline_name)
    if key is not None and (tool_identity, library_identity) == (
        _file_identity(_tessera_opt()), _file_identity(_library_path(architecture))
    ):
        with _UNARY_PACKAGE_CACHE_LOCK:
            _SCHEDULED_UNARY_PACKAGE_CACHE[key] = deepcopy(package)
            _SCHEDULED_UNARY_PACKAGE_CACHE.move_to_end(key)
            if len(_SCHEDULED_UNARY_PACKAGE_CACHE) > _UNARY_PACKAGE_CACHE_LIMIT:
                _SCHEDULED_UNARY_PACKAGE_CACHE.popitem(last=False)
    return package


def _package_scheduled_kernel_uncached(
    artifact: ScheduledKernelArtifact,
    *,
    pipeline_name: str,
) -> X86NativePackage:
    """Package the exact E2E-REAL-5 Tile artifact without Graph resynthesis."""

    artifact.validate()
    if artifact.record:
        return _package_x86_kernel(artifact, pipeline_name=pipeline_name)
    from .native_unary_contract import verify_unary_ancestry
    baseline = artifact.architecture == "x86_64_base"
    architecture = X86_BASE_ARCHITECTURE if baseline else X86_AVX512_ARCHITECTURE
    verify_unary_ancestry(artifact, target="x86", architecture=artifact.architecture)
    if (
        artifact.target != "x86"
        or artifact.architecture not in ("zen5-avx512", "x86_64_base")
        or artifact.dtype != "fp32"
        or artifact.storage != "f32"
        or artifact.accum != "f32"
    ):
        raise ValueError("x86 scheduled semantic kernel requires a supported f32 architecture contract")
    scalars: tuple[ScalarArgument, ...]
    semantic_provenance: dict[str, object] = {}
    if artifact.family == "softmax":
        symbol, abi = ("tessera_x86_base_softmax_f32" if baseline else "tessera_x86_avx512_softmax_f32"), X86_SOFTMAX_F32_ABI
        scalars = (ScalarArgument(2, "Rows", "int64"), ScalarArgument(3, "K", "int64"))
        geometry = architecture + "_rows"
    elif artifact.family == "reduce" and artifact.axis == len(artifact.input_shape) - 1:
        symbol, abi = ("tessera_x86_base_reduce_f32" if baseline else "tessera_x86_avx512_reduce_f32"), X86_REDUCE_F32_ABI
        scalars = (
            ScalarArgument(2, "Outer", "int64"),
            ScalarArgument(3, "AxisExtent", "int64"),
            ScalarArgument(4, "Inner", "int64"),
        )
        geometry = architecture + "_rows"
        # NaN policy is semantic (Decision #21a): read it from the replayed
        # Tile op and carry it into the descriptor (Decision #32). Both x86
        # reduce kernels implement only ``propagate`` (avx512_reduce_f32.cpp,
        # base_e2e_f32.cpp); anything else fails closed.
        nan_modes = re.findall(r'\bnan_mode = "([a-z_]+)"', artifact.tile_ir)
        if nan_modes != ["propagate"]:
            raise ValueError('x86 scheduled reduction requires one replayed nan_mode = "propagate"')
        semantic_provenance = {"nan_mode": nan_modes[0]}
    elif artifact.family == "norm" and not baseline:
        return _package_x86_norm(artifact, pipeline_name=pipeline_name)
    else:
        raise ValueError("unsupported x86 scheduled semantic-kernel family")
    family = "reduction" if artifact.family == "reduce" else artifact.family
    target_ir, payload, compiler, toolchain = (
        _lower(artifact.tile_ir, symbol, family, architecture) if baseline
        else _lower(artifact.tile_ir, symbol, family)
    )
    image = _image(
        target_ir=target_ir, payload=payload, compiler=compiler,
        toolchain=toolchain, pipeline_name=pipeline_name, symbol=symbol, abi=abi, architecture=architecture,
    )
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest,
        entry_symbol=symbol,
        abi_id=abi,
        buffers=(
            BufferBinding(0, artifact.input_name, "input", "fp32", len(artifact.input_shape), "row_major", 4),
            BufferBinding(1, artifact.output_name, "output", "fp32", len(artifact.output_shape), "row_major", 4),
        ),
        scalars=scalars,
        shape_guards=tuple(
            [ShapeGuard(artifact.input_name, i, "eq", extent) for i, extent in enumerate(artifact.input_shape)]
            + [ShapeGuard(artifact.output_name, i, "eq", extent) for i, extent in enumerate(artifact.output_shape)]
        ),
        geometry=LaunchGeometry(policy=geometry),
        ordering=OrderingSemantics(ordered_submission=True, residency="all", synchronization=("return",)),
        provenance={
            "work_item": "E2E-REAL-5",
            "sync_key": "E2E-REAL-2026-08-05",
            "route": "canonical_scheduled_tile_consumer",
            "family": artifact.family,
            "kind": artifact.kind,
            "shape": list(artifact.input_shape),
            "output_shape": list(artifact.output_shape),
            "axis": artifact.axis,
            "keepdims": artifact.keepdims,
            "rows": artifact.rows,
            "columns": artifact.columns,
            "outer": artifact.outer,
            "axis_extent": artifact.axis_extent,
            "inner": artifact.inner,
            "exp_mode": "accurate",
            "ftz": False,
            "storage": artifact.storage,
            "accum": artifact.accum,
            **semantic_provenance,
            "schedule_digest": artifact.schedule_digest,
            "tile_ir_digest": artifact.tile_digest,
            "required_features": [] if baseline else ["avx512f"],
        },
    )
    return X86NativePackage(artifact.tile_ir, target_ir, target_ir, image, descriptor)


def _package_x86_norm(artifact: ScheduledKernelArtifact, *, pipeline_name: str) -> X86NativePackage:
    """The x86 row-normalization ABI from a replayed ``schedule.norm`` (E2E-REAL-6).

    ``verify_unary_ancestry`` has already replayed Schedule -> Tile and matched
    kind, shape, storage and epsilon against the native parent. The epsilon in
    the descriptor is the f32 the Schedule hashed and the kernel receives.
    """
    import struct

    if (artifact.kind not in {"rmsnorm", "layernorm"} or artifact.axis != -1
            or artifact.output_shape != artifact.input_shape
            or not math.isfinite(artifact.epsilon) or artifact.epsilon <= 0.0):
        raise ValueError("unsupported x86 scheduled norm contract")
    tile_eps = re.findall(r"arith\.constant ([-+0-9.eE]+) : f32", artifact.tile_ir)
    if len(tile_eps) != 1 or struct.pack("f", float(tile_eps[0])) != struct.pack("f", artifact.epsilon):
        raise ValueError("x86 scheduled norm epsilon disagrees with native Tile IR")
    symbol = ("tessera_x86_avx512_rmsnorm_f32" if artifact.kind == "rmsnorm"
              else "tessera_x86_avx512_layernorm_f32")
    target_ir, payload, compiler, toolchain = _lower(artifact.tile_ir, symbol, "norm")
    image = _image(
        target_ir=target_ir, payload=payload, compiler=compiler, toolchain=toolchain,
        pipeline_name=pipeline_name, symbol=symbol, abi=X86_NORM_F32_ABI,
    )
    shape = artifact.input_shape
    names = (artifact.input_name, artifact.output_name)
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest, entry_symbol=symbol, abi_id=X86_NORM_F32_ABI,
        buffers=tuple(
            BufferBinding(index, name, "input" if index == 0 else "output", "fp32",
                          len(shape), "row_major", 4)
            for index, name in enumerate(names)
        ),
        scalars=(
            ScalarArgument(2, "Rows", "int64"), ScalarArgument(3, "Cols", "int64"),
            ScalarArgument(4, "Epsilon", "float32"),
        ),
        shape_guards=tuple(
            ShapeGuard(name, axis, "eq", extent)
            for name in names for axis, extent in enumerate(shape)
        ),
        geometry=LaunchGeometry(policy="x86_avx512_norm"),
        ordering=OrderingSemantics(
            ordered_submission=True, residency="all", synchronization=("return",),
        ),
        provenance={
            "work_item": "E2E-REAL-6", "route": "canonical_scheduled_tile_consumer",
            "family": "norm", "kind": artifact.kind, "shape": list(shape),
            "output_shape": list(artifact.output_shape),
            "rows": artifact.rows, "cols": artifact.columns, "storage": "f32",
            "accum": artifact.accum, "eps": float(artifact.epsilon),
            "schedule_digest": artifact.schedule_digest,
            "tile_ir_digest": artifact.tile_digest,
            "required_features": ["avx512f"],
        },
    )
    return X86NativePackage(artifact.tile_ir, target_ir, target_ir, image, descriptor)


_X86_ELEMENTWISE_ENTRIES: dict[str, tuple[str, str]] = {
    "unary": ("tessera_x86_avx512_unary_f32", X86_UNARY_F32_ABI),
    "binary": ("tessera_x86_avx512_binary_f32", X86_BINARY_F32_ABI),
    "predicate": ("tessera_x86_avx512_predicate_f32", X86_PREDICATE_F32_ABI),
    "compare": ("tessera_x86_avx512_compare_f32", X86_COMPARE_F32_ABI),
    "logical": ("tessera_x86_avx512_logical_i8", X86_LOGICAL_I8_ABI),
    "bitwise": ("tessera_x86_avx512_bitwise_i32", X86_BITWISE_I32_ABI),
    "where": ("tessera_x86_avx512_where_f32", X86_WHERE_F32_ABI),
    "transcendental": ("tessera_x86_avx512_transcendental_f32", X86_TRANSCENDENTAL_F32_ABI),
}
_X86_STORAGE_DTYPE = {"f32": "fp32", "i8": "bool", "i32": "int32", "i64": "int64"}
_X86_ORDERING = OrderingSemantics(ordered_submission=True, residency="all", synchronization=("return",))


def _tile_kernel_attrs(tile_ir: str, op: str) -> dict[str, str]:
    match = re.search(re.escape(op) + r" [^{]*\{([^{}]*)\}", tile_ir, re.S)
    if match is None:
        raise ValueError(f"x86 native kernel Tile artifact lost its {op}")
    return dict(re.findall(r'([\w.]+) = ("[^"]*"|true|false|-?\d+ : i64)', match[1]))


def _package_x86_kernel(
    artifact: ScheduledKernelArtifact, *, pipeline_name: str, level: str | None = None,
) -> X86NativePackage:
    """Package a replayed x86 elementwise / cohort-2 / breadth native contract.

    E2E-REAL-6 (2026-09-28). Every descriptor field comes from the contract
    serialized in native-printed Tile IR (``native_x86_kernel.project``): the
    binding order, per-binding shape and storage, the ABI's compile-time
    scalars and the ABI key. The descriptor reproduces what the retired
    Graph-owned constructors produced (differential:
    ``tests/unit/test_x86_kernel_differential.py``), with the route stated.
    """
    from . import native_x86_kernel

    projection = native_x86_kernel.project(artifact)
    names, shapes = projection.bindings, projection.shapes
    dtypes = tuple(_X86_STORAGE_DTYPE[storage] for storage in projection.storage)
    family, sub, kind = projection.family, projection.subfamily, projection.kind
    common = {
        "work_item": "E2E-REAL-6", "route": "canonical_scheduled_tile_consumer",
        "numeric_policy": projection.numeric_policy,
        "schedule_digest": projection.schedule_digest,
        "tile_ir_digest": artifact.tile_digest,
    }
    tile_attrs = _tile_kernel_attrs(artifact.tile_ir, native_x86_kernel.TILE_OPS[family])
    guards = tuple(
        ShapeGuard(name, axis, "eq", extent)
        for name, shape in zip(names, shapes) for axis, extent in enumerate(shape)
    )
    if family == "elementwise":
        if tile_attrs.get("family") != f'"{sub}"' or tile_attrs.get("kind") != f'"{kind}"':
            raise ValueError("x86 native elementwise Tile op disagrees with its contract")
        if sub == "binary_math":
            symbol = "tessera_x86_avx512_pow_f32" if kind == "pow" else "tessera_x86_avx512_silu_mul_f32"
            abi = X86_BINARY_MATH_F32_ABI
        else:
            symbol, abi = _X86_ELEMENTWISE_ENTRIES[sub]
        n = math.prod(shapes[-1])
        if projection.scalars.get("N", n) != n:
            raise ValueError("x86 native elementwise element count disagrees with its shape")
        buffers = tuple(
            BufferBinding(index, name, "input" if index < len(names) - 1 else "output",
                          dtype, len(shape), "row_major", 1 if dtype == "bool" else 4)
            for index, (name, dtype, shape) in enumerate(zip(names, dtypes, shapes))
        )
        scalars: tuple[ScalarArgument, ...] = (ScalarArgument(len(buffers), "N", "int64"),)
        geometry = "x86_avx512_flat"
        pipeline_family = "elementwise"
        provenance: dict[str, object] = {
            "family": sub, "kind": kind, "shape": list(shapes[-1]), "elements": n,
            "storage": ("mixed_i8_f32" if sub == "where" else projection.storage[0]),
            "output_storage": projection.storage[-1],
        }
    elif family in {"argreduce", "scan", "rope", "alibi"}:
        symbol, abi = {
            "argreduce": ("tessera_x86_avx512_argreduce_f32", X86_ARGREDUCE_F32_ABI),
            "scan": ("tessera_x86_avx512_scan_f32", X86_SCAN_F32_ABI),
            "rope": ("tessera_x86_avx512_rope_f32", X86_ROPE_F32_ABI),
            "alibi": ("tessera_x86_avx512_alibi_f32", X86_ALIBI_F32_ABI),
        }[family]
        logical = projection.extras.get("logical_shape", shapes[0])
        if not isinstance(logical, tuple) or math.prod(logical) != math.prod(shapes[0]):
            raise ValueError("x86 native argreduce/scan logical shape disagrees with its operand")
        # The operand is described at its real shape. A flattened (`axis=None`)
        # argmax reads it as one row of `Cols` contiguous elements; the retired
        # constructor described a rank-1 operand the caller never passes, and
        # the runtime refused that descriptor for any rank >= 2 operand.
        input_shapes = list(shapes[:-1])
        rows, cols = (
            (int(projection.scalars["H"]), int(projection.scalars["S"]))
            if family == "alibi" else
            (int(projection.scalars["Rows"]), int(projection.scalars["Cols"]))
        )
        buffers = tuple(
            BufferBinding(index, name, "input", "fp32", len(shape), "row_major", 4)
            for index, (name, shape) in enumerate(zip(names[:-1], input_shapes))
        ) + (BufferBinding(len(names) - 1, names[-1], "output", dtypes[-1],
                           len(shapes[-1]), "row_major", 4),)
        guards = tuple(
            ShapeGuard(name, axis, "eq", extent)
            for name, shape in zip(names, (*input_shapes, shapes[-1]))
            for axis, extent in enumerate(shape)
        )
        scalar_names = ("H", "S") if family == "alibi" else ("Rows", "Cols")
        scalars = (ScalarArgument(len(buffers), scalar_names[0], "int64"),
                   ScalarArgument(len(buffers) + 1, scalar_names[1], "int64"))
        geometry = f"x86_avx512_{family}"
        pipeline_family = family
        provenance = {
            "family": family, "kind": kind, "shape": list(input_shapes[0]),
            "output_shape": list(shapes[-1]), "rows": rows, "cols": cols, "storage": "f32",
            **({"tie_break": "first"} if family == "argreduce" else {}),
            **({"inclusive": True} if family == "scan" else {}),
        }
        expected = ({"kind": f'"{kind}"', "tie_break": '"first"'} if family == "argreduce"
                    else {"kind": f'"{kind}"', "inclusive": "true"} if family == "scan"
                    else {"layout": '"interleaved_pairs"'} if family == "rope"
                    else {"formula": '"slope_times_j_minus_i"'})
        if any(tile_attrs.get(key) != value for key, value in expected.items()):
            raise ValueError(f"x86 native {family} Tile op disagrees with its contract")
    else:
        from .x86_breadth import X86_BREADTH_ABIS

        spec = X86_BREADTH_ABIS.get(sub)
        if spec is None:
            raise ValueError(f"x86 native breadth ABI {sub!r} is not registered")
        if (tile_attrs.get("symbol") != f'"{spec.symbol}"' or tile_attrs.get("abi") != f'"{spec.abi_id}"'
                or tile_attrs.get("family") != f'"{spec.family}"'):
            raise ValueError("x86 native breadth Tile carrier disagrees with the ABI registry")
        symbol, abi = spec.symbol, spec.abi_id
        buffer_args = tuple(argument for argument in spec.args if argument.kind == "buffer")
        if len(buffer_args) != len(names):
            raise ValueError("x86 native breadth bindings disagree with the ABI registry")
        public = {argument.name: name for argument, name in zip(buffer_args, names)}
        buffers = tuple(
            BufferBinding(index, name, argument.direction, argument.dtype, len(shape), "row_major", 4)
            for index, (argument, name, shape) in enumerate(zip(buffer_args, names, shapes))
        )
        scalar_args = tuple(argument for argument in spec.args if argument.kind == "scalar")
        if set(projection.scalars) != {argument.name for argument in scalar_args}:
            raise ValueError("x86 native breadth scalars disagree with the ABI registry")
        scalars = tuple(
            ScalarArgument(len(buffers) + index, argument.name, argument.dtype)
            for index, argument in enumerate(scalar_args)
        )
        geometry = f"x86_avx512_{spec.family}"
        pipeline_family = spec.family
        graph_scalars = {argument.name: projection.scalars[argument.name] for argument in scalar_args}
        provenance = {
            "cohort": spec.cohort, "family": spec.family, "effects": spec.effects,
            "public_route": spec.public_route, "returns_status": spec.returns_status,
            "abi_arguments": [
                {"name": arg.name, "kind": arg.kind, "dtype": arg.dtype,
                 "direction": arg.direction,
                 **({"binding": public[arg.name]} if arg.name in public else {})}
                for arg in spec.args
            ],
            "graph_level": True, "selector_family": kind, "graph_scalars": graph_scalars,
            **({"kind": int(graph_scalars["Kind"]), "parameter": float(graph_scalars["Parameter"])}
               if kind == "pointwise_loss" else {}),
        }
    architecture = X86_AVX512_ARCHITECTURE
    if level is not None:
        # X86-ISA-TIER-1 V2: same Tile kernel, same C ABI, generated for level.
        if family != "elementwise" or sub not in _GENERATED_ELEMENTWISE:
            raise ValueError(f"{_GENERATED_COVERAGE}, not {family}/{sub}")
        if (sub, kind) in _GENERATED_REFUSED_KINDS:
            raise ValueError(f"{_GENERATED_COVERAGE}, not {sub}/{kind}")
        target_ir, payload, compiler, toolchain, symbol = _lower_generated(artifact.tile_ir, level)
        architecture = level
        geometry = f"x86_{level.replace('-', '_')}_flat"
        common = {**common, "codegen": "generated_llvm", "x86_level": level}
    else:
        target_ir, payload, compiler, toolchain = _lower(artifact.tile_ir, symbol, pipeline_family)
    image = _image(
        target_ir=target_ir, payload=payload, compiler=compiler, toolchain=toolchain,
        pipeline_name=pipeline_name, symbol=symbol, abi=abi, architecture=architecture,
    )
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest, entry_symbol=symbol, abi_id=abi,
        buffers=buffers, scalars=scalars, shape_guards=guards,
        geometry=LaunchGeometry(policy=geometry), ordering=_X86_ORDERING,
        provenance={**provenance, **common},
    )
    return X86NativePackage(artifact.tile_ir, target_ir, target_ir, image, descriptor)


def package_scheduled_attention(
    artifact: ScheduledAttentionArtifact,
    *,
    pipeline_name: str,
) -> X86NativePackage:
    """Package the exact E2E-REAL-5A Tile artifact without Graph re-entry."""

    artifact.validate()
    from .native_attention_contract import verify_attention_ancestry
    verify_attention_ancestry(artifact, target='x86', architecture='zen5-avx512')
    if (
        artifact.target != "x86"
        or artifact.architecture != "zen5-avx512"
        or artifact.dtype != "fp32"
        or artifact.storage != "f32"
        or artifact.accum != "f32"
        or artifact.dropout_p != 0.0
        or artifact.window_left != artifact.window_right
        or artifact.backward_lse_policy != "save_lse"
        or artifact.backward_lse_selection != "saved"
    ):
        raise ValueError("x86 scheduled attention requires the Zen 5 f32 policy")
    extended = (
        artifact.bias_name is not None
        or artifact.window_left >= 0
        or artifact.softcap > 0.0
    )
    symbol = (
        "tessera_x86_flash_attn_ext_f32"
        if extended
        else "tessera_x86_flash_attn_f32"
    )
    abi = X86_ATTENTION_EXT_F32_ABI if extended else X86_ATTENTION_F32_ABI
    target_ir, payload, compiler, toolchain = _lower(
        artifact.tile_ir, symbol, "attention"
    )
    image = _image(
        target_ir=target_ir,
        payload=payload,
        compiler=compiler,
        toolchain=toolchain,
        pipeline_name=pipeline_name,
        symbol=symbol,
        abi=abi,
    )
    b, hq, hkv, sq, sk, d, dv = artifact.dims
    bindings = [
        BufferBinding(0, artifact.q_name, "input", "fp32", 4, "row_major", 4),
        BufferBinding(1, artifact.k_name, "input", "fp32", 4, "row_major", 4),
        BufferBinding(2, artifact.v_name, "input", "fp32", 4, "row_major", 4),
    ]
    if artifact.bias_name is not None:
        bindings.append(
            BufferBinding(3, artifact.bias_name, "input", "fp32", 4, "row_major", 4)
        )
    bindings.append(
        BufferBinding(
            len(bindings), artifact.output_name, "output", "fp32", 4,
            "row_major", 4,
        )
    )
    shapes = {
        artifact.q_name: (b, hq, sq, d),
        artifact.k_name: (b, hkv, sk, d),
        artifact.v_name: (b, hkv, sk, dv),
        artifact.output_name: (b, hq, sq, dv),
    }
    if artifact.bias_name is not None:
        shapes[artifact.bias_name] = (b, hq, sq, sk)
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest,
        entry_symbol=symbol,
        abi_id=abi,
        buffers=tuple(bindings),
        scalars=tuple(
            ScalarArgument(len(bindings) + index, name, "int64")
            for index, name in enumerate(("B", "Hq", "Hkv", "Sq", "Sk", "D", "Dv"))
        ),
        shape_guards=tuple(
            ShapeGuard(name, axis, "eq", extent)
            for name, shape in shapes.items()
            for axis, extent in enumerate(shape)
        ),
        geometry=LaunchGeometry(policy="x86_avx512_attention_rows"),
        ordering=OrderingSemantics(
            ordered_submission=True,
            residency="all",
            synchronization=("return",),
        ),
        provenance={
            "work_item": "E2E-REAL-5A",
            "sync_key": "E2E-REAL-ATTENTION-2026-08-05",
            "route": "canonical_scheduled_tile_consumer",
            "semantic_route": artifact.recurrence,
            "shape": list(artifact.dims),
            "storage": artifact.storage,
            "accum": artifact.accum,
            "scale": artifact.scale,
            "causal": artifact.causal,
            "bias": artifact.bias_name is not None,
            "window": artifact.window_left,
            "window_left": artifact.window_left,
            "window_right": artifact.window_right,
            "softcap": artifact.softcap,
            "dropout_p": artifact.dropout_p,
            "tile_q": artifact.tile_q,
            "tile_kv": artifact.tile_kv,
            "backward_lse_policy": artifact.backward_lse_policy,
            "backward_lse_selection": artifact.backward_lse_selection,
            "schedule_digest": artifact.schedule_digest,
            "semantic_ir_digest": artifact.semantic_ir_digest,
            "tile_ir_digest": artifact.tile_digest,
            "required_features": ["avx512f"],
        },
    )
    return X86NativePackage(artifact.tile_ir, target_ir, target_ir, image, descriptor)


def package_scheduled_attention_backward(
    artifact: ScheduledAttentionBackwardArtifact,
    *,
    pipeline_name: str,
) -> X86NativePackage:
    """Package the exact E2E-REAL-5B backward Tile artifact."""

    artifact.validate()
    if (
        artifact.target != "x86"
        or artifact.architecture != "zen5-avx512"
        or artifact.storage != "f32"
        or artifact.dropout_p != 0.0
        or artifact.window_left != artifact.window_right
        or artifact.lse_checkpoint_policy != "save_lse"
        or artifact.lse_checkpoint_selection != "saved"
        or artifact.reduction_order != (0, 1)
    ):
        raise ValueError("x86 scheduled attention backward requires the Zen 5 saved-LSE policy")
    symbol = "tessera_x86_flash_attn_bwd_f32"
    target_ir, payload, compiler, toolchain = _lower(
        artifact.tile_ir, symbol, "attention_backward"
    )
    image = _image(
        target_ir=target_ir, payload=payload, compiler=compiler,
        toolchain=toolchain, pipeline_name=pipeline_name, symbol=symbol,
        abi=X86_ATTENTION_BACKWARD_LSE_F32_ABI,
    )
    b, hq, hkv, sq, sk, d, dv = artifact.dims
    do_name, q_name, k_name, v_name = artifact.input_names
    dq_name, dk_name, dv_name = artifact.output_names
    specs = [
        (do_name, "input", 4), (q_name, "input", 4),
        (k_name, "input", 4), (v_name, "input", 4),
    ]
    if artifact.bias_name is not None:
        specs.append((artifact.bias_name, "input", 4))
    specs.extend([
        ("row_lse", "input", 3), (dq_name, "output", 4),
        (dk_name, "output", 4), (dv_name, "output", 4),
    ])
    bindings = tuple(
        BufferBinding(index, name, direction, "fp32", rank, "row_major", 4)
        for index, (name, direction, rank) in enumerate(specs)
    )
    shapes = {
        do_name: (b, hq, sq, dv), q_name: (b, hq, sq, d),
        k_name: (b, hkv, sk, d), v_name: (b, hkv, sk, dv),
        "row_lse": (b, hq, sq), dq_name: (b, hq, sq, d),
        dk_name: (b, hkv, sk, d), dv_name: (b, hkv, sk, dv),
    }
    if artifact.bias_name is not None:
        shapes[artifact.bias_name] = (b, hq, sq, sk)
    descriptor = LaunchDescriptor(
        image_digest=image.image_digest, entry_symbol=symbol,
        abi_id=X86_ATTENTION_BACKWARD_LSE_F32_ABI, buffers=bindings,
        scalars=tuple(
            ScalarArgument(len(bindings) + index, name, "int64")
            for index, name in enumerate(("B", "Hq", "Hkv", "Sq", "Sk", "D", "Dv"))
        ),
        shape_guards=tuple(
            ShapeGuard(name, axis, "eq", extent)
            for name, shape in shapes.items() for axis, extent in enumerate(shape)
        ),
        geometry=LaunchGeometry(policy="x86_avx512_attention_backward_rows"),
        ordering=OrderingSemantics(
            ordered_submission=True, residency="all", synchronization=("return",)
        ),
        provenance={
            "work_item": "E2E-REAL-5B",
            "sync_key": "E2E-REAL-ATTENTION-BACKWARD-2026-08-05",
            "route": "canonical_scheduled_tile_consumer",
            "semantic_route": artifact.recurrence,
            "shape": list(artifact.dims), "storage": "f32", "accum": "f32",
            "scale": artifact.scale, "causal": artifact.causal,
            "bias": artifact.bias_name is not None,
            "window": artifact.window_left, "softcap": artifact.softcap,
            "lse_checkpoint_policy": artifact.lse_checkpoint_policy,
            "lse_checkpoint_selection": artifact.lse_checkpoint_selection,
            "reduction_order": list(artifact.reduction_order),
            "schedule_digest": artifact.schedule_digest,
            "semantic_ir_digest": artifact.semantic_ir_digest,
            "tile_ir_digest": artifact.tile_digest,
            "required_features": ["avx512f"],
        },
    )
    return X86NativePackage(artifact.tile_ir, target_ir, target_ir, image, descriptor)


def package_attention(module: GraphIRModule, *, pipeline_name: str) -> X86NativePackage:
    if _attention_contract(module) is None:
        raise ValueError('x86 attention requires its static f32 MHA contract')
    from .scheduled_attention import lower_scheduled_attention
    return package_scheduled_attention(lower_scheduled_attention(module, target='x86'),
                                       pipeline_name=pipeline_name)


def package_elementwise(
    module: GraphIRModule, *, pipeline_name: str, level: str | None = None,
) -> X86NativePackage:
    """Compile an x86 elementwise op through native Schedule and Tile IR.

    E2E-REAL-6 (x86 elementwise family, 2026-09-28): no Python Tile
    construction and no Graph-owned admission. ``NativeX86Kernel.h`` (and
    ``NativeAbsolute.h`` for absolute/floor/ceil) owns the contract; the
    package is projected from the replayed IR by
    :func:`package_scheduled_kernel`. The retired constructor is the
    differential oracle ``tests/_support/x86_kernel_baseline.py``.
    """
    from . import scheduled_kernel

    if not requests_elementwise(module):
        raise ValueError(
            "x86 native elementwise requires one static same-shape f32 unary/binary "
            "operation or f32-to-bool predicate"
        )
    return package_scheduled_kernel(
        scheduled_kernel.lower_scheduled_kernel(module, target="x86"),
        pipeline_name=pipeline_name, level=level,
    )


__all__ = [
    "X86NativePackage", "X86_ALIBI_F32_ABI", "X86_ARGREDUCE_F32_ABI",
    "X86_ATTENTION_EXT_F32_ABI", "X86_ATTENTION_F32_ABI",
    "X86_ATTENTION_BACKWARD_LSE_F32_ABI",
    "X86_BINARY_F32_ABI", "X86_BINARY_MATH_F32_ABI", "X86_BITWISE_I32_ABI", "X86_COMPARE_F32_ABI",
    "X86_LOGICAL_I8_ABI", "X86_MATMUL_BF16_F32_ABI", "X86_MATMUL_F32_ABI",
    "X86_MATMUL_F64_ABI", "X86_MATMUL_U8S8_S32_ABI", "X86_PREDICATE_F32_ABI",
    "X86_NORM_F32_ABI", "X86_REDUCE_F32_ABI", "X86_ROPE_F32_ABI",
    "X86_SCAN_F32_ABI", "X86_SOFTMAX_F32_ABI", "X86_TRANSCENDENTAL_F32_ABI",
    "X86_UNARY_F32_ABI", "X86_WHERE_F32_ABI",
    "X86_BINARY_MATH_KINDS", "X86_BITWISE_KINDS", "X86_COMPARE_KINDS",
    "X86_LOGICAL_KINDS", "X86_TRANSCENDENTAL_KINDS", "X86_WHERE_KINDS",
    "emit_attention_tile_ir", "emit_matmul_tile_ir",
    "native_package_kind", "package_attention", "package_matmul",
    "generated_level_refusal",
    "package_native", "package_scheduled_kernel", "package_scheduled_matmul",
    "emit_attention_graph_ir", "package_attention_backward_semantics",
    "package_scheduled_attention", "package_scheduled_attention_backward",
    "package_cohort2", "package_elementwise",
    "package_reduction", "package_softmax", "requests_attention",
    "requests_cohort2",
    "requests_matmul", "requests_reduction", "requests_softmax",
    "supports_attention", "supports_cohort2", "supports_elementwise", "supports_promoted_elementwise",
    "supports_matmul", "supports_promoted_matmul", "supports_reduction",
    "host_supports_architecture", "unavailable_reason_for_architecture",
    "supports_native_package", "supports_softmax",
    "tools_available", "tools_available_for_architecture", "unavailable_reason",
]
