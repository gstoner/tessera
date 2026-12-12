"""Apple Value Target IR sprint — pipeline-intent contract guard.

The `-full` pipelines are *value-preserving*: they emit value-producing
tessera_apple.{cpu.call,gpu.kernel_call} ops that carry real SSA results, and
the final module must contain NO `ub.poison`, NO `tensor.empty`, and NO
surviving `tile.*`.  The artifact pipelines remain metadata-only and may use the
`ub.poison` husk.  This guard pins both sides via the real `tessera-opt`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tests._support.apple import skip_if_apple_pipeline_unregistered

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_opt() -> str | None:
    """Resolve the driver through the shared discovery.

    This used to prefer `build-apple/` and fall back to `build/` only when the
    file was *absent* — so a build tree left behind by a previous toolchain,
    whose binaries no longer link, outranked a working one and turned every
    test in this module into a dyld failure. `tessera_opt_candidates()` ranks
    the trees and drops any binary that cannot start.
    """
    configured = os.environ.get("TESSERA_OPT")
    if configured and os.access(configured, os.X_OK):
        return configured
    from tests._support.compiler_tool import tessera_opt_path

    found = tessera_opt_path()
    if found is not None:
        return str(found)
    return shutil.which("tessera-opt")


_OPT = _find_opt()
def _has_apple_backend(tool: object) -> bool:
    """Whether `tool` is a resolvable driver carrying the Apple backend."""
    from tests._support.apple import apple_backend_in_tessera_opt
    if not tool:
        return False
    try:
        return bool(apple_backend_in_tessera_opt(str(tool)))
    except Exception:
        return False


def _front_door_opt() -> object:
    """The driver the front door will invoke -- a DIFFERENT resolver from
    `_find_opt()`: it prefers `TESSERA_OPT`, then PATH, then the in-repo build,
    where `_find_opt()` prefers the in-repo build."""
    try:
        from tessera.compiler import driver as _driver
        return _driver._resolve_tessera_opt()
    except Exception:
        return None





pytestmark = pytest.mark.skipif(_OPT is None, reason="tessera-opt not built")

# Resolver-specific, because the two resolvers can select different files and
# a test is only affected by the one it actually invokes (review finding on
# #659). A single combined predicate got this wrong in both directions: it
# skipped `_OPT`-only tests because an unrelated PATH binary lacked the Apple
# backend, and -- since it filtered falsey values -- let front-door tests run
# when the front-door resolver returned nothing at all.
_requires_apple_backend = pytest.mark.skipif(
    not _has_apple_backend(_OPT),
    reason="the in-repo tessera-opt lacks the Apple backend, so the Apple "
           "value route cannot be selected (configure "
           "-DTESSERA_BUILD_APPLE_BACKEND=ON, or set TESSERA_OPT)",
)

# NOTE the exception: `test_front_door_value_mode_works_without_environment`
# scrubs TESSERA_OPT and PATH before resolving, so at run time the front door
# falls through to the in-repo build. It is gated on `_OPT` with the others
# above, not on this mark, which is evaluated at import against the real PATH.
_requires_front_door_apple_backend = pytest.mark.skipif(
    not _has_apple_backend(_front_door_opt()),
    reason="the driver the front door resolves (TESSERA_OPT, then PATH, then "
           "the in-repo build) is missing or lacks the Apple backend",
)

_GRAPH = {
    "cholesky": 'func.func @f(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {\n'
                '  %0 = tessera.cholesky %a : (tensor<8x8xf32>) -> tensor<8x8xf32>\n'
                '  return %0 : tensor<8x8xf32>\n}',
    "tri_solve": 'func.func @f(%a: tensor<4x4xf32>, %b: tensor<4x2xf32>) -> tensor<4x2xf32> {\n'
                 '  %0 = tessera.tri_solve %a, %b : (tensor<4x4xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>\n'
                 '  return %0 : tensor<4x2xf32>\n}',
    "cholesky_solve": 'func.func @f(%a: tensor<4x4xf32>, %b: tensor<4x2xf32>) -> tensor<4x2xf32> {\n'
                      '  %0 = tessera.cholesky_solve %a, %b : (tensor<4x4xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>\n'
                      '  return %0 : tensor<4x2xf32>\n}',
    "lu": 'func.func @f(%a: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>) {\n'
          '  %lu, %p = tessera.lu %a : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>)\n'
          '  return %lu, %p : tensor<4x4xf32>, tensor<4xi32>\n}',
    "qr": 'func.func @f(%a: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4x4xf32>) {\n'
          '  %q, %r = tessera.qr %a : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4x4xf32>)\n'
          '  return %q, %r : tensor<6x4xf32>, tensor<4x4xf32>\n}',
    "svd": 'func.func @f(%a: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>) {\n'
           '  %u, %s, %v = tessera.svd %a : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>)\n'
           '  return %u, %s, %v : tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>\n}',
    "ppo_policy_loss": 'func.func @f(%n: tensor<2x3x5xf32>, %o: tensor<2x3x5xf32>, %a: tensor<2x3x5xf32>) -> tensor<f32> {\n'
                       '  %0 = tessera.rl.ppo_policy_loss %n, %o, %a {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0>, clip_epsilon = 2.000000e-01 : f64, reduction = "mean"} : (tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<f32>\n'
                       '  return %0 : tensor<f32>\n}',
    "ppo_policy_loss_full": 'func.func @f(%n: tensor<2x3x5xf32>, %o: tensor<2x3x5xf32>, %a: tensor<2x3x5xf32>, %m: tensor<2x3x5xf32>, %r: tensor<2x3x5xf32>, %e: tensor<2x3x5xf32>) -> tensor<f32> {\n'
                            '  %0 = tessera.rl.ppo_policy_loss %n, %o, %a, %m, %r, %e {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1>, clip_epsilon = 2.000000e-01 : f64, kl_coef = 1.000000e-02 : f64, entropy_coef = 2.000000e-02 : f64, reduction = "mean"} : (tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<f32>\n'
                            '  return %0 : tensor<f32>\n}',
    "ebm_energy_quadratic": 'func.func @f(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> tensor<2xf32> {\n'
                            '  %0 = tessera.ebm.energy_quadratic %x, %y : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2xf32>\n'
                            '  return %0 : tensor<2xf32>\n}',
    "ebm_langevin_step": 'func.func @f(%y: tensor<2x3xf32>, %g: tensor<2x3xf32>, %n: tensor<2x3xf32>) -> tensor<2x3xf32> {\n'
                         '  %0 = tessera.ebm.langevin_step %y, %g, %n {eta = 1.250000e-01 : f64, noise_scale = 2.500000e-01 : f64} : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>\n'
                         '  return %0 : tensor<2x3xf32>\n}',
    "ebm_refinement": 'func.func @f(%y: tensor<2x3xf32>, %g: tensor<2x3xf32>) -> tensor<2x3xf32> {\n'
                      '  %0 = tessera.ebm.refinement %y, %g {eta = 1.250000e-01 : f64, steps = 4 : i64} : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>\n'
                      '  return %0 : tensor<2x3xf32>\n}',
    "ebm_partition_exact": 'func.func @f(%e: tensor<2x3xf32>) -> tensor<f32> {\n'
                           '  %0 = tessera.ebm.partition_exact %e {temperature = 7.500000e-01 : f64, reduction = "logsumexp"} : (tensor<2x3xf32>) -> tensor<f32>\n'
                           '  return %0 : tensor<f32>\n}',
    "clifford_geometric_product": 'func.func @f(%a: tensor<2x8xf32>, %b: tensor<2x8xf32>) -> tensor<2x8xf32> {\n'
                                  '  %0 = tessera.clifford.geometric_product %a, %b {p = 3 : i64, q = 0 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>\n'
                                  '  return %0 : tensor<2x8xf32>\n}',
}

# Every CPU-converted linalg op (LF1–LF5 + cholesky pilot) lowers via cpu.call.
_CPU_LINALG_OPS = ("cholesky", "tri_solve", "cholesky_solve", "lu", "qr", "svd")


def _run(pipeline: str, body: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [_OPT, f"-{pipeline}", "-"],
        input=body, capture_output=True, text=True, timeout=60)
    skip_if_apple_pipeline_unregistered(proc, _OPT)
    return proc


# The value-mode module must contain none of: the poison/empty husks, any
# surviving tile.<linalg> op, or any leftover Graph-IR tessera.* op.
_FORBIDDEN = (
    "ub.poison", "tensor.empty",
    "tile.cholesky", "tile.tri_solve", "tile.cholesky_solve",
    "tile.lu", "tile.qr", "tile.svd",
    "= tessera.",
)


def test_cpu_full_is_value_preserving():
    """All 6 CPU linalg ops lower to value cpu.call with no husk / no tile leftover."""
    for op in _CPU_LINALG_OPS:
        p = _run("tessera-lower-to-apple_cpu-full", _GRAPH[op])
        assert p.returncode == 0, f"{op}: {p.stderr}"
        assert "tessera_apple.cpu.call" in p.stdout, op
        for bad in _FORBIDDEN:
            assert bad not in p.stdout, f"{op}: forbidden '{bad}' in value-mode output"


def test_gpu_full_value_executable_ops():
    """cholesky + tri_solve lower to gpu.kernel_call (executable); no husk/tile."""
    for op in ("cholesky", "tri_solve"):
        p = _run("tessera-lower-to-apple_gpu-full", _GRAPH[op])
        assert p.returncode == 0, p.stderr
        assert "tessera_apple.gpu.kernel_call" in p.stdout, op
        assert 'status = "executable"' in p.stdout, op
        for bad in _FORBIDDEN:
            assert bad not in p.stdout, f"{op}: forbidden '{bad}' in value-mode output"


def test_gpu_full_nonexecutable_linalg_fails_with_named_diagnostic():
    """svd has no executable GPU dispatch yet → the value-only full pipeline must
    fail loudly with a named diagnostic, never silently degrade to an artifact."""
    p = _run("tessera-lower-to-apple_gpu-full", _GRAPH["svd"])
    assert p.returncode != 0
    assert "no executable GPU dispatch" in p.stderr
    assert "tessera.svd" in p.stderr


def test_gpu_full_ppo_policy_loss_emits_value_symbol():
    p = _run("tessera-lower-to-apple_gpu-full", _GRAPH["ppo_policy_loss"])
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.gpu.kernel_call" in p.stdout
    assert 'op_kind = "ppo_policy_loss"' in p.stdout
    assert 'symbol = "tessera_apple_gpu_ppo_policy_loss_f32"' in p.stdout
    assert 'framework = "MPSGraph"' in p.stdout
    assert "tile.ppo_policy_loss" not in p.stdout

    from tessera.compiler import driver

    calls = driver.extract_apple_value_calls(p.stdout)
    assert len(calls) == 1
    c = calls[0]
    assert c["op"] == "tessera_apple.gpu.kernel_call"
    assert c["op_kind"] == "ppo_policy_loss"
    assert c["symbol"] == "tessera_apple_gpu_ppo_policy_loss_f32"
    assert c["abi"] == "mpsgraph_ppo_policy_loss_f32"
    assert c["status"] == "executable"
    assert c["framework"] == "MPSGraph"
    assert c["reduction"] == "mean"
    assert "clip_epsilon" in c


def test_gpu_full_ppo_policy_loss_optional_operands_emit_extended_value_symbol():
    p = _run("tessera-lower-to-apple_gpu-full", _GRAPH["ppo_policy_loss_full"])
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.gpu.kernel_call" in p.stdout
    assert 'op_kind = "ppo_policy_loss"' in p.stdout
    assert 'symbol = "tessera_apple_gpu_ppo_policy_loss_ex_f32"' in p.stdout
    assert 'abi = "mpsgraph_ppo_policy_loss_ex_f32"' in p.stdout
    assert "tile.ppo_policy_loss" not in p.stdout

    from tessera.compiler import driver

    calls = driver.extract_apple_value_calls(p.stdout)
    assert len(calls) == 1
    c = calls[0]
    assert c["op"] == "tessera_apple.gpu.kernel_call"
    assert c["op_kind"] == "ppo_policy_loss"
    assert c["symbol"] == "tessera_apple_gpu_ppo_policy_loss_ex_f32"
    assert c["abi"] == "mpsgraph_ppo_policy_loss_ex_f32"
    assert c["status"] == "executable"
    assert c["has_mask"] is True
    assert c["has_ref_kl"] is True
    assert c["has_entropy"] is True
    assert c["kl_coef"] == pytest.approx(0.01)
    assert c["entropy_coef"] == pytest.approx(0.02)


@pytest.mark.parametrize("name,op_kind,symbol,abi", [
    ("ebm_energy_quadratic", "ebm_energy_quadratic",
     "tessera_apple_gpu_ebm_energy_quadratic_value_f32",
     "msl_ebm_energy_quadratic_value_f32"),
    ("ebm_langevin_step", "ebm_langevin_step",
     "tessera_apple_gpu_ebm_langevin_step_value_f32",
     "msl_ebm_langevin_step_value_f32"),
    ("ebm_refinement", "ebm_refinement",
     "tessera_apple_gpu_ebm_refinement_value_f32",
     "msl_ebm_refinement_value_f32"),
    ("ebm_partition_exact", "ebm_partition_exact",
     "tessera_apple_gpu_ebm_partition_exact_value_f32",
     "msl_ebm_partition_exact_value_f32"),
    ("clifford_geometric_product", "clifford_geometric_product",
     "tessera_apple_gpu_clifford_geo_product_cl30_value_f32",
     "msl_clifford_geo_product_cl30_value_f32"),
])
def test_gpu_full_ebm_ga_value_kernels_emit_value_symbols(name, op_kind, symbol, abi):
    p = _run("tessera-lower-to-apple_gpu-full", _GRAPH[name])
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.gpu.kernel_call" in p.stdout
    assert f'op_kind = "{op_kind}"' in p.stdout
    assert f'symbol = "{symbol}"' in p.stdout
    assert f'abi = "{abi}"' in p.stdout
    assert 'framework = "Metal"' in p.stdout
    assert f"tile.{op_kind}" not in p.stdout

    from tessera.compiler import driver

    calls = driver.extract_apple_value_calls(p.stdout)
    assert len(calls) == 1
    c = calls[0]
    assert c["op"] == "tessera_apple.gpu.kernel_call"
    assert c["op_kind"] == op_kind
    assert c["symbol"] == symbol
    assert c["abi"] == abi
    assert c["status"] == "executable"
    if op_kind == "ebm_langevin_step":
        assert c["eta"] == pytest.approx(0.125)
        assert c["noise_scale"] == pytest.approx(0.25)
    if op_kind == "ebm_refinement":
        assert c["eta"] == pytest.approx(0.125)
        assert c["steps"] == 4
    if op_kind == "ebm_partition_exact":
        assert c["temperature"] == pytest.approx(0.75)
        assert c["reduction"] == "logsumexp"
    if op_kind == "clifford_geometric_product":
        assert c["p"] == 3
        assert c["q"] == 0


def test_front_door_records_value_target_ir_in_runtime_metadata():
    """RV-P1: the front door (CompileResult.to_runtime_artifact) actually
    *consumes* the classifier/extractor — the runtime artifact metadata records
    apple_target_ir_kind and, for the value lane, the dispatch tuples."""
    import dataclasses

    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.driver import LoweringArtifact, stable_hash
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )

    t = IRType("tensor<8x8xf32>", ("8", "8"), "fp32")
    fn = GraphIRFunction(
        name="f", args=[IRArg("a", t)], result_types=[t],
        body=[IROp(result="c", op_name="tessera.cholesky", operands=["%a"],
                   operand_types=["tensor<8x8xf32>"], result_type="tensor<8x8xf32>")],
        return_values=["%c"],
    )
    res = canonical_compile(GraphIRModule(functions=[fn]), target="apple_cpu")

    # The key is always recorded for Apple targets (consumption proof).
    base_meta = res.to_runtime_artifact().metadata
    assert "apple_target_ir_kind" in base_meta

    # Inject value-IR as the target IR and confirm the front door classifies it
    # as the value lane and extracts the dispatch tuple the runtime reads.
    value_ir = (
        "module {\n  func.func @f(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {\n"
        '    %0 = tessera_apple.cpu.call %a {op_kind = "cholesky", '
        'symbol = "tessera_apple_cpu_cholesky_f32", abi = "lapack_spotrf", '
        'status = "executable", framework = "Accelerate"} '
        ": (tensor<8x8xf32>) -> tensor<8x8xf32>\n"
        "    return %0 : tensor<8x8xf32>\n  }\n}\n"
    )
    # This intentionally swaps in synthetic Target IR.  Keep the synthetic
    # NativeImageArtifact coherent with that IR so the front-door provenance
    # check is still exercised, rather than bypassed.  A host that cannot
    # package Apple CPU natively (no runtime library, or a tessera-opt built
    # without the Apple backend -- e.g. a TESSERA_OPT pointing at such a tree)
    # compiles no image, so there is no provenance to keep coherent; the
    # classification below must hold either way.
    native_image = res.bundle.native_image
    if native_image is not None:
        native_image = dataclasses.replace(
            native_image, target_ir_digest=stable_hash(value_ir))
    value_bundle = dataclasses.replace(
        res.bundle,
        target_ir=LoweringArtifact("target", value_ir),
        native_image=native_image,
        # This fixture validates Target-IR classification.  It does not model a
        # new compiler package, so it must not retain the descriptor whose
        # image digest belongs to the replaced IR.
        launch_descriptor=None,
    )
    value_res = dataclasses.replace(res, bundle=value_bundle)
    meta = value_res.to_runtime_artifact().metadata
    assert meta["apple_target_ir_kind"] == "value_target_ir"
    assert meta["apple_value_calls"][0]["symbol"] == "tessera_apple_cpu_cholesky_f32"
    assert meta["apple_value_calls"][0]["status"] == "executable"


def test_front_door_classifies_value_vs_artifact_and_extracts_dispatch():
    """driver.classify_apple_target_ir distinguishes the value lane from the
    artifact lane, and extract_apple_value_calls reads the dispatch tuple the
    runtime consumes (symbol + executable gating)."""
    from tessera.compiler import driver

    # Value lane: -full → value ops → value_target_ir; calls are executable.
    p = _run("tessera-lower-to-apple_cpu-full", _GRAPH["cholesky"])
    assert p.returncode == 0, p.stderr
    assert driver.classify_apple_target_ir(p.stdout) == "value_target_ir"
    calls = driver.extract_apple_value_calls(p.stdout)
    assert len(calls) == 1
    c = calls[0]
    assert c["op"] == "tessera_apple.cpu.call"
    assert c["op_kind"] == "cholesky"
    assert c["symbol"] == "tessera_apple_cpu_cholesky_f32"
    assert driver.apple_value_call_is_executable(c)

    # Artifact lane (bare tile → artifact pass) → target_ir_artifact, no value calls.
    body = ('func.func @f(%a: tensor<6x4xf32>) -> tensor<6x4xf32> {\n'
            '  %0 = "tile.svd"(%a) {source = "tessera.svd", result = "v0", ordinal = 0 : i64}'
            ' : (tensor<6x4xf32>) -> tensor<6x4xf32>\n'
            '  return %0 : tensor<6x4xf32>\n}')
    pa = _run("tessera-lower-to-apple_cpu", body)
    assert pa.returncode == 0, pa.stderr
    assert driver.classify_apple_target_ir(pa.stdout) == "target_ir_artifact"
    assert driver.extract_apple_value_calls(pa.stdout) == []


def test_extractor_survives_line_wrapped_attr_dicts():
    """RV-P3: the extractor anchors to the op mnemonic and spans (DOTALL) to its
    first {...}, so a value op whose attr dict is pretty-printed across multiple
    lines is still parsed correctly."""
    from tessera.compiler import driver

    wrapped = (
        "module {\n"
        "  func.func @f(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {\n"
        "    %0 = tessera_apple.cpu.call %a {\n"
        '        op_kind = "cholesky",\n'
        '        symbol = "tessera_apple_cpu_cholesky_f32",\n'
        '        abi = "lapack_spotrf",\n'
        '        status = "executable",\n'
        '        framework = "Accelerate"\n'
        "    } : (tensor<8x8xf32>) -> tensor<8x8xf32>\n"
        "    return %0 : tensor<8x8xf32>\n"
        "  }\n}\n"
    )
    calls = driver.extract_apple_value_calls(wrapped)
    assert len(calls) == 1
    c = calls[0]
    assert c["op_kind"] == "cholesky"
    assert c["symbol"] == "tessera_apple_cpu_cholesky_f32"
    assert driver.apple_value_call_is_executable(c)

    spoofed = dict(c)
    spoofed["symbol"] = "tessera_apple_cpu_reference_cholesky_f32"
    assert not driver.apple_value_call_is_executable(spoofed)


def test_extractor_survives_json_braces_in_argument_layout():
    """RV-P3/S2-1: an argument_layout value that is itself a JSON object (with
    nested braces inside the quoted string) does not terminate the attr dict."""
    from tessera.compiler import driver

    ir = (
        '%0 = tessera_apple.gpu.package_call %a {op_kind = "svd", '
        'symbol = "tessera_apple_gpu_svd_f32", status = "executable", '
        'argument_layout = "{\\"buffers\\":[{\\"idx\\":0}],\\"grid\\":{\\"x\\":1}}"} '
        ": (tensor<6x4xf32>) -> tensor<6x4xf32>"
    )
    calls = driver.extract_apple_value_calls(ir)
    assert len(calls) == 1
    c = calls[0]
    assert c["op_kind"] == "svd" and c["symbol"] == "tessera_apple_gpu_svd_f32"
    assert c["argument_layout"].startswith("{") and "buffers" in c["argument_layout"]


# ── Sprint 2: metadata → execution closure ──────────────────────────────────

def _value_cpu_cholesky_artifact():
    """A RuntimeArtifact whose metadata carries an executable CPU cholesky
    value call (the shape canonical_compile produces for the value lane)."""
    from tessera.runtime import RuntimeArtifact
    return RuntimeArtifact(
        target_ir=(
            '%0 = tessera_apple.cpu.call %a {op_kind = "cholesky", '
            'symbol = "tessera_apple_cpu_cholesky_f32", abi = "lapack_spotrf", '
            'status = "executable", framework = "Accelerate"} '
            ": (tensor<3x3xf32>) -> tensor<3x3xf32>"),
        metadata={
            "target": "apple_cpu",
            "compiler_path": "apple_value_target_ir",
            "executable": True,
            "apple_target_ir_kind": "value_target_ir",
            "apple_value_calls": [{
                "op": "tessera_apple.cpu.call", "op_kind": "cholesky",
                "symbol": "tessera_apple_cpu_cholesky_f32", "status": "executable",
            }],
            "arg_names": ["a"],
        },
    )


def test_value_artifact_routes_through_apple_value_target_ir():
    """The (apple_cpu, apple_value_target_ir) pair resolves to the executable
    value-call row (not the accelerate-gemm row)."""
    from tessera.compiler import execution_matrix as EM
    art = _value_cpu_cholesky_artifact()
    row = EM.executor_for_metadata(art.metadata)
    assert row is not None and row.executable
    assert row.executor_id == "apple_value_target_ir"
    assert row.execution_kind == "native_cpu"


@pytest.mark.integration
def test_launch_executes_cholesky_by_ir_named_symbol():
    """End-to-end: runtime.launch dispatches the symbol named in
    apple_value_calls and returns the correct Cholesky factor."""
    import numpy as np
    from tessera.runtime import launch
    from tests._support.apple import require_apple_accelerate

    require_apple_accelerate()

    rng = np.random.default_rng(0)
    m = rng.standard_normal((3, 3)).astype(np.float32)
    a = (m @ m.T + 3 * np.eye(3, dtype=np.float32)).astype(np.float32)
    res = launch(_value_cpu_cholesky_artifact(), a)
    assert res["ok"] is True, res
    assert res["runtime_status"] == "success"
    assert res["compiler_path"] == "apple_value_target_ir"
    np.testing.assert_allclose(res["output"], np.linalg.cholesky(a),
                               rtol=1e-4, atol=1e-4)


def test_gpu_non_batched_value_call_is_gated_not_executed():
    """A *non-batched* apple_gpu value call (here a GPU cholesky kernel_call) is
    classified but NOT dispatched — launch returns a structured non-success,
    never a silent fallback. NOTE: Sprint 8 made GPU rank-3 *batched_gemm*
    kernel_calls executable (see TestSprint8 / test_gpu_batched_value_*); the GPU
    value executor only accepts op_kind == "batched_gemm", so every other GPU
    kernel_call op_kind (cholesky/tri_solve/…) stays gated."""
    from tessera.runtime import RuntimeArtifact, launch
    art = RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call", "op_kind": "cholesky",
            "symbol": "tessera_apple_gpu_cholesky_f32", "status": "executable",
        }],
    })
    res = launch(art, None)
    assert res["ok"] is False
    assert "output" not in res


def test_package_call_is_not_executable_cpu_dispatch():
    """A package_call (or any non-cpu.call) routed to the CPU value executor is
    a named follow-on → invalid_artifact, not a wrong dispatch."""
    from tessera.runtime import RuntimeArtifact, launch
    art = RuntimeArtifact(metadata={
        "target": "apple_cpu",
        "compiler_path": "apple_value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.package_call", "op_kind": "svd",
            "symbol": "tessera_apple_gpu_svd_f32", "status": "executable",
        }],
        "arg_names": ["a"],
    })
    res = launch(art, None)
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"
    assert "package_call" in res["reason"] or "cpu.call" in res["reason"]


def test_cpu_full_spine_symbol_matches_runtime_allowlist():
    """The symbol the CPU full-spine lowering writes into the IR is exactly the
    one the runtime value executor will dispatch (IR ↔ runtime agreement)."""
    from tessera.compiler import driver
    from tessera.runtime import _APPLE_VALUE_CPU_SYMBOLS
    body = ('func.func @f(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {\n'
            '  %0 = tessera.cholesky %a : (tensor<8x8xf32>) -> tensor<8x8xf32>\n'
            '  return %0 : tensor<8x8xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    calls = driver.extract_apple_value_calls(p.stdout)
    assert calls and calls[0]["symbol"] in _APPLE_VALUE_CPU_SYMBOLS


def test_artifact_pipeline_still_emits_metadata_ops():
    """The artifact pipeline keeps emitting value-less metadata ops (consumed by
    dashboards) — the bare Tile op husk path is unchanged."""
    body = ('func.func @f(%a: tensor<6x4xf32>) -> tensor<6x4xf32> {\n'
            '  %0 = "tile.svd"(%a) {source = "tessera.svd", result = "v0", ordinal = 0 : i64}'
            ' : (tensor<6x4xf32>) -> tensor<6x4xf32>\n'
            '  return %0 : tensor<6x4xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu", body)
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.cpu.vector_op" in p.stdout
    assert "ub.poison" in p.stdout  # artifact husk is allowed here
    assert "tessera_apple.cpu.call" not in p.stdout  # value op is NOT in artifact mode


# ── Sprint 3: front-door value mode + full CPU linalg family ────────────────
#
# These exercise the *canonical front door*: canonical_compile(..., target=
# "apple_cpu", options={"apple_target_ir_mode": "value"}) runs the real
# tessera-lower-to-apple_cpu-full pipeline and captures the emitted value IR —
# no test-only IR injection.  Then runtime.launch dispatches the C ABI symbol
# named in metadata["apple_value_calls"] and checks numerics vs numpy.

def _build_module(op_name, result, arg_specs, result_types, returns, kwargs=None):
    """Construct a single-op GraphIRModule. arg_specs / result_types are
    (mlir_str, shape) tuples; result is comma-joined SSA names."""
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )

    def _t(spec):
        s, shp = spec
        return IRType(s, tuple(str(x) for x in shp), "fp32")

    args = [IRArg(f"a{i}", _t(spec)) for i, spec in enumerate(arg_specs)]
    rtypes = [_t(spec) for spec in result_types]
    rt_mlir = ("(" + ", ".join(t.mlir_str for t in rtypes) + ")"
               if len(rtypes) > 1 else rtypes[0].mlir_str)
    op = IROp(
        result=result, op_name=op_name,
        operands=[f"%a{i}" for i in range(len(arg_specs))],
        operand_types=[spec[0] for spec in arg_specs],
        result_type=rt_mlir, kwargs=kwargs or {},
    )
    return GraphIRModule(functions=[GraphIRFunction(
        name="f", args=args, result_types=rtypes, body=[op],
        return_values=returns)])


def _front_door(module):
    """Compile a module through the canonical front door in value mode and
    return the RuntimeArtifact."""
    from tessera.compiler.canonical_compile import canonical_compile
    res = canonical_compile(module, target="apple_cpu",
                            options={"apple_target_ir_mode": "value"})
    return res.to_runtime_artifact()


@_requires_front_door_apple_backend
def test_front_door_value_mode_routes_cholesky_without_injected_ir():
    """canonical_compile value mode produces compiler_path == apple_value_target_ir
    and a value IR carrying the cholesky cpu.call — entirely from a Graph IR
    module, no hand-written/injected Target IR."""
    from tessera.compiler import driver
    m = _build_module("tessera.cholesky", "c",
                      [("tensor<3x3xf32>", (3, 3))],
                      [("tensor<3x3xf32>", (3, 3))], ["%c"])
    art = _front_door(m)
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    assert art.metadata["executable"] is True
    # The value IR really came from the -full pipeline, not an injected string.
    assert "tessera_apple.cpu.call" in (art.target_ir or "")
    calls = driver.extract_apple_value_calls(art.target_ir or "")
    assert calls and calls[0]["symbol"] == "tessera_apple_cpu_cholesky_f32"


def test_front_door_default_mode_stays_artifact():
    """Without the value option the front door keeps the artifact lane — no
    drift for dashboards / apple_cpu_accelerate."""
    m = _build_module("tessera.cholesky", "c",
                      [("tensor<3x3xf32>", (3, 3))],
                      [("tensor<3x3xf32>", (3, 3))], ["%c"])
    from tessera.compiler.canonical_compile import canonical_compile
    res = canonical_compile(m, target="apple_cpu")
    meta = res.to_runtime_artifact().metadata
    assert meta.get("compiler_path") != "apple_value_target_ir"
    assert meta["apple_target_ir_kind"] != "value_target_ir"


@pytest.mark.integration
def test_front_door_launch_cholesky_end_to_end():
    """Front door → launch: no injected IR, dispatched by the IR-named symbol."""
    import numpy as np
    from tessera.runtime import launch
    from tests._support.apple import require_apple_accelerate

    require_apple_accelerate()
    rng = np.random.default_rng(0)
    mm = rng.standard_normal((4, 4)).astype(np.float32)
    a = (mm @ mm.T + 4 * np.eye(4, dtype=np.float32)).astype(np.float32)
    m = _build_module("tessera.cholesky", "c",
                      [("tensor<4x4xf32>", (4, 4))],
                      [("tensor<4x4xf32>", (4, 4))], ["%c"])
    res = launch(_front_door(m), a)
    assert res["ok"] is True, res
    assert res["compiler_path"] == "apple_value_target_ir"
    np.testing.assert_allclose(res["output"], np.linalg.cholesky(a),
                               rtol=1e-4, atol=1e-4)


@pytest.mark.integration
def test_front_door_launch_qr_multi_result_end_to_end():
    """Multi-result op (QR) through the front door returns a tuple in SSA order
    (Q, R) with the right shapes, no injected IR."""
    import numpy as np
    from tessera.runtime import launch
    from tests._support.apple import require_apple_accelerate

    require_apple_accelerate()
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 4)).astype(np.float32)
    m = _build_module("tessera.qr", "q,r",
                      [("tensor<6x4xf32>", (6, 4))],
                      [("tensor<6x4xf32>", (6, 4)), ("tensor<4x4xf32>", (4, 4))],
                      ["%q", "%r"])
    res = launch(_front_door(m), a)
    assert res["ok"] is True, res
    out = res["output"]
    assert isinstance(out, tuple) and len(out) == 2
    q, r = out
    assert q.shape == (6, 4) and r.shape == (4, 4)
    np.testing.assert_allclose(q @ r, a, rtol=1e-3, atol=1e-3)
    assert np.allclose(np.tril(r, -1), 0.0, atol=1e-4)  # R upper-triangular


# Per-op numerical conformance through the front door + launch (Darwin).
@pytest.mark.integration
class TestFrontDoorLinalgFamilyLaunch:
    @pytest.fixture(autouse=True)
    def _require_accelerate(self):
        from tests._support.apple import require_apple_accelerate

        require_apple_accelerate()

    def _spd(self, n, rng):
        import numpy as np
        m = rng.standard_normal((n, n)).astype(np.float32)
        return (m @ m.T + n * np.eye(n, dtype=np.float32)).astype(np.float32)

    def test_cholesky(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(10)
        a = self._spd(5, rng)
        m = _build_module("tessera.cholesky", "c",
                          [("tensor<5x5xf32>", (5, 5))],
                          [("tensor<5x5xf32>", (5, 5))], ["%c"])
        r = launch(_front_door(m), a)
        assert r["ok"], r
        np.testing.assert_allclose(r["output"], np.linalg.cholesky(a),
                                   rtol=1e-4, atol=1e-4)

    def test_tri_solve(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(11)
        n, k = 5, 3
        L = (np.tril(rng.standard_normal((n, n)).astype(np.float32))
             + n * np.eye(n, dtype=np.float32))
        b = rng.standard_normal((n, k)).astype(np.float32)
        m = _build_module(
            "tessera.tri_solve", "x",
            [("tensor<5x5xf32>", (n, n)), ("tensor<5x3xf32>", (n, k))],
            [("tensor<5x3xf32>", (n, k))], ["%x"],
            kwargs={"lower": True, "trans": False, "unit_diag": False})
        r = launch(_front_door(m), [L, b])  # multi-operand → list args
        assert r["ok"], r
        np.testing.assert_allclose(L @ r["output"], b, rtol=1e-3, atol=1e-3)

    def test_cholesky_solve(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(12)
        n, k = 6, 2
        a = self._spd(n, rng)
        b = rng.standard_normal((n, k)).astype(np.float32)
        m = _build_module(
            "tessera.cholesky_solve", "x",
            [("tensor<6x6xf32>", (n, n)), ("tensor<6x2xf32>", (n, k))],
            [("tensor<6x2xf32>", (n, k))], ["%x"], kwargs={"lower": True})
        r = launch(_front_door(m), [a, b])
        assert r["ok"], r
        np.testing.assert_allclose(a @ r["output"], b, rtol=1e-3, atol=1e-3)

    def test_lu_p_a_eq_l_u(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(13)
        n = 6
        a = self._spd(n, rng)
        m = _build_module("tessera.lu", "lu,piv",
                          [("tensor<6x6xf32>", (n, n))],
                          [("tensor<6x6xf32>", (n, n)), ("tensor<6xi32>", (n,))],
                          ["%lu", "%piv"])
        r = launch(_front_door(m), a)
        assert r["ok"], r
        lu, piv = r["output"]
        assert lu.shape == (n, n) and piv.shape == (n,)
        Lm = np.tril(lu, -1) + np.eye(n, dtype=np.float32)
        Um = np.triu(lu)
        Ap = a.copy()
        for i in range(n):  # apply 1-based sequential row swaps → P*A
            j = int(piv[i]) - 1
            Ap[[i, j]] = Ap[[j, i]]
        np.testing.assert_allclose(Ap, Lm @ Um, rtol=1e-3, atol=1e-3)

    def test_qr(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(14)
        a = rng.standard_normal((5, 3)).astype(np.float32)
        m = _build_module("tessera.qr", "q,r",
                          [("tensor<5x3xf32>", (5, 3))],
                          [("tensor<5x3xf32>", (5, 3)), ("tensor<3x3xf32>", (3, 3))],
                          ["%q", "%r"])
        r = launch(_front_door(m), a)
        assert r["ok"], r
        q, rr = r["output"]
        np.testing.assert_allclose(q @ rr, a, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(q.T @ q, np.eye(3), rtol=1e-3, atol=1e-3)

    def test_svd(self):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(15)
        a = rng.standard_normal((6, 4)).astype(np.float32)
        m = _build_module(
            "tessera.svd", "u,s,v",
            [("tensor<6x4xf32>", (6, 4))],
            [("tensor<6x4xf32>", (6, 4)), ("tensor<4xf32>", (4,)),
             ("tensor<4x4xf32>", (4, 4))], ["%u", "%s", "%v"])
        r = launch(_front_door(m), a)
        assert r["ok"], r
        u, s, v = r["output"]
        assert u.shape == (6, 4) and s.shape == (4,) and v.shape == (4, 4)
        np.testing.assert_allclose(u @ np.diag(s) @ v, a, rtol=1e-3, atol=1e-3)
        assert np.all(s[:-1] >= s[1:] - 1e-4)  # descending singular values


@_requires_front_door_apple_backend
def test_value_mode_output_has_no_husk_or_tile_leftover():
    """The captured value IR from the front door is value-preserving — no
    ub.poison / tensor.empty / tile.* survive."""
    m = _build_module("tessera.svd", "u,s,v",
                      [("tensor<6x4xf32>", (6, 4))],
                      [("tensor<6x4xf32>", (6, 4)), ("tensor<4xf32>", (4,)),
                       ("tensor<4x4xf32>", (4, 4))], ["%u", "%s", "%v"])
    art = _front_door(m)
    ir = art.target_ir or ""
    assert "tessera_apple.cpu.call" in ir
    for bad in ("ub.poison", "tensor.empty", "tile.svd", "tile.qr",
                "tile.lu", "tile.cholesky"):
        assert bad not in ir, f"forbidden '{bad}' survived in value-mode front-door IR"


# ── Sprint 4: resolver hardening + honest coverage boundaries ───────────────
#
# Sprint 4 fixes the Sprint 3 portability blocker: the value front door must
# find the in-repo build/tools/tessera-opt/tessera-opt without TESSERA_OPT or
# PATH (the old parents[2] fallback pointed at python/build/, which never
# exists). It also pins the coverage boundary: CPU linalg value calls execute;
# GPU value calls and non-linalg value calls stay gated / artifact-mode.

# Same rule as `_find_opt` above: rank the build trees and skip any binary that
# cannot start, so a tree left over from an earlier toolchain does not win.
_REPO_BUILT_OPT = (
    REPO_ROOT / "build" / "tools" / "tessera-opt" / "tessera-opt")


def test_repo_root_walk_finds_source_root():
    """_tessera_repo_root walks up to the dir containing python/tessera AND
    src/compiler — not the python/ dir the old parents[2] assumption hit."""
    from tessera.compiler import driver
    root = driver._tessera_repo_root()
    assert root is not None
    assert (root / "python" / "tessera").is_dir()
    assert (root / "src" / "compiler").is_dir()
    assert root == REPO_ROOT


@pytest.mark.skipif(not _REPO_BUILT_OPT.is_file(),
                    reason="repo-built tessera-opt is absent")
def test_resolver_finds_repo_built_opt_without_env_or_path(monkeypatch, tmp_path):
    """With TESSERA_OPT cleared and PATH scrubbed of tessera-opt, the resolver
    still finds the in-repo build (the Sprint 3 portability fix)."""
    from tessera.compiler import driver
    monkeypatch.delenv("TESSERA_OPT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))  # no tessera-opt on this PATH
    assert shutil.which("tessera-opt") is None  # precondition: PATH is scrubbed
    resolved = driver._resolve_tessera_opt()
    assert resolved is not None
    assert Path(resolved) == _REPO_BUILT_OPT


def test_resolver_precedence_env_first(monkeypatch):
    """TESSERA_OPT takes precedence over PATH and the in-repo build."""
    from tessera.compiler import driver
    monkeypatch.setenv("TESSERA_OPT", "/custom/tessera-opt")
    assert driver._resolve_tessera_opt() == "/custom/tessera-opt"


@pytest.mark.skipif(not _REPO_BUILT_OPT.is_file(),
                    reason="repo-built tessera-opt is absent")
@_requires_apple_backend
def test_front_door_value_mode_works_without_environment(monkeypatch, tmp_path):
    """canonical_compile value mode succeeds with no TESSERA_OPT and a scrubbed
    PATH — proving the front door relies on the resolver, not the environment."""
    from tessera.compiler.canonical_compile import canonical_compile
    monkeypatch.delenv("TESSERA_OPT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    m = _build_module("tessera.cholesky", "c",
                      [("tensor<3x3xf32>", (3, 3))],
                      [("tensor<3x3xf32>", (3, 3))], ["%c"])
    art = canonical_compile(m, target="apple_cpu",
                            options={"apple_target_ir_mode": "value"}).to_runtime_artifact()
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    assert art.metadata.get("apple_value_target_ir_error") is None


def test_value_mode_failure_records_named_error(monkeypatch):
    """When the -full lowering can't run (bad tessera-opt), the front door keeps
    the artifact IR but records apple_value_target_ir_error — never silent."""
    from tessera.compiler.canonical_compile import canonical_compile
    monkeypatch.setenv("TESSERA_OPT", "/nonexistent/tessera-opt-xyz")
    m = _build_module("tessera.cholesky", "c",
                      [("tensor<3x3xf32>", (3, 3))],
                      [("tensor<3x3xf32>", (3, 3))], ["%c"])
    art = canonical_compile(m, target="apple_cpu",
                            options={"apple_target_ir_mode": "value"}).to_runtime_artifact()
    assert art.metadata.get("compiler_path") != "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "target_ir_artifact"
    err = art.metadata.get("apple_value_target_ir_error")
    assert err and "tessera-opt" in err


# GPU linalg value mode: classified but gated (no execution, no fallback output).
@pytest.mark.parametrize("op,result,args,rtype,returns,kwargs", [
    ("tessera.cholesky", "c", [("tensor<8x8xf32>", (8, 8))],
     "tensor<8x8xf32>", ["%c"], None),
    ("tessera.tri_solve", "x",
     [("tensor<4x4xf32>", (4, 4)), ("tensor<4x2xf32>", (4, 2))],
     "tensor<4x2xf32>", ["%x"], {"lower": True, "trans": False, "unit_diag": False}),
])
@_requires_front_door_apple_backend
def test_gpu_value_mode_linalg_is_classified_and_gated(op, result, args, rtype, returns, kwargs):
    """apple_gpu cholesky / tri_solve lower to gpu.kernel_call and route to the
    non-executable apple_gpu/apple_value_target_ir matrix row — structured
    non-success, never fallback output."""
    from tessera.runtime import launch
    m = _build_module(op, result, args, [(rtype, ())], returns, kwargs=kwargs)
    art = _front_door_gpu(m)
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    calls = art.metadata.get("apple_value_calls") or []
    assert calls and calls[0]["op"] == "tessera_apple.gpu.kernel_call"
    # The GPU value row is non-executable: launch must not fabricate output.
    assert art.metadata.get("executable") is not True
    res = launch(art, None)
    assert res["ok"] is False
    assert "output" not in res


def _front_door_gpu(module):
    from tessera.compiler.canonical_compile import canonical_compile
    return canonical_compile(module, target="apple_gpu",
                             options={"apple_target_ir_mode": "value"}).to_runtime_artifact()


# Non-linalg coverage probes — prove current artifact/gated behavior; do NOT
# advertise these as value-executable. Each must satisfy:
#   (a) default mode keeps its prior path (never apple_value_target_ir), and
#   (b) value mode does not become value-executable — either no value-call
#       routing, or a recorded apple_value_target_ir_error (named diagnostic).
#   NOTE (Sprint 5): tessera.matmul is no longer in this list — fp32 rank-2
#   matmul is now an executable CPU value call (see TestSprint5Matmul below).
_NON_LINALG_PROBES = [
    ("tessera.gelu", "o", [("a", "tensor<4x4xf32>", (4, 4))], "tensor<4x4xf32>"),
    ("tessera.conv2d", "o",
     [("a", "tensor<1x8x8x3xf32>", (1, 8, 8, 3)),
      ("b", "tensor<3x3x3x4xf32>", (3, 3, 3, 4))], "tensor<1x6x6x4xf32>"),
]


def _build_non_linalg(op_name, result, arg_specs, rtype):
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )
    args = [IRArg(n, IRType(t, tuple(str(x) for x in shp), "fp32"))
            for (n, t, shp) in arg_specs]
    op = IROp(result=result, op_name=op_name,
              operands=[f"%{n}" for (n, _, _) in arg_specs],
              operand_types=[t for (_, t, _) in arg_specs],
              result_type=rtype)
    return GraphIRModule(functions=[GraphIRFunction(
        name="f", args=args, result_types=[IRType(rtype, (), "fp32")],
        body=[op], return_values=[f"%{result}"])])


@pytest.mark.parametrize("target", ["apple_cpu", "apple_gpu"])
@pytest.mark.parametrize("op,result,arg_specs,rtype", _NON_LINALG_PROBES)
def test_non_linalg_default_mode_never_value_path(target, op, result, arg_specs, rtype):
    """Default (artifact) compile of matmul/softmax/gelu/conv2d never routes to
    the value lane — Sprint 4 does not add value execution for these."""
    from tessera.compiler.canonical_compile import canonical_compile
    m = _build_non_linalg(op, result, arg_specs, rtype)
    meta = canonical_compile(m, target=target).to_runtime_artifact().metadata
    assert meta.get("compiler_path") != "apple_value_target_ir"
    assert meta.get("apple_target_ir_kind") != "value_target_ir"


@pytest.mark.parametrize("target", ["apple_cpu", "apple_gpu"])
@pytest.mark.parametrize("op,result,arg_specs,rtype", _NON_LINALG_PROBES)
def test_non_linalg_value_mode_not_value_executable(target, op, result, arg_specs, rtype):
    """Value mode for non-linalg ops is honestly bounded: it never produces an
    executable value call. Either no value routing (compiler_path unchanged) or
    a recorded apple_value_target_ir_error — but never a value cpu.call that the
    runtime would dispatch."""
    from tessera.compiler.canonical_compile import canonical_compile
    m = _build_non_linalg(op, result, arg_specs, rtype)
    meta = canonical_compile(m, target=target,
                             options={"apple_target_ir_mode": "value"}).to_runtime_artifact().metadata
    # Never routes through the value executor.
    assert meta.get("compiler_path") != "apple_value_target_ir"
    # No executable cpu.call value op was emitted for a non-linalg op.
    calls = meta.get("apple_value_calls") or []
    assert not any(c.get("op") == "tessera_apple.cpu.call"
                   and c.get("status") == "executable" for c in calls), \
        f"{op} on {target} unexpectedly produced an executable CPU value call"


# ── Sprint 5: first non-linalg executable value op — CPU fp32 rank-2 matmul ──
#
# fp32 rank-2 matmul/gemm is the first non-linalg op to execute on the value
# lane. The TilingPass value path preserves it as a single tile op (no scf.for),
# Tile→Apple emits a tessera_apple.cpu.call with tessera_apple_cpu_gemm_f32, and
# the runtime dispatches Accelerate cblas_sgemm. GPU + non-fp32 + batched stay
# gated.

def _matmul_module(M, K, N, dtype="f32", mlir_dtype="f32"):
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )
    ta = IRType(f"tensor<{M}x{K}x{mlir_dtype}>", (str(M), str(K)), dtype)
    tb = IRType(f"tensor<{K}x{N}x{mlir_dtype}>", (str(K), str(N)), dtype)
    tc = IRType(f"tensor<{M}x{N}x{mlir_dtype}>", (str(M), str(N)), dtype)
    return GraphIRModule(functions=[GraphIRFunction(
        name="f", args=[IRArg("a", ta), IRArg("b", tb)], result_types=[tc],
        body=[IROp(result="c", op_name="tessera.matmul", operands=["%a", "%b"],
                   operand_types=[ta.mlir_str, tb.mlir_str],
                   result_type=tc.mlir_str)],
        return_values=["%c"])])


def test_cpu_full_matmul_lowers_to_gemm_value_call():
    """Static rank-2 f32 matmul lowers (via the value `-full` pipeline) to a
    tessera_apple.cpu.call carrying the tessera_apple_cpu_gemm_f32 symbol — no
    husk, no scf.for, no surviving tile.matmul."""
    body = ('func.func @f(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) '
            '-> tensor<4x16xf32> {\n'
            '  %0 = tessera.matmul %a, %b : '
            '(tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>\n'
            '  return %0 : tensor<4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.cpu.call" in p.stdout
    assert 'symbol = "tessera_apple_cpu_gemm_f32"' in p.stdout
    assert 'op_kind = "matmul"' in p.stdout
    for bad in ("ub.poison", "tensor.empty", "scf.for", "tile.matmul"):
        assert bad not in p.stdout, f"forbidden '{bad}' in matmul value output"


def _low_precision_matmul_body(dtype, policy):
    attrs = f" {{numeric_policy = {policy}}}" if policy else ""
    return (f'func.func @f(%a: tensor<8x8x{dtype}>, %b: tensor<8x8x{dtype}>) '
            f'-> tensor<8x8x{dtype}> {{\n'
            f'  %0 = tessera.matmul %a, %b{attrs} : '
            f'(tensor<8x8x{dtype}>, tensor<8x8x{dtype}>) -> tensor<8x8x{dtype}>\n'
            f'  return %0 : tensor<8x8x{dtype}>\n}}')


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("accum", ["fp32", "fp16"])
def test_gpu_full_low_precision_rank2_matmul_selects_tile_simdgroup_abi(dtype, accum):
    """APPLE-ACCUM-1: the TILE-1 call carries the program's accumulator and
    the declared result dtype. An fp16 accumulator into a bf16 result would
    round twice and is refused (review P1-1)."""
    body = _low_precision_matmul_body(dtype, f'{{accum = "{accum}"}}')
    p = _run("tessera-lower-to-apple_gpu-full", body)
    if dtype == "bf16" and accum == "fp16":
        assert p.returncode != 0
        assert "APPLE_SIMDGROUP_ACCUM_UNSUPPORTED" in p.stderr
        assert "single-rounding" in p.stderr
        assert "tile_simdgroup_gemm" not in p.stdout
        return
    assert f'tessera_apple.result_dtype = "{ {"f16": "fp16"}.get(dtype, dtype) }"' in p.stdout
    assert p.returncode == 0, p.stderr
    assert 'op_kind = "tile_simdgroup_gemm"' in p.stdout
    assert f'symbol = "tessera_apple_gpu_tile_simdgroup_gemm_{dtype}"' in p.stdout
    assert f'tessera_apple.accumulate = "{accum}"' in p.stdout


@pytest.mark.parametrize("policy, code", [
    (None, "APPLE_SIMDGROUP_ACCUM_MISSING"),
    ('{accum = "bf16"}', "APPLE_SIMDGROUP_ACCUM_UNSUPPORTED"),
    ('{accum = "int32"}', "APPLE_SIMDGROUP_ACCUM_UNSUPPORTED"),
])
def test_gpu_full_tile_simdgroup_refuses_a_missing_or_unfaithful_accumulator(policy, code):
    """The accumulator selects semantics (#21a): absent is refused, not fp32;
    bf16 is refused because Apple7 runs it as fp32 + RTZ (measured)."""
    p = _run("tessera-lower-to-apple_gpu-full", _low_precision_matmul_body("bf16", policy))
    assert p.returncode != 0
    assert code in p.stderr
    assert "tile_simdgroup_gemm" not in p.stdout


def test_cpu_full_matmul_symbol_on_runtime_allowlist():
    """The gemm symbol the value lowering writes is exactly what the runtime
    value executor dispatches (IR ↔ runtime agreement)."""
    from tessera.compiler import driver
    from tessera.runtime import _APPLE_VALUE_CPU_SYMBOLS
    body = ('func.func @f(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) '
            '-> tensor<4x16xf32> {\n'
            '  %0 = tessera.matmul %a, %b : '
            '(tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>\n'
            '  return %0 : tensor<4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    calls = driver.extract_apple_value_calls(p.stdout)
    assert calls and calls[0]["symbol"] == "tessera_apple_cpu_gemm_f32"
    assert calls[0]["symbol"] in _APPLE_VALUE_CPU_SYMBOLS


@_requires_front_door_apple_backend
def test_front_door_matmul_routes_value_without_injection():
    """canonical_compile value mode routes a Graph IR matmul to the value lane
    (compiler_path == apple_value_target_ir, gemm symbol), no injected IR."""
    art = _front_door(_matmul_module(4, 8, 16))
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    assert "tessera_apple_cpu_gemm_f32" in (art.target_ir or "")
    calls = art.metadata.get("apple_value_calls") or []
    assert calls and calls[0]["symbol"] == "tessera_apple_cpu_gemm_f32"


def test_front_door_default_matmul_stays_artifact():
    """Default matmul compile keeps the artifact path (no value routing)."""
    from tessera.compiler.canonical_compile import canonical_compile
    meta = canonical_compile(_matmul_module(4, 8, 16),
                             target="apple_cpu").to_runtime_artifact().metadata
    assert meta.get("compiler_path") != "apple_value_target_ir"
    assert meta.get("apple_target_ir_kind") != "value_target_ir"


@pytest.mark.integration
class TestSprint5Matmul:
    @pytest.fixture(autouse=True)
    def _require_accelerate(self):
        from tests._support.apple import require_apple_accelerate

        require_apple_accelerate()

    def _launch(self, M, K, N, seed):
        import numpy as np
        from tessera.runtime import launch
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((M, K)).astype(np.float32)
        b = rng.standard_normal((K, N)).astype(np.float32)
        r = launch(_front_door(_matmul_module(M, K, N)), [a, b])
        return r, a, b

    def test_matmul_matches_numpy(self):
        import numpy as np
        for (M, K, N), seed in (((4, 8, 16), 0), ((32, 32, 32), 1),
                                ((1, 7, 5), 2), ((17, 3, 9), 3)):
            r, a, b = self._launch(M, K, N, seed)
            assert r["ok"], r
            assert r["compiler_path"] == "apple_value_target_ir"
            np.testing.assert_allclose(r["output"], a @ b, rtol=1e-4, atol=1e-4)

    def test_matmul_output_shape(self):
        r, a, b = self._launch(6, 10, 4, 7)
        assert r["ok"], r
        assert r["output"].shape == (6, 4)


# ── Sprint 5 boundaries: GPU + non-fp32 + batched matmul stay gated ─────────

def test_gpu_value_matmul_is_gated_no_output():
    """apple_gpu value matmul never becomes value-executable and launch returns
    a structured non-success (no fabricated output)."""
    from tessera.runtime import launch
    art = _front_door_gpu(_matmul_module(4, 8, 16))
    # GPU `-full` does not preserve matmul as a value op, so it is not routed to
    # the executable value lane.
    assert art.metadata.get("compiler_path") != "apple_value_target_ir" \
        or art.metadata.get("executable") is not True
    calls = art.metadata.get("apple_value_calls") or []
    assert not any(c.get("op") == "tessera_apple.cpu.call"
                   and c.get("status") == "executable" for c in calls)
    res = launch(art, None)
    assert res["ok"] is False
    assert "output" not in res


# ── Sprint 7: rank-2 f16 / bf16 matmul is executable on the CPU value lane ───

@pytest.mark.parametrize("mlir_dtype,dtype,symbol", [
    ("f16", "fp16", "tessera_apple_cpu_gemm_f16"),
    ("bf16", "bf16", "tessera_apple_cpu_gemm_bf16"),
])
@_requires_front_door_apple_backend
def test_non_fp32_matmul_value_mode_lowers_to_dtype_symbol(mlir_dtype, dtype, symbol):
    """Sprint 7: f16/bf16 rank-2 matmul reaches the value lane and lowers to its
    dtype-specific GEMM symbol (replaces the Sprint 5 'non-fp32 is gated' test)."""
    from tessera.compiler.canonical_compile import canonical_compile
    m = _matmul_module(4, 8, 16, dtype=dtype, mlir_dtype=mlir_dtype)
    art = canonical_compile(m, target="apple_cpu",
                            options={"apple_target_ir_mode": "value"}).to_runtime_artifact()
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert symbol in (art.target_ir or "")
    calls = art.metadata.get("apple_value_calls") or []
    assert calls and calls[0]["symbol"] == symbol and calls[0]["op_kind"] == "matmul"


@pytest.mark.integration
def test_f16_matmul_executes_vs_fp32_oracle():
    import numpy as np
    from tessera.runtime import launch
    from tests._support.apple import require_apple_accelerate

    require_apple_accelerate()
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 8)).astype(np.float16)
    b = rng.standard_normal((8, 16)).astype(np.float16)
    r = launch(_front_door(_matmul_module(4, 8, 16, dtype="fp16", mlir_dtype="f16")),
               [a, b])
    assert r["ok"], r
    assert r["output"].dtype == np.float16  # honest f16 output dtype
    ref = a.astype(np.float32) @ b.astype(np.float32)
    np.testing.assert_allclose(r["output"].astype(np.float32), ref, rtol=3e-2, atol=3e-2)


@pytest.mark.integration
def test_bf16_matmul_executes_or_skips_cleanly():
    """bf16 matmul executes when ml_dtypes is available; if not, launch fails
    with a *named* unsupported-dependency error — never a silent fp32 fallback."""
    import numpy as np
    import pytest as _pytest
    from tessera.runtime import launch
    from tests._support.apple import require_apple_accelerate

    require_apple_accelerate()
    try:
        import ml_dtypes  # noqa: F401
    except Exception:
        _pytest.skip("ml_dtypes unavailable")
    bf16 = ml_dtypes.bfloat16
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 8)).astype(bf16)
    b = rng.standard_normal((8, 16)).astype(bf16)
    r = launch(_front_door(_matmul_module(4, 8, 16, dtype="bf16", mlir_dtype="bf16")),
               [a, b])
    assert r["ok"], r
    assert r["output"].dtype == bf16  # honest bf16 output dtype
    ref = a.astype(np.float32) @ b.astype(np.float32)
    np.testing.assert_allclose(r["output"].astype(np.float32), ref, rtol=5e-2, atol=5e-2)


@_requires_front_door_apple_backend
def test_gpu_non_fp32_matmul_value_mode_selects_tile_simdgroup_executor():
    """TILE-1 promotes rank-2 f16/bf16 value matmul to the native simdgroup
    executor; neither dtype may be represented as an Apple CPU call."""
    for dt, mlir, symbol in (
            ("fp16", "f16", "tessera_apple_gpu_tile_simdgroup_gemm_f16"),
            ("bf16", "bf16", "tessera_apple_gpu_tile_simdgroup_gemm_bf16")):
        art = _front_door_gpu(_matmul_module(4, 8, 16, dtype=dt, mlir_dtype=mlir))
        calls = art.metadata.get("apple_value_calls") or []
        assert not any(c.get("op") == "tessera_apple.cpu.call"
                       and c.get("status") == "executable" for c in calls), (dt, mlir)
        assert art.metadata.get("compiler_path") == "apple_value_target_ir"
        # The produced value bundle is executable on Apple silicon. A
        # non-Apple authoring host must keep the final artifact hardware-gated
        # instead of overclaiming that Metal can launch locally.
        assert art.metadata.get("bundle_executable") is True
        if sys.platform == "darwin":
            assert art.metadata.get("executable") is True
        else:
            assert art.metadata.get("executable") is False
            assert art.metadata.get("canonical_first_failing_gate") == "hardware_smoke"
        assert calls and calls[0]["op"] == "tessera_apple.gpu.kernel_call"
        assert calls[0]["symbol"] == symbol


# NOTE: static rank-3 batched matmul is no longer gated — Sprint 6 promoted it
# to an executable value call (see TestSprint6BatchedMatmul). Out-of-envelope
# batched cases (broadcast / rank-4 / dynamic / non-f32) remain gated below.


# ── Sprint 5 review fixes (P1/P2) ───────────────────────────────────────────

def test_matmul_result_shape_mismatch_is_rejected():
    """P1: a malformed (4x8)@(8x16)->(5x5) passes rank+static+f32+K but must NOT
    become an executable value call. The MatmulOp verifier rejects it with a
    named result-dimension diagnostic before any value lowering."""
    body = ('func.func @f(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) '
            '-> tensor<5x5xf32> {\n'
            '  %0 = tessera.matmul %a, %b : '
            '(tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<5x5xf32>\n'
            '  return %0 : tensor<5x5xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.cpu.call" not in p.stdout
    assert "result row dimension" in p.stderr or "result column dimension" in p.stderr


def test_matmul_value_executor_requires_exact_operand_count():
    """P2: the CPU value executor requires an exact operand count — an extra
    operand is rejected (invalid_artifact), never silently ignored."""
    from tessera.runtime import RuntimeArtifact, launch
    import numpy as np
    art = RuntimeArtifact(metadata={
        "target": "apple_cpu",
        "compiler_path": "apple_value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.cpu.call", "op_kind": "matmul",
            "symbol": "tessera_apple_cpu_gemm_f32", "status": "executable",
        }],
    })
    a = np.ones((4, 8), np.float32)
    b = np.ones((8, 16), np.float32)
    extra = np.ones((1, 1), np.float32)
    res = launch(art, [a, b, extra])  # one operand too many
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"
    assert "exactly 2" in res["reason"] or "input" in res["reason"]


# ── Sprint 5 nuance lock: transposed rank-2 matmul is gated ─────────────────

def test_transposed_matmul_value_mode_is_gated():
    """A transposed rank-2 matmul has a consistent result shape and passes the
    MatmulOp verifier, but the value ABI / runtime only honor the physical
    (M,K)@(K,N) layout. It must be gated (named diagnostic), never lowered to an
    executable value call that silently computes the non-transposed product —
    until the value ABI carries transpose attrs and the runtime honors them."""
    # transposeA: lhs is (K,M)=(8,4), rhs (K,N)=(8,16) → result (M,N)=(4,16).
    for attr in ("transposeA = true", "transposeB = true"):
        body = (f'func.func @f(%a: tensor<8x4xf32>, %b: tensor<8x16xf32>) '
                f'-> tensor<4x16xf32> {{\n'
                f'  %0 = tessera.matmul %a, %b {{{attr}}} : '
                f'(tensor<8x4xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>\n'
                f'  return %0 : tensor<4x16xf32>\n}}'
                if attr == "transposeA = true" else
                f'func.func @f(%a: tensor<4x8xf32>, %b: tensor<16x8xf32>) '
                f'-> tensor<4x16xf32> {{\n'
                f'  %0 = tessera.matmul %a, %b {{{attr}}} : '
                f'(tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>\n'
                f'  return %0 : tensor<4x16xf32>\n}}')
        p = _run("tessera-lower-to-apple_cpu-full", body)
        assert p.returncode != 0, f"{attr}: expected gating, got success"
        assert "tessera_apple.cpu.call" not in p.stdout, attr
        assert "no value-producing CPU target op" in p.stderr, attr


# ── Sprint 6: CPU fp32 rank-3 batched matmul value lane ─────────────────────

def _batched_module(B, M, K, N, dtype="f32", mlir_dtype="f32"):
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )
    ta = IRType(f"tensor<{B}x{M}x{K}x{mlir_dtype}>", (str(B), str(M), str(K)), dtype)
    tb = IRType(f"tensor<{B}x{K}x{N}x{mlir_dtype}>", (str(B), str(K), str(N)), dtype)
    tc = IRType(f"tensor<{B}x{M}x{N}x{mlir_dtype}>", (str(B), str(M), str(N)), dtype)
    return GraphIRModule(functions=[GraphIRFunction(
        name="f", args=[IRArg("a", ta), IRArg("b", tb)], result_types=[tc],
        body=[IROp(result="c", op_name="tessera.batched_gemm",
                   operands=["%a", "%b"],
                   operand_types=[ta.mlir_str, tb.mlir_str],
                   result_type=tc.mlir_str)],
        return_values=["%c"])])


def test_cpu_full_batched_lowers_to_batched_gemm_value_call():
    """Static rank-3 f32 batched matmul lowers to a tessera_apple.cpu.call with
    tessera_apple_cpu_gemm_f32_batched — no husk, no scf.for, no tile leftover."""
    body = ('func.func @f(%a: tensor<2x4x8xf32>, %b: tensor<2x8x16xf32>) '
            '-> tensor<2x4x16xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>\n'
            '  return %0 : tensor<2x4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    assert "tessera_apple.cpu.call" in p.stdout
    assert 'symbol = "tessera_apple_cpu_gemm_f32_batched"' in p.stdout
    assert 'op_kind = "batched_gemm"' in p.stdout
    for bad in ("ub.poison", "tensor.empty", "scf.for", "tile.batched_gemm"):
        assert bad not in p.stdout, f"forbidden '{bad}' in batched value output"


def test_batched_symbol_on_runtime_allowlist():
    from tessera.compiler import driver
    from tessera.runtime import _APPLE_VALUE_CPU_SYMBOLS
    body = ('func.func @f(%a: tensor<2x4x8xf32>, %b: tensor<2x8x16xf32>) '
            '-> tensor<2x4x16xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>\n'
            '  return %0 : tensor<2x4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    calls = driver.extract_apple_value_calls(p.stdout)
    assert calls and calls[0]["symbol"] == "tessera_apple_cpu_gemm_f32_batched"
    assert calls[0]["symbol"] in _APPLE_VALUE_CPU_SYMBOLS


@_requires_front_door_apple_backend
def test_front_door_batched_routes_value_without_injection():
    art = _front_door(_batched_module(2, 4, 8, 16))
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    assert "tessera_apple_cpu_gemm_f32_batched" in (art.target_ir or "")


def test_front_door_default_batched_stays_artifact():
    from tessera.compiler.canonical_compile import canonical_compile
    meta = canonical_compile(_batched_module(2, 4, 8, 16),
                             target="apple_cpu").to_runtime_artifact().metadata
    assert meta.get("compiler_path") != "apple_value_target_ir"


@pytest.mark.integration
class TestSprint6BatchedMatmul:
    @pytest.fixture(autouse=True)
    def _require_accelerate(self):
        from tests._support.apple import require_apple_accelerate

        require_apple_accelerate()

    def test_batched_matches_numpy(self):
        import numpy as np
        from tessera.runtime import launch
        for (B, M, K, N), seed in (((2, 4, 8, 16), 0), ((1, 7, 3, 5), 1),
                                   ((5, 1, 9, 2), 2)):
            a = np.random.default_rng(seed).standard_normal((B, M, K)).astype(np.float32)
            b = np.random.default_rng(seed + 99).standard_normal((B, K, N)).astype(np.float32)
            r = launch(_front_door(_batched_module(B, M, K, N)), [a, b])
            assert r["ok"], r
            assert r["compiler_path"] == "apple_value_target_ir"
            assert r["output"].shape == (B, M, N)
            np.testing.assert_allclose(r["output"], a @ b, rtol=1e-4, atol=1e-4)

    def test_batched_exact_operand_count(self):
        import numpy as np
        from tessera.runtime import RuntimeArtifact, launch
        art = RuntimeArtifact(metadata={
            "target": "apple_cpu", "compiler_path": "apple_value_target_ir",
            "executable": True,
            "apple_value_calls": [{
                "op": "tessera_apple.cpu.call", "op_kind": "batched_gemm",
                "symbol": "tessera_apple_cpu_gemm_f32_batched", "status": "executable",
            }]})
        a = np.ones((2, 4, 8), np.float32)
        b = np.ones((2, 8, 16), np.float32)
        res = launch(art, [a, b, np.ones((1,), np.float32)])  # one too many
        assert res["ok"] is False
        assert res["runtime_status"] == "invalid_artifact"


# Out-of-envelope batched cases stay gated (glass jaws).
def test_broadcast_batched_is_gated():
    """Broadcast (batch 1 vs B) is rejected by the verifier — no implicit
    expansion, never an executable value call."""
    body = ('func.func @f(%a: tensor<1x4x8xf32>, %b: tensor<2x8x16xf32>) '
            '-> tensor<2x4x16xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<1x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>\n'
            '  return %0 : tensor<2x4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.cpu.call" not in p.stdout
    assert "batch dimensions must match" in p.stderr


def test_batched_result_shape_mismatch_is_gated():
    body = ('func.func @f(%a: tensor<2x4x8xf32>, %b: tensor<2x8x16xf32>) '
            '-> tensor<2x5x5xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x5x5xf32>\n'
            '  return %0 : tensor<2x5x5xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.cpu.call" not in p.stdout
    assert "result M" in p.stderr or "result N" in p.stderr


def test_rank4_batched_is_gated():
    """Rank-4 'batched_gemm' is rejected — the rank-3 contract is strict."""
    body = ('func.func @f(%a: tensor<2x3x4x8xf32>, %b: tensor<2x3x8x16xf32>) '
            '-> tensor<2x3x4x16xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<2x3x4x8xf32>, tensor<2x3x8x16xf32>) -> tensor<2x3x4x16xf32>\n'
            '  return %0 : tensor<2x3x4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.cpu.call" not in p.stdout
    assert "rank-3" in p.stderr


def test_dynamic_batched_is_gated():
    """Dynamic batch/M/N/K passes the verifier (dynamic dims agree) but the
    value tiling pattern requires static shapes — it is left as a raw op and
    gated with a named diagnostic, never an executable value call."""
    body = ('func.func @f(%a: tensor<?x4x8xf32>, %b: tensor<?x8x16xf32>) '
            '-> tensor<?x4x16xf32> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<?x4x8xf32>, tensor<?x8x16xf32>) -> tensor<?x4x16xf32>\n'
            '  return %0 : tensor<?x4x16xf32>\n}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.cpu.call" not in p.stdout
    assert "no value-producing CPU target op" in p.stderr


def test_non_f32_batched_is_gated():
    """f16 batched matmul: gated. Either the Graph IR target-capability verifier
    rejects it, or it reaches the value lowering as a raw op and is gated — never
    an executable f32 batched call."""
    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.graph_ir import GraphIRVerificationError
    m = _batched_module(2, 4, 8, 16, dtype="fp16", mlir_dtype="f16")
    try:
        meta = canonical_compile(m, target="apple_cpu",
                                 options={"apple_target_ir_mode": "value"}).to_runtime_artifact().metadata
    except GraphIRVerificationError:
        return  # earliest honest gate
    assert meta.get("compiler_path") != "apple_value_target_ir"
    calls = meta.get("apple_value_calls") or []
    assert not any(c.get("op") == "tessera_apple.cpu.call"
                   and c.get("status") == "executable" for c in calls)


# NOTE (Sprint 8): apple_gpu f32 rank-3 batched matmul is now EXECUTABLE on the
# GPU value lane (see TestSprint8/test_gpu_batched_value_* above). It is NOT a
# cpu.call — it routes to tessera_apple.gpu.kernel_call dispatched by the
# apple_gpu_value_target_ir executor. The "gated" assertion below now only holds
# for the *CPU* lane (GPU batched no longer hits a CPU value call).
@_requires_front_door_apple_backend
def test_gpu_value_batched_is_not_a_cpu_value_call():
    """apple_gpu batched matmul never produces an executable CPU cpu.call — it
    is a GPU kernel_call (Sprint 8). Guards against accidental CPU mis-dispatch."""
    art = _front_door_gpu(_batched_module(2, 4, 8, 16))
    calls = art.metadata.get("apple_value_calls") or []
    assert not any(c.get("op") == "tessera_apple.cpu.call"
                   and c.get("status") == "executable" for c in calls)
    # It IS an executable GPU kernel_call batched_gemm.
    assert any(c.get("op") == "tessera_apple.gpu.kernel_call"
               and c.get("op_kind") == "batched_gemm" for c in calls)


# ── Sprint 6 P2 review fix: Python AST front door for batched_gemm ──────────

def test_graphir_builder_infers_batched_gemm_result_rank3():
    """The GraphIRBuilder lowers `tessera.ops.batched_gemm(A, B)` to a
    tessera.batched_gemm op and infers a rank-3 result (B×M×N) — not the
    dynamic / first-operand fallback. This is the front-door fix: an annotated
    Python function no longer emits a dynamic result that fails value lowering."""
    import tessera
    from tessera.compiler.graph_ir import GraphIRBuilder

    def bmm_fn(A: "tensor<2x4x8xf32>", B: "tensor<2x8x16xf32>",  # noqa: F722
               C: "tensor<2x4x16xf32>"):  # noqa: F722
        C[:] = tessera.ops.batched_gemm(A, B)

    fn_ir = GraphIRBuilder().lower(bmm_fn)
    ops = [op for op in fn_ir.body if op.op_name == "tessera.batched_gemm"]
    assert ops, f"no batched_gemm op emitted; got {[o.op_name for o in fn_ir.body]}"
    # Result type is rank-3 with the contracted N from B (not rank-4, not dynamic).
    rt = ops[0].result_type
    assert "x?x" not in rt and rt.count("x") == 3, rt  # 2x4x16xf32 → 3 'x'
    assert rt.endswith("xf32>")


def test_infer_result_type_batched_gemm_unit():
    """Direct unit on the inference helper: rank-3 B×M×K @ B×K×N → B×M×N."""
    from tessera.compiler.graph_ir import IRType, _infer_result_type
    rt = _infer_result_type("tessera.batched_gemm", [
        IRType("tensor<2x4x8xf32>", ("2", "4", "8"), "fp32"),
        IRType("tensor<2x8x16xf32>", ("2", "8", "16"), "fp32"),
    ])
    assert rt.shape == ("2", "4", "16")
    assert rt.dtype == "fp32"


def test_default_artifact_batched_routes_to_real_gemm():
    """P1: the default (artifact) apple_cpu compile of a batched matmul routes
    to a real GEMM artifact (`accelerate_gemm`, batched abi) — NOT the generic
    cpu.vector_op fallback. (Mirrors the C++ TileToApple artifact path.)"""
    from tessera.compiler.canonical_compile import canonical_compile
    art = canonical_compile(_batched_module(2, 4, 8, 16),
                            target="apple_cpu").to_runtime_artifact()
    tir = art.target_ir or ""
    assert "tessera_apple.cpu.accelerate_gemm" in tir
    assert "cblas_sgemm_batched_loop" in tir
    assert "cpu.vector_op" not in tir


def test_batched_gemm_in_runtime_accelerate_op_set():
    """P1 (runtime side): the artifact dispatcher's Accelerate op set includes
    batched_gemm, so the JIT artifact path routes it through Accelerate's batched
    cblas_sgemm (shape-selected rank-3) rather than the numpy reference
    fall-through. (Numerical launch is exercised via the value lane in
    TestSprint6BatchedMatmul; the bare-artifact numerical launch needs JIT-only
    arg_names/ops metadata — a pre-existing limitation shared with rank-2
    matmul, not batched-specific.)"""
    from tessera.runtime import _APPLE_CPU_ACCELERATE_OPS
    assert "tessera.batched_gemm" in _APPLE_CPU_ACCELERATE_OPS


# ── Sprint 7: value-envelope coverage table ─────────────────────────────────
#
# A compact, single-source lock on "what the Apple CPU value lane executes vs
# gates today". Executable = the runtime value-dispatch allowlist; gated cases
# are proven non-executable by the dedicated tests referenced in each comment.

def test_value_envelope_executable_allowlist_exact():
    """The CPU value-dispatch allowlist is exactly the Sprint 2–7 executable
    surface: 6 linalg + f32 rank-2 matmul + f32 rank-3 batched + f16/bf16 rank-2
    matmul + static f32 row-softmax. Adding/removing an executable symbol must
    update this lock."""
    from tessera.runtime import _APPLE_VALUE_CPU_SYMBOLS
    assert _APPLE_VALUE_CPU_SYMBOLS == frozenset({
        # Sprint 3 — CPU linalg family
        "tessera_apple_cpu_cholesky_f32",
        "tessera_apple_cpu_tri_solve_f32",
        "tessera_apple_cpu_cholesky_solve_f32",
        "tessera_apple_cpu_lu_f32",
        "tessera_apple_cpu_qr_f32",
        "tessera_apple_cpu_svd_f32",
        # Sprint 5 — fp32 rank-2 matmul
        "tessera_apple_cpu_gemm_f32",
        # Sprint 6 — fp32 rank-3 batched matmul
        "tessera_apple_cpu_gemm_f32_batched",
        # Sprint 7 — f16 / bf16 rank-2 matmul
        "tessera_apple_cpu_gemm_f16",
        "tessera_apple_cpu_gemm_bf16",
        # E2E-2 — static rank-2 f32 last-axis softmax
        "tessera_apple_cpu_softmax_f32",
    })


def test_value_envelope_static_f32_softmax_routes_to_cpu_abi():
    """E2E-2 lowers only the static rank-2 f32 last-axis softmax envelope."""
    body = '''func.func @f(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = tessera.softmax %a : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}'''
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    assert 'tessera_apple.cpu.call' in p.stdout
    assert 'symbol = "tessera_apple_cpu_softmax_f32"' in p.stdout
    assert 'abi = "row_softmax_f32"' in p.stdout


@pytest.mark.parametrize("name,lower_body,expect", [
    # executable rank-2 matmul, all three dtypes
    ("matmul_f32", 'tensor<4x8xf32>', "tessera_apple_cpu_gemm_f32"),
    ("matmul_f16", 'tensor<4x8xf16>', "tessera_apple_cpu_gemm_f16"),
    ("matmul_bf16", 'tensor<4x8xbf16>', "tessera_apple_cpu_gemm_bf16"),
])
def test_value_envelope_matmul_dtype_routing(name, lower_body, expect):
    """rank-2 matmul routes to the dtype-specific GEMM symbol (f32/f16/bf16)."""
    dt = lower_body.split("x")[-1].rstrip(">")
    body = (f'func.func @f(%a: tensor<4x8x{dt}>, %b: tensor<8x16x{dt}>) '
            f'-> tensor<4x16x{dt}> {{\n'
            f'  %0 = tessera.matmul %a, %b : '
            f'(tensor<4x8x{dt}>, tensor<8x16x{dt}>) -> tensor<4x16x{dt}>\n'
            f'  return %0 : tensor<4x16x{dt}>\n}}')
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode == 0, p.stderr
    assert f'symbol = "{expect}"' in p.stdout


@pytest.mark.parametrize("desc,body", [
    # f16 batched matmul — batched f16/bf16 is NOT in the envelope (no
    # tile.batched_gemm value path for non-f32) → named diagnostic.
    ("f16_batched",
     'func.func @f(%a: tensor<2x4x8xf16>, %b: tensor<2x8x16xf16>) -> tensor<2x4x16xf16> {\n'
     '  %0 = tessera.batched_gemm %a, %b : (tensor<2x4x8xf16>, tensor<2x8x16xf16>) -> tensor<2x4x16xf16>\n'
     '  return %0 : tensor<2x4x16xf16>\n}'),
    # transposed f16 matmul — transpose gated regardless of dtype.
    ("f16_transposed",
     'func.func @f(%a: tensor<8x4xf16>, %b: tensor<8x16xf16>) -> tensor<4x16xf16> {\n'
     '  %0 = tessera.matmul %a, %b {transposeA = true} : (tensor<8x4xf16>, tensor<8x16xf16>) -> tensor<4x16xf16>\n'
     '  return %0 : tensor<4x16xf16>\n}'),
    # dynamic f16 matmul — dynamic gated regardless of dtype.
    ("f16_dynamic",
     'func.func @f(%a: tensor<?x8xf16>, %b: tensor<8x16xf16>) -> tensor<?x16xf16> {\n'
     '  %0 = tessera.matmul %a, %b : (tensor<?x8xf16>, tensor<8x16xf16>) -> tensor<?x16xf16>\n'
     '  return %0 : tensor<?x16xf16>\n}'),
])
def test_value_envelope_gated_cases(desc, body):
    """Out-of-envelope f16/bf16 cases (batched / transpose / dynamic) are gated
    with a named diagnostic — never an executable value call."""
    p = _run("tessera-lower-to-apple_cpu-full", body)
    assert p.returncode != 0, f"{desc}: expected gating, got success"
    assert "tessera_apple.cpu.call" not in p.stdout, desc


# ── Sprint 8: Apple GPU value lane — rank-3 batched matmul (f32/f16/bf16) ────

def _batched_module_dt(B, M, K, N, dtype, mlir_dtype):
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )
    ta = IRType(f"tensor<{B}x{M}x{K}x{mlir_dtype}>", (str(B), str(M), str(K)), dtype)
    tb = IRType(f"tensor<{B}x{K}x{N}x{mlir_dtype}>", (str(B), str(K), str(N)), dtype)
    tc = IRType(f"tensor<{B}x{M}x{N}x{mlir_dtype}>", (str(B), str(M), str(N)), dtype)
    return GraphIRModule(functions=[GraphIRFunction(
        name="f", args=[IRArg("a", ta), IRArg("b", tb)], result_types=[tc],
        body=[IROp(result="c", op_name="tessera.batched_gemm",
                   operands=["%a", "%b"],
                   operand_types=[ta.mlir_str, tb.mlir_str],
                   result_type=tc.mlir_str)],
        return_values=["%c"])])


@pytest.mark.parametrize("dtype,mlir,symbol", [
    ("fp32", "f32", "tessera_apple_gpu_bmm_f32"),
    ("fp16", "f16", "tessera_apple_gpu_bmm_f16"),
    ("bf16", "bf16", "tessera_apple_gpu_bmm_bf16"),
])
@_requires_front_door_apple_backend
def test_gpu_batched_value_routes_to_apple_value_target_ir(dtype, mlir, symbol):
    """Sprint 8: apple_gpu value-mode rank-3 batched matmul routes to the value
    lane with the dtype-specific bmm symbol and is marked executable."""
    art = _front_door_gpu(_batched_module_dt(2, 4, 8, 16, dtype, mlir))
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["apple_target_ir_kind"] == "value_target_ir"
    assert art.metadata["executable"] is True
    calls = art.metadata.get("apple_value_calls") or []
    assert calls and calls[0]["op"] == "tessera_apple.gpu.kernel_call"
    assert calls[0]["op_kind"] == "batched_gemm"
    assert calls[0]["symbol"] == symbol


def test_gpu_value_executor_allowlist_exact():
    from tessera.compiler import driver
    from tessera.runtime import _APPLE_VALUE_GPU_SYMBOLS
    expected = frozenset({
        "tessera_apple_gpu_bmm_f32",
        "tessera_apple_gpu_bmm_f16",
        "tessera_apple_gpu_bmm_bf16",
        "tessera_apple_gpu_tile_simdgroup_gemm_f16",
        "tessera_apple_gpu_tile_simdgroup_gemm_bf16",
        "tessera_apple_gpu_mtl4_matmul2d_view",           # APPLE-MATMUL2D-1: one view
        "tessera_apple_gpu_mtl4_matmul2d_view_epilogue",  # symbol per op, every pair
            "tessera_apple_gpu_native_sparse_attn_f32",
            "tessera_apple_gpu_flash_attn_gqa_f32",
        "tessera_apple_gpu_ppo_policy_loss_f32",
        "tessera_apple_gpu_ppo_policy_loss_ex_f32",
        "tessera_apple_gpu_ebm_energy_quadratic_value_f32",
        "tessera_apple_gpu_ebm_langevin_step_value_f32",
        "tessera_apple_gpu_ebm_refinement_value_f32",
        "tessera_apple_gpu_ebm_partition_exact_value_f32",
        "tessera_apple_gpu_clifford_geo_product_cl30_value_f32",
    })
    assert _APPLE_VALUE_GPU_SYMBOLS == expected
    assert set(driver._APPLE_VALUE_GPU_SYMBOL_PROBES) == expected


def test_gpu_ebm_value_metadata_needs_active_runtime_probe(monkeypatch):
    """A value-call symbol on the allowlist is not enough to mark EBM GPU
    execution; the corresponding tiny Metal numerical probe must pass."""
    from tessera import runtime

    monkeypatch.setattr(
        runtime, "_apple_gpu_ebm_energy_quadratic_value_available",
        lambda: False)
    ir = '''
func.func @f(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> tensor<2xf32> {
  %0 = tessera_apple.gpu.kernel_call %x, %y {
    op_kind = "ebm_energy_quadratic",
    symbol = "tessera_apple_gpu_ebm_energy_quadratic_value_f32",
    status = "executable"
  } : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}'''
    meta = _inject_value_ir("apple_gpu", ir)
    assert meta["apple_target_ir_kind"] == "value_target_ir"
    assert meta["apple_value_calls"][0]["op_kind"] == "ebm_energy_quadratic"
    assert meta.get("executable") is not True


def test_gpu_ebm_value_call_executable_is_per_symbol_and_probe(monkeypatch):
    """Stage 16D: executable is a per-symbol runtime envelope claim. The
    status-returning EBM value ABI can become executable when its numerical
    probe passes; the legacy void EBM ABI cannot borrow that claim."""
    from tessera import runtime
    from tessera.compiler import driver

    monkeypatch.setattr(
        runtime, "_apple_gpu_ebm_energy_quadratic_value_available",
        lambda: True)
    p = _run("tessera-lower-to-apple_gpu-full", _GRAPH["ebm_energy_quadratic"])
    assert p.returncode == 0, p.stderr
    call = driver.extract_apple_value_calls(p.stdout)[0]
    assert call["op"] == "tessera_apple.gpu.kernel_call"
    assert call["op_kind"] == "ebm_energy_quadratic"
    assert call["symbol"] == "tessera_apple_gpu_ebm_energy_quadratic_value_f32"
    assert driver.apple_value_call_is_executable(call)

    legacy = dict(call)
    legacy["symbol"] = "tessera_apple_gpu_ebm_energy_quadratic_f32"
    assert not driver.apple_value_call_is_executable(legacy)

    off_allowlist = dict(call)
    off_allowlist["symbol"] = "tessera_apple_gpu_ebm_energy_quadratic_reference_cpu_f32"
    assert not driver.apple_value_call_is_executable(off_allowlist)


def test_gpu_ebm_value_non_darwin_stub_is_not_executable(monkeypatch):
    """Non-Darwin value symbols return non-success; launch must not fabricate a
    CPU result while claiming Apple GPU value execution."""
    import numpy as np
    import pytest
    import sys
    from tessera import runtime

    monkeypatch.setattr(sys, "platform", "linux")
    artifact = runtime.RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "apple_target_ir_kind": "value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call",
            "op_kind": "ebm_langevin_step",
            "symbol": "tessera_apple_gpu_ebm_langevin_step_value_f32",
            "status": "executable",
            "eta": 0.125,
            "noise_scale": 0.25,
        }],
    })
    y = np.zeros((2, 3), dtype=np.float32)
    res = runtime.launch(artifact, [y, y, y])
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"


def test_gpu_ebm_refinement_value_dispatch_validates_and_matches_reference(monkeypatch):
    import numpy as np
    from tessera import runtime

    def _ival(x):
        return int(x.value if hasattr(x, "value") else x)

    def _fval(x):
        return float(x.value if hasattr(x, "value") else x)

    def fake_refinement(y_p, grad_p, eta, steps, out_p, n):
        size = _ival(n)
        y = np.ctypeslib.as_array(y_p, shape=(size,))
        grad = np.ctypeslib.as_array(grad_p, shape=(size,))
        out = np.ctypeslib.as_array(out_p, shape=(size,))
        out[:] = y - _ival(steps) * _fval(eta) * grad
        return 1

    monkeypatch.setattr(runtime, "_apple_gpu_ebm_refinement_value_f32",
                        lambda: fake_refinement)
    monkeypatch.setattr(runtime, "_apple_gpu_ebm_refinement_value_available",
                        lambda: True)
    artifact = runtime.RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "apple_target_ir_kind": "value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call",
            "op_kind": "ebm_refinement",
            "symbol": "tessera_apple_gpu_ebm_refinement_value_f32",
            "status": "executable",
            "eta": 0.125,
            "steps": 4,
        }],
    })
    y0 = np.asarray([[0.5, -1.0, 2.0], [1.25, 0.0, -0.5]], dtype=np.float32)
    grad = np.asarray([[0.25, -0.5, 1.0], [0.5, -0.25, 0.75]], dtype=np.float32)
    res = runtime.launch(artifact, [y0, grad])
    assert res["ok"], res
    np.testing.assert_allclose(res["output"], y0 - 4 * 0.125 * grad)

    bad = runtime.launch(artifact, [y0, grad, grad])
    assert bad["ok"] is False
    assert bad["runtime_status"] == "invalid_artifact"


def test_gpu_ebm_partition_exact_value_dispatch_validates_and_matches_reference(monkeypatch):
    import numpy as np
    from tessera import runtime

    def _ival(x):
        return int(x.value if hasattr(x, "value") else x)

    def _fval(x):
        return float(x.value if hasattr(x, "value") else x)

    def fake_partition(e_p, n, temperature, out_p):
        size = _ival(n)
        temp = _fval(temperature)
        e = np.ctypeslib.as_array(e_p, shape=(size,))
        out = np.ctypeslib.as_array(out_p, shape=(1,))
        scaled = -e / temp
        out[0] = np.exp(np.max(scaled)) * np.sum(np.exp(scaled - np.max(scaled)))
        return 1

    monkeypatch.setattr(runtime, "_apple_gpu_ebm_partition_exact_value_f32",
                        lambda: fake_partition)
    monkeypatch.setattr(runtime, "_apple_gpu_ebm_partition_exact_value_available",
                        lambda: True)
    artifact = runtime.RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "apple_target_ir_kind": "value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call",
            "op_kind": "ebm_partition_exact",
            "symbol": "tessera_apple_gpu_ebm_partition_exact_value_f32",
            "status": "executable",
            "temperature": 0.75,
            "reduction": "logsumexp",
        }],
    })
    energies = np.asarray([[0.2, -0.3, 1.0], [0.1, 0.4, -0.2]], dtype=np.float32)
    res = runtime.launch(artifact, [energies])
    assert res["ok"], res
    scaled = -energies.reshape(-1) / 0.75
    expected = np.exp(np.max(scaled)) * np.sum(np.exp(scaled - np.max(scaled)))
    np.testing.assert_allclose(res["output"], np.asarray(expected, dtype=np.float32))

    artifact.metadata["apple_value_calls"][0]["reduction"] = "sum"
    bad = runtime.launch(artifact, [energies])
    assert bad["ok"] is False
    assert bad["runtime_status"] == "invalid_artifact"


def test_gpu_clifford_geometric_product_value_dispatch_matches_reference(monkeypatch):
    import numpy as np
    from tessera import runtime

    def _ival(x):
        return int(x.value if hasattr(x, "value") else x)

    def fake_geo(a_p, b_p, out_p, batch):
        rows = _ival(batch)
        a = np.ctypeslib.as_array(a_p, shape=(rows, 8))
        b = np.ctypeslib.as_array(b_p, shape=(rows, 8))
        out = np.ctypeslib.as_array(out_p, shape=(rows, 8))
        out[:] = runtime._clifford_geo_product_cl30_np(np, a, b)
        return 1

    monkeypatch.setattr(runtime, "_apple_gpu_clifford_geo_product_cl30_value_f32",
                        lambda: fake_geo)
    monkeypatch.setattr(runtime,
                        "_apple_gpu_clifford_geo_product_cl30_value_available",
                        lambda: True)
    artifact = runtime.RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "apple_target_ir_kind": "value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call",
            "op_kind": "clifford_geometric_product",
            "symbol": "tessera_apple_gpu_clifford_geo_product_cl30_value_f32",
            "status": "executable",
            "p": 3,
            "q": 0,
        }],
    })
    a = np.asarray([[1.0, 0.2, -0.4, 0.5, 0.1, -0.3, 0.7, -0.2],
                    [0.3, -0.6, 0.8, -0.1, 0.4, 0.2, -0.5, 0.9]],
                   dtype=np.float32)
    b = np.asarray([[0.5, -0.1, 0.6, 0.2, -0.7, 0.3, 0.4, -0.8],
                    [-0.2, 0.9, -0.3, 0.7, 0.1, -0.4, 0.6, 0.5]],
                   dtype=np.float32)
    res = runtime.launch(artifact, [a, b])
    assert res["ok"], res
    np.testing.assert_allclose(
        res["output"], runtime._clifford_geo_product_cl30_np(np, a, b),
        rtol=1.0e-5, atol=1.0e-6)

    artifact.metadata["apple_value_calls"][0]["q"] = 1
    bad = runtime.launch(artifact, [a, b])
    assert bad["ok"] is False
    assert bad["runtime_status"] == "invalid_artifact"


@pytest.mark.hardware_apple_gpu
def test_gpu_ebm_one_step_langevin_value_launch_vs_numpy():
    import numpy as np
    import pytest
    from tessera import runtime
    from tessera.runtime import launch

    assert runtime._apple_gpu_ebm_langevin_step_value_available()
    m = _build_module(
        "tessera.ebm.langevin_step", "o",
        [("tensor<2x3xf32>", (2, 3)), ("tensor<2x3xf32>", (2, 3)),
         ("tensor<2x3xf32>", (2, 3))],
        [("tensor<2x3xf32>", (2, 3))], ["%o"],
        kwargs={"eta": 0.125, "noise_scale": 0.25})
    art = _front_door_gpu(m)
    assert art.metadata["compiler_path"] == "apple_value_target_ir"
    assert art.metadata["executable"] is True
    rng = np.random.default_rng(13)
    y = rng.standard_normal((2, 3)).astype(np.float32)
    grad = rng.standard_normal((2, 3)).astype(np.float32)
    noise = rng.standard_normal((2, 3)).astype(np.float32)
    res = launch(art, [y, grad, noise])
    assert res["ok"], res
    np.testing.assert_allclose(
        res["output"], y - 0.125 * grad + 0.25 * noise,
        rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.hardware_apple_gpu
@pytest.mark.parametrize("dtype,mlir", [("fp32", "f32"), ("fp16", "f16"), ("bf16", "bf16")])
@pytest.mark.parametrize("shape", [(2, 4, 8, 16), (2, 5, 7, 9)])
def test_gpu_batched_value_launch_vs_numpy(dtype, mlir, shape):
    """Value Tile batched GEMM executes both aligned and ragged M/N/K shapes.

    The fixture owns only logical dimensions.  The Apple value lowering selects
    the BMM route and its physical MPS/Metal packing; no test-authored lane map
    or fragment layout is permitted here.
    """
    import numpy as np
    from tessera.runtime import launch
    batch, m, k, n = shape
    npdt = {"fp32": np.float32, "fp16": np.float16}.get(dtype)
    if npdt is None:
        import pytest as _p
        try:
            import ml_dtypes
        except Exception:
            _p.skip("ml_dtypes unavailable")
        npdt = ml_dtypes.bfloat16
    rng = np.random.default_rng(0)
    a = rng.standard_normal((batch, m, k)).astype(npdt)
    b = rng.standard_normal((batch, k, n)).astype(npdt)
    r = launch(_front_door_gpu(
        _batched_module_dt(batch, m, k, n, dtype, mlir)), [a, b])
    assert r["ok"], r
    assert r["compiler_path"] == "apple_value_target_ir"
    assert r["execution_kind"] == "native_gpu", r
    assert r["execution_mode"] == "metal_runtime", r
    assert r["output"].shape == (batch, m, n)
    assert r["output"].dtype == npdt  # honest dtype
    ref = a.astype(np.float32) @ b.astype(np.float32)
    np.testing.assert_allclose(r["output"].astype(np.float32), ref, rtol=5e-2, atol=5e-2)


def test_gpu_batched_broadcast_is_gated():
    """Broadcast batch (1 vs B) is rejected by the BatchedGemmOp verifier — no
    implicit expansion on the value lane."""
    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType, GraphIRVerificationError,
    )
    ta = IRType("tensor<1x4x8xf16>", ("1", "4", "8"), "fp16")
    tb = IRType("tensor<2x8x16xf16>", ("2", "8", "16"), "fp16")
    tc = IRType("tensor<2x4x16xf16>", ("2", "4", "16"), "fp16")
    m = GraphIRModule(functions=[GraphIRFunction(
        name="f", args=[IRArg("a", ta), IRArg("b", tb)], result_types=[tc],
        body=[IROp(result="c", op_name="tessera.batched_gemm", operands=["%a", "%b"],
                   operand_types=[ta.mlir_str, tb.mlir_str], result_type=tc.mlir_str)],
        return_values=["%c"])])
    try:
        meta = canonical_compile(m, target="apple_gpu",
                                 options={"apple_target_ir_mode": "value"}).to_runtime_artifact().metadata
    except GraphIRVerificationError:
        return  # verifier rejected broadcast — honest gate
    assert meta.get("compiler_path") != "apple_value_target_ir" or meta.get("executable") is not True


def test_gpu_batched_dynamic_is_gated():
    """Dynamic batch passes the verifier but the value tiling requires static
    shapes → gated with a named diagnostic (no executable value call)."""
    body = ('func.func @f(%a: tensor<?x4x8xf16>, %b: tensor<?x8x16xf16>) '
            '-> tensor<?x4x16xf16> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<?x4x8xf16>, tensor<?x8x16xf16>) -> tensor<?x4x16xf16>\n'
            '  return %0 : tensor<?x4x16xf16>\n}')
    p = _run("tessera-lower-to-apple_gpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.gpu.kernel_call" not in p.stdout


def test_gpu_batched_rank4_is_gated():
    body = ('func.func @f(%a: tensor<2x3x4x8xf16>, %b: tensor<2x3x8x16xf16>) '
            '-> tensor<2x3x4x16xf16> {\n'
            '  %0 = tessera.batched_gemm %a, %b : '
            '(tensor<2x3x4x8xf16>, tensor<2x3x8x16xf16>) -> tensor<2x3x4x16xf16>\n'
            '  return %0 : tensor<2x3x4x16xf16>\n}')
    p = _run("tessera-lower-to-apple_gpu-full", body)
    assert p.returncode != 0
    assert "tessera_apple.gpu.kernel_call" not in p.stdout


def test_gpu_value_package_call_is_blocked():
    """gpu.package_call is not executable on the GPU value lane — invalid_artifact."""
    from tessera.runtime import RuntimeArtifact, launch
    art = RuntimeArtifact(metadata={
        "target": "apple_gpu", "compiler_path": "apple_value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.package_call", "op_kind": "batched_gemm",
            "symbol": "tessera_apple_gpu_bmm_f32", "status": "executable"}]})
    res = launch(art, None)
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"


def test_gpu_value_multi_op_is_blocked():
    """Multi-op GPU value programs return a structured non-success."""
    from tessera.runtime import RuntimeArtifact, launch
    one = {"op": "tessera_apple.gpu.kernel_call", "op_kind": "batched_gemm",
           "symbol": "tessera_apple_gpu_bmm_f32", "status": "executable"}
    art = RuntimeArtifact(metadata={
        "target": "apple_gpu", "compiler_path": "apple_value_target_ir",
        "executable": True, "apple_value_calls": [one, dict(one)]})
    res = launch(art, None)
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"


def test_gpu_value_extra_operand_is_rejected():
    from tessera.runtime import RuntimeArtifact, launch
    import numpy as np
    art = RuntimeArtifact(metadata={
        "target": "apple_gpu", "compiler_path": "apple_value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call", "op_kind": "batched_gemm",
            "symbol": "tessera_apple_gpu_bmm_f32", "status": "executable"}]})
    a = np.ones((2, 4, 8), np.float32); b = np.ones((2, 8, 16), np.float32)
    res = launch(art, [a, b, np.ones((1,), np.float32)])
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"


@pytest.mark.hardware_apple_gpu
def test_gpu_value_repeated_launch_no_unbounded_growth():
    """Leak/concurrency guard: repeated GPU value batched launches do not grow
    the MPSGraph cache without bound (it is LRU-capped)."""
    import numpy as np
    from tessera import runtime as _R
    from tessera.runtime import launch
    art = _front_door_gpu(_batched_module_dt(2, 4, 8, 16, "fp16", "f16"))
    a = np.ones((2, 4, 8), np.float16); b = np.ones((2, 8, 16), np.float16)
    size_fn = getattr(_R, "_apple_gpu_mpsgraph_cache_size", None)
    for _ in range(40):
        r = launch(art, [a, b])
        assert r["ok"]
    if size_fn is not None:
        # Same shape/dtype repeated → cache holds a bounded number of graphs.
        assert size_fn() < 64


# ── Sprint 8 review (P2): exact executability for value artifacts ────────────

def _inject_value_ir(target, value_ir):
    """Compile a trivial module for `target`, then replace its target IR with
    `value_ir` and return the resulting runtime metadata (exercises the front
    door's value-call classifier + exactness logic)."""
    import dataclasses
    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.driver import LoweringArtifact, stable_hash
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType,
    )
    from tessera.compiler.native_artifact import NativeEntryPoint, NativeImageArtifact
    t = IRType("tensor<3x3xf32>", ("3", "3"), "fp32")
    fn = GraphIRFunction(
        name="f", args=[IRArg("a", t)], result_types=[t],
        body=[IROp(result="c", op_name="tessera.cholesky", operands=["%a"],
                   operand_types=["tensor<3x3xf32>"], result_type="tensor<3x3xf32>")],
        return_values=["%c"])
    res = canonical_compile(GraphIRModule(functions=[fn]), target=target)
    # The classifier needs native-image provenance, but must not require a
    # host Apple runtime merely to inspect synthetic Value Target IR.  Build a
    # minimal contract-valid carrier rather than borrowing a device package.
    image = NativeImageArtifact(
        target=target,
        architecture=f"{target}-unit-test",
        pipeline_name=res.bundle.request.pipeline_name,
        compiler_fingerprint="unit-test",
        toolchain_fingerprint="unit-test",
        target_ir_digest=stable_hash(value_ir),
        binary_format="shared_object",
        payload=b"unit-test",
        entry_points=(NativeEntryPoint("unit_test_entry", "unit.test.v1"),),
        compile_state="prepackaged",
    )
    bundle = dataclasses.replace(
        res.bundle,
        target_ir=LoweringArtifact("target", value_ir),
        native_image=image,
        # Synthetic IR has no corresponding descriptor image.  Dropping the
        # old descriptor keeps this classifier fixture provenance-correct.
        launch_descriptor=None,
    )
    return dataclasses.replace(res, bundle=bundle).to_runtime_artifact().metadata


def test_multi_op_cpu_value_program_is_not_marked_executable():
    """A 2-call CPU value program is NOT executable=True — the executor accepts
    exactly one call, so marking it executable would overclaim (it would then
    fail as invalid_artifact at launch). Exact classifier, P2."""
    two = (
        "module {\n  func.func @f(%a: tensor<3x3xf32>) -> tensor<3x3xf32> {\n"
        '    %0 = tessera_apple.cpu.call %a {op_kind = "cholesky", '
        'symbol = "tessera_apple_cpu_cholesky_f32", status = "executable"} '
        ": (tensor<3x3xf32>) -> tensor<3x3xf32>\n"
        '    %1 = tessera_apple.cpu.call %0 {op_kind = "cholesky", '
        'symbol = "tessera_apple_cpu_cholesky_f32", status = "executable"} '
        ": (tensor<3x3xf32>) -> tensor<3x3xf32>\n"
        "    return %1 : tensor<3x3xf32>\n  }\n}\n")
    meta = _inject_value_ir("apple_cpu", two)
    assert meta["apple_target_ir_kind"] == "value_target_ir"
    assert len(meta.get("apple_value_calls") or []) == 2
    assert meta.get("executable") is not True  # not overclaimed


def test_single_supported_cpu_value_program_is_executable():
    """Sanity: the single-call supported case stays executable=True (the exact
    classifier must not regress the real path)."""
    one = (
        "module {\n  func.func @f(%a: tensor<3x3xf32>) -> tensor<3x3xf32> {\n"
        '    %0 = tessera_apple.cpu.call %a {op_kind = "cholesky", '
        'symbol = "tessera_apple_cpu_cholesky_f32", status = "executable"} '
        ": (tensor<3x3xf32>) -> tensor<3x3xf32>\n"
        "    return %0 : tensor<3x3xf32>\n  }\n}\n")
    meta = _inject_value_ir("apple_cpu", one)
    assert meta["executable"] is True


def test_off_allowlist_symbol_is_not_marked_executable():
    """A single value call naming an unknown symbol is NOT executable=True even
    with status 'executable' — executability requires the runtime allowlist."""
    bogus = (
        "module {\n  func.func @f(%a: tensor<3x3xf32>) -> tensor<3x3xf32> {\n"
        '    %0 = tessera_apple.cpu.call %a {op_kind = "mystery", '
        'symbol = "tessera_apple_cpu_not_a_real_symbol", status = "executable"} '
        ": (tensor<3x3xf32>) -> tensor<3x3xf32>\n"
        "    return %0 : tensor<3x3xf32>\n  }\n}\n")
    meta = _inject_value_ir("apple_cpu", bogus)
    assert meta.get("executable") is not True


# ── Sprint 9: registered Tile IR — no --allow-unregistered-dialect ───────────

def test_apple_value_lowering_uses_no_unregistered_dialect_flag():
    """Guard (Sprint 9): the Apple value lane runs against the *registered* Tile
    IR dialect — it must never pass `--allow-unregistered-dialect`. Fails if the
    flag is reintroduced in the driver, this test's `_run`, or the value-pipeline
    lit fixtures."""
    import pathlib
    from tessera.compiler import driver
    # (1) Driver's value-lowering subprocess must not use the flag.
    src = pathlib.Path(driver.__file__).read_text()
    # Isolate the `_lower_apple_value_target_ir` body.
    start = src.index("def _lower_apple_value_target_ir")
    end = src.index("\ndef ", start + 1)
    body = src[start:end]
    assert "subprocess.run" in body
    # Match the quoted CLI *argument* form (not a backtick-quoted comment).
    assert '"--allow-unregistered-dialect"' not in body, (
        "the Apple value lane must run against the registered Tile dialect")
    # (2) This module's `_run` (used by every lit-style value test) must not use it.
    this = pathlib.Path(__file__).read_text()
    run_start = this.index("def _run(")
    run_end = this.index("\n\n", run_start)
    assert '"--allow-unregistered-dialect"' not in this[run_start:run_end]
    # (3) The value-pipeline (`-full`) lit fixtures must not use it.
    fixtures = (REPO_ROOT / "tests" / "tessera-ir" / "phase8")
    for mlir in fixtures.glob("apple_*value*.mlir"):
        text = mlir.read_text()
        for line in text.splitlines():
            if "RUN:" in line and "-full" in line:
                assert "%tessera_strict_opt" in line, (
                    f"{mlir.name} value RUN line must use the strict "
                    "tessera-opt substitution")
                assert "--allow-unregistered-dialect" not in line, (
                    f"{mlir.name} value RUN line still uses the flag")


@_requires_apple_backend
def test_value_pipeline_runs_without_unregistered_flag_positive():
    """Positive proof: the value `-full` pipeline lowers a matmul to a cpu.call
    with NO --allow-unregistered-dialect — i.e. tile.matmul is a *registered*
    op. (If the Tile dialect weren't registered, tessera-opt would error here.)"""
    body = ('func.func @f(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) '
            '-> tensor<4x16xf32> {\n'
            '  %0 = tessera.matmul %a, %b : '
            '(tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>\n'
            '  return %0 : tensor<4x16xf32>\n}')
    import subprocess
    proc = subprocess.run([_OPT, "-tessera-lower-to-apple_cpu-full", "-"],
                          input=body, capture_output=True, text=True, timeout=60)
    skip_if_apple_pipeline_unregistered(proc, _OPT)
    assert proc.returncode == 0, proc.stderr
    assert "tessera_apple.cpu.call" in proc.stdout
    assert "tile.matmul" not in proc.stdout  # consumed, not leaked


def test_registered_tile_matmul_verifier_rejects_bad_shape():
    """The registered tile.matmul carries a real verifier: a shape-inconsistent
    tile.matmul (fed directly, no --allow-unregistered-dialect) is rejected."""
    import subprocess
    # tile.matmul with a wrong result row dim — verifier must fire.
    body = ('func.func @f(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) '
            '-> tensor<5x16xf32> {\n'
            '  %0 = tile.matmul %a, %b : '
            '(tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<5x16xf32>\n'
            '  return %0 : tensor<5x16xf32>\n}')
    # Plain `tessera-opt -` parses + verifies; no --allow-unregistered-dialect.
    proc = subprocess.run([_OPT, "-"],
                          input=body, capture_output=True, text=True, timeout=60)
    skip_if_apple_pipeline_unregistered(proc, _OPT)
    assert proc.returncode != 0
    assert "result row dimension must equal lhs M" in proc.stderr


@_requires_apple_backend
def test_value_pipeline_rejects_opaque_tile_ops_even_without_unregistered_flag():
    """Sprint 11: no `--allow-unregistered-dialect` is necessary but not
    sufficient because TileDialect still permits unknown artifact-lane ops. The
    Apple value pipeline must reject opaque tile.* ops explicitly."""
    import subprocess
    body = ('func.func @f(%a: tensor<4x4xf32>) -> tensor<4x4xf32> {\n'
            '  %0 = "tile.fake_value_op"(%a) : '
            '(tensor<4x4xf32>) -> tensor<4x4xf32>\n'
            '  return %0 : tensor<4x4xf32>\n}')
    proc = subprocess.run([_OPT, "-tessera-lower-to-apple_gpu-full", "-"],
                          input=body, capture_output=True, text=True,
                          timeout=60)
    skip_if_apple_pipeline_unregistered(proc, _OPT)
    assert proc.returncode != 0
    assert "unregistered op 'tile.fake_value_op'" in proc.stderr


@_requires_apple_backend
def test_apple_value_tile_verifier_is_standalone_pass():
    """Stage 12: the value Tile verifier must be directly testable, not only
    reachable as an implementation detail inside the Apple -full pipelines."""
    import subprocess

    help_proc = subprocess.run([_OPT, "--help"], capture_output=True, text=True,
                               timeout=30)
    skip_if_apple_pipeline_unregistered(help_proc, _OPT)
    assert help_proc.returncode == 0
    assert "tessera-verify-apple-value-tile-ir" in help_proc.stdout

    body = ('func.func @f(%a: tensor<4x4xf32>) -> tensor<4x4xf32> {\n'
            '  %0 = "tile.fake_value_op"(%a) : '
            '(tensor<4x4xf32>) -> tensor<4x4xf32>\n'
            '  return %0 : tensor<4x4xf32>\n}')
    proc = subprocess.run([_OPT, "-tessera-verify-apple-value-tile-ir", "-"],
                          input=body, capture_output=True, text=True,
                          timeout=60)
    skip_if_apple_pipeline_unregistered(proc, _OPT)
    assert proc.returncode != 0
    assert "unregistered op 'tile.fake_value_op'" in proc.stderr


def test_native_sparse_value_call_attrs_extract_as_ints_and_bool():
    from tessera.compiler.driver import extract_apple_value_calls
    ir = '''
func.func @f(%q: tensor<1x2x8x4xf32>, %k: tensor<1x2x8x4xf32>,
             %v: tensor<1x2x8x4xf32>, %g: tensor<1x2x8x2xf32>)
    -> tensor<1x2x8x4xf32> {
  %0 = tessera_apple.gpu.kernel_call %q, %k, %v, %g {
    op_kind = "native_sparse_attn_fused",
    symbol = "tessera_apple_gpu_native_sparse_attn_f32",
    status = "executable",
    window_size = 4,
    block_size = 4,
    top_k = 1,
    causal = true
  } : (tensor<1x2x8x4xf32>, tensor<1x2x8x4xf32>, tensor<1x2x8x4xf32>,
       tensor<1x2x8x2xf32>) -> tensor<1x2x8x4xf32>
  return %0 : tensor<1x2x8x4xf32>
}'''
    call = extract_apple_value_calls(ir)[0]
    assert call["op_kind"] == "native_sparse_attn_fused"
    assert call["window_size"] == 4
    assert call["block_size"] == 4
    assert call["top_k"] == 1
    assert call["causal"] is True


def test_native_sparse_value_metadata_needs_active_runtime_probe(monkeypatch):
    """A native-sparse value call on the symbol allowlist is not enough to mark
    the artifact executable; the real Metal executor probe must also succeed."""
    from tessera import runtime

    monkeypatch.setattr(runtime, "_apple_gpu_native_sparse_attn_f32",
                        lambda: None)
    ir = '''
func.func @f(%q: tensor<1x2x8x4xf32>, %k: tensor<1x2x8x4xf32>,
             %v: tensor<1x2x8x4xf32>, %g: tensor<1x2x8x2xf32>)
    -> tensor<1x2x8x4xf32> {
  %0 = tessera_apple.gpu.kernel_call %q, %k, %v, %g {
    op_kind = "native_sparse_attn_fused",
    symbol = "tessera_apple_gpu_native_sparse_attn_f32",
    status = "executable",
    window_size = 4,
    block_size = 4,
    top_k = 1,
    causal = true
  } : (tensor<1x2x8x4xf32>, tensor<1x2x8x4xf32>, tensor<1x2x8x4xf32>,
       tensor<1x2x8x2xf32>) -> tensor<1x2x8x4xf32>
  return %0 : tensor<1x2x8x4xf32>
}'''
    meta = _inject_value_ir("apple_gpu", ir)
    assert meta["apple_target_ir_kind"] == "value_target_ir"
    assert meta["apple_value_calls"][0]["symbol"] == (
        "tessera_apple_gpu_native_sparse_attn_f32")
    assert meta.get("executable") is not True


def test_gpu_value_native_sparse_non_darwin_stub_is_not_executable(monkeypatch):
    """The non-Darwin C++ stub exports the native-sparse symbol but zero-fills;
    the value executor must reject it instead of fabricating success."""
    import sys
    import numpy as np
    import pytest
    from tessera import runtime

    monkeypatch.setattr(sys, "platform", "linux")
    artifact = runtime.RuntimeArtifact(metadata={
        "target": "apple_gpu",
        "compiler_path": "apple_value_target_ir",
        "apple_target_ir_kind": "value_target_ir",
        "executable": True,
        "apple_value_calls": [{
            "op": "tessera_apple.gpu.kernel_call",
            "op_kind": "native_sparse_attn_fused",
            "symbol": "tessera_apple_gpu_native_sparse_attn_f32",
            "status": "executable",
            "window_size": 4,
            "block_size": 4,
            "top_k": 1,
            "causal": True,
        }],
    })
    q = np.zeros((1, 2, 8, 4), dtype=np.float32)
    gate = np.zeros((1, 2, 8, 2), dtype=np.float32)
    res = runtime.launch(artifact, [q, q, q, gate])
    assert res["ok"] is False
    assert res["runtime_status"] == "invalid_artifact"
    assert "non-Darwin stub is not executable" in res["reason"]


def test_value_mode_unresolved_dtype_records_named_semantic_key_error():
    """Decision #21a at the parser boundary: an argument with no element type
    is refused BEFORE tessera-opt with a named GRAPH_IR_UNRESOLVED_ELEMENT_TYPE
    reason -- not the parser's symptom -- and the artifact route is kept."""
    from tessera.compiler.canonical_compile import canonical_compile
    from tessera.compiler.graph_ir import (
        GraphIRFunction, GraphIRModule, IRArg, IROp, IRType, tensor_ir_type,
    )
    sym = tensor_ir_type(("?", "?"), None)            # tensor<?x?x?>
    t = IRType("tensor<8x8xf32>", ("8", "8"), "fp32")
    fn = GraphIRFunction(
        name="f", args=[IRArg("a", sym)], result_types=[t],
        body=[IROp(result="c", op_name="tessera.cholesky", operands=["%a"],
                   operand_types=[str(sym)], result_type="tensor<8x8xf32>")],
        return_values=["%c"],
    )
    art = canonical_compile(GraphIRModule(functions=[fn]), target="apple_cpu",
                            options={"apple_target_ir_mode": "value"}).to_runtime_artifact()
    assert art.metadata.get("compiler_path") != "apple_value_target_ir"
    err = art.metadata.get("apple_value_target_ir_error")
    assert err and "GRAPH_IR_UNRESOLVED_ELEMENT_TYPE" in err and "%a" in err
    assert "expected 'x'" not in err   # the parser's symptom is no longer the reason
