"""Compiler driver contracts and instrumentation for Tessera frontend lowering.

The driver is the narrow boundary between Python frontend lowering and backend
artifact/codegen paths.  It intentionally records what happened at each layer so
tests and examples can distinguish executable CPU lowering from target-only
artifacts and explicit fallback paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

#: Backend keys that steer only the templated fallback packagers. The compiled
#: Graph->Schedule->Tile->Target route picks its own physical schedule, so a
#: request carried in one of these cannot be honoured there.
_FALLBACK_ONLY_SCHEDULE_KEYS: dict[str, tuple[str, ...]] = {
    "nvidia_sm120": ("nvidia_schedule",),
}


def _warn_schedule_key_not_honored(target_kind: str, options) -> None:
    """Say so when a schedule key cannot apply, instead of dropping it.

    Decision #21a: a *performance* key may fall back, but never silently. The
    compiled route is authoritative whenever ``tessera-opt`` is available --
    that is the whole point of the MLIR foundation -- so `nvidia_schedule`
    steers only the templated packager used in its absence. Silently ignoring
    it produced four sm_120 tests that requested "shared" and then asserted the
    fallback packager's artifacts, which read as a staging defect for weeks.

    ``auto`` is not reported: it means "you choose", which is exactly what the
    compiled route does.
    """
    for key in _FALLBACK_ONLY_SCHEDULE_KEYS.get(target_kind, ()):
        requested = (options or {}).get(key)
        if requested is None or str(requested) == "auto":
            continue
        warnings.warn(
            f"SCHEDULE_KEY_NOT_HONORED_ON_COMPILED_ROUTE: {key}={requested!r} was "
            f"supplied, but this module compiled through the MLIR scheduled "
            f"route, which selects its own physical schedule. The key steers "
            f"only the templated fallback packager used when tessera-opt is "
            f"unavailable. Drop it or pass \"auto\".",
            RuntimeWarning,
            stacklevel=3,
        )
from typing import Any, Mapping

from .graph_ir import GraphIRModule, GraphIRVerificationError, unresolved_element_type_diagnostics
from .capabilities import CAPABILITY_REGISTRY_VERSION, supports_op
from .matmul_pipeline import (
    CPUPlan,
    JitDiagnostic,
    LoweringArtifact,
    build_cpu_plan,
    explain_cpu_plan,
    normalize_target_kind,
)
from .pipeline_registry import current_driver_pipeline_map, target_pipeline_lookup
from .native_artifact import LaunchDescriptor, NativeImageArtifact


COMPILER_TRACE_SCHEMA_VERSION = "tessera.compiler.trace.v1"

PIPELINE_BY_TARGET = current_driver_pipeline_map()


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CompileRequest:
    source_origin: str
    function_name: str
    graph_ir: str
    target: str = "cpu"
    pipeline_name: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)
    example_id: str | None = None

    def __post_init__(self) -> None:
        target = normalize_target_kind(self.target)
        object.__setattr__(self, "target", target)
        if not self.pipeline_name:
            object.__setattr__(self, "pipeline_name", PIPELINE_BY_TARGET.get(target, "tessera-target-artifact"))

    @property
    def graph_hash(self) -> str:
        return stable_hash(self.graph_ir)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_origin": self.source_origin,
            "function_name": self.function_name,
            "graph_ir_hash": self.graph_hash,
            "target": self.target,
            "pipeline_name": self.pipeline_name,
            "options": dict(self.options),
            "example_id": self.example_id,
        }


@dataclass(frozen=True)
class CompileTraceEvent:
    pass_name: str
    target: str
    input_hash: str
    output_hash: str
    elapsed_ms: float
    status: str
    diagnostic_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": COMPILER_TRACE_SCHEMA_VERSION,
            "pass_name": self.pass_name,
            "target": self.target,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "elapsed_ms": self.elapsed_ms,
            "status": self.status,
            "diagnostic_count": self.diagnostic_count,
            "metadata": dict(self.metadata),
        }

    def to_chrome_trace_event(self, *, pid: int = 1, tid: int = 0) -> dict[str, Any]:
        return {
            "name": self.pass_name,
            "cat": "tessera.compiler",
            "ph": "X",
            "pid": pid,
            "tid": tid,
            "ts": 0,
            "dur": self.elapsed_ms * 1000.0,
            "args": self.to_dict(),
        }


@dataclass(frozen=True)
class ToolInvocation:
    tool: str
    pipeline_name: str
    available: bool
    status: str
    elapsed_ms: float = 0.0
    stdout_hash: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "pipeline_name": self.pipeline_name,
            "available": self.available,
            "status": self.status,
            "elapsed_ms": self.elapsed_ms,
            "stdout_hash": self.stdout_hash,
            "stderr": self.stderr,
        }


@dataclass(frozen=True)
class CompileArtifactBundle:
    request: CompileRequest
    graph: LoweringArtifact
    schedule: LoweringArtifact | None = None
    tile: LoweringArtifact | None = None
    target_ir: LoweringArtifact | None = None
    backend: LoweringArtifact | None = None
    executable: bool = False
    runtime_status: str = "unsupported"
    execution_mode: str = "artifact_only"
    execution_kind: str = "artifact_only"
    diagnostics: tuple[JitDiagnostic, ...] = ()
    trace_events: tuple[CompileTraceEvent, ...] = ()
    tool_invocations: tuple[ToolInvocation, ...] = ()
    cpu_plan: CPUPlan | None = None
    # Sprint 4 (S4): when value mode was requested but the `-full` lowering
    # failed, the reason is recorded here and surfaced as
    # `apple_value_target_ir_error` — the front door keeps the artifact IR but
    # the failure is observable, not silent.
    value_mode_error: str | None = None
    # E2E-SPINE-2: backend packaging attaches compiler-produced native bytes
    # and, once ABI lowering is complete, the descriptor that launches them.
    # Both fields remain empty for today's artifact-only and legacy routes.
    native_image: NativeImageArtifact | None = None
    launch_descriptor: LaunchDescriptor | None = None

    def __post_init__(self) -> None:
        if self.launch_descriptor is not None and self.native_image is None:
            raise ValueError("a launch descriptor requires a native image")
        if self.native_image is None:
            return
        if self.native_image.target != self.request.target:
            raise ValueError("native image target does not match compile request")
        if self.native_image.pipeline_name != self.request.pipeline_name:
            resolution = target_pipeline_lookup(self.request.target)
            declared_producer = (
                resolution.declared_pipeline
                if resolution is not None and self.request.pipeline_name == resolution.current_driver_pipeline
                else None
            )
            if self.native_image.pipeline_name != declared_producer:
                raise ValueError("native image pipeline does not match compile request")
        if self.target_ir is None:
            raise ValueError("a native image requires compiler Target IR")
        if self.native_image.target_ir_digest != stable_hash(self.target_ir.text):
            raise ValueError("native image was not produced from this bundle's Target IR")
        if self.launch_descriptor is not None:
            self.launch_descriptor.validate_image(self.native_image)

    def artifact(self, level: str) -> LoweringArtifact | None:
        if level == "graph":
            return self.graph
        if level == "schedule":
            return self.schedule
        if level == "tile":
            return self.tile
        if level == "target":
            return self.target_ir
        if level == "backend":
            return self.backend
        return None

    def lowering_artifacts(self) -> tuple[LoweringArtifact, ...]:
        return tuple(
            artifact
            for artifact in (self.graph, self.schedule, self.tile, self.target_ir, self.backend)
            if artifact is not None
        )

    @property
    def artifact_hashes(self) -> dict[str, str]:
        return {artifact.level: artifact.output_digest for artifact in self.lowering_artifacts()}

    @property
    def lineage_complete(self) -> bool:
        """Whether every emitted stage names the artifact it actually consumed.

        This is intentionally stricter than ``spine_stages``.  A package that
        replaces a shared Tile artifact with one rebuilt from Graph IR keeps
        all of its stages, but the non-adjacent input digest makes this false.
        """
        artifacts = self.lowering_artifacts()
        if not artifacts or not all(item.has_declared_lineage for item in artifacts):
            return False
        if [artifact.level for artifact in artifacts[:4]] != [
            "graph",
            "schedule",
            "tile",
            "target",
        ]:
            return False
        if artifacts[0].level != "graph" or artifacts[0].input_digest is not None:
            return False
        for previous, current in zip(artifacts, artifacts[1:]):
            if current.input_digest != previous.output_digest:
                return False
        if self.native_image is not None:
            if self.target_ir is None or self.native_image.target_ir_digest != self.target_ir.output_digest:
                return False
        if self.launch_descriptor is not None:
            if self.native_image is None or self.launch_descriptor.image_digest != self.native_image.image_digest:
                return False
        return True

    @property
    def artifact_lineage(self) -> tuple[dict[str, str | None], ...]:
        return tuple(
            {
                "level": artifact.level,
                "producer": artifact.producer,
                "input_digest": artifact.input_digest,
                "output_digest": artifact.output_digest,
                "representation": artifact.representation,
                "contract_version": artifact.contract_version,
            }
            for artifact in self.lowering_artifacts()
        )

    def diagnostics_text(self) -> tuple[str, ...]:
        return tuple(d.format() for d in self.diagnostics)

    @property
    def orchestration_state(self) -> str:
        """Highest compiler-spine state reached without inferring execution."""
        if self.launch_descriptor is not None:
            return "launchable"
        if self.native_image is not None:
            return "packaged"
        if self.target_ir is not None:
            return "compileable"
        return "artifact_only"

    def spine_stages(self) -> tuple[dict[str, Any], ...]:
        """Deterministic stage ledger for canonical orchestration consumers."""
        stages: list[dict[str, Any]] = []
        for name, artifact in (
            ("graph", self.graph),
            ("schedule", self.schedule),
            ("tile", self.tile),
            ("target", self.target_ir),
            ("backend", self.backend),
        ):
            stages.append(
                {
                    "stage": name,
                    "status": "complete" if artifact is not None else "not_produced",
                    "digest": artifact.output_digest if artifact is not None else None,
                    "producer": artifact.producer if artifact is not None else None,
                    "input_digest": artifact.input_digest if artifact is not None else None,
                    "representation": artifact.representation if artifact is not None else None,
                    "contract_version": artifact.contract_version if artifact is not None else None,
                }
            )
        stages.extend(
            (
                {
                    "stage": "native_image",
                    "status": "complete" if self.native_image is not None else "not_produced",
                    "digest": self.native_image.image_digest if self.native_image is not None else None,
                },
                {
                    "stage": "launch_descriptor",
                    "status": "complete" if self.launch_descriptor is not None else "not_produced",
                    "digest": (
                        self.launch_descriptor.descriptor_digest if self.launch_descriptor is not None else None
                    ),
                },
            )
        )
        return tuple(stages)

    def trace_json(self) -> str:
        return json.dumps([event.to_dict() for event in self.trace_events], sort_keys=True)

    def chrome_trace_json(self) -> str:
        return json.dumps(
            {"traceEvents": [event.to_chrome_trace_event(tid=i) for i, event in enumerate(self.trace_events)]},
            sort_keys=True,
        )

    def to_metadata(self) -> dict[str, Any]:
        artifact_hashes = self.artifact_hashes
        profiling: dict[str, Any] = {
            "schema": COMPILER_TRACE_SCHEMA_VERSION,
            "op": self.request.function_name,
            "target": self.request.target,
            "graph_hash": self.request.graph_hash,
            "schedule_hash": artifact_hashes.get("schedule"),
            "tile_hash": artifact_hashes.get("tile"),
            "target_hash": artifact_hashes.get("target"),
            "runtime_status": self.runtime_status,
            "execution_mode": self.execution_mode,
            "execution_kind": self.execution_kind,
            "capability_version": CAPABILITY_REGISTRY_VERSION,
        }
        if self.cpu_plan is not None:
            profiling["selected_schedule"] = self.cpu_plan.selected_schedule
        extra: dict[str, Any] = {}
        if self.value_mode_error is not None:
            extra["apple_value_target_ir_error"] = self.value_mode_error
        return {
            **extra,
            "target": self.request.target,
            "function_name": self.request.function_name,
            "source_origin": self.request.source_origin,
            "pipeline_name": self.request.pipeline_name,
            "example_id": self.request.example_id,
            "options": dict(self.request.options),
            "artifact_hashes": artifact_hashes,
            "profiling": profiling,
            "executable": self.executable,
            "runtime_status": self.runtime_status,
            "execution_mode": self.execution_mode,
            "execution_kind": self.execution_kind,
            "capability_version": CAPABILITY_REGISTRY_VERSION,
            "capability_reason": _capability_reason(self),
            "selected_schedule": self.cpu_plan.selected_schedule if self.cpu_plan is not None else None,
            "diagnostics": list(self.diagnostics_text()),
            "trace": [event.to_dict() for event in self.trace_events],
            "tool_invocations": [invocation.to_dict() for invocation in self.tool_invocations],
            "orchestration_state": self.orchestration_state,
            "spine_stages": list(self.spine_stages()),
            "artifact_lineage": list(self.artifact_lineage),
            "lineage_complete": self.lineage_complete,
            "native_image_digest": (self.native_image.image_digest if self.native_image is not None else None),
            "launch_descriptor_digest": (
                self.launch_descriptor.descriptor_digest if self.launch_descriptor is not None else None
            ),
        }


def _package_artifacts(
    graph: LoweringArtifact,
    target_kind: str,
    tile_text: str,
    target_text: str,
    backend_text: str,
) -> tuple[LoweringArtifact, LoweringArtifact, LoweringArtifact]:
    """Record the retained Graph-owned package fork without disguising it.

    Current native package APIs consume ``GraphIRModule`` directly.  Their Tile
    artifact therefore names Graph as its input, which intentionally breaks
    adjacency when the shared Schedule artifact is also present.  E2E-REAL-3
    will change this helper's input to the canonical Tile artifact when each
    backend API actually consumes it.
    """
    tile = LoweringArtifact(
        "tile",
        tile_text,
        producer=f"{target_kind}.package_native.tile",
        input_digest=graph.output_digest,
        representation="mlir",
    )
    target = LoweringArtifact(
        "target",
        target_text,
        producer=f"{target_kind}.package_native.target",
        input_digest=tile.output_digest,
        representation="target_ir",
    )
    backend = LoweringArtifact(
        "backend",
        backend_text,
        producer=f"{target_kind}.package_native.backend",
        input_digest=target.output_digest,
        representation="target_ir",
    )
    return tile, target, backend


def _apple_scheduled_boundary_available() -> bool:
    """Whether Apple may enter the shared scheduled Graph->Schedule->Tile lane.

    The shared artifact is produced by running production ``tessera-opt``, so
    without that tool there is nothing to consume.  A runtime-only install is
    the common Apple case, and its descriptor route is independently proven —
    so the honest behavior is to fall back to that route rather than fail the
    compile.  Callers must consult this before treating a `supports_scheduled_*`
    answer as a decision.
    """
    from .scheduled_matmul import find_tessera_opt

    return find_tessera_opt() is not None


def _scheduled_package_artifacts(
    graph: LoweringArtifact,
    schedule_text: str,
    tile_text: str,
    target_kind: str,
    target_text: str,
    backend_text: str,
) -> tuple[LoweringArtifact, LoweringArtifact, LoweringArtifact, LoweringArtifact]:
    """Record one adjacent production Graph -> Schedule -> Tile package spine."""

    schedule = LoweringArtifact(
        "schedule",
        schedule_text,
        producer="tessera-opt.tessera-graph-to-schedule",
        input_digest=graph.output_digest,
        representation="mlir",
    )
    tile = LoweringArtifact(
        "tile",
        tile_text,
        producer="tessera-opt.tessera-schedule-to-tile",
        input_digest=schedule.output_digest,
        representation="mlir",
    )
    target = LoweringArtifact(
        "target",
        target_text,
        producer=f"{target_kind}.package_scheduled.target",
        input_digest=tile.output_digest,
        representation="target_ir",
    )
    backend = LoweringArtifact(
        "backend",
        backend_text,
        producer=f"{target_kind}.package_scheduled.backend",
        input_digest=target.output_digest,
        representation="target_ir",
    )
    return schedule, tile, target, backend


def compile_graph_module(
    module: GraphIRModule,
    *,
    source_origin: str,
    target: object = "cpu",
    cpu_tile: tuple[int, int, int] = (128, 128, 64),
    options: Mapping[str, Any] | None = None,
    example_id: str | None = None,
    enable_tool_validation: bool = False,
) -> CompileArtifactBundle:
    """Lower ``module`` toward ``target`` and package the stage artifacts.

    ``enable_tool_validation=True`` is a strict, opt-in gate: the recorded
    Graph IR artifact is parsed and verified by ``tessera-opt`` with no
    pipeline and no ``--allow-unregistered-dialect``, and any failure -- an
    unparseable render, a verifier rejection, or no runnable ``tessera-opt``
    -- raises :class:`GraphIRToolValidationError`. It used to default on,
    run a lowering pipeline over a render the parser cannot read, record
    ``status="failed"``, and let nothing read the record.
    """
    target_kind = normalize_target_kind(target)
    resolved_options = dict(options or {})
    if target_kind in ("apple_cpu", "apple_gpu"):
        apple_target_ir_mode = _resolve_apple_target_ir_mode(resolved_options)
        if apple_target_ir_mode == "value" and resolved_options.get("package_native") is True:
            raise ValueError(
                "apple_target_ir_mode='value' conflicts with package_native=True; "
                "use the canonical descriptor route or the explicit value route"
            )
    else:
        apple_target_ir_mode = "artifact"
    x86_level = resolved_options.get("x86_level")
    if x86_level is not None and (
            target_kind != "x86" or not resolved_options.get("package_native", False)):
        raise ValueError(
            "x86_level applies only to target='x86' with native packaging "
            f"(target={target_kind!r}, package_native={resolved_options.get('package_native', False)!r})")
    options = resolved_options
    # Decision #19 — auto-emit fusion descriptors. Before the Graph IR is
    # rendered, stamp `tessera.fusion.intent` on each recognized fusion chain's
    # terminal op so the Apple Target IR fusion passes *consume* the compiler's
    # intent (the fused call is tagged source="descriptor") instead of
    # re-discovering the chain. Apple-gated (the only Target IR consumer today);
    # the descriptor is backend-agnostic, so this extends to other backends when
    # their Target IR consumes it. Lazy import avoids the canonical_compile ↔
    # driver cycle.
    if target_kind in ("apple_gpu", "apple_cpu"):
        from .canonical_compile import stamp_fusion_intents

        stamp_fusion_intents(module)
    # Capability legality belongs to the requested compilation target.  The
    # Graph IR verifier defaults to CPU for standalone callers, so the driver
    # must carry its normalized target through this pre-lowering verification.
    graph_text = module.to_mlir(target=target_kind)
    default_graph_text = graph_text
    scheduled_matmul_artifact = None
    scheduled_kernel_artifact = None
    scheduled_attention_artifact = None
    scheduled_depth_attention_artifact = None
    scheduled_checkpoint_artifact = None
    scheduled_paged_kv_artifact = None
    from .scheduled_paged_kv import ScheduledPagedKVArtifact, supports_scheduled_paged_kv
    from .scheduled_moe_dispatch import ScheduledMoeDispatchArtifact, supports_scheduled_moe_dispatch
    scheduled_rocm_movement_artifact: ScheduledPagedKVArtifact | ScheduledMoeDispatchArtifact | None = None
    scheduled_rocm_movement_kind = None
    scheduled_math_recipe = None
    scheduled_block_quant_recipe = None
    scheduled_parent_view_recipe = None
    scheduled_typed_scaled_program = None
    scheduled_checkpoint_storage_module = None
    if bool(options.get("package_native", False)) and target_kind in {
        "x86",
        "rocm_gfx1151",
        "rocm_gfx1201",
        "nvidia_sm120",
    }:
        from . import scheduled_matmul

        from . import scheduled_depth_attention

        from . import nvidia_native, rocm_native
        checkpoint_contract = None
        paged_contract = None
        if target_kind == "nvidia_sm120":
            checkpoint_contract = nvidia_native._attention_lse_contract(module) or nvidia_native._attention_backward_lse_contract(module)
            paged_contract = nvidia_native._paged_kv_contract(module)
        from .rocm_nvfp4_ingest_native import (
            supports_nvfp4_ingest,project_nvfp4_ingest_graph)
        from .rocm_nvfp4_expand_native import (
            supports_nvfp4_expansion,project_nvfp4_expansion_graph)
        from .rocm_mxfp4_storage_native import supports_mxfp4_storage,project_mxfp4_storage_graph
        from .rocm_math_native import supports_math, lower_math_graph
        from .rocm_typed_scaled_native import supports_typed_scaled, lower_typed_scaled
        from .rocm_parent_view_native import supports_parent_view, lower_parent_view_graph
        from .rocm_block_quant_native import supports_block_quant, lower_block_quant_graph
        if target_kind == "rocm_gfx1201" and supports_block_quant(module):
            scheduled_block_quant_recipe = lower_block_quant_graph(module, target_kind)
            graph_text = scheduled_block_quant_recipe.graph_ir
        elif target_kind == "rocm_gfx1201" and supports_parent_view(module):
            scheduled_parent_view_recipe = lower_parent_view_graph(module, target_kind)
            graph_text = scheduled_parent_view_recipe.graph_ir
        elif target_kind == "rocm_gfx1201" and supports_typed_scaled(module):
            scheduled_typed_scaled_program = lower_typed_scaled(module)
            graph_text = scheduled_typed_scaled_program.graph_ir
        elif target_kind in {"rocm_gfx1151", "rocm_gfx1201"} and supports_math(module):
            scheduled_math_recipe = lower_math_graph(module, target_kind)
            graph_text = scheduled_math_recipe.graph_ir
        elif target_kind=="rocm_gfx1201" and supports_nvfp4_expansion(module):
            scheduled_checkpoint_storage_module=project_nvfp4_expansion_graph(module)
            graph_text=scheduled_checkpoint_storage_module.to_mlir(target=target_kind,canonical=True)
        elif target_kind=="rocm_gfx1201" and (supports_nvfp4_ingest(module) or supports_mxfp4_storage(module)):
            projector=project_nvfp4_ingest_graph if supports_nvfp4_ingest(module) else project_mxfp4_storage_graph
            scheduled_checkpoint_storage_module=projector(module)
            graph_text=scheduled_checkpoint_storage_module.to_mlir(target=target_kind,canonical=True)
        elif supports_scheduled_paged_kv(module, target=target_kind):
            from .scheduled_paged_kv import lower_scheduled_paged_kv_graph
            scheduled_rocm_movement_kind = "paged_kv"
            scheduled_rocm_movement_artifact = lower_scheduled_paged_kv_graph(module, target=target_kind)
            graph_text = scheduled_rocm_movement_artifact.graph_ir
        elif supports_scheduled_moe_dispatch(module, target=target_kind):
            from .scheduled_moe_dispatch import lower_scheduled_moe_dispatch
            scheduled_rocm_movement_kind = "moe_dispatch"
            scheduled_rocm_movement_artifact = lower_scheduled_moe_dispatch(module, target=target_kind)
            graph_text = scheduled_rocm_movement_artifact.graph_ir
        elif checkpoint_contract is not None:
            from .scheduled_checkpoint import lower_checkpoint_graph
            scheduled_checkpoint_artifact = lower_checkpoint_graph(
                module, backward=nvidia_native.supports_attention_backward_lse(module))
            graph_text = scheduled_checkpoint_artifact.graph_ir
        elif paged_contract is not None:
            from .scheduled_paged_kv import lower_scheduled_paged_kv
            pages, table, dims = paged_contract
            output = module.functions[0].body[0].result or "output"
            scheduled_paged_kv_artifact = lower_scheduled_paged_kv((pages, table, output), dims)
            graph_text = scheduled_paged_kv_artifact.graph_ir
        elif target_kind in {"rocm_gfx1151", "rocm_gfx1201"} and scheduled_depth_attention.supports_scheduled_depth_attention(
            module, target=target_kind
        ):
            scheduled_depth_attention_artifact = (
                scheduled_depth_attention.lower_scheduled_depth_attention(
                    module,
                    target=target_kind,
                )
            )
            graph_text = scheduled_depth_attention_artifact.graph_ir
        elif (
            (target_kind != "nvidia_sm120" or scheduled_matmul.find_tessera_opt() is not None)
            and scheduled_matmul.supports_scheduled_matmul(module, target=target_kind)
        ):
            scheduled_matmul_artifact = scheduled_matmul.lower_scheduled_matmul(
                module,
                target=target_kind,
            )
            graph_text = scheduled_matmul_artifact.graph_ir
            _warn_schedule_key_not_honored(target_kind, options)
        else:
            from . import scheduled_attention

            if scheduled_attention.supports_scheduled_attention(
                module, target=target_kind
            ):
                scheduled_attention_artifact = (
                    scheduled_attention.lower_scheduled_attention(
                        module,
                        target=target_kind,
                    )
                )
                graph_text = scheduled_attention_artifact.graph_ir
            else:
                from . import scheduled_kernel

                if (scheduled_kernel.supports_scheduled_kernel(module, target=target_kind)
                        and (target_kind != "nvidia_sm120" or (
                            scheduled_matmul.find_tessera_opt() is not None
                        ))):
                    scheduled_kernel_artifact = scheduled_kernel.lower_scheduled_kernel(
                        module,
                        target=target_kind,
                        **({"schedule": options["nvidia_reduction_schedule"]}
                           if target_kind == "nvidia_sm120" and "nvidia_reduction_schedule" in options else {}),
                    )
                    graph_text = scheduled_kernel_artifact.graph_ir
    elif bool(options.get("package_native", False)) and target_kind == "apple_gpu":
        # E2E-REAL-3/5 Apple slice — rank-2 f32 matmul and f32 softmax are wired
        # to the shared scheduled boundary; every other Apple GPU op stays on the
        # existing descriptor package route below.
        from . import scheduled_matmul

        if not _apple_scheduled_boundary_available():
            # No production tessera-opt: leave every family on the descriptor
            # route below instead of entering a lane that cannot be produced.
            pass
        elif scheduled_matmul.supports_scheduled_matmul(module, target=target_kind):
            scheduled_matmul_artifact = scheduled_matmul.lower_scheduled_matmul(
                module,
                target=target_kind,
            )
            graph_text = scheduled_matmul_artifact.graph_ir
        else:
            from . import scheduled_attention, scheduled_kernel

            if scheduled_attention.supports_scheduled_attention(
                module, target=target_kind
            ):
                scheduled_attention_artifact = (
                    scheduled_attention.lower_scheduled_attention(
                        module,
                        target=target_kind,
                    )
                )
                graph_text = scheduled_attention_artifact.graph_ir
            elif scheduled_kernel.supports_scheduled_kernel(module, target=target_kind):
                scheduled_kernel_artifact = scheduled_kernel.lower_scheduled_kernel(
                    module,
                    target=target_kind,
                )
                graph_text = scheduled_kernel_artifact.graph_ir
    function_name = module.functions[0].name if module.functions else "<unknown>"
    request = CompileRequest(
        source_origin=source_origin,
        function_name=function_name,
        graph_ir=graph_text,
        target=target_kind,
        pipeline_name="tessera-rocm-executable" if (scheduled_parent_view_recipe is not None or scheduled_block_quant_recipe is not None) else "",
        options=options or {},
        example_id=example_id,
    )

    diagnostics: list[JitDiagnostic] = []
    trace_events: list[CompileTraceEvent] = []
    tool_invocations: list[ToolInvocation] = []

    start = time.perf_counter()
    measured_schedule = (options or {}).get("measured_schedule")
    cpu_plan = build_cpu_plan(
        module,
        tile=cpu_tile,
        target_kind=target_kind,
        measured_schedule=measured_schedule,
    )
    diagnostics.append(explain_cpu_plan(module, target=target_kind))
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    output_text = cpu_plan.target_ir if cpu_plan is not None else graph_text
    status = "ok" if cpu_plan is not None else "fallback"
    execution_mode = _execution_mode_for(target_kind, cpu_plan is not None)
    execution_kind = _execution_kind_for(target_kind, cpu_plan)
    trace_events.append(
        CompileTraceEvent(
            pass_name="python-frontend-artifact-builder",
            target=target_kind,
            input_hash=stable_hash(graph_text),
            output_hash=stable_hash(output_text),
            elapsed_ms=elapsed_ms,
            status=status,
            diagnostic_count=len(diagnostics),
            metadata={"pipeline_name": request.pipeline_name, "execution_mode": execution_mode},
        )
    )

    if enable_tool_validation:
        # The default render is the inspection form; validate the parser-bound
        # (canonical) render of the same module. A scheduled route recorded its
        # own artifact text, already the form tessera-opt consumes.
        if graph_text == default_graph_text:
            # Decision #21a, as the value lane applies it: a symbolic module
            # whose element types are unresolved is not meant for the parser,
            # so refuse it by its semantic key rather than by the parser's
            # symptom ("expected non-function type").
            unresolved = unresolved_element_type_diagnostics(module)
            if unresolved:
                raise GraphIRToolValidationError(
                    f"Graph IR tool validation was requested for "
                    f"{function_name!r} (target {target_kind!r}), but the "
                    f"module is not specialized: "
                    + "; ".join(f"{d.code}: {d.message}" for d in unresolved))
            validated_text = module.to_mlir(target=target_kind, canonical=True, verify=False)
        else:
            validated_text = graph_text
        invocation, event = _validate_graph_ir_with_tessera_opt(request, validated_text)
        tool_invocations.append(invocation)
        trace_events.append(event)

    graph = LoweringArtifact(
        "graph",
        graph_text,
        producer=(
            "graph-ir-renderer.targeted"
            if scheduled_matmul_artifact is not None
            or scheduled_kernel_artifact is not None
            or scheduled_attention_artifact is not None
            or scheduled_depth_attention_artifact is not None
            or scheduled_checkpoint_storage_module is not None
            or scheduled_rocm_movement_artifact is not None
            else "graph-ir-renderer"
        ),
        representation="mlir",
    )
    schedule = (
        LoweringArtifact(
            "schedule",
            cpu_plan.schedule_ir,
            producer="python.schedule_ir.lower_graph_to_schedule_ir",
            input_digest=graph.output_digest,
            representation="python_object",
        )
        if cpu_plan is not None
        else None
    )
    tile = (
        LoweringArtifact(
            "tile",
            cpu_plan.tile_ir,
            producer="python.tile_ir.lower_schedule_to_tile_ir",
            input_digest=schedule.output_digest,
            representation="python_object",
        )
        if cpu_plan is not None and schedule is not None
        else None
    )
    target_artifact = (
        LoweringArtifact(
            "target",
            cpu_plan.target_ir,
            producer="python.target_ir.lower_tile_to_target_ir",
            input_digest=tile.output_digest,
            representation="target_ir",
        )
        if cpu_plan is not None and tile is not None
        else None
    )
    backend_artifact = _backend_artifact_for(target_kind, cpu_plan)
    if backend_artifact is not None and target_artifact is not None:
        backend_artifact = LoweringArtifact(
            "backend",
            backend_artifact.text,
            producer=f"python.backend_artifact.{target_kind}",
            input_digest=target_artifact.output_digest,
            representation="target_ir",
        )

    executable = cpu_plan is not None and (
        target_kind == "cpu" or _is_apple_cpu_accelerate_executable(cpu_plan) or _is_apple_gpu_mps_executable(cpu_plan)
    )
    if executable:
        runtime_status = "ready"
    elif cpu_plan is not None:
        runtime_status = "artifact_only"
    else:
        runtime_status = "unsupported"
    if _is_apple_gpu_mps_executable(cpu_plan):
        execution_mode = "metal_runtime"
    execution_kind = _execution_kind_for(target_kind, cpu_plan, executable=executable)

    # Apple Value Target IR sprint 3 — explicit value-mode front door. When the
    # caller asks for value mode on an Apple target, run the value-preserving
    # `-full` pipeline and use the emitted value Target IR as the target
    # artifact (so to_runtime_artifact routes to apple_value_target_ir). Default
    # (artifact) behavior is untouched — no opt-in, no change.
    value_mode_error: str | None = None
    if apple_target_ir_mode == "value":
        # Feed the *canonical* (parseable custom-assembly) Graph IR straight to
        # the value pipeline — no text rewrite. `graph_text` above is the paren
        # form kept for hashing / display; the canonical render is parser-ready.
        # Decision #21a -- an unresolved element type fails closed HERE, with a
        # named reason, before the parser sees it. Previously the recorded
        # reason was the parser's symptom ("expected 'x' in dimension list"),
        # which names neither the argument nor the missing semantic key.
        unresolved = unresolved_element_type_diagnostics(module)
        value_ir, value_mode_error = (
            (None, "; ".join(f"{d.code}: {d.message}" for d in unresolved))
            if unresolved
            else _lower_apple_value_graph(module, target_kind)
        )
        if value_ir:
            target_artifact = LoweringArtifact(
                "target",
                value_ir,
                producer="apple.value_target_ir",
                input_digest=graph.output_digest,
                representation="target_ir",
            )
            # CPU value calls are executable now; the GPU value row stays gated
            # in the execution matrix regardless, so this flag is safe there.
            if target_kind == "apple_cpu":
                executable = True
                runtime_status = "ready"
                execution_kind = "native_cpu"
                execution_mode = "cpu_accelerate"
        # Sprint 4 (S4): a failure (value_mode_error set) is recorded on the
        # bundle and surfaced as apple_value_target_ir_error — the artifact IR
        # is preserved but the failure is observable, never silent.

    native_image: NativeImageArtifact | None = None
    launch_descriptor: LaunchDescriptor | None = None
    if target_kind == "nvidia_sm120" and bool((options or {}).get("package_native", False)):
        from . import nvidia_native

        resolution = target_pipeline_lookup(target_kind)
        producer = (
            (resolution.declared_pipeline or request.pipeline_name) if resolution is not None else request.pipeline_name
        )
        package_start = time.perf_counter()
        package_kind = nvidia_native.native_package_kind(module)
        if scheduled_checkpoint_artifact is not None:
            nvidia_package = nvidia_native.package_scheduled_checkpoint(scheduled_checkpoint_artifact, pipeline_name=producer)
        elif scheduled_paged_kv_artifact is not None:
            nvidia_package = nvidia_native.package_scheduled_paged_kv(scheduled_paged_kv_artifact, pipeline_name=producer)
        elif scheduled_matmul_artifact is not None:
            # NVFP4 and INT4 artifacts dispatch inside package_scheduled_matmul
            # to consumers that project their scale/packing ABI from the
            # replayed native Schedule (E2E-REAL-6, 2026-11-04).
            # Consume the shared Schedule -> launch-Tile artifact directly;
            # this keeps NVIDIA's physical lowering while removing the second
            # Graph-local schedule classification.
            nvidia_package = nvidia_native.package_scheduled_matmul(
                scheduled_matmul_artifact,
                pipeline_name=producer,
            )
        elif scheduled_attention_artifact is not None:
            nvidia_package = nvidia_native.package_scheduled_attention(scheduled_attention_artifact, pipeline_name=producer)
        elif scheduled_kernel_artifact is not None:
            nvidia_package = nvidia_native.package_scheduled_kernel(
                scheduled_kernel_artifact, pipeline_name=producer,
            )
        else:
            nvidia_package = nvidia_native.package_native(
                module,
                pipeline_name=producer,
                options=options,
            )
        package_dtype = nvidia_package.descriptor.buffers[0].dtype
        if scheduled_checkpoint_artifact is not None:
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_checkpoint_artifact.schedule_ir, nvidia_package.tile_ir,
                target_kind, nvidia_package.target_ir, nvidia_package.backend_ir)
        elif scheduled_paged_kv_artifact is not None:
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_paged_kv_artifact.schedule_ir, nvidia_package.tile_ir,
                target_kind, nvidia_package.target_ir, nvidia_package.backend_ir)
        elif scheduled_matmul_artifact is not None:
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_matmul_artifact.schedule_ir, nvidia_package.tile_ir,
                target_kind, nvidia_package.target_ir, nvidia_package.backend_ir,
            )
        elif scheduled_attention_artifact is not None:
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_attention_artifact.schedule_ir, nvidia_package.tile_ir,
                target_kind, nvidia_package.target_ir, nvidia_package.backend_ir,
            )
        elif scheduled_kernel_artifact is not None:
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_kernel_artifact.schedule_ir, nvidia_package.tile_ir,
                target_kind, nvidia_package.target_ir, nvidia_package.backend_ir,
            )
        else:
            tile, target_artifact, backend_artifact = _package_artifacts(
                graph,
                target_kind,
                nvidia_package.tile_ir,
                nvidia_package.target_ir,
                nvidia_package.backend_ir,
            )
        native_image = nvidia_package.image
        launch_descriptor = nvidia_package.descriptor
        executable = True
        runtime_status = "ready"
        execution_mode = "native_descriptor"
        execution_kind = "native_gpu"
        trace_events.append(
            CompileTraceEvent(
                pass_name="nvidia-sm120-native-package",
                target=target_kind,
                input_hash=stable_hash(nvidia_package.tile_ir),
                output_hash=nvidia_package.image.image_digest,
                elapsed_ms=(time.perf_counter() - package_start) * 1000.0,
                status="ok",
                metadata={
                    "pipeline_name": producer,
                    "binary_format": nvidia_package.image.binary_format,
                    "compile_state": nvidia_package.image.compile_state,
                    "entry_symbol": nvidia_package.descriptor.entry_symbol,
                    "dtype": package_dtype,
                    "op_family": package_kind,
                },
            )
        )
    elif target_kind in {"rocm_gfx1151", "rocm_gfx1201"} and bool((options or {}).get("package_native", False)):
        from . import rocm_native

        resolution = target_pipeline_lookup(target_kind)
        producer = (
            (resolution.declared_pipeline or request.pipeline_name) if resolution is not None else request.pipeline_name
        )
        package_start = time.perf_counter()
        if scheduled_block_quant_recipe is not None:
            from .rocm_block_quant_native import package_block_quant_recipe
            producer = "tessera-rocm-executable"
            rocm_package = package_block_quant_recipe(scheduled_block_quant_recipe,pipeline_name=producer)
            package_kind = "block_quant"
            schedule,tile,target_artifact,backend_artifact = _scheduled_package_artifacts(
                graph,scheduled_block_quant_recipe.schedule_ir,rocm_package.tile_ir,
                target_kind,rocm_package.target_ir,rocm_package.backend_ir)
        elif scheduled_parent_view_recipe is not None:
            from .rocm_parent_view_native import package_parent_view_recipe
            producer = "tessera-rocm-executable"
            rocm_package = package_parent_view_recipe(scheduled_parent_view_recipe, pipeline_name=producer)
            package_kind = "parent_view"
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_parent_view_recipe.schedule_ir, rocm_package.tile_ir,
                target_kind, rocm_package.target_ir, rocm_package.backend_ir)
        elif scheduled_typed_scaled_program is not None:
            from .rocm_typed_scaled_native import package_typed_scaled
            rocm_package = package_typed_scaled(module,scheduled_typed_scaled_program,pipeline_name=producer)
            package_kind = "typed_scaled_matmul"
            schedule,tile,target_artifact,backend_artifact=_scheduled_package_artifacts(
                graph,scheduled_typed_scaled_program.schedule_ir,rocm_package.tile_ir,
                target_kind,rocm_package.target_ir,rocm_package.backend_ir)
        elif scheduled_math_recipe is not None:
            from .rocm_math_native import package_math_recipe
            rocm_package = package_math_recipe(scheduled_math_recipe, pipeline_name=producer)
            package_kind = "math"
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_math_recipe.schedule_ir, rocm_package.tile_ir,
                target_kind, rocm_package.target_ir, rocm_package.backend_ir)
        elif scheduled_rocm_movement_artifact is not None:
            package_kind = scheduled_rocm_movement_kind
            packager = (rocm_native.package_paged_kv_read if package_kind == "paged_kv"
                        else rocm_native.package_moe_dispatch)
            rocm_package = packager(
                module, pipeline_name=producer,
                architecture=target_kind.removeprefix("rocm_"),
                scheduled_artifact=scheduled_rocm_movement_artifact)
            if rocm_package.tile_ir != scheduled_rocm_movement_artifact.tile_ir:
                raise ValueError("packaged movement Tile disagrees with the native Schedule")
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph, scheduled_rocm_movement_artifact.schedule_ir, rocm_package.tile_ir,
                target_kind, rocm_package.target_ir, rocm_package.backend_ir)
        elif scheduled_checkpoint_storage_module is not None:
            from .rocm_nvfp4_ingest_native import package_nvfp4_ingest_graph
            from .rocm_mxfp4_storage_native import package_mxfp4_storage_graph,supports_mxfp4_storage
            from .rocm_nvfp4_expand_native import package_nvfp4_expansion,supports_nvfp4_expansion
            if supports_nvfp4_expansion(scheduled_checkpoint_storage_module):
                ingest_package=package_nvfp4_expansion(scheduled_checkpoint_storage_module)
                package_kind="nvfp4_expand"
            elif supports_mxfp4_storage(scheduled_checkpoint_storage_module):
                ingest_package=package_mxfp4_storage_graph(scheduled_checkpoint_storage_module)
                package_kind="mxfp4_folded_storage"
            else:
                ingest_package=package_nvfp4_ingest_graph(scheduled_checkpoint_storage_module)
                package_kind="nvfp4_requantize"
            rocm_package=ingest_package.native
            schedule,tile,target_artifact,backend_artifact=_scheduled_package_artifacts(
                graph,ingest_package.schedule_ir,rocm_package.tile_ir,target_kind,
                rocm_package.target_ir,rocm_package.backend_ir)
        elif scheduled_depth_attention_artifact is not None:
            package_kind = "depth_attention"
            rocm_package = rocm_native.package_scheduled_depth_attention(
                scheduled_depth_attention_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_depth_attention_artifact.schedule_ir,
                rocm_package.tile_ir,
                target_kind,
                rocm_package.target_ir,
                rocm_package.backend_ir,
            )
        elif scheduled_matmul_artifact is not None:
            package_kind = "matmul"
            rocm_package = rocm_native.package_scheduled_matmul(
                scheduled_matmul_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_matmul_artifact.schedule_ir,
                rocm_package.tile_ir,
                target_kind,
                rocm_package.target_ir,
                rocm_package.backend_ir,
            )
        elif scheduled_attention_artifact is not None:
            package_kind = "attention"
            rocm_package = rocm_native.package_scheduled_attention(
                scheduled_attention_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_attention_artifact.schedule_ir,
                rocm_package.tile_ir,
                target_kind,
                rocm_package.target_ir,
                rocm_package.backend_ir,
            )
        elif scheduled_kernel_artifact is not None:
            package_kind = scheduled_kernel_artifact.family
            rocm_package = rocm_native.package_scheduled_kernel(
                scheduled_kernel_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_kernel_artifact.schedule_ir,
                rocm_package.tile_ir,
                target_kind,
                rocm_package.target_ir,
                rocm_package.backend_ir,
            )
        else:
            if target_kind == "rocm_gfx1201":
                raise ValueError("gfx1201 native packaging requires a supported scheduled artifact")
            package_kind = rocm_native.native_package_kind(module)
            rocm_package = rocm_native.package_native(
                module,
                pipeline_name=producer,
            )
            tile, target_artifact, backend_artifact = _package_artifacts(
                graph,
                target_kind,
                rocm_package.tile_ir,
                rocm_package.target_ir,
                rocm_package.backend_ir,
            )
        native_image = rocm_package.image
        launch_descriptor = rocm_package.descriptor
        executable = True
        runtime_status = "ready"
        execution_mode = "native_descriptor"
        execution_kind = "native_gpu"
        trace_events.append(
            CompileTraceEvent(
                pass_name="rocm-gfx1151-native-package",
                target=target_kind,
                input_hash=stable_hash(rocm_package.tile_ir),
                output_hash=rocm_package.image.image_digest,
                elapsed_ms=(time.perf_counter() - package_start) * 1000.0,
                status="ok",
                metadata={
                    "pipeline_name": producer,
                    "binary_format": rocm_package.image.binary_format,
                    "compile_state": rocm_package.image.compile_state,
                    "entry_symbol": rocm_package.descriptor.entry_symbol,
                    "dtype": rocm_package.descriptor.buffers[0].dtype,
                    "op_family": package_kind,
                    "work_item": (
                        "E2E-REAL-6"
                        if scheduled_rocm_movement_artifact is not None or scheduled_math_recipe is not None
                        else "E2E-REAL-3"
                        if package_kind == "matmul"
                        else "E2E-REAL-5A"
                        if scheduled_attention_artifact is not None
                        else "E2E-REAL-5"
                        if scheduled_kernel_artifact is not None
                        else "ROCM-E2E-1" if package_kind == "softmax" else "ROCM-E2E-2"
                    ),
                },
            )
        )
    elif target_kind == "x86" and bool((options or {}).get("package_native", False)):
        from . import x86_native

        resolution = target_pipeline_lookup(target_kind)
        producer = (
            (resolution.declared_pipeline or request.pipeline_name) if resolution is not None else request.pipeline_name
        )
        package_start = time.perf_counter()
        if x86_level is not None and (
                scheduled_matmul_artifact is not None or scheduled_attention_artifact is not None):
            raise ValueError("x86 generated kernels at a declared level do not cover "
                             + ("matmul" if scheduled_matmul_artifact is not None else "attention"))
        if scheduled_matmul_artifact is not None:
            package_kind = "matmul"
            x86_package = x86_native.package_scheduled_matmul(
                scheduled_matmul_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_matmul_artifact.schedule_ir,
                x86_package.tile_ir,
                target_kind,
                x86_package.target_ir,
                x86_package.backend_ir,
            )
        elif scheduled_attention_artifact is not None:
            package_kind = "attention"
            x86_package = x86_native.package_scheduled_attention(
                scheduled_attention_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_attention_artifact.schedule_ir,
                x86_package.tile_ir,
                target_kind,
                x86_package.target_ir,
                x86_package.backend_ir,
            )
        elif scheduled_kernel_artifact is not None:
            package_kind = scheduled_kernel_artifact.family
            x86_package = x86_native.package_scheduled_kernel(
                scheduled_kernel_artifact,
                pipeline_name=producer,
                level=x86_level,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_kernel_artifact.schedule_ir,
                x86_package.tile_ir,
                target_kind,
                x86_package.target_ir,
                x86_package.backend_ir,
            )
        else:
            package_kind = x86_native.native_package_kind(module)
            x86_package = x86_native.package_native(
                module,
                pipeline_name=producer,
                level=x86_level,
            )
            tile, target_artifact, backend_artifact = _package_artifacts(
                graph,
                target_kind,
                x86_package.tile_ir,
                x86_package.target_ir,
                x86_package.backend_ir,
            )
        native_image = x86_package.image
        launch_descriptor = x86_package.descriptor
        executable = True
        runtime_status = "ready"
        execution_mode = "native_descriptor"
        execution_kind = "native_cpu"
        trace_events.append(
            CompileTraceEvent(
                pass_name="x86-native-package",
                target=target_kind,
                input_hash=stable_hash(x86_package.tile_ir),
                output_hash=x86_package.image.image_digest,
                elapsed_ms=(time.perf_counter() - package_start) * 1000.0,
                status="ok",
                metadata={
                    "pipeline_name": producer,
                    "binary_format": x86_package.image.binary_format,
                    "compile_state": x86_package.image.compile_state,
                    "entry_symbol": x86_package.descriptor.entry_symbol,
                    "dtype": x86_package.descriptor.buffers[0].dtype,
                    "op_family": package_kind,
                    **({"x86_level": x86_level} if x86_level is not None else {}),
                    "work_item": (
                        "ROCM-NVFP4-INGEST-1" if package_kind in {"nvfp4_expand","nvfp4_requantize","mxfp4_folded_storage"} else
                        "E2E-REAL-3"
                        if scheduled_matmul_artifact is not None
                        else "E2E-REAL-5A"
                        if scheduled_attention_artifact is not None
                        else "E2E-REAL-5"
                        if scheduled_kernel_artifact is not None
                        else "X86-E2E-2"
                        if package_kind in {"elementwise", "cohort2", "breadth"}
                        else "X86-E2E-1"
                    ),
                },
            )
        )
    elif target_kind == "apple_cpu" and bool((options or {}).get("package_native", False)):
        from . import apple_cpu_native

        package_kind = apple_cpu_native.native_package_kind(module)
        if package_kind is None:
            raise ValueError("Apple CPU native packaging requires one static supported descriptor contract")
        resolution = target_pipeline_lookup(target_kind)
        producer = (
            (resolution.declared_pipeline or request.pipeline_name) if resolution is not None else request.pipeline_name
        )
        package_start = time.perf_counter()
        apple_cpu_package = apple_cpu_native.package_native(module, pipeline_name=producer)
        tile, target_artifact, backend_artifact = _package_artifacts(
            graph,
            target_kind,
            apple_cpu_package.tile_ir,
            apple_cpu_package.target_ir,
            apple_cpu_package.backend_ir,
        )
        native_image = apple_cpu_package.image
        launch_descriptor = apple_cpu_package.descriptor
        executable = True
        runtime_status = "ready"
        execution_mode = "native_descriptor"
        execution_kind = "native_cpu"
        trace_events.append(
            CompileTraceEvent(
                pass_name="apple-cpu-native-package",
                target=target_kind,
                input_hash=stable_hash(apple_cpu_package.tile_ir),
                output_hash=apple_cpu_package.image.image_digest,
                elapsed_ms=(time.perf_counter() - package_start) * 1000.0,
                status="ok",
                metadata={
                    "pipeline_name": producer,
                    "binary_format": apple_cpu_package.image.binary_format,
                    "compile_state": apple_cpu_package.image.compile_state,
                    "entry_symbol": apple_cpu_package.descriptor.entry_symbol,
                    "dtype": apple_cpu_package.descriptor.buffers[0].dtype,
                    "op_family": package_kind,
                    "descriptor_op_family": apple_cpu_package.descriptor.provenance["op_kind"],
                    "work_item": apple_cpu_package.descriptor.provenance["work_item"],
                },
            )
        )
    elif target_kind == "apple_gpu" and bool((options or {}).get("package_native", False)):
        from . import apple_native

        resolution = target_pipeline_lookup(target_kind)
        producer = (
            (resolution.declared_pipeline or request.pipeline_name) if resolution is not None else request.pipeline_name
        )
        package_start = time.perf_counter()
        if scheduled_matmul_artifact is not None:
            # E2E-REAL-3 — consume the shared Graph->Schedule->launch-Tile matmul
            # artifact instead of re-classifying the Graph module.
            package_kind = "matmul"
            apple_package = apple_native.package_scheduled_matmul(
                scheduled_matmul_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_matmul_artifact.schedule_ir,
                apple_package.tile_ir,
                target_kind,
                apple_package.target_ir,
                apple_package.backend_ir,
            )
        elif scheduled_attention_artifact is not None:
            # E2E-REAL-5A — consume the shared rank-4 forward attention artifact.
            package_kind = "attention"
            apple_package = apple_native.package_scheduled_attention(
                scheduled_attention_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_attention_artifact.schedule_ir,
                apple_package.tile_ir,
                target_kind,
                apple_package.target_ir,
                apple_package.backend_ir,
            )
        elif scheduled_kernel_artifact is not None:
            # E2E-REAL-5 — consume the shared softmax launch-Tile artifact.
            package_kind = scheduled_kernel_artifact.family
            apple_package = apple_native.package_scheduled_kernel(
                scheduled_kernel_artifact,
                pipeline_name=producer,
            )
            schedule, tile, target_artifact, backend_artifact = _scheduled_package_artifacts(
                graph,
                scheduled_kernel_artifact.schedule_ir,
                apple_package.tile_ir,
                target_kind,
                apple_package.target_ir,
                apple_package.backend_ir,
            )
        else:
            package_kind = apple_native.native_package_kind(module)
            if package_kind is None:
                raise ValueError("Apple GPU native packaging requires one static supported descriptor contract")
            apple_package = apple_native.package_native(module, pipeline_name=producer)
            tile, target_artifact, backend_artifact = _package_artifacts(
                graph,
                target_kind,
                apple_package.tile_ir,
                apple_package.target_ir,
                apple_package.backend_ir,
            )
        native_image = apple_package.image
        launch_descriptor = apple_package.descriptor
        executable = True
        runtime_status = "ready"
        execution_mode = "native_descriptor"
        execution_kind = "native_gpu"
        trace_events.append(
            CompileTraceEvent(
                pass_name="apple-gpu-native-package",
                target=target_kind,
                input_hash=stable_hash(apple_package.tile_ir),
                output_hash=apple_package.image.image_digest,
                elapsed_ms=(time.perf_counter() - package_start) * 1000.0,
                status="ok",
                metadata={
                    "pipeline_name": producer,
                    "binary_format": apple_package.image.binary_format,
                    "compile_state": apple_package.image.compile_state,
                    "entry_symbol": apple_package.descriptor.entry_symbol,
                    "dtype": apple_package.descriptor.buffers[0].dtype,
                    "op_family": package_kind,
                    "descriptor_op_family": apple_package.descriptor.provenance["op_kind"],
                    "work_item": apple_package.descriptor.provenance["work_item"],
                },
            )
        )

    bundle = CompileArtifactBundle(
        request=request,
        graph=graph,
        schedule=schedule,
        tile=tile,
        target_ir=target_artifact,
        backend=backend_artifact,
        executable=executable,
        runtime_status=runtime_status,
        execution_mode=execution_mode,
        execution_kind=execution_kind,
        diagnostics=tuple(diagnostics),
        trace_events=tuple(trace_events),
        tool_invocations=tuple(tool_invocations),
        cpu_plan=cpu_plan,
        value_mode_error=value_mode_error,
        native_image=native_image,
        launch_descriptor=launch_descriptor,
    )
    _maybe_dump_debug_artifacts(bundle)
    return bundle


#: Graph ops whose Apple value lowering selects an accumulator (the TILE-1
#: simdgroup GEMM and the canonical GEMM routes read ``numeric_policy.accum``).
_ACCUMULATING_GRAPH_OPS = frozenset({"tessera.matmul"})


class AppleAccumulatorPolicyError(ValueError):
    """The front door cannot state a matmul's accumulator faithfully."""


#: Element types whose registered matmul default (``accum=fp32``) is the
#: documented Decision #15a default. Anything else -- int8/int4 storage, FP8,
#: a packed format -- has a different documented accumulator (int32, or a
#: format-specific one) or none, so the front door does not stamp it.
_FLOAT_STORAGE_ELEMENTS = frozenset({"f16", "bf16", "f32", "f64"})


def _tensor_element_type(type_text: str | None) -> str | None:
    """Element type of a ranked/unranked tensor type string, or None."""
    if not type_text:
        return None
    match = re.search(r"[<x]([A-Za-z][A-Za-z0-9_]*)>\s*$", type_text.strip())
    return match.group(1) if match else None


def _carried_accumulator(op: Any) -> tuple[bool, str | None]:
    """Read ``IROp.numeric_policy``'s accumulator.

    Returns ``(recognized, accum)``. The recognized carrier shapes are the ones
    ``jit._serialized_numeric_policy`` serializes: ``None``, a ``dict``, or a
    ``primitive_coverage.NumericPolicy``. ``graph_ir.NumericPolicy`` is NOT
    recognized even though it has an ``accum`` field: its ``accum`` defaults to
    ``"f32"``, so a defaulted value is indistinguishable from a declared one
    and reading it would launder a default into a declaration (#21a). No
    producer sets ``IROp.numeric_policy`` to that class today; if one starts
    to, this refuses instead of guessing.
    """
    from .primitive_coverage import NumericPolicy as RegistryNumericPolicy

    carried = getattr(op, "numeric_policy", None)
    if carried is None:
        return True, None
    if isinstance(carried, Mapping):
        accum = carried.get("accum")
        return True, (str(accum) if accum not in (None, "") else None)
    if isinstance(carried, RegistryNumericPolicy):
        return True, carried.accum
    return False, None


def materialize_matmul_accumulators(module: GraphIRModule) -> GraphIRModule:
    """Write the frontend's accumulator into the IR the Apple backend reads.

    APPLE-ACCUM-1. Decision #15a states the matmul numeric policy as
    ``storage=<tensor dtype>, accum=fp32`` and the primitive registry
    (``primitive_coverage._matmul_policy``) records that same default, but the
    canonical Graph IR render never carried it: ``IROp.numeric_policy`` is not
    rendered and no pipeline runs ``propagate_numeric_policy``. The Apple
    backend reads the accumulator from ``numeric_policy.accum`` and refuses an
    op without one (#21a), so the front door states it here:

    * an op whose rendered ``numeric_policy`` kwarg exists is left unchanged
      (the program declared it; the backend judges it);
    * a carried ``IROp.numeric_policy`` (dict or registry ``NumericPolicy``)
      that names an accumulator is rendered as declared;
    * otherwise the registered default is stamped -- only for floating-point
      operands (f16/bf16/f32/f64), because the registry's fp32 default ignores
      storage and an int8 or FP8 matmul's documented accumulator is not fp32;
      such an op is left without one and the backend refuses it, named;
    * a carrier of any other shape raises ``AppleAccumulatorPolicyError``
      (``APPLE_ACCUM_POLICY_UNRECOGNIZED``) rather than being overwritten.

    Returns a copy; the caller's module (and the digests computed from it) is
    not mutated.
    """
    import copy

    from .numeric_policy_pass import _policy_for_op_name

    stamped = copy.deepcopy(module)
    for fn in stamped.functions:
        for op in fn.body:
            if op.op_name not in _ACCUMULATING_GRAPH_OPS:
                continue
            if "numeric_policy" in op.kwargs:
                continue
            recognized, accum = _carried_accumulator(op)
            if not recognized:
                raise AppleAccumulatorPolicyError(
                    "APPLE_ACCUM_POLICY_UNRECOGNIZED: "
                    f"{op.op_name} carries a numeric_policy of type "
                    f"{type(op.numeric_policy).__name__}, which the Apple front "
                    "door cannot read an accumulator from without guessing; "
                    "state numeric_policy = {accum = ...} on the op")
            if accum is None:
                elements = {_tensor_element_type(t) for t in op.operand_types}
                if not elements or not elements <= _FLOAT_STORAGE_ELEMENTS:
                    continue  # no documented float default: backend refuses, named.
                registered = _policy_for_op_name(op.op_name)
                accum = getattr(registered, "accum", None)
            if accum is None:
                continue  # no documented default: the backend refuses, named.
            op.kwargs["numeric_policy"] = {"accum": str(accum)}
    return stamped


def _lower_apple_value_graph(
    module: GraphIRModule, target_kind: str,
) -> tuple[str | None, str | None]:
    """Materialize accumulators, then run the Apple value pipeline."""
    try:
        materialized = materialize_matmul_accumulators(module)
    except AppleAccumulatorPolicyError as exc:
        return None, str(exc)
    return _lower_apple_value_target_ir(
        materialized.to_mlir(verify=False, canonical=True), target_kind)


def _resolve_apple_target_ir_mode(options: Mapping[str, Any]) -> str:
    """Validate and normalize Apple's deliberately explicit Target-IR route.

    ``artifact`` is the descriptor-capable default; ``value`` is retained only
    for the separately named compatibility/probe executor.  Keeping this
    choice closed prevents an arbitrary string or a conflicting native-package
    request from silently selecting a third route.
    """
    raw = options.get("apple_target_ir_mode", "artifact")
    if raw is None or raw == "":
        return "artifact"
    if isinstance(raw, str) and raw in {"artifact", "value"}:
        return raw
    raise ValueError(f"apple_target_ir_mode must be 'artifact' or 'value', got {raw!r}")


def canonical_compile_options(
    module: GraphIRModule,
    *,
    target: object,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve target-owned defaults used by the canonical compiler wrapper.

    Direct ``compile_graph_module`` callers remain behavior-compatible and may
    request packaging explicitly. Canonical compilation promotes only a
    complete, host-available descriptor contract; unsupported or dynamic
    modules keep their retained route. Explicit Apple Value Target-IR requests
    deliberately retain that value-executor surface so its ABI/probe tests can
    exercise it independently of the descriptor launcher.
    """

    resolved = dict(options or {})
    target_kind = normalize_target_kind(target)
    if target_kind in ("apple_cpu", "apple_gpu"):
        apple_target_ir_mode = _resolve_apple_target_ir_mode(resolved)
        if apple_target_ir_mode == "value" and resolved.get("package_native") is True:
            raise ValueError(
                "apple_target_ir_mode='value' conflicts with package_native=True; "
                "use the canonical descriptor route or the explicit value route"
            )
    else:
        apple_target_ir_mode = "artifact"
    if target_kind == "nvidia_sm120" and "package_native" not in resolved:
        from .nvidia_native import supports_native_package, tools_available

        resolved["package_native"] = supports_native_package(module) and tools_available()
    if target_kind == "rocm_gfx1151" and "package_native" not in resolved:
        from .rocm_native import (
            native_packaging_available,
            supports_native_package,
        )

        from .rocm_math_native import supports_math
        from .scheduled_matmul import supports_scheduled_matmul
        resolved["package_native"] = (supports_native_package(module) or supports_math(module)
            or supports_scheduled_matmul(module, target=target_kind)) and native_packaging_available()
    if target_kind == "rocm_gfx1201" and "package_native" not in resolved:
        from .rocm_native import native_packaging_available, supports_paged_kv_read, requests_softmax
        from .scheduled_kernel import supports_scheduled_kernel
        from .rocm_nvfp4_ingest_native import supports_nvfp4_ingest
        from .rocm_nvfp4_expand_native import supports_nvfp4_expansion

        from .rocm_mxfp4_storage_native import supports_mxfp4_storage
        from .rocm_math_native import supports_math
        from .rocm_typed_scaled_native import supports_typed_scaled
        from .rocm_parent_view_native import supports_parent_view
        from .scheduled_matmul import supports_scheduled_matmul
        from .rocm_block_quant_native import supports_block_quant
        from .scheduled_moe_dispatch import supports_scheduled_moe_dispatch
        resolved["package_native"] = (
            supports_scheduled_matmul(module, target=target_kind) or
            supports_block_quant(module) or supports_parent_view(module) or supports_typed_scaled(module) or supports_nvfp4_expansion(module) or supports_nvfp4_ingest(module) or supports_mxfp4_storage(module)
            or supports_paged_kv_read(module) or supports_math(module)
            or supports_scheduled_moe_dispatch(module, target=target_kind)
            or (requests_softmax(module) and supports_scheduled_kernel(module,target=target_kind))
        ) and native_packaging_available()
    if target_kind == "x86" and resolved.get("x86_level") is not None:
        # X86-ISA-TIER-1 V2: a declared level selects generated code legal on
        # every host at that level. It is a contract about the code, not a
        # performance hint, so it never falls back silently (Decision #21a):
        # a module without a generated kernel, a host that cannot run the
        # level, or missing LLVM tools refuse here. The measured promotion
        # thresholds in supports_native_package are not applied: they compare
        # the AVX-512 C kernels with the retained route, not this lane.
        from .x86_native import generated_level_refusal

        level = str(resolved["x86_level"])
        if resolved.get("package_native") is False:
            raise ValueError("x86_level requires native packaging; package_native=False conflicts")
        if refusal := generated_level_refusal(module, level):
            raise ValueError(f"x86_level={level!r}: {refusal}")
        resolved["package_native"] = True
    if target_kind == "x86" and "package_native" not in resolved:
        from .x86_native import supports_native_package, tools_available

        resolved["package_native"] = supports_native_package(module) and tools_available()
    if target_kind == "apple_gpu" and "package_native" not in resolved:
        from .apple_native import native_package_available, native_package_kind, tools_available
        from .scheduled_attention import supports_scheduled_attention
        from .scheduled_kernel import supports_scheduled_kernel
        from .scheduled_matmul import supports_scheduled_matmul

        resolved["package_native"] = (
            apple_target_ir_mode != "value"
            and tools_available()
            and (
                # E2E-REAL-6: a domain or linalg family also needs the Apple
                # GPU value lowering in tessera-opt (native_package_available).
                (native_package_kind(module) is not None and native_package_available(module))
                # E2E-REAL-3/5/5A — a rank-2 f32 matmul, f32 softmax, or rank-4
                # f32 attention is not an Apple descriptor kind, but it is a
                # shared scheduled-boundary consumer.  Only claim it when that
                # boundary can actually be produced, or a runtime-only install
                # would enable packaging for a family it cannot package.
                or (
                    _apple_scheduled_boundary_available()
                    and (
                        supports_scheduled_matmul(module, target="apple_gpu")
                        or supports_scheduled_kernel(module, target="apple_gpu")
                        or supports_scheduled_attention(module, target="apple_gpu")
                    )
                )
            )
        )
    if target_kind == "apple_cpu" and "package_native" not in resolved:
        from .apple_cpu_native import native_package_available

        # E2E-REAL-6 Apple CPU: a scheduled family also needs tessera-opt.
        resolved["package_native"] = apple_target_ir_mode != "value" and native_package_available(module)
    return resolved


def _capability_reason(bundle: CompileArtifactBundle) -> str:
    if bundle.cpu_plan is None:
        return "no supported compiler plan was emitted"
    return supports_op(bundle.request.target, bundle.cpu_plan.op_name).reason


def _execution_mode_for(target_kind: str, has_plan: bool) -> str:
    if target_kind == "apple_cpu" and has_plan:
        return "cpu_accelerate"
    if target_kind == "apple_gpu" and has_plan:
        return "metal_artifact"
    if target_kind == "cpu" and has_plan:
        return "jit_cpu_numpy"
    return "artifact_only"


def _execution_kind_for(target_kind: str, cpu_plan: CPUPlan | None, *, executable: bool | None = None) -> str:
    if cpu_plan is None:
        return "fallback_eager"
    if target_kind == "cpu":
        return "native_cpu" if _is_native_cpu_gemm_plan(cpu_plan) else "reference_cpu"
    if target_kind == "apple_cpu":
        return "native_cpu" if executable is not False else "artifact_only"
    if target_kind == "apple_gpu":
        return "native_gpu" if executable else "artifact_only"
    return "artifact_only"


def _is_native_cpu_gemm_plan(cpu_plan: CPUPlan | None) -> bool:
    if cpu_plan is None or cpu_plan.target_kind != "cpu" or len(cpu_plan.ops) != 1:
        return False
    return cpu_plan.ops[0].op_name in {"tessera.matmul", "tessera.gemm"}


_APPLE_CPU_ACCELERATE_OPS: frozenset[str] = frozenset(
    {
        "tessera.matmul",
        "tessera.gemm",
    }
)


def is_apple_cpu_accelerate_op(op_name: str) -> bool:
    """Return True when an op is dispatched via Accelerate's CBLAS path."""

    return op_name in _APPLE_CPU_ACCELERATE_OPS


def _is_apple_cpu_accelerate_executable(cpu_plan: CPUPlan | None) -> bool:
    """An apple_cpu plan is executable as long as at least one op exists; the
    runtime dispatches matmul/gemm via Accelerate (cblas_sgemm) and falls
    through to the numpy reference path for every other supported op. Multi-op
    programs are now first-class — chain order is preserved by `cpu_plan.ops`.
    """

    if cpu_plan is None or cpu_plan.target_kind != "apple_cpu":
        return False
    return len(cpu_plan.ops) > 0


# P1 (2026-06-09) — the Apple GPU runtime envelope is single-sourced in
# apple_gpu_envelope.py (compile-time gating here, lane dispatch in
# runtime.py, the generated C++ kRuntimeOps table, and the kernel
# descriptor registry all read the same tables). Names are re-exported
# unchanged so driver._APPLE_GPU_* consumers keep working.
from .apple_gpu_envelope import (  # noqa: F401
    _APPLE_GPU_MPS_OPS,
    _APPLE_GPU_MSL_OPS,
    _APPLE_GPU_OPTIMIZER_OPS,
    _APPLE_GPU_SCATTER_OPS,
    _APPLE_GPU_MPSGRAPH_OPS,
    _APPLE_GPU_PROJECTION_OPS,
    _APPLE_GPU_REDUCTION_OPS,
    _APPLE_GPU_CONV_OPS,
    _APPLE_GPU_LINALG_OPS,
    _APPLE_GPU_SSM_OPS,
    _APPLE_GPU_MOE_OPS,
    _APPLE_GPU_LDT_OPS,
    _APPLE_GPU_CLIFFORD_OPS,
    _APPLE_GPU_EBM_OPS,
    _APPLE_GPU_EBM_LOSS_OPS,
    _APPLE_GPU_LOSS_COMPOSE_OPS,
    _APPLE_GPU_NORM_COMPOSE_OPS,
    _APPLE_GPU_ATTN_WRAPPER_OPS,
    _APPLE_GPU_LINEAR_ATTN_OPS,
    _APPLE_GPU_MASKED_ATTN_OPS,
    _APPLE_GPU_DELTA_ATTN_OPS,
    _APPLE_GPU_HYBRID_ATTN_OPS,
    _APPLE_GPU_SPARSE_ATTN_OPS,
    _APPLE_GPU_COMPOSITE_HELPER_OPS,
    _APPLE_GPU_RUNTIME_OPS,
    lane_for,
)


# ── Apple Value Target IR (sprint, 2026-06-03) ──────────────────────────────
# The value-preserving `-full` pipelines emit value-producing target ops that
# carry real SSA operands + results; the artifact pipelines emit attribute-only
# metadata ops.  These helpers let the front door (canonical_compile / JIT) tag
# the lowered module as `value_target_ir` vs `target_ir_artifact`, and let the
# runtime dispatcher read the dispatch tuple straight off each value op (the
# seam-closure contract: the IR names the C ABI `symbol` that executes it).
_APPLE_VALUE_OPS: tuple[str, ...] = (
    "tessera_apple.cpu.call",
    "tessera_apple.gpu.kernel_call",
    "tessera_apple.gpu.package_call",
)
_APPLE_ARTIFACT_OPS: tuple[str, ...] = (
    "tessera_apple.cpu.vector_op",
    "tessera_apple.cpu.accelerate_gemm",
    "tessera_apple.cpu.vector_reduce",
    "tessera_apple.gpu.metal_kernel",
)

# String attr `key = "value"` pairs inside an already-isolated attr dict.
# `(?:\\.|[^"\\])*` matches a quoted body with escaped quotes/backslashes, so a
# value containing JSON-like braces (e.g. argument_layout = "{\"buffers\":[…]}")
# round-trips intact.
# Keys may be dialect-prefixed (`tessera_apple.a_stride = 512`): the matmul2d
# view ABI rides the call that way, and a bare `\w+` used to capture only the
# suffix, so the dispatcher never saw the projected ABI (found 2026-09-15).
_APPLE_ATTR_RE = re.compile(r'([\w.]+)\s*=\s*"((?:\\.|[^"\\])*)"')
# Bool attrs print unquoted (`lower = true`).  Sprint 3: the linalg semantic
# attrs (lower/trans/unit_diag/full_matrices) ride the value op as BoolAttrs, so
# the extractor must surface them — runtime dispatch must not assume defaults.
_APPLE_BOOL_ATTR_RE = re.compile(r"([\w.]+)\s*=\s*(true|false)\b")
_APPLE_INT_ATTR_RE = re.compile(r"([\w.]+)\s*=\s*(-?\d+)\b")
_APPLE_FLOAT_ATTR_RE = re.compile(r"([\w.]+)\s*=\s*(-?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?)\s*:\s*f(?:32|64)\b")

_APPLE_VALUE_CPU_EXECUTABLE_SYMBOLS: frozenset[str] = frozenset(
    {
        "tessera_apple_cpu_cholesky_f32",
        "tessera_apple_cpu_tri_solve_f32",
        "tessera_apple_cpu_cholesky_solve_f32",
        "tessera_apple_cpu_lu_f32",
        "tessera_apple_cpu_qr_f32",
        "tessera_apple_cpu_svd_f32",
        "tessera_apple_cpu_gemm_f32",
        "tessera_apple_cpu_gemm_f32_batched",
        "tessera_apple_cpu_gemm_f16",
        "tessera_apple_cpu_gemm_bf16",
        "tessera_apple_cpu_softmax_f32",
    }
)

# Stage 16D: Apple GPU value executable truth is per C ABI symbol, not per op
# family. Symbols with status-returning/probed runtime helpers use those probes;
# legacy value symbols that predate probe helpers still require the runtime
# resolver to bind and are tracked as follow-ons for numerical-probe parity.
_APPLE_VALUE_GPU_SYMBOL_PROBES: Mapping[str, str] = {
    "tessera_apple_gpu_bmm_f32": "_apple_gpu_bmm_f32",
    "tessera_apple_gpu_bmm_f16": "_apple_gpu_bmm_f16",
    "tessera_apple_gpu_bmm_bf16": "_apple_gpu_bmm_bf16",
    "tessera_apple_gpu_tile_simdgroup_gemm_f16": "_apple_gpu_tile_simdgroup_gemm_available",
    "tessera_apple_gpu_tile_simdgroup_gemm_bf16": "_apple_gpu_tile_simdgroup_gemm_available",
    # APPLE-MATMUL2D-1: Metal 4 matmul2d reached through verified Target IR.
    "tessera_apple_gpu_mtl4_matmul2d_view": "_apple_gpu_mtl4_matmul2d_lane_available",
    "tessera_apple_gpu_mtl4_matmul2d_view_epilogue": "_apple_gpu_mtl4_matmul2d_lane_available",
    "tessera_apple_gpu_native_sparse_attn_f32": "_apple_gpu_native_sparse_attn_f32",
    "tessera_apple_gpu_flash_attn_gqa_f32": "_apple_gpu_flash_attn_gqa_f32",
    "tessera_apple_gpu_ppo_policy_loss_f32": "_apple_gpu_ppo_policy_loss_available",
    "tessera_apple_gpu_ppo_policy_loss_ex_f32": "_apple_gpu_ppo_policy_loss_ex_available",
    "tessera_apple_gpu_ebm_energy_quadratic_value_f32": "_apple_gpu_ebm_energy_quadratic_value_available",
    "tessera_apple_gpu_ebm_langevin_step_value_f32": "_apple_gpu_ebm_langevin_step_value_available",
    "tessera_apple_gpu_ebm_refinement_value_f32": "_apple_gpu_ebm_refinement_value_available",
    "tessera_apple_gpu_ebm_partition_exact_value_f32": "_apple_gpu_ebm_partition_exact_value_available",
    "tessera_apple_gpu_clifford_geo_product_cl30_value_f32": "_apple_gpu_clifford_geo_product_cl30_value_available",
}


def _scan_value_call_attr_dicts(ir_text: str) -> list[tuple[str, str]]:
    """Brace-safe scanner (Sprint 2, S2-1): for every value-op mnemonic, walk
    forward to its attribute dict and return ``(op_name, attr_dict_body)``.

    Replaces the old regex (which matched only same-line / no-nested-brace attr
    dicts).  Walks to the matching top-level ``}`` while *skipping braces inside
    quoted strings* (respecting ``\\`` escapes), so an ``argument_layout`` whose
    value is itself a JSON object with braces does not terminate the dict early.
    """
    found: list[tuple[int, str, str]] = []  # (position, op, attr_body)
    n = len(ir_text)
    for op in _APPLE_VALUE_OPS:
        start = 0
        while True:
            hit = ir_text.find(op, start)
            if hit < 0:
                break
            start = hit + len(op)
            i = ir_text.find("{", start)  # the op's attr dict opens here
            if i < 0:
                break
            # Walk to the matching close brace, honoring quoted strings + escapes.
            depth, j, in_str, esc = 0, i, False, False
            body_start = i + 1
            while j < n:
                ch = ir_text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        found.append((hit, op, ir_text[body_start:j]))
                        break
                j += 1
            start = j + 1
    found.sort(key=lambda t: t[0])  # source order, not grouped by op-type
    return [(op, body) for _, op, body in found]


def classify_apple_target_ir(ir_text: str) -> str:
    """Classify a lowered Apple module as 'value_target_ir' (contains
    value-producing call ops — the `-full` semantics-preserving lane),
    'target_ir_artifact' (attribute-only metadata ops — the inspection lane),
    or 'none'. Value classification wins if both appear."""
    if any(op in ir_text for op in _APPLE_VALUE_OPS):
        return "value_target_ir"
    if any(op in ir_text for op in _APPLE_ARTIFACT_OPS):
        return "target_ir_artifact"
    return "none"


def extract_apple_value_calls(ir_text: str) -> list[dict[str, object]]:
    """Read the dispatch tuple off every value-producing Apple target op.

    The runtime dispatcher consumes this: for cpu.call it invokes the named
    Accelerate/LAPACK C ABI `symbol`; for gpu.kernel_call / gpu.package_call it
    reports native_gpu execution only when ``status == "executable"``. Returns
    one dict per value op with at least {op, op_kind, symbol, status}.
    """
    calls: list[dict[str, object]] = []
    for op_name, attr_blob in _scan_value_call_attr_dicts(ir_text):
        attrs: dict[str, object] = {k: v for k, v in _APPLE_ATTR_RE.findall(attr_blob)}
        # Bool attrs (unquoted) — don't clobber a same-named string attr.
        for k, v in _APPLE_BOOL_ATTR_RE.findall(attr_blob):
            attrs.setdefault(k, v == "true")
        for k, v in _APPLE_FLOAT_ATTR_RE.findall(attr_blob):
            attrs.setdefault(k, float(v))
        for k, v in _APPLE_INT_ATTR_RE.findall(attr_blob):
            attrs.setdefault(k, int(v))
        # Consumers written against the old suffix-only capture (`stage_depth`,
        # `causal`, ...) keep working: the bare suffix is set when no attr owns it.
        for key, value in list(attrs.items()):
            if "." in key:
                attrs.setdefault(key.rsplit(".", 1)[1], value)
        attrs["op"] = op_name
        attrs.setdefault("status", "")
        calls.append(attrs)
    return calls


def _gpu_value_symbol_available(symbol: str) -> bool:
    probe_name = _APPLE_VALUE_GPU_SYMBOL_PROBES.get(symbol)
    if probe_name is None:
        return False
    try:
        from tessera import runtime as _rt

        probe = getattr(_rt, probe_name, None)
        if probe is None:
            return False
        return bool(probe())
    except Exception:
        return False


def apple_value_call_is_executable(call: Mapping[str, object]) -> bool:
    """Return true only for per-symbol allowlisted Apple value calls.

    ``status="executable"`` is necessary but not sufficient: the call must use
    the expected value-op mnemonic and a C ABI symbol on the exact CPU/GPU
    allowlist. GPU symbols also need their runtime resolver/probe to succeed, so
    a stub or stale dylib cannot become executable by metadata alone.
    """
    if call.get("status") != "executable":
        return False
    symbol = str(call.get("symbol") or "")
    op = str(call.get("op") or "")
    if op == "tessera_apple.cpu.call":
        return symbol in _APPLE_VALUE_CPU_EXECUTABLE_SYMBOLS
    if op == "tessera_apple.gpu.kernel_call":
        return _gpu_value_symbol_available(symbol)
    return False


def is_apple_gpu_mps_op(op_name: str) -> bool:
    """Return True when an op is dispatched via Metal Performance Shaders."""

    return op_name in _APPLE_GPU_MPS_OPS


def is_apple_gpu_msl_op(op_name: str) -> bool:
    """Phase 8.4: return True when an op is dispatched via a custom MSL kernel."""

    return op_name in _APPLE_GPU_MSL_OPS


def _is_apple_gpu_mps_executable(cpu_plan: CPUPlan | None) -> bool:
    """Phase 8.3 + 8.4: an apple_gpu plan is executable when:
      - it is a single op in the runtime envelope (matmul/gemm via MPS,
        rope/flash_attn/softmax/gelu via custom MSL), OR
      - it is a recognized op chain (Phase 8.4.3: matmul -> softmax fused
        into a single MSL kernel).

    Multi-op programs that don't match a recognized fusion pattern stay on
    the metal_artifact contract.

    Name kept for backward compatibility — it now spans MPS + MSL +
    fusion paths.
    """

    if cpu_plan is None or cpu_plan.target_kind != "apple_gpu":
        return False
    if len(cpu_plan.ops) == 1:
        return cpu_plan.ops[0].op_name in _APPLE_GPU_RUNTIME_OPS
    return _apple_gpu_chain_kind(cpu_plan) is not None


def _apple_gpu_matmul_dtype_suffix(cpu_plan: CPUPlan | None) -> str:
    """Phase 8.4.4 — extract the matmul element type from a CPUPlan and
    map it to the runtime symbol's dtype suffix.

    The graph IR operand types are strings like "tensor<*xf32>", "tensor<*xf16>",
    or "tensor<*xbf16>". The matching runtime symbol is one of:
      - tessera_apple_gpu_mps_matmul_f32   (Phase 8.3, native MPSDataTypeFloat32)
      - tessera_apple_gpu_mps_matmul_f16   (Phase 8.4.4, native MPSDataTypeFloat16)
      - tessera_apple_gpu_mps_matmul_bf16  (Phase 8.4.4, fp32-conversion path)

    Defaults to f32 when the operand type can't be parsed — matches the pre-
    Phase 8.4.4 behavior so existing single-op f32 programs are unchanged.
    """

    if cpu_plan is None or not cpu_plan.ops:
        return "f32"
    op = cpu_plan.ops[0]
    operand_types = list(getattr(op, "operand_types", ()) or ())
    for t in operand_types:
        if "bf16" in t:
            return "bf16"
        if "f16" in t and "bf16" not in t:
            return "f16"
    return "f32"


def _apple_gpu_chain_kind(cpu_plan: CPUPlan | None) -> str | None:
    """Phase 8.4.3 + 8.4.5: classify multi-op apple_gpu plans against the
    recognized fusion patterns. Returns one of:
      - "matmul_softmax_matmul": 3-op chain matmul -> softmax -> matmul
        (full attention block, Phase 8.4.5)
      - "matmul_softmax": 2-op chain matmul -> softmax (Phase 8.4.3)
      - None: plan doesn't match any recognized fusion pattern.

    Longer chains are checked first so the most-specific fusion wins.
    Each chain link enforces single-use consumer (the intermediate is
    materialized only inside the fused kernel, never observed elsewhere)
    and matching dtypes/axes.
    """

    if cpu_plan is None or cpu_plan.target_kind != "apple_gpu":
        return None
    ops = cpu_plan.ops

    def _operand_matches(consumer, expected_name: str) -> bool:
        if not consumer.operands:
            return False
        op0 = consumer.operands[0]
        if op0.startswith("%"):
            op0 = op0[1:]
        return op0 == expected_name

    def _softmax_axis_ok(softmax_op) -> bool:
        axis = softmax_op.kwargs.get("axis", -1) if hasattr(softmax_op, "kwargs") else -1
        if axis in {-1, None}:
            return True
        try:
            return int(axis) in {-1, 1}
        except (TypeError, ValueError):
            return False

    # Phase 8.4.8 (Stage 3 of the SwiGLU Performance Plan): 4-op fusion.
    # matmul(x, Wg) -> matmul(x, Wu) -> silu_mul(gate, up) -> matmul(_, Wd).
    # Both gate and up matmuls must consume the same `x` SSA value.
    if len(ops) == 4:
        m_gate, m_up, sm_op, m_down = ops[0], ops[1], ops[2], ops[3]
        # Single-use chain on intermediates: m_gate.result is consumed only
        # by silu_mul; m_up.result only by silu_mul; silu_mul.result only by
        # m_down. We can't ask the IR directly for use counts here, so
        # (mirroring the existing 2-op / 3-op detectors) the operand-name
        # equality check stands in as a structural single-use proxy.
        if (
            m_gate.op_name in {"tessera.matmul", "tessera.gemm"}
            and m_up.op_name in {"tessera.matmul", "tessera.gemm"}
            and sm_op.op_name == "tessera.silu_mul"
            and m_down.op_name in {"tessera.matmul", "tessera.gemm"}
            and m_gate.result
            and m_up.result
            and sm_op.result
            and len(m_gate.operands) >= 1
            and len(m_up.operands) >= 1
            and m_gate.operands[0] == m_up.operands[0]  # shared %x
            and len(sm_op.operands) == 2
            and _operand_matches(sm_op, m_gate.result)  # silu_mul[0] == gate
            # silu_mul[1] == up.result (operand 1, not 0).
            and (sm_op.operands[1].lstrip("%") == m_up.result)
            and _operand_matches(m_down, sm_op.result)
        ):
            return "swiglu"

    # Gated matmul (SwiGLU gate from PRIMITIVE ops, no down-proj):
    #   gate = matmul(x, Wg); up = matmul(x, Wu)   # share %x
    #   gact = f(gate)                              # unary activation
    #   out  = mul(gact, up)
    # Matched STRUCTURALLY (op order varies with how the gate is spelled) so the
    # plan routes to apple_gpu_mps; the runtime prepass
    # (discover_gated_matmul_regions) synthesizes the fused kernel. Distinct from
    # `swiglu` above (fused silu_mul op + down-projection).
    if len(ops) == 4:
        _MM = {"tessera.matmul", "tessera.gemm"}
        _ACTS = {"tessera.silu", "tessera.gelu", "tessera.relu", "tessera.sigmoid", "tessera.tanh"}
        _MULS = {"tessera.mul", "tessera.multiply"}
        mm_idx = [k for k in range(4) if ops[k].op_name in _MM]
        act_idx = [k for k in range(4) if ops[k].op_name in _ACTS]
        mul_idx = [k for k in range(4) if ops[k].op_name in _MULS]
        if len(mm_idx) == 2 and len(act_idx) == 1 and len(mul_idx) == 1:
            act, mul = ops[act_idx[0]], ops[mul_idx[0]]
            if act.operands and act.result and len(mul.operands) == 2:
                act_in = act.operands[0].lstrip("%")
                gate_mm = next((ops[k] for k in mm_idx if ops[k].result and ops[k].result == act_in), None)
                if gate_mm is not None:
                    up_mm = next(ops[k] for k in mm_idx if ops[k] is not gate_mm)
                    if (
                        gate_mm.operands
                        and up_mm.operands
                        and up_mm.result
                        and gate_mm.operands[0].lstrip("%") == up_mm.operands[0].lstrip("%")
                    ):
                        mul_ins = {o.lstrip("%") for o in mul.operands}
                        if mul_ins == {act.result, up_mm.result}:
                            return "gated_matmul"

    # Phase 8.4.5: 3-op fusion. matmul -> softmax -> matmul.
    if len(ops) == 3:
        m1, sm, m2 = ops[0], ops[1], ops[2]
        if (
            m1.op_name in {"tessera.matmul", "tessera.gemm"}
            and sm.op_name in {"tessera.softmax", "tessera.softmax_safe"}
            and m2.op_name in {"tessera.matmul", "tessera.gemm"}
            and m1.result
            and sm.result
            and _operand_matches(sm, m1.result)
            and _operand_matches(m2, sm.result)
            and _softmax_axis_ok(sm)
        ):
            return "matmul_softmax_matmul"

    # P6 (Metal 4 epilogue fusion): linear + bias + activation. Decomposed by
    # nn.functional.linear as gemm -> add(bias); an MLP block adds an activation:
    # gemm -> add(bias) -> {gelu | relu | silu}. Recognized STRUCTURALLY (the trace
    # leaves operand element types as `?`, so dtype is only known at call time).
    # The runtime dispatcher routes f16/bf16 to the MPP matmul2d epilogue (bias +
    # act fused in-register) and otherwise runs the matmul on MPS + bias/act —
    # either way correct, and a strict win over the all-numpy eager path these
    # multi-op chains hit today.
    _MM = {"tessera.matmul", "tessera.gemm"}
    _ACT = {"tessera.gelu": "matmul_bias_gelu", "tessera.relu": "matmul_bias_relu", "tessera.silu": "matmul_bias_silu"}
    if len(ops) == 3:
        m, addop, act = ops[0], ops[1], ops[2]
        if (
            m.op_name in _MM
            and addop.op_name == "tessera.add"
            and m.result
            and addop.result
            and _operand_matches(addop, m.result)
            and _operand_matches(act, addop.result)
            and act.op_name in _ACT
        ):
            return _ACT[act.op_name]
    if len(ops) == 2:
        m, addop = ops[0], ops[1]
        if m.op_name in _MM and addop.op_name == "tessera.add" and m.result and _operand_matches(addop, m.result):
            return "matmul_bias"

    # Phase 8.4.3 + 8.4.7: 2-op fusions. matmul -> {softmax | gelu | rmsnorm}.
    if len(ops) == 2:
        first, second = ops[0], ops[1]
        if (
            first.op_name in {"tessera.matmul", "tessera.gemm"}
            and first.result
            and _operand_matches(second, first.result)
        ):
            if second.op_name in {"tessera.softmax", "tessera.softmax_safe"} and _softmax_axis_ok(second):
                return "matmul_softmax"
            if second.op_name == "tessera.gelu":
                return "matmul_gelu"
            if second.op_name in {"tessera.rmsnorm", "tessera.rmsnorm_safe"}:
                return "matmul_rmsnorm"

    # General pointwise DAG (≥2 ops, every op in the pointwise-synthesizer
    # vocabulary) — checked LAST so the specific matmul-rooted chains above win.
    # Routes the program to apple_gpu_mps, where the runtime prepass
    # (discover_pointwise_graph) fuses it into one kernel; any op the prepass
    # declines still runs per-op on Metal (single pointwise ops are
    # mps-executable). The vocabulary is fusion's single source of truth, so the
    # routing recognizer and the prepass discoverer never drift.
    if len(ops) >= 2:
        from .fusion import is_pointwise_op

        if all(is_pointwise_op(op.op_name) for op in ops):
            return "pointwise"

    # General residency gate (2026-06-17): a multi-op program where EVERY op has
    # an Apple GPU dispatch lane runs per-op on Metal (each op dispatches to its
    # lane in the runtime per-op loop; the fusion prepass still fuses what it can).
    # Checked LAST so the specific fused chains above win. This keeps mixed
    # programs that interleave compute with structural ops (e.g.
    # matmul -> transpose -> gelu) on metal_runtime instead of demoting the whole
    # program to artifact_only just because the chain isn't a named fusion. An op
    # whose lane handler can't run a given case still falls back per-op (recorded),
    # never silently — so the program claim stays honest.
    if len(ops) >= 2 and all(lane_for(op.op_name) is not None for op in ops):
        return "per_op_metal"
    return None


def _backend_artifact_for(target_kind: str, cpu_plan: CPUPlan | None) -> LoweringArtifact | None:
    if cpu_plan is None:
        return None
    if target_kind == "apple_cpu":
        text = "\n".join(
            [
                'module attributes {tessera.ir.level = "backend", tessera.target = "apple_cpu", tessera.execution_mode = "cpu_accelerate"} {',
                '  "tessera_apple.cpu.runtime_pipeline"() {',
                '    pipeline = "tessera-lower-to-apple_cpu-runtime",',
                '    symbol = "tessera_apple_cpu_gemm_f32",',
                '    framework = "Accelerate",',
                '    abi = "cblas_sgemm",',
                '    dtype = "f32"',
                "  } : () -> ()",
                "}",
            ]
        )
        return LoweringArtifact("backend", text)
    if target_kind == "apple_gpu" and _is_apple_gpu_mps_executable(cpu_plan):
        # Pick the runtime symbol/framework pair based on which op (or chain)
        # is in the plan. Single-op cases route to one of the per-op kernels;
        # recognized fusion chains route to a fused kernel (Phase 8.4.3).
        chain = _apple_gpu_chain_kind(cpu_plan)
        # Optimizing-Compiler Plan F2 — matmul -> {gelu, rmsnorm} fuse via the
        # generic SYNTHESIZED epilogue kernel (one symbol, the epilogue carried
        # as a region descriptor) rather than a per-epilogue hand-written kernel.
        # matmul_softmax keeps its named kernel (its large-N threadgroup-tiled
        # path is not yet in the synthesizer).
        fused_epilogue = None
        if chain == "swiglu":
            symbol = "tessera_apple_gpu_swiglu_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
        elif chain == "matmul_softmax_matmul":
            symbol = "tessera_apple_gpu_matmul_softmax_matmul_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
        elif chain == "matmul_softmax":
            symbol = "tessera_apple_gpu_synth_matmul_epilogue_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
            fused_epilogue = "softmax"
        elif chain == "matmul_gelu":
            symbol = "tessera_apple_gpu_synth_matmul_epilogue_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
            fused_epilogue = "gelu"
        elif chain == "matmul_rmsnorm":
            symbol = "tessera_apple_gpu_synth_matmul_epilogue_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
            fused_epilogue = "rmsnorm"
        elif chain == "gated_matmul":
            # Gate from primitives — the runtime prepass synthesizes the fused
            # dual-weight kernel; name it here so the Target IR is descriptive.
            symbol = "tessera_apple_gpu_synth_gated_matmul_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
        elif chain == "pointwise":
            # General pointwise DAG — the runtime prepass synthesizes one fused
            # elementwise kernel; name it here so the Target IR is descriptive.
            symbol = "tessera_apple_gpu_synth_pointwise_f32"
            framework = "Metal"
            abi = "MSLComputePipelineState"
        elif chain == "per_op_metal":
            # General residency: every op has a GPU lane; the runtime dispatches
            # each op per-op on Metal (fusing sub-chains where possible). No single
            # fused symbol — the descriptor names the per-op-metal contract.
            symbol = "tessera_apple_gpu_per_op_metal"
            framework = "Metal"
            abi = "MSLComputePipelineState"
        elif chain in {"matmul_bias", "matmul_bias_gelu", "matmul_bias_relu", "matmul_bias_silu"}:
            # P6 — linear+bias(+act) fused via the MPP matmul2d epilogue (f16/bf16).
            dtype_suffix = _apple_gpu_matmul_dtype_suffix(cpu_plan)
            symbol = f"tessera_apple_gpu_mtl4_matmul2d_epilogue_{dtype_suffix}"
            framework = "MetalPerformancePrimitives"
            abi = "MTL4MatMul2dCooperative"
        else:
            only_op = cpu_plan.ops[0].op_name
            if only_op in _APPLE_GPU_MPS_OPS:
                # Phase 8.4.4 — pick the matmul symbol by element type. The
                # actual element type comes from the Graph IR operand types
                # ("tensor<*xf16>" etc); fall back to f32 if the parse fails.
                dtype_suffix = _apple_gpu_matmul_dtype_suffix(cpu_plan)
                symbol = f"tessera_apple_gpu_mps_matmul_{dtype_suffix}"
                framework = "MetalPerformanceShaders"
                abi = "MPSMatrixMultiplication"
            elif only_op == "tessera.rope":
                symbol = "tessera_apple_gpu_rope_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            elif only_op == "tessera.flash_attn":
                symbol = "tessera_apple_gpu_flash_attn_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            elif only_op in {"tessera.softmax", "tessera.softmax_safe"}:
                symbol = "tessera_apple_gpu_softmax_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            elif only_op == "tessera.gelu":
                symbol = "tessera_apple_gpu_gelu_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            elif only_op in _APPLE_GPU_OPTIMIZER_OPS:
                # Stateful p/g/m/v f32 update ABI, shared semantically with
                # the x86 AVX-512 and ROCm optimizer kernels.
                symbol = "tessera_apple_gpu_optimizer_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            elif only_op in _APPLE_GPU_SCATTER_OPS:
                symbol = "tessera_apple_gpu_scatter_f32"
                framework = "Metal"
                abi = "MSLComputePipelineState"
            else:
                symbol = "tessera_apple_gpu_unknown"
                framework = "Metal"
                abi = "unknown"
        descriptor_line = f'    fused_epilogue = "{fused_epilogue}",' if fused_epilogue is not None else None
        text = "\n".join(
            line
            for line in [
                'module attributes {tessera.ir.level = "backend", tessera.target = "apple_gpu", tessera.execution_mode = "metal_runtime"} {',
                '  "tessera_apple.gpu.runtime_pipeline"() {',
                '    pipeline = "tessera-lower-to-apple_gpu-runtime",',
                f'    symbol = "{symbol}",',
                descriptor_line,
                f'    framework = "{framework}",',
                f'    abi = "{abi}",',
                '    dtype = "f32"',
                "  } : () -> ()",
                "}",
            ]
            if line is not None
        )
        return LoweringArtifact("backend", text)
    return None


class GraphIRToolValidationError(GraphIRVerificationError):
    """``enable_tool_validation=True`` and ``tessera-opt`` did not accept the
    Graph IR artifact, or no runnable ``tessera-opt`` exists to ask."""


def _validate_graph_ir_with_tessera_opt(
    request: CompileRequest, graph_text: str,
) -> tuple[ToolInvocation, CompileTraceEvent]:
    """Parse and verify ``graph_text`` with ``tessera-opt``; raise on failure.

    No pipeline runs and ``--allow-unregistered-dialect`` is never passed: the
    question is whether the artifact is valid MLIR in the registered dialects,
    and an op no dialect declares is exactly the answer to report.
    """
    tool = _resolve_tessera_opt()
    input_hash = stable_hash(graph_text)
    if tool is None:
        raise GraphIRToolValidationError(
            f"Graph IR tool validation was requested for {request.function_name!r} "
            f"(target {request.target!r}), but no runnable tessera-opt was found "
            f"(set TESSERA_OPT, add it to PATH, or build build/tools/tessera-opt)")
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [tool, "-", "-o", os.devnull],
            input=graph_text,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GraphIRToolValidationError(
            f"Graph IR tool validation could not run {tool}: "
            f"{type(exc).__name__}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        first = next((line for line in lines if "error:" in line),
                     lines[0] if lines else f"returncode {proc.returncode}")
        raise GraphIRToolValidationError(
            f"tessera-opt rejected the Graph IR for {request.function_name!r} "
            f"(target {request.target!r}): {first}")
    invocation = ToolInvocation(
        tool=tool,
        pipeline_name="parse+verify",
        available=True,
        status="ok",
        elapsed_ms=elapsed_ms,
        stdout_hash=stable_hash(proc.stdout),
        stderr=proc.stderr.strip()[:1000],
    )
    event = CompileTraceEvent(
        pass_name="tessera-opt-parse-verify",
        target=request.target,
        input_hash=input_hash,
        output_hash=input_hash,
        elapsed_ms=elapsed_ms,
        status="tool-ok",
        metadata={"tool": tool},
    )
    return invocation, event


def _find_tessera_opt() -> str | None:
    env = os.environ.get("TESSERA_OPT")
    if env:
        return env
    found = shutil.which("tessera-opt")
    if found:
        return found
    return None


def _tessera_repo_root() -> Path | None:
    """Locate the Tessera repo root by walking up from this file until a
    directory containing both ``python/tessera`` and ``src/compiler`` is found.

    This is robust to where ``driver.py`` lives in the package tree (the old
    ``parents[2]`` assumption pointed at ``python/`` rather than the repo root,
    so the in-repo fallback never resolved). Returns None if no such ancestor
    exists (e.g. an installed wheel with no source tree alongside it)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "python" / "tessera").is_dir() and (parent / "src" / "compiler").is_dir():
            return parent
    return None


_opt_runs_cache: dict[str, bool] = {}


def _tessera_opt_runs(path: str) -> bool:
    """Whether this driver binary actually starts.

    The executable bit is not the question — a build directory from a previous
    toolchain keeps its executables, and they link a shared library that may no
    longer be installed. The process then dies in the dynamic loader before
    ``main`` (``Library not loaded: @rpath/libLLVM.<ver>.dylib``), and every
    caller sees a compiler that appears to exist and fails at everything.
    Result is cached: this runs on the compile path.
    """
    cached = _opt_runs_cache.get(path)
    if cached is None:
        try:
            cached = subprocess.run(
                [path, "--version"], capture_output=True,
                check=False, timeout=60,
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            cached = False
        _opt_runs_cache[path] = cached
    return cached


def _resolve_tessera_opt() -> str | None:
    """Find tessera-opt with precedence: TESSERA_OPT env, then PATH (both via
    _find_tessera_opt), then an in-repo platform build followed by the generic
    build.

    ``build-apple`` is preferred on Darwin source checkouts so a stale generic
    binary cannot silently win over the compiler that owns the active Apple
    backend — but preference alone once inverted the very guarantee it was
    written for: when the *platform* tree went stale instead (its LLVM
    uninstalled), it outranked a perfectly good generic build and every Apple
    lowering failed in dyld. Rank by preference, then take the first candidate
    that can actually run, which is the symmetric form of the same rule.
    """
    found = _find_tessera_opt()
    if found:
        return found
    repo = _tessera_repo_root()
    if repo is not None:
        build_dirs = ("build-apple", "build") if sys.platform == "darwin" else ("build",)
        for build_dir in build_dirs:
            built = repo / build_dir / "tools" / "tessera-opt" / "tessera-opt"
            if (built.is_file() and os.access(built, os.X_OK)
                    and _tessera_opt_runs(str(built))):
                return str(built)
    return None


def _lower_apple_value_target_ir(graph_text: str, target_kind: str) -> tuple[str | None, str | None]:
    """Run the value-preserving ``tessera-lower-to-apple_{cpu,gpu}-full``
    pipeline; return ``(value_ir, error_reason)``.

    On success ``error_reason`` is None. On any failure ``value_ir`` is None and
    ``error_reason`` is a short, named explanation (so the front door can record
    ``apple_value_target_ir_error`` rather than silently degrading to artifact
    metadata). Sprint 4 (S4): the failure path is observable, not silent."""
    if target_kind not in ("apple_cpu", "apple_gpu"):
        return None, f"value mode is only defined for apple_cpu/apple_gpu, not {target_kind!r}"
    tool = _resolve_tessera_opt()
    if not tool:
        return None, "tessera-opt not found (set TESSERA_OPT, add to PATH, or build build/tools/tessera-opt)"
    pipeline = f"tessera-lower-to-{target_kind}-full"
    # `graph_text` is expected to be the CANONICAL (parseable custom-assembly)
    # Graph IR render — `GraphIRModule.to_mlir(canonical=True)`. No text rewrite
    # happens here anymore: the previous `tessera.op(...)` -> `tessera.op ...`
    # regex was a fragile pre-parse seam (it mishandled nested operand parens and
    # — until recently — dotted op names). The canonical render emits the form the
    # parser already accepts, so the seam is gone.
    parse_text = graph_text
    try:
        # Sprint 9: the Apple value lane runs against the *registered* Tile IR
        # dialect — no `--allow-unregistered-dialect`. If a tile.* op were
        # unregistered, tessera-opt would now fail loudly (the guard test
        # `test_apple_value_lowering_uses_no_unregistered_dialect_flag` enforces
        # this is never reintroduced).
        proc = subprocess.run([tool, f"-{pipeline}", "-"], input=parse_text, capture_output=True, text=True, timeout=60)
    except Exception as exc:  # noqa: BLE001 — surface the reason, don't swallow
        return None, f"tessera-opt invocation failed: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        # Record the diagnostic itself (the first `error:` line carries the
        # stable code), not the trailing `note: see current operation` -- the
        # tail alone dropped every named refusal's code (APPLE-ACCUM-1 review).
        errors = [line for line in detail if " error: " in line or line.startswith("error:")]
        tail = errors[0] if errors else (detail[-1] if detail else f"returncode {proc.returncode}")
        return None, f"{pipeline} failed: {tail}"
    if not proc.stdout.strip():
        return None, f"{pipeline} produced empty output"
    return proc.stdout, None


def _maybe_dump_debug_artifacts(bundle: CompileArtifactBundle) -> None:
    debug_ir = os.environ.get("TESSERA_DEBUG_IR") == "1"
    dump_state = os.environ.get("TESSERA_DUMP_STATE") == "1"
    if not debug_ir and not dump_state:
        return
    dump_root = Path(os.environ.get("TESSERA_DUMP_DIR", Path(tempfile.gettempdir()) / "tessera_debug"))
    label = _safe_dump_label(bundle)
    out_dir = dump_root / label
    out_dir.mkdir(parents=True, exist_ok=True)
    if debug_ir:
        for artifact in bundle.lowering_artifacts():
            (out_dir / f"{artifact.level}.mlir").write_text(artifact.text + "\n", encoding="utf-8")
    if dump_state:
        (out_dir / "metadata.json").write_text(
            json.dumps(bundle.to_metadata(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out_dir / "trace.json").write_text(bundle.chrome_trace_json() + "\n", encoding="utf-8")


def _safe_dump_label(bundle: CompileArtifactBundle) -> str:
    function = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in bundle.request.function_name)
    return f"{function}-{bundle.request.target}-{bundle.request.graph_hash[:12]}"


__all__ = [
    "COMPILER_TRACE_SCHEMA_VERSION",
    "PIPELINE_BY_TARGET",
    "CompileArtifactBundle",
    "CompileRequest",
    "CompileTraceEvent",
    "GraphIRToolValidationError",
    "ToolInvocation",
    "compile_graph_module",
    "stable_hash",
]
