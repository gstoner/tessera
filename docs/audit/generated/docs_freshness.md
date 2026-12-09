# Documentation Freshness Dashboard

Generated from `python/tessera/compiler/docs_manifest.py`.  Don't edit by hand — regenerate via `python -c "from tessera.compiler.docs_manifest import render_dashboard; open('docs/audit/generated/docs_freshness.md', 'w').write(render_dashboard())"`.  Drift gated by `tests/unit/test_docs_freshness.py`.

Reference date for staleness: **2026-12-09**.

## Headline

- **192** docs catalogued across the canonical doc tree.
- **191** carry a `last_updated:` marker; **1** are undated (invisible to the freshness audit until tagged).
- **7** updated within the last 30 days.
- **101** older than 90 days; **14** older than 180 days.

## Undated docs (no parseable `last_updated`)

These docs need either YAML frontmatter (`last_updated: YYYY-MM-DD`) or a body-form `Last updated:` line to participate in the audit.  Until tagged, the freshness signal is unavailable.

- `docs/reference/tessera_frontend_lanes.md`

## Per-root inventory

### `docs/spec/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `APPLE_ARENA_NUMERICAL_POLICY.md` | - | 2026-09-12 | 88 | ✓ |
| `AUTODIFF_SPEC.md` | - | 2026-10-14 | 56 | ✓ |
| `CITL_ROCM_TRACE_PROFILER_SPEC.md` | Draft | 2026-08-06 | 125 | ✓ |
| `CLIFFORD_SPEC.md` | - | 2026-10-24 | 46 | ✓ |
| `COMPILER_REFERENCE.md` | Normative | 2026-06-25 | 167 | ✓ |
| `CONFORMANCE.md` | Normative | 2026-12-09 | 0 | ✓ |
| `CONTROL_FLOW_CONTRACT.md` | - | 2026-09-06 | 94 | ✓ |
| `EBM_SPEC.md` | - | 2026-10-24 | 46 | ✓ |
| `GA_EBM_EXECUTION_STATUS.md` | - | 2026-07-18 | 144 | ✓ |
| `GRAPH_IR_SPEC.md` | Normative | 2026-09-27 | 73 | ✓ |
| `LANGUAGE_AND_IR_SPEC.md` | Normative | 2026-10-24 | 46 | ✓ |
| `LANGUAGE_SPEC.md` | Normative | 2026-07-14 | 148 | ✓ |
| `LOWERING_PIPELINE_SPEC.md` | Normative | 2026-07-13 | 149 | ✓ |
| `MEMORY_MODEL_SPEC.md` | Normative | 2026-10-24 | 46 | ✓ |
| `NATIVE_ARTIFACT_SPEC.md` | Normative | 2026-07-19 | 143 | ✓ |
| `NATIVE_BOUNDED_QUERY_NORM.md` | - | 2026-10-19 | 51 | ✓ |
| `NATIVE_BOUNDED_SOURCE_ATTENTION_REVERSE.md` | - | 2026-10-19 | 51 | ✓ |
| `NATIVE_BOUNDED_SOURCE_OWNER.md` | - | 2026-10-19 | 51 | ✓ |
| `NATIVE_BOUNDED_SOURCE_PUBLIC.md` | - | 2026-10-19 | 51 | ✓ |
| `NATIVE_FP8_BLOCK_QUANT_FOUNDATION.md` | - | 2026-10-17 | 53 | ✓ |
| `NATIVE_GRAPH_SLICE_CONTRACT.md` | - | 2026-10-16 | 54 | ✓ |
| `NATIVE_NVFP4_BOUNDED_SOURCE_CONTRACT.md` | - | 2026-10-16 | 54 | ✓ |
| `NATIVE_PARENT_VIEW_CONTRACT.md` | - | 2026-10-17 | 53 | ✓ |
| `NATIVE_ROCM_SILU_MATH_CONTRACT.md` | - | 2026-10-16 | 54 | ✓ |
| `NATIVE_ROW_LOGICAL_PREFIX.md` | - | 2026-10-18 | 52 | ✓ |
| `NATIVE_SOURCE_ATTENTION_PROGRAM.md` | - | 2026-10-18 | 52 | ✓ |
| `NATIVE_TENSOR_FRAME_OWNER.md` | - | 2026-10-20 | 50 | ✓ |
| `NATIVE_TENSOR_JIT.md` | - | 2026-10-20 | 50 | ✓ |
| `NATIVE_TENSOR_PROGRAM_BOUNDED.md` | - | 2026-10-21 | 49 | ✓ |
| `NATIVE_TENSOR_PROGRAM_PACKAGE.md` | - | 2026-10-20 | 50 | ✓ |
| `NATIVE_TENSOR_PROGRAM_PIPELINE.md` | - | 2026-10-20 | 50 | ✓ |
| `PRODUCTION_COMPILER_PLAN.md` | Ratified | 2026-06-05 | 187 | ✓ |
| `PYTHON_API_SPEC.md` | Normative | 2026-10-15 | 55 | ✓ |
| `ROCM_FOLDED_INPUT_VIEWS.md` | - | 2026-10-16 | 54 | ✓ |
| `ROCM_MIXED_SCALAR_CONTRACTION.md` | - | 2026-10-18 | 52 | ✓ |
| `ROCM_SOURCE_PULLBACK.md` | - | 2026-10-18 | 52 | ✓ |
| `RUNTIME_ABI_SPEC.md` | Normative | 2026-07-18 | 144 | ✓ |
| `SHAPE_SYSTEM.md` | Normative | 2026-10-24 | 46 | ✓ |
| `SM120_ATTENTION_ROW_OWNER_CONTRACT.md` | - | 2026-10-17 | 53 | ✓ |
| `SM120_FP8_RHS_EDGE_CONTRACT.md` | - | 2026-10-26 | 44 | ✓ |
| `SM120_SAVED_LSE_STORAGE_CONTRACT.md` | - | 2026-10-26 | 44 | ✓ |
| `SM120_TYPED_ATTENTION_BACKWARD_CONTRACT.md` | - | 2026-10-17 | 53 | ✓ |
| `SM120_TYPED_ATTENTION_JVP_CONTRACT.md` | - | 2026-10-17 | 53 | ✓ |
| `TARGET_IR_SPEC.md` | Normative | 2026-08-24 | 107 | ✓ |
| `TILE_IR.md` | Normative | 2026-10-02 | 68 | ✓ |
| `VALIDATION_SPINE.md` | Normative | 2026-08-02 | 129 | ✓ |
| `VALUE_TARGET_IR_CONTRACT.md` | Normative | 2026-12-09 | 0 | ✓ |
| `ir/gfx1201_folded_fragment_schedule.md` | - | 2026-10-15 | 55 | ✓ |
| `ir/normalization_ad_accumulator_policy.md` | - | 2026-10-16 | 54 | ✓ |
| `ir/rocm_nvfp4_source_preserving_program.md` | - | 2026-10-16 | 54 | ✓ |
| `ir/sm120_activation_schedule_tile_contract.md` | - | 2026-10-15 | 55 | ✓ |
| `ir/sm120_native_tensor_result_contract.md` | - | 2026-10-18 | 52 | ✓ |
| `ir/sm120_paired_tensor_program_contract.md` | - | 2026-10-15 | 55 | ✓ |
| `ir/sm120_scalar_contraction_contract.md` | - | 2026-10-18 | 52 | ✓ |
| `ir/source_active_row_jvp.md` | - | 2026-10-16 | 54 | ✓ |

### `docs/guides/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `Tessera_Debugging_Tools_Guide.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Developer_Frontend_End_To_End.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Differentiable_NAS_Guide.md` | Draft | 2026-10-24 | 46 | ✓ |
| `Tessera_Error_Handling_And_Diagnostics_Guide.md` | Normative | 2026-10-24 | 46 | ✓ |
| `Tessera_Fault_Tolerance_And_Elasticity_Guide.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Inference_Server_Guide.md` | Informative | 2026-06-11 | 181 | ✓ |
| `Tessera_Production_Reliability_And_Chaos_Guide.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Profiler_Release_Gates.md` | Informative | 2026-08-06 | 125 | ✓ |
| `Tessera_Profiling_And_Autotuning_Guide.md` | Informative | 2026-08-06 | 125 | ✓ |
| `Tessera_QA_Reliability_Guide.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Runtime_ABI_Guide.md` | Tutorial | 2026-07-14 | 148 | ✓ |
| `Tessera_Tensor_Layout_And_Data_Movement_Guide.md` | Normative | 2026-07-14 | 148 | ✓ |
| `porting_advanced_examples.md` | Informative | 2026-09-21 | 79 | ✓ |

### `docs/programming_guide/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `Tessera_Goals.md` | Tutorial | 2026-07-14 | 148 | ✓ |
| `Tessera_Programming_Guide_Appendix_NVL72.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter10_Portability.md` | Tutorial | 2026-07-13 | 149 | ✓ |
| `Tessera_Programming_Guide_Chapter11_Conclusion.md` | Tutorial | 2026-07-14 | 148 | ✓ |
| `Tessera_Programming_Guide_Chapter1_Introduction_Overview.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter2_Programming_Model.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter3_Memory_Model.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter4_Execution_Model.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter5_Kernel_Programming.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter6_Numerics_Model.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter7_Autodiff.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter8_Layouts_Data_Movement.md` | Tutorial | 2026-06-11 | 181 | ✓ |
| `Tessera_Programming_Guide_Chapter9_Libraries_Primitives.md` | Tutorial | 2026-06-11 | 181 | ✓ |

### `docs/operations/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `Tessera_Standard_Operations.md` | Normative | 2026-07-13 | 149 | ✓ |
| `backend_local_proofs.md` | - | 2026-07-15 | 147 | ✓ |
| `release_gates.md` | Normative | 2026-07-13 | 149 | ✓ |

### `docs/architecture/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `Compiler/Tessera_Compiler_Architecture_Overview.md` | Informative | 2026-07-14 | 148 | ✓ |
| `Compiler/Tessera_Compiler_Frontend_Design_GraphIR.md` | Informative | 2026-07-14 | 148 | ✓ |
| `Compiler/Tessera_Compiler_ScheduleIR_Design.md` | Informative | 2026-07-14 | 148 | ✓ |
| `Compiler/Tessera_Compiler_TargetIR_Design.md` | Informative | 2026-07-14 | 148 | ✓ |
| `Compiler/Tessera_Compiler_TileIR_Design.md` | Informative | 2026-07-14 | 148 | ✓ |
| `Compiler/tessera_ir_layers.md` | Informative | 2026-07-13 | 149 | ✓ |
| `Compiler/tessera_tile_ir_documentation.md` | Informative | 2026-07-14 | 148 | ✓ |
| `README.md` | Informative | 2026-10-24 | 46 | ✓ |
| `Tessera_Kernel_Compilation_Stages_Overview.md` | Informative | 2026-10-24 | 46 | ✓ |
| `compiler_gaps_1_3_5_plan.md` | - | 2026-07-14 | 148 | ✓ |
| `compiler_test_architecture.md` | Normative | 2026-08-02 | 129 | ✓ |
| `distributed/megamoe.md` | - | 2026-06-09 | 183 | ✓ |
| `frontend_substrate_plan.md` | Active | 2026-10-24 | 46 | ✓ |
| `inference/serving.md` | - | 2026-07-13 | 149 | ✓ |
| `proposals/tile_fragment_abi.md` | Proposal | 2026-09-13 | 87 | ✓ |
| `proposals/tiled_ssd_tile_ir_schedule.md` | - | 2026-07-14 | 148 | ✓ |
| `stencil_materialize_and_window_lowering.md` | Informative | 2026-10-24 | 46 | ✓ |
| `system_overview.md` | Informative | 2026-06-11 | 181 | ✓ |
| `tessera_target_ir_usage_guide.md` | Informative | 2026-10-24 | 46 | ✓ |
| `workloads/attention-family.md` | Planning | 2026-07-14 | 148 | ✓ |
| `workloads/dflash.md` | - | 2026-07-14 | 148 | ✓ |
| `workloads/msa-cuda-phase3.md` | - | 2026-07-13 | 149 | ✓ |
| `workloads/msa.md` | - | 2026-07-13 | 149 | ✓ |

### `docs/reference/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `tessera-api-reference.md` | Informative | 2026-07-13 | 149 | ✓ |
| `tessera_frontend_lanes.md` | - | _undated_ | - | _body_ |
| `tessera_tensor_attributes.md` | Normative | 2026-10-24 | 46 | ✓ |

### `docs/audit/`

| Path | status | last_updated | days stale | frontmatter |
|------|--------|--------------|-----------:|--|
| `MASTER_AUDIT.md` | - | 2026-09-27 | 73 | ✓ |
| `README.md` | - | 2026-09-06 | 94 | ✓ |
| `backend/BACKEND_AUDIT.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/E2E_COMPILATION_AUDIT.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/README.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/X86_AVX512_ABI_INVENTORY.md` | - | 2026-07-22 | 140 | ✓ |
| `backend/apple/APPLE_AUDIT.md` | - | 2026-09-25 | 75 | ✓ |
| `backend/apple/MPSGRAPH_RUNTIME_GLASS_JAWS.md` | - | 2026-07-13 | 149 | ✓ |
| `backend/apple/README.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/apple/todo.md` | - | 2026-10-21 | 49 | ✓ |
| `backend/nvidia/BLACKWELL_SM120_EXECUTION_PLAN.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/nvidia/NVIDIA_AUDIT.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/nvidia/SM120_DIFFERENTIATION_DASHBOARD.md` | - | 2026-09-27 | 73 | ✓ |
| `backend/nvidia/VERIFY_TARGET_IR_TAIL.md` | - | 2026-07-13 | 149 | ✓ |
| `backend/nvidia/spikes/sm120_mma_sync/README.md` | - | 2026-06-24 | 168 | ✓ |
| `backend/nvidia/todo.md` | - | 2026-12-09 | 0 | ✓ |
| `backend/rocm/GEMM_PERF_LADDER.md` | - | 2026-08-04 | 127 | ✓ |
| `backend/rocm/GFX125X_CDNA5_COMPILER_REFERENCE.md` | - | 2026-08-14 | 117 | ✓ |
| `backend/rocm/GIN_EXACT_DEVICE_RUNBOOK.md` | - | 2026-08-09 | 122 | ✓ |
| `backend/rocm/NATIVE_RDNA4_COMMISSIONING.md` | - | 2026-09-15 | 85 | ✓ |
| `backend/rocm/ROCM_AUDIT.md` | - | 2026-09-21 | 79 | ✓ |
| `backend/rocm/ROCM_LANE_MAP.md` | - | 2026-09-26 | 74 | ✓ |
| `backend/rocm/ROCM_PATTERNS_FROM_AMD_ECOSYSTEM.md` | - | 2026-07-28 | 134 | ✓ |
| `backend/rocm/STRIX_HALO_EXECUTION_PLAN.md` | - | 2026-09-05 | 95 | ✓ |
| `backend/rocm/todo.md` | - | 2026-12-09 | 0 | ✓ |
| `backend/x86/todo.md` | - | 2026-10-21 | 49 | ✓ |
| `compiler/AMD_KERNEL_COMPILER_SURVEY.md` | - | 2026-09-22 | 78 | ✓ |
| `compiler/ANN_CALCULUS_DESIGN_SPIKE.md` | - | 2026-09-04 | 96 | ✓ |
| `compiler/AR_DECODE_PROGRAM_PLAN.md` | - | 2026-11-22 | 17 | ✓ |
| `compiler/AUTODIFF_ARCHITECTURE_REVIEW.md` | - | 2026-09-06 | 94 | ✓ |
| `compiler/AUTODIFF_EXECUTION_PLAN.md` | - | 2026-10-23 | 47 | ✓ |
| `compiler/AUTODIFF_NEXTGEN_PLAN.md` | - | 2026-09-06 | 94 | ✓ |
| `compiler/AUTODIFF_UNIFICATION_PLAN.md` | - | 2026-09-06 | 94 | ✓ |
| `compiler/BLOCK_ATTNRES_ROCM_PLAN.md` | - | 2026-09-09 | 91 | ✓ |
| `compiler/COMPILER_ARCHITECTURE_SWEEP.md` | - | 2026-09-09 | 91 | ✓ |
| `compiler/COMPILER_AUDIT.md` | - | 2026-09-16 | 84 | ✓ |
| `compiler/COMPILER_REFACTOR_PLAN.md` | - | 2026-09-08 | 92 | ✓ |
| `compiler/COMPILER_THEORY_OF_OPERATION.md` | - | 2026-07-28 | 134 | ✓ |
| `compiler/CORE_SUBSTRATE_VIEW.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/CUTE_IR_ASSESSMENT.md` | - | 2026-08-24 | 107 | ✓ |
| `compiler/DIFFERENTIABLE_PROGRAMMING_REVIEW.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/EGGROLL_SUPPORT_PLAN.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/EVALUATOR_PLAN.md` | - | 2026-10-06 | 64 | ✓ |
| `compiler/FIVE_SLICE_STATUS_20261007.md` | - | 2026-10-21 | 49 | ✓ |
| `compiler/FORGE_ASSESSMENT.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/FRONTEND_GRAPH_SCHEDULE_REVIEW.md` | - | 2026-08-02 | 129 | ✓ |
| `compiler/FRONT_END_LOWERING_ASSESSMENT.md` | - | 2026-09-03 | 97 | ✓ |
| `compiler/FUNCTIONAL_ANALYSIS_TSOL_PLAN.md` | - | 2026-09-06 | 94 | ✓ |
| `compiler/GAME_THEORY_PLAN.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/HEAP_BARRIER_ARCHITECTURE_REVIEW.md` | - | 2026-09-11 | 89 | ✓ |
| `compiler/INTEGRATED_COMPILER_LOG.md` | - | 2026-11-07 | 32 | ✓ |
| `compiler/INTEGRATED_COMPILER_PLAN.md` | - | 2026-11-07 | 32 | ✓ |
| `compiler/INTRA_KERNEL_FEEDBACK_PLAN.md` | - | 2026-09-23 | 77 | ✓ |
| `compiler/IR_STACK_INTEGRATION_REVIEW.md` | - | 2026-08-02 | 129 | ✓ |
| `compiler/LEAN_VALIDATION_PILOT_PLAN.md` | - | 2026-11-23 | 16 | ✓ |
| `compiler/LSE_CHECKPOINT_CONTRACT.md` | - | 2026-07-27 | 135 | ✓ |
| `compiler/MATH_SOURCE_WORKSTREAM.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/MATRIX_CALCULUS_REVIEW.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/MLIR_NATIVE_FOUNDATION_SURVEY.md` | - | 2026-11-03 | 36 | ✓ |
| `compiler/ODS_OP_CONNECTION_TRIAGE.md` | - | 2026-09-28 | 72 | ✓ |
| `compiler/OPTIMIZING_COMPILER_PLAN.md` | - | 2026-08-08 | 123 | ✓ |
| `compiler/PDE_STENCIL_CAPABILITY_PLAN.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/README.md` | - | 2026-11-22 | 17 | ✓ |
| `compiler/RIEMANNIAN_OT_PLAN.md` | - | 2026-09-07 | 93 | ✓ |
| `compiler/SCHEDULE_OBJECT_DESIGN.md` | - | 2026-08-16 | 115 | ✓ |
| `compiler/SEQUENCE_MIXER_ENGINEERING_PLAN.md` | - | 2026-09-10 | 90 | ✓ |
| `compiler/SEQUENCE_MIXER_THEORY.md` | - | 2026-09-08 | 92 | ✓ |
| `compiler/SPARDA_REVIEW.md` | - | 2026-08-12 | 119 | ✓ |
| `compiler/TARGET_IR_REVIEW.md` | - | 2026-09-06 | 94 | ✓ |
| `compiler/TILERT_ASSESSMENT.md` | - | 2026-09-05 | 95 | ✓ |
| `compiler/TILESIGHT_ASSESSMENT.md` | - | 2026-07-30 | 132 | ✓ |
| `compiler/W1_1_TYPING_DESIGN.md` | - | 2026-10-11 | 59 | ✓ |
| `compiler/W4_ADMISSIBLE_EFFECTS_PLAN.md` | - | 2026-08-25 | 106 | ✓ |
| `compiler/compiler_enhancement.md` | - | 2026-09-08 | 92 | ✓ |
| `compiler/native_public_jvp_integration_plan.md` | - | 2026-10-14 | 56 | ✓ |
| `coverage/COVERAGE_AUDIT.md` | - | 2026-10-11 | 59 | ✓ |
| `domain/DOMAIN_AUDIT.md` | - | 2026-09-16 | 84 | ✓ |
| `domain/EBM_NATIVE_LOOP_ARCHITECTURE.md` | - | 2026-09-16 | 84 | ✓ |
| `domain/GA_EBM_ARCHITECTURE_REVIEW.md` | - | 2026-09-16 | 84 | ✓ |
| `roadmap/CF_CROSS_ELEMENT_PLAN.md` | - | 2026-06-30 | 162 | ✓ |
| `roadmap/MODEL_CLASS_ROADMAP.md` | - | 2026-08-12 | 119 | ✓ |
| `roadmap/ROADMAP_AUDIT.md` | - | 2026-08-11 | 120 | ✓ |
