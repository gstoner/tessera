
set(LLVM_LINK_COMPONENTS Support)

add_library(TesseraPasses
  # Phase 1
  CanonicalizeTesseraIR.cpp
  DecomposeCompositeOpsPass.cpp
  VerifyTesseraIR.cpp
  MigrateTesseraIR.cpp
  Passes.cpp

  # Phase 2 lowering chain
  DistributionLoweringPass.cpp
  SemanticEffects.cpp
  GraphDataflow.cpp
  RegionAdjointInterface.cpp
  EffectAnnotationPass.cpp
  TilingPass.cpp
  TileToX86Pass.cpp
  X86GenerateElementwisePass.cpp

  # Phase 0 production spine — Graph IR → upstream linalg
  # (docs/spec/PRODUCTION_COMPILER_PLAN.md).
  TesseraToLinalgPass.cpp

  # CF0 — control-flow target guard (CONTROL_FLOW_AND_DEEPSEEK_ACCELERATION_PLAN)
  ControlFlowTargetGuardPass.cpp
  # CF2 — control-flow → scf lowering (control_for → scf.for)
  LowerControlFlowToSCFPass.cpp
  # CF4a — decode the control_for op-list payload into a real @body func
  MaterializeControlPayloadPass.cpp

  # Phase 3 GPU / FA-4 Tile IR lowering
  TileIRLoweringPass.cpp

  # Phase 4 distributed training
  GPUCollectiveInsertionPass.cpp
  AwaitSinkingPass.cpp
  PipelineStageInsertionPass.cpp

  # Phase F4 autodiff (reverse-mode via AdjointInterface).
  # ODS scaffold lives at src/compiler/ir/include/Tessera/AdjointInterface.td.
  AutodiffPass.cpp
  NativeTapeToGPUPass.cpp
  RowProgramToGPUPass.cpp
  DeviceClockSpanPass.cpp
  AutodiffPairedPass.cpp
  AutodiffForwardPass.cpp

  # Phase F5 — adjoint collective insertion (runs after AutodiffPass).
  AdjointCollectiveInsertionPass.cpp

  # Phase F2 (IR form) — activation rematerialization (runs after AutodiffPass).
  ActivationRematerializationPass.cpp
  TrainingStepFusionPass.cpp

  # Phase 8.4.8 — SwiGLU fusion (Stage 2b of SwiGLU Performance Plan).
  SwigluFusionPass.cpp

  # attention_variants_plan, MLA-1 — DeepSeek MLA decode fusion.
  MLAFusionPass.cpp

  # attention_variants_plan, NSA-4 — DeepSeek NSA fusion.
  NativeSparseAttnFusionPass.cpp

  # attention-family plan — Lightning / Delta / hybrid pass slots.
  AttentionFamilyPasses.cpp

  # Stage 13 — RL policy-loss compiler visibility / decomposition markers.
  RLLossDecomposePass.cpp
  VarlenSdpaDecomposePass.cpp

  # Sprint V2 (2026-05-22) — layout legality skeleton (SHAPE_SYSTEM §11.2 closure).
  LayoutLegalityPass.cpp
  LayoutAssignmentPass.cpp
  X86GraphLayoutMaterializationPass.cpp
  NVIDIAGraphLayoutMaterializationPass.cpp
  # 2026-07-08 — Tile IR global buffer assignment/reuse (Workstream H / W3).
  TileBufferReusePass.cpp
  # 2026-07-08 — realize the reuse plan into a concrete SMEM/TMEM arena (consumer).
  TileBufferArenaPass.cpp
  # 2026-06-19 — dtype / aliasing / buffer-binding contracts (Decision #15a).
  IRContractLegalityPass.cpp
  MetadataObligationPass.cpp
  # 2026-06-23 — C2: barriers as a layout-reuse correctness property (TIRx review).
  TileBarrierReuseLegalityPass.cpp
  # 2026-06-23 — C3: typed barriers + PipelineState cross-op legality (TIRx review).
  TilePipelineLegalityPass.cpp
  # 2026-06-23 — C4: compute/storage dtype legalize split (Decision #15a, TIRx review).
  DtypeLegalizePass.cpp
  LowpConversionsPass.cpp
  # 2026-06-23 — C6: warp-spec structural diagnostics (TIRx debugging appendix).
  TileDataflowLegalityPass.cpp
  WarpSpecLegalityPass.cpp
  # 2026-06-23 — pipeline-parallel: real stage partitioning + 1F1B schedule proof.
  PipelineStagePartitionPass.cpp
  PipelineScheduleLegalityPass.cpp

  # Sprint V5 (2026-05-22) — symbolic dim equality verifier (SHAPE_SYSTEM §11.2 closure).
  SymbolicDimEqualityPass.cpp

  # Phase 6 diagnostics
  ${CMAKE_SOURCE_DIR}/src/compiler/diagnostics/ShapeInferencePass.cpp
  ${CMAKE_SOURCE_DIR}/src/compiler/diagnostics/ErrorReporter.cpp

  ${CMAKE_SOURCE_DIR}/src/compiler/tile_opt_fa4/lib/WarpSpecializationPass.cpp
  ${CMAKE_SOURCE_DIR}/src/compiler/tile_opt_fa4/lib/AsyncCopyLoweringPass.cpp
  ${CMAKE_SOURCE_DIR}/src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVWGMMALoweringPass.cpp
  ${CMAKE_SOURCE_DIR}/src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVTMADescriptorPass.cpp
  ${CMAKE_SOURCE_DIR}/src/compiler/codegen/tessera_gpu_backend_NVIDIA/NVFlashAttnKernelEmitter.cpp
)

target_include_directories(TesseraPasses
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../compiler/ir/include
    ${CMAKE_CURRENT_BINARY_DIR}/../../compiler/ir
    ${CMAKE_CURRENT_SOURCE_DIR}/../../compiler/tile_opt_fa4/include
)

# TileToX86Pass must declare TesseraX86Dialect before pass execution.  Keep the
# dependency optional: builds without the x86 Target IR retain the pass name,
# but invoking it fails closed before rewriting the module.
if(TARGET TesseraX86IR)
  target_compile_definitions(TesseraPasses PRIVATE
    TESSERA_HAS_X86_TARGET_IR=1)
  target_link_libraries(TesseraPasses PRIVATE TesseraX86IR)
endif()

# Phase F4 / AD-CORE-LINEAR-1 — pass bodies need both generated derivative
# interface headers before compiling.
add_dependencies(TesseraPasses
  TesseraAdjointInterfaceTableGen
  TesseraLinearTransposeInterfaceTableGen
  TesseraTangentInterfaceTableGen
)

target_link_libraries(TesseraPasses
  PUBLIC
    TesseraIR
    TesseraScheduleIR
    TesseraPM
    TesseraCollectiveDialect
    MLIRIR
    MLIRAnalysis
    MLIRPresburger
    MLIRPass
    MLIRParser
    MLIRSupport
    MLIRTransforms
    # Phase 2 dialect dependencies
    MLIRFuncDialect
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRDLTIDialect
    MLIRSCFDialect
    MLIRTensorDialect
    MLIRLinalgDialect
    MLIRMathDialect
    # X86-ISA-TIER-1 V2 generated kernels -> LLVM dialect
    MLIRArithToLLVM
    MLIRControlFlowToLLVM
    MLIRFuncToLLVM
    MLIRMathToLLVM
    MLIRMathTransforms
    MLIRVectorToLLVMPass
    MLIRReconcileUnrealizedCasts
    MLIRSCFToControlFlow
    MLIRMemRefDialect
    MLIRBufferizationDialect
    MLIRBufferizationTransforms
    # Phase 3 dialect dependencies
    TesseraAttnDialect
    MLIRNVVMDialect
    MLIRNVGPUDialect
    MLIRGPUDialect
)

mlir_check_all_link_libraries(TesseraPasses)
