
#include "Tessera/Transforms/Passes.h"
#include "tessera/ProgrammingModel/PMPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace tessera {

// Opt-in knob for the named lowering pipelines: run LayoutAssignmentPass
// (seed kernel layouts → propagate through pointwise → insert
// `tessera.cast{layout}` markers) immediately before LayoutLegalityPass, so the
// two-sided layout contract (assign + verify) executes inside the pipeline.
//
// Layout assignment defaults on where a named pipeline has an immediate
// physical cast consumer: x86 and NVIDIA. ROCm consumes structured
// #tile.layout in its backend pipeline; Apple owns its Graph-layout boundary.
struct TesseraLoweringPipelineOptions
    : public PassPipelineOptions<TesseraLoweringPipelineOptions> {
  Option<bool> assignLayouts{
      *this, "assign-layouts",
      llvm::cl::desc("Run LayoutAssignmentPass before layout legality "
                     "(default on for x86/NVIDIA physical consumers)."),
      llvm::cl::init(false)};
  // Legacy force-on switch retained for command-line compatibility. The normal
  // path now uses per-target defaults: x86/NVIDIA enable compute legalization.
  // NVIDIA's scale-bearing launch kernels consume terminal pack descriptors,
  // but the generic value-level Tile path has no scale ABI, so terminal
  // packing remains opt-in there. ROCm defaults both stages on in its backend
  // pipeline, immediately followed by StoragePackConsume.
  Option<bool> legalizeDtypes{
      *this, "legalize-dtypes",
      llvm::cl::desc("Run compute-legalize (early) + storage-legalize "
                     "(terminal), overriding per-target defaults."),
      llvm::cl::init(false)};
};

struct TargetDtypeLegalizationDefaults {
  bool compute;
  bool storage;
};

static TargetDtypeLegalizationDefaults
dtypeLegalizationDefaults(llvm::StringRef target) {
  if (target == "x86")
    return {/*compute=*/true, /*storage=*/false};
  if (target.starts_with("nvidia_"))
    return {/*compute=*/true, /*storage=*/true};
  return {/*compute=*/false, /*storage=*/false};
}

static bool computeLegalizationEnabled(
    const TesseraLoweringPipelineOptions &opts, llvm::StringRef target) {
  return opts.legalizeDtypes || dtypeLegalizationDefaults(target).compute;
}

static bool storageLegalizationEnabled(
    const TesseraLoweringPipelineOptions &opts, llvm::StringRef target) {
  return opts.legalizeDtypes || dtypeLegalizationDefaults(target).storage;
}

static bool layoutAssignmentEnabled(
    const TesseraLoweringPipelineOptions &opts, llvm::StringRef target) {
  return opts.assignLayouts || target == "x86" || target.starts_with("nvidia_");
}

// Shared Graph IR pre-lowering stage (audit 2026-06-10). Previously this
// sequence was copy-pasted into tessera-lower-to-x86, tessera-lower-to-gpu,
// and the CUDA-13 pipeline builder — adding a fusion pass required three
// edits. It also gains the standard upstream cleanup that no named pipeline
// scheduled before: canonicalizer (folding + DCE of unused Pure ops) and CSE
// (dedup of repeated pure computations), run AFTER the Tessera fusion passes
// so lowering sees fused, deduplicated IR.
static void addGraphIRPreLoweringPasses(OpPassManager &pm) {
  pm.addPass(createEffectAnnotationPass());
  pm.addPass(createCanonicalizeTesseraIRPass());
  pm.addPass(createSwigluFusionPass());
  pm.addPass(createMLAFusionPass());
  pm.addPass(createNativeSparseAttnFusionPass());
  pm.addPass(createHybridAttnExpandPass());
  pm.addPass(createLightningAttnFusionPass());
  pm.addPass(createDeltaAttnChunkingPass());
  pm.addPass(createLookaheadSparseAttnExpandPass());
  pm.addPass(createTrainingStepFusionPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
}

// NVIDIA-E2E-2: the named exact-SM front pipelines must not inherit SM90 pass
// options by alias.  SM90 may consume the proven legacy WGMMA/FlashAttention
// marker lowering.  SM100 and SM120 retain typed tile.mma/attention carriers
// for their architecture-owned backend passes; treating either as Hopper
// WGMMA would encode an unsupported physical schedule.
static void addCUDA13PipelineForSM(
    OpPassManager &pm, const TesseraLoweringPipelineOptions &opts, int sm,
    llvm::StringRef target) {
  if (sm == 120)
    pm.addPass(createTileIRLoweringPass(sm, /*canonicalRecoveryOnly=*/true));
  addGraphIRPreLoweringPasses(pm);
  pm.addPass(createLowerControlFlowToSCFPass());
  pm.addPass(createDistributionLoweringPass());
  if (layoutAssignmentEnabled(opts, target))
    pm.addPass(createLayoutAssignmentPass());
  pm.addPass(createLayoutLegalityPass());
  if (layoutAssignmentEnabled(opts, target))
    pm.addPass(createNVIDIAGraphLayoutMaterializationPass());
  if (computeLegalizationEnabled(opts, target))
    pm.addPass(createComputeLegalizePass());
  pm.addPass(createIRContractLegalityPass());
  pm.addPass(createSymbolicDimEqualityPass());
  // W1.3 / Decision #32 — bracket the Graph -> Tile boundary. Registering
  // these standalone was not enough (PR #500 review): production
  // compilation got no boundary checking, and a future metadata drop
  // would stay silent unless a caller reproduced the fixture's CLI by
  // hand. The record pass only stamps a module attribute, so the cost is
  // one walk.
  pm.addPass(createRecordMetadataPass());
  // SM120 matmul producers must enter the typed fragment route before the
  // generic tensor-valued Tile fallback. The PM passes retain Graph lineage,
  // select a checked architecture schedule, and materialize pointer-backed
  // tile.view -> fragment_pack -> tile.mma producers. Unsupported schedules
  // fail at Graph->Schedule rather than emitting a tensor-valued MMA that the
  // SM120 backend cannot legally consume.
  if (sm == 120) {
    pm.addPass(createPMV11VerifierPass());
    pm.addPass(createGraphToSchedulePass());
    pm.addPass(createScheduleToTilePass());
    pm.addPass(mlir::createCanonicalizerPass());
  }
  pm.addPass(createTileIRLoweringPass(sm));
  pm.addPass(createVerifyMetadataObligationPass());
  pm.addPass(createControlFlowTargetGuardPass(target));
  pm.addPass(createWarpSpecializationPass());
  pm.addPass(
      createTileDataflowLegalityPass(TileRelationalStage::PreLowering));
  pm.addPass(createAsyncCopyLoweringPass(sm));
  if (sm == 90)
    pm.addPass(createNVWGMMALoweringPass(sm));
  pm.addNestedPass<func::FuncOp>(createNVTMADescriptorPass());
  // P1a (2026-08-15): derived sync legality over the fully retrofitted
  // barriers/tokens — arrive→wait pairing, barrier origin, ring advancement,
  // SSA-keyed expect agreement across block-argument edges.
  pm.addPass(createTileDataflowLegalityPass(TileRelationalStage::Final));
  if (sm == 90)
    pm.addPass(createNVFlashAttnKernelEmitterPass(sm));
  if (storageLegalizationEnabled(opts, target)) {
    pm.addPass(createStorageLegalizePass(target));
    if (target.starts_with("nvidia_"))
      pm.addPass(createStoragePackConsumePass());
  }
}

namespace {

constexpr StringLiteral kX86ExecutablePipeline = "tessera-x86-executable";

struct X86ExecutablePipelineOptions
    : public PassPipelineOptions<X86ExecutablePipelineOptions> {
  Option<std::string> family{
      *this, "family", llvm::cl::desc("registered x86 physical family plugin"),
      llvm::cl::init("matmul")};
  Option<std::string> input{
      *this, "input", llvm::cl::desc("producer level: tile"),
      llvm::cl::init("tile")};
  Option<std::string> output{
      *this, "output", llvm::cl::desc("terminal artifact level: target"),
      llvm::cl::init("target")};
  Option<std::string> arch{
      *this, "arch", llvm::cl::desc("exact x86 architecture package"),
      llvm::cl::init("x86_64_avx512")};
  Option<std::string> level{
      *this, "level",
      llvm::cl::desc("x86-64 level for generated kernels (X86-ISA-TIER-1 V2); "
                     "empty = the prebuilt shared object"),
      llvm::cl::init("")};
};

static bool isRegisteredX86Family(StringRef family) {
  static constexpr StringLiteral families[] = {
      "alibi", "argreduce", "attention", "attention_backward", "clifford",
      "coalition_butterfly", "deltanet", "ebm", "elementwise",
      "es_low_rank_correction", "fft",
      "kv_cache", "linalg",
      "loss", "matmul", "moe", "movement", "norm", "optimizer",
      "quantization", "reduction", "rng", "rope", "scan", "softmax",
      "solver_ift", "sort", "sparse", "spectral_backward", "ssm",
      "tridiagonal_solve"};
  return llvm::is_contained(families, family);
}

static StringRef directCarrierForX86Family(StringRef family) {
  if (family == "matmul")
    return "tile.matmul_kernel";
  if (family == "softmax")
    return "tile.softmax_kernel";
  if (family == "reduction")
    return "tile.reduce_kernel";
  if (family == "attention")
    return "tile.attention_kernel";
  if (family == "attention_backward")
    return "tile.attention_backward_kernel";
  if (family == "spectral_backward")
    return "tile.spectral_backward_kernel";
  if (family == "solver_ift")
    return "tile.solver_ift_kernel";
  if (family == "es_low_rank_correction")
    return "tile.es_low_rank_correction_kernel";
  if (family == "tridiagonal_solve")
    return "tile.tridiagonal_solve_kernel";
  if (family == "coalition_butterfly")
    return "tile.coalition_butterfly_kernel";
  if (family == "elementwise")
    return "tile.elementwise_kernel";
  if (family == "argreduce")
    return "tile.argreduce_kernel";
  if (family == "scan")
    return "tile.scan_kernel";
  if (family == "norm")
    return "tile.norm_kernel";
  if (family == "rope")
    return "tile.rope_kernel";
  if (family == "alibi")
    return "tile.alibi_kernel";
  return "tile.x86_abi_kernel";
}

static bool isX86FamilyCarrier(Operation *op) {
  StringRef name = op->getName().getStringRef();
  return name == "tile.matmul_kernel" || name == "tile.softmax_kernel" ||
         name == "tile.reduce_kernel" || name == "tile.attention_kernel" ||
         name == "tile.attention_backward_kernel" ||
         name == "tile.spectral_backward_kernel" ||
         name == "tile.solver_ift_kernel" ||
         name == "tile.tridiagonal_solve_kernel" ||
         name == "tile.coalition_butterfly_kernel" ||
         name == "tile.es_low_rank_correction_kernel" ||
         name == "tile.elementwise_kernel" ||
         name == "tile.argreduce_kernel" || name == "tile.scan_kernel" ||
         name == "tile.norm_kernel" || name == "tile.rope_kernel" ||
         name == "tile.alibi_kernel" || name == "tile.x86_abi_kernel";
}

struct DeclareX86PipelineContractPass
    : PassWrapper<DeclareX86PipelineContractPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DeclareX86PipelineContractPass)

  DeclareX86PipelineContractPass() = default;
  DeclareX86PipelineContractPass(StringRef family, StringRef input,
                                 StringRef output, StringRef arch,
                                 StringRef level)
      : family(family.str()), input(input.str()), output(output.str()),
        arch(arch.str()), level(level.str()) {}
  DeclareX86PipelineContractPass(const DeclareX86PipelineContractPass &other)
      : PassWrapper(other), family(other.family), input(other.input),
        output(other.output), arch(other.arch), level(other.level) {}

  StringRef getArgument() const final { return "declare-x86-pipeline-contract"; }
  StringRef getDescription() const final {
    return "Validate and declare the x86 Tile producer, Target consumer, and native image plugin";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!isRegisteredX86Family(family)) {
      module.emitError("unknown x86 family plugin '") << family << "'";
      return signalPassFailure();
    }
    if (input != "tile" || output != "target") {
      module.emitError(kX86ExecutablePipeline)
          << " currently requires input=tile and output=target";
      return signalPassFailure();
    }
    if (arch != "x86_64_avx512" && arch != "x86_64_base") {
      module.emitError(kX86ExecutablePipeline)
          << ": architecture '" << arch << "' has no family-plugin profile";
      return signalPassFailure();
    }
    if (arch == "x86_64_base" && family != "softmax" &&
        family != "reduction") {
      module.emitError(kX86ExecutablePipeline)
          << ": x86_64_base exposes only softmax/reduction plugins";
      return signalPassFailure();
    }

    if (!level.empty()) {
      // X86-ISA-TIER-1 V2: generated kernels exist for elementwise only.
      static constexpr StringLiteral levels[] = {"x86-64", "x86-64-v2",
                                                 "x86-64-v3", "x86-64-v4"};
      if (!llvm::is_contained(levels, StringRef(level))) {
        module.emitError(kX86ExecutablePipeline)
            << ": level '" << level
            << "' is not x86-64, x86-64-v2, x86-64-v3 or x86-64-v4";
        return signalPassFailure();
      }
      if (family != "elementwise" || arch != "x86_64_avx512") {
        module.emitError(kX86ExecutablePipeline)
            << ": generated kernels at a declared level exist only for the "
               "elementwise family";
        return signalPassFailure();
      }
    }

    StringRef expected = directCarrierForX86Family(family);
    unsigned carriers = 0;
    unsigned primaryCarriers = 0;
    bool mismatch = false;
    module.walk([&](Operation *op) {
      if (!isX86FamilyCarrier(op))
        return;
      ++carriers;
      StringRef carrier = op->getName().getStringRef();
      bool backwardRecomputeCompanion =
          family == "attention_backward" && carrier == "tile.attention_kernel";
      if (carrier != expected && !backwardRecomputeCompanion) {
        op->emitError("x86 family plugin '")
            << family << "' cannot consume " << op->getName();
        mismatch = true;
        return;
      }
      if (carrier == expected)
        ++primaryCarriers;
      if (expected == "tile.x86_abi_kernel") {
        auto carrierFamily = op->getAttrOfType<StringAttr>("family");
        if (!carrierFamily || carrierFamily.getValue() != family) {
          op->emitError("x86 ABI carrier family does not match configured plugin '")
              << family << "'";
          mismatch = true;
        }
      }
    });
    if (mismatch)
      return signalPassFailure();
    bool validCarrierCount = primaryCarriers == 1 &&
        (family == "attention_backward" ? carriers <= 2 : carriers == 1);
    if (!validCarrierCount) {
      module.emitError(kX86ExecutablePipeline)
          << " requires exactly one primary family carrier"
          << (family == "attention_backward"
                  ? " and at most one forward-recompute companion, found "
                  : ", found ")
          << carriers;
      return signalPassFailure();
    }

    Builder builder(&getContext());
    module->setAttr("tessera.pipeline.schema",
                    builder.getStringAttr("tessera.executable_pipeline.v1"));
    module->setAttr("tessera.pipeline.family", builder.getStringAttr(family));
    module->setAttr("tessera.pipeline.tile_producer",
                    builder.getStringAttr("content_addressed_tile"));
    module->setAttr("tessera.pipeline.target_ir_consumer",
                    builder.getStringAttr("tessera_x86"));
    module->setAttr("tessera.pipeline.backend_codegen",
                    builder.getStringAttr(level.empty()
                                              ? "prebuilt_native_shared_object"
                                              : "generated_llvm"));
    if (!level.empty())
      module->setAttr("tessera.pipeline.x86_level", builder.getStringAttr(level));
    module->setAttr("tessera.pipeline.arch", builder.getStringAttr(arch));
    module->setAttr("tessera.pipeline.output", builder.getStringAttr(output));
  }

  std::string family, input, output, arch, level;
};

struct VerifyX86ExecutablePass
    : PassWrapper<VerifyX86ExecutablePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyX86ExecutablePass)

  StringRef getArgument() const final { return "verify-x86-executable"; }
  StringRef getDescription() const final {
    return "Reject surviving Tile carriers at the typed x86 Target boundary";
  }

  void runOnOperation() override {
    bool invalid = false;
    bool hasNativeCall = false;
    bool hasTargetMarker = false;
    getOperation().walk([&](Operation *op) {
      if (isX86FamilyCarrier(op)) {
        op->emitError("operation survived the strict x86 Target boundary");
        invalid = true;
      }
      if (auto call = dyn_cast<func::CallOp>(op))
        hasNativeCall |= call.getCallee().starts_with("tessera_x86_");
      if (op->getName().getStringRef() == "tessera_x86.abi_call")
        hasTargetMarker = true;
    });
    if (!hasNativeCall) {
      getOperation().emitError(
          "typed x86 family plugin produced no native ABI call");
      invalid = true;
    }
    if (!hasTargetMarker) {
      getOperation().emitError(
          "typed x86 family plugin produced no tessera_x86 Target marker");
      invalid = true;
    }
    if (invalid)
      signalPassFailure();
  }
};

static void buildX86ExecutablePipeline(
    OpPassManager &pm, const X86ExecutablePipelineOptions &opts) {
  pm.addPass(std::make_unique<DeclareX86PipelineContractPass>(
      opts.family, opts.input, opts.output, opts.arch, opts.level));
  StringRef passArch = opts.arch == "x86_64_base" ? "base" : "avx512";
  pm.addPass(createTileToX86Pass(/*preferAMX=*/false, passArch));
  if (!opts.level.empty())
    pm.addPass(createX86GenerateElementwisePass(opts.level));
  pm.addPass(std::make_unique<VerifyX86ExecutablePass>());
}

} // namespace

void registerTesseraPasses() {
  // ── Phase 1 passes ────────────────────────────────────────────────────────
  ::mlir::registerPass([]() { return createCanonicalizeTesseraIRPass(); });
  ::mlir::registerPass([]() { return createVerifyTesseraIRPass(); });
  ::mlir::registerPass([]() { return createMigrateTesseraIRPass(); });

  ::mlir::PassPipelineRegistration<>
    cleanupPipeline("tessera-cleanup", "Migration + canonicalization pipeline",
      [](OpPassManager &pm) {
        pm.addPass(createMigrateTesseraIRPass());
        pm.addPass(createCanonicalizeTesseraIRPass());
      });

  // ── Phase 2 passes ────────────────────────────────────────────────────────
  ::mlir::registerPass([]() { return createDistributionLoweringPass(); });
  ::mlir::registerPass([]() { return createEffectAnnotationPass(); });
  ::mlir::registerPass([]() { return createGraphDataflowAnnotationPass(); });
  ::mlir::registerPass([]() { return createTilingPass(); });
  ::mlir::registerPass([]() { return createTileToX86Pass(); });
  registerX86GeneratedKernelPasses();
  ::mlir::registerPass(
      []() { return std::make_unique<DeclareX86PipelineContractPass>(); });
  ::mlir::registerPass(
      []() { return std::make_unique<VerifyX86ExecutablePass>(); });

  // ── Phase 0 production spine — Graph IR → upstream linalg ──────────────────
  ::mlir::registerPass([]() { return createTesseraToLinalgPass(); });
  ::mlir::registerPass([]() { return createTrainingStepFusionPass(); });

  // ── CF0 — control-flow target guard (standalone + wired into the non-Apple
  // pipelines below). Standalone form names the target via the `target` option.
  ::mlir::registerPass([]() { return createControlFlowTargetGuardPass(); });

  // ── CF2 — control-flow → scf lowering (control_for → scf.for).
  ::mlir::registerPass([]() { return createLowerControlFlowToSCFPass(); });

  // ── CF4a — decode the control_for op-list payload into a real @body func.
  ::mlir::registerPass([]() { return createMaterializeControlPayloadPass(); });

  // Full Phase 2 lowering chain: Graph IR → x86 CPU calls.
  //
  // Pass order (normative — matches docs/spec/LOWERING_PIPELINE_SPEC.md §2.1):
  //   1. tessera-effect-annotation     — annotate tessera.effect on func.func
  //   2. tessera-canonicalize          — fuse/simplify Graph IR patterns
  //   3. tessera-distribution-lowering — tessera.shard → schedule.mesh.*
  //   4. tessera-tiling                — tessera.matmul → scf.for tile loops
  //   5. tessera-tile-to-x86           — tiled matmul → func.call @tessera_x86_*
  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    lowerToX86("tessera-lower-to-x86",
               "Full Phase 2 lowering chain to x86 AMX/AVX-512 backend",
      [](OpPassManager &pm, const TesseraLoweringPipelineOptions &opts) {
        addGraphIRPreLoweringPasses(pm);
        // CF2: lower tessera.control_for → scf.for FIRST, so a lowerable loop
        // becomes a portable scf.for and never reaches the guard below; the
        // executable-payload form is skipped and still guarded.
        pm.addPass(createLowerControlFlowToSCFPass());
        // CF0: x86 has no device control-flow lowering — reject the control_*
        // ops CF2 left with a stable diagnostic instead of a confusing
        // downstream failure.
        pm.addPass(createControlFlowTargetGuardPass("x86"));
        pm.addPass(createDistributionLoweringPass());
        // Layout assignment runs just before legality so
        // the verifier validates the assignment + inserted cast{layout} markers.
        // x86 defaults on and consumes markers immediately after legality.
        if (layoutAssignmentEnabled(opts, "x86"))
          pm.addPass(createLayoutAssignmentPass());
        // 2026-06-17: layout legality now runs in the named pipelines (was
        // standalone) — early, so unknown-layout / producer-consumer-mismatch /
        // scale-without-layout violations surface with the other structural
        // diagnostics before lowering.
        pm.addPass(createLayoutLegalityPass());
        if (layoutAssignmentEnabled(opts, "x86"))
          pm.addPass(createX86GraphLayoutMaterializationPass());
        // C4 (2026-06-23): compute-legalize before the contract check so
        // reduced-precision storage gains a wide accum and passes #15a (gated).
        if (computeLegalizationEnabled(opts, "x86"))
          pm.addPass(createComputeLegalizePass());
        // 2026-06-19: dtype / aliasing / buffer-binding contracts (Decision
        // #15a) alongside layout legality — same early placement.
        pm.addPass(createIRContractLegalityPass());
        // Sprint V6b (2026-05-22): re-check symbolic-dim equality
        // AFTER DistributionLoweringPass so a downstream pass that
        // accidentally breaks a `where D = H * Dh` clause fails
        // here with a stable diagnostic (SYMDIM_*).  Ops without
        // dim-name annotations are skipped silently.
        pm.addPass(createSymbolicDimEqualityPass());
        pm.addPass(createTilingPass());
        pm.addPass(createTileToX86Pass());
        // C4 terminal storage-legalize — pack sub-byte storage last (gated).
        if (storageLegalizationEnabled(opts, "x86"))
          pm.addPass(createStorageLegalizePass("x86"));
      });

  ::mlir::PassPipelineRegistration<X86ExecutablePipelineOptions>
      x86Executable(
          "tessera-x86-executable",
          "Typed family-plugin x86 pipeline from Tile IR to native ABI Target IR",
          buildX86ExecutablePipeline);

  // ── Phase 3 passes ────────────────────────────────────────────────────────
  ::mlir::registerPass([]() { return createTileIRLoweringPass(); });
  ::mlir::registerPass([]() { return createWarpSpecializationPass(); });
  ::mlir::registerPass([]() { return createAsyncCopyLoweringPass(); });
  ::mlir::registerPass([]() { return createNVWGMMALoweringPass(); });
  ::mlir::registerPass([]() { return createNVTMADescriptorPass(); });
  ::mlir::registerPass([]() { return createNVFlashAttnKernelEmitterPass(); });

  // ── Phase 4 passes ────────────────────────────────────────────────────────
  ::mlir::registerPass([]() { return createGPUCollectiveInsertionPass(); });
  ::mlir::registerPass([]() { return createAwaitSinkingPass(); });
  ::mlir::registerPass([]() { return createPipelineStageInsertionPass(); });
  // 2026-06-23: real pipeline-stage partitioning + 1F1B schedule proof.
  ::mlir::registerPass([]() { return createPipelineStagePartitionPass(); });
  ::mlir::registerPass([]() { return createPipelineScheduleLegalityPass(); });

  // Pipeline-parallel lowering: partition into stages → insert send/recv SSA
  // rewrites → prove the 1F1B schedule. The single alias that drives the layer
  // from an unpartitioned function to a verified 1F1B pipeline.
  ::mlir::PassPipelineRegistration<>
    pipelinePP("tessera-pipeline",
               "Pipeline-parallel: stage partition -> send/recv insertion -> "
               "1F1B schedule legality",
      [](OpPassManager &pm) {
        pm.addPass(createPipelineStagePartitionPass());
        pm.addPass(createPipelineStageInsertionPass());
        pm.addPass(createPipelineScheduleLegalityPass());
      });

  // ── Phase F4 autodiff (reverse-mode via AdjointInterface) ──────────────────
  // ODS scaffold: src/compiler/ir/include/Tessera/AdjointInterface.td
  // Pass body: src/transforms/lib/AutodiffPass.cpp
  // Registers as `--tessera-autodiff` for `tessera-opt`. Until tablegen on
  // the .td runs, the pass body is a registered no-op (Python-tape autodiff
  // remains the production path). See docs/spec/AUTODIFF_SPEC.md §Phase F4.
  ::mlir::registerPass([]() { return createAutodiffPass(); });
  // Phase 2 — paired forward/backward autodiff (separate @f__bwd function).
  ::mlir::registerPass([]() { return createAutodiffPairedPass(); });
  ::mlir::registerPass([]() { return createNativeTapeToGPUPass(); });
  ::mlir::registerPass([]() { return createRowProgramToGPUPass(); });
  ::mlir::registerPass([]() { return createDeviceClockSpanPass(); });
  // AD-FWD-CORE-1 — paired forward-mode JVP through TangentInterface.
  ::mlir::registerPass([]() { return createAutodiffForwardPass(); });
  ::mlir::registerPass([]() { return createAutodiffHvpPreparePass(); });

  // ── Phase 8.4.8 SwiGLU fusion (Stage 2b of SwiGLU Performance Plan) ───────
  // Matches the 3-op SwiGLU chain at the Graph IR layer and emits
  // `tessera.swiglu_fused`. Runs ahead of backend-specific lowering so
  // each backend gets the fused op as input (longest-fusion-first matches
  // Apple GPU pipeline ordering — see `apple_backend.md`).
  ::mlir::registerPass([]() { return createSwigluFusionPass(); });

  // ── attention_variants_plan, MLA-1 — DeepSeek MLA decode fusion ────────
  // Matches the (compress → expand_k/v → flash_attn) chain and emits
  // `tessera.mla_decode_fused`. Runs ahead of backend-specific lowering
  // for the same reason as SwigluFusion.
  ::mlir::registerPass([]() { return createMLAFusionPass(); });

  // ── attention_variants_plan, NSA-4 — DeepSeek NSA fusion ────────────────
  // Matches the three-branch NSA shape and emits
  // `tessera.native_sparse_attn_fused`.
  ::mlir::registerPass([]() { return createNativeSparseAttnFusionPass(); });

  // ── attention-family plan — Ling/Kimi/Lightning/Delta pass slots ────────
  ::mlir::registerPass([]() { return createHybridAttnExpandPass(); });
  ::mlir::registerPass([]() { return createLightningAttnFusionPass(); });
  ::mlir::registerPass([]() { return createDeltaAttnChunkingPass(); });
  ::mlir::registerPass([]() { return createLookaheadSparseAttnExpandPass(); });
  ::mlir::registerPass([]() { return createLookaheadSparsePrefetchPass(); });
  ::mlir::registerPass([]() { return createMSAExpandPass(); });

  // ── Stage 13 — RL policy-loss compiler visibility/decomposition ─────────
  ::mlir::registerPass([]() { return createRLLossDecomposePass(); });
  ::mlir::registerPass([]() { return createDecomposeCompositeOpsPass(); });
  ::mlir::registerPass([]() { return createVarlenSdpaDecomposePass(); });

  // ── Sprint V2 (2026-05-22) — Layout legality skeleton ─────────────────
  // Closes the "no LayoutLegalityPass" gap in SHAPE_SYSTEM.md §11.2.
  // First rule: tessera.cast with `tessera.layout` attribute outside
  // the canonical accept-set emits LAYOUT_LEGALITY_UNKNOWN_LAYOUT and
  // signals pass failure.  Registered standalone for now; inserted into
  // x86 / GPU pipelines in a follow-up sprint.
  ::mlir::registerPass([]() { return createLayoutLegalityPass(); });
  // 2026-06-17: layout assignment (seed → propagate → insert cast{layout}),
  // verified by LayoutLegalityPass. Graph-cast materializers are still
  // incomplete across targets; the x86 emitter layout and ROCm #tile.layout
  // consumer are separate executable contracts. Registered standalone as
  // --tessera-layout-assignment.
  ::mlir::registerPass([]() { return createLayoutAssignmentPass(); });
  ::mlir::registerPass(
      []() { return createX86GraphLayoutMaterializationPass(); });
  ::mlir::registerPass(
      []() { return createNVIDIAGraphLayoutMaterializationPass(); });
  // 2026-07-08: Tile IR global buffer assignment/reuse (Workstream H / W3) —
  // disjoint-live-range shared buffers share a reuse group (tile.buffer_group).
  // Assignment half of shared-memory planning; verified by
  // TileBarrierReuseLegalityPass. Registered as --tessera-tile-buffer-reuse.
  ::mlir::registerPass([]() { return createTileBufferReusePass(); });
  // 2026-07-08: realize the reuse plan into a concrete SMEM/TMEM arena
  // (tile.smem_offset / tile.tmem_offset + arena bytes) — the first consumer of
  // tile.buffer_group. Registered as --tessera-tile-buffer-arena.
  ::mlir::registerPass([]() { return createTileBufferArenaPass(); });
  // 2026-06-19: dtype / aliasing / buffer-binding contracts (Decision #15a).
  // LayoutLegalityPass's sibling for the remaining contract families;
  // registered standalone as --tessera-ir-contracts.
  ::mlir::registerPass([]() { return createIRContractLegalityPass(); });
  ::mlir::registerPass([]() { return createRecordMetadataPass(); });
  ::mlir::registerPass([]() { return createVerifyMetadataObligationPass(); });
  // 2026-06-23: C2 — barriers as a layout-reuse correctness property (TIRx
  // review). Standalone as --tessera-tile-barrier-reuse-legality.
  ::mlir::registerPass([]() { return createTileBarrierReuseLegalityPass(); });
  // 2026-06-23: C3 — typed-barrier + pipeline-state cross-op legality (phase
  // asymmetry + barrier-kind consistency). --tessera-tile-pipeline-legality.
  ::mlir::registerPass([]() { return createTilePipelineLegalityPass(); });
  // 2026-06-23: C4 — compute/storage dtype legalize split (Decision #15a as
  // pass ordering). --tessera-compute-legalize (early) / --tessera-storage-
  // legalize (terminal).
  ::mlir::registerPass([]() { return createComputeLegalizePass(); });
  ::mlir::registerPass([]() { return createLowpConversionsPass(); });
  ::mlir::registerPass([]() { return createStorageLegalizePass(); });
  // 2026-06-23: the first real consumer of the C4 packing markers.
  ::mlir::registerPass([]() { return createStoragePackConsumePass(); });
  // 2026-06-23: C6 — warp-spec structural diagnostics (init placement,
  // collective-in-branch, loop-count agreement, TMA visibility fence).
  // --tessera-warpspec-legality.
  ::mlir::registerPass([]() { return createWarpSpecLegalityPass(); });
  // 2026-08-15: P1a / CAKE §5.3 — derived Tile sync legality across
  // block-argument edges. --tessera-tile-dataflow-legality.
  ::mlir::registerPass([]() { return createTileDataflowLegalityPass(); });

  // ── Sprint V5 (2026-05-22) — Symbolic dim equality verifier ───────────
  // Closes the 4th MLIR-verifier gap in SHAPE_SYSTEM.md §11.2.
  // Reads `tessera.dim_bindings` + `tessera.dim_sizes` on each
  // func.func and validates the equations + per-op dim-name contracts
  // for reshape / transpose / matmul.  Registered standalone; inserted
  // after DistributionLoweringPass in named pipelines in V2.
  ::mlir::registerPass([]() { return createSymbolicDimEqualityPass(); });

  // ── Phase F5 adjoint collective insertion ──────────────────────────────────
  // Runs after AutodiffPass on functions carrying both
  // tessera.autodiff="reverse" and tessera.weight_sharding. Plans
  // reduce_scatter/all_gather/all_reduce per arg and records the choice as
  // `tessera.adjoint_collective_plan`.
  ::mlir::registerPass([]() { return createAdjointCollectiveInsertionPass(); });

  // ── Phase F2 (IR form) activation rematerialization ─────────────────────────
  // Clones `tessera.recompute`-tagged pure activations to their backward
  // consumers (activation checkpointing at the IR level). The Graph-IR
  // counterpart of the tessera.autodiff.rematerialize Python surface.
  ::mlir::registerPass(
      []() { return createActivationRematerializationPass(); });

  // Full reverse-mode autodiff pipeline: forward → autodiff → rematerialize →
  // collective insertion. Remat runs before collective insertion so the
  // recomputed activations live inside the backward region the collectives
  // then synchronise.
  ::mlir::PassPipelineRegistration<>
    autodiffPipeline("tessera-autodiff-pipeline",
                     "Phase F4+F2+F5 — reverse-mode autodiff with rematerialization "
                     "and adjoint collective insertion",
      [](OpPassManager &pm) {
        pm.addPass(createAutodiffPass());
        pm.addPass(createActivationRematerializationPass());
        pm.addPass(createAdjointCollectiveInsertionPass());
        pm.addPass(createAwaitSinkingPass());
      });

  ::mlir::PassPipelineRegistration<>
    autodiffHvpPipeline(
        "tessera-autodiff-hvp-pipeline",
        "Exact forward-over-reverse HVP: paired reverse -> tangent product",
        [](OpPassManager &pm) {
          pm.addPass(createAutodiffPairedPass());
          pm.addPass(createAutodiffHvpPreparePass());
          pm.addPass(createAutodiffForwardPass());
        });

  // Full Phase 3 GPU lowering chain: Graph IR → SM_90 PTX.
  //
  // Pass order (normative — matches docs/spec/LOWERING_PIPELINE_SPEC.md §2.2):
  //   1. tessera-effect-annotation     — annotate tessera.effect on func.func
  //   2. tessera-canonicalize          — fuse/simplify Graph IR patterns
  //   3. tessera-distribution-lowering — tessera.shard → schedule.mesh.*
  //   4. tessera-tile-ir-lowering      — schedule.mesh.region → tile.* + attn.*
  //   5. tessera-warp-specialization   — warp role assignment + queue barriers
  //   6. tessera-async-copy-lowering   — tile.async_copy → TMA / cp.async
  //   7. tessera-nvwgmma-lowering      — tile.mma → wgmma.mma_async PTX
  //   8. tessera-nvtma-descriptor      — TMA descriptor hoisting + mbarrier init
  //   9. tessera-nvflash-attn-emitter  — FA-4 kernel finalisation
  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    lowerToGPU("tessera-lower-to-gpu",
               "Full Phase 3 lowering chain to NVIDIA SM_90 GPU backend",
      [](OpPassManager &pm, const TesseraLoweringPipelineOptions &opts) {
        addGraphIRPreLoweringPasses(pm);
        // CF2: lower region-structured forms to SCF first. Executable payload
        // forms remain Graph ops until TileIRLowering gives them a typed Tile
        // carrier; only unsupported residual Graph forms are guarded below.
        pm.addPass(createLowerControlFlowToSCFPass());
        pm.addPass(createDistributionLoweringPass());
        // 2026-06-22: optional layout assignment (see lowerToX86 / opts).
        if (layoutAssignmentEnabled(opts, "nvidia_sm90"))
          pm.addPass(createLayoutAssignmentPass());
        // 2026-06-17: layout legality in the named pipeline (see lowerToX86).
        pm.addPass(createLayoutLegalityPass());
        if (layoutAssignmentEnabled(opts, "nvidia_sm90"))
          pm.addPass(createNVIDIAGraphLayoutMaterializationPass());
        // C4 (2026-06-23): compute-legalize before the contract check (gated).
        if (computeLegalizationEnabled(opts, "nvidia_sm90"))
          pm.addPass(createComputeLegalizePass());
        // 2026-06-19: dtype / aliasing / buffer-binding contracts (Decision
        // #15a) alongside layout legality — matches lowerToX86 / CUDA13.
        pm.addPass(createIRContractLegalityPass());
        // Sprint V6b (2026-05-22): symbolic-dim equality recheck
        // after distribution lowering (see lowerToX86 comment).
        pm.addPass(createSymbolicDimEqualityPass());
        // W1.3 / Decision #32 — bracket the Graph -> Tile boundary. Registering
        // these standalone was not enough (PR #500 review): production
        // compilation got no boundary checking, and a future metadata drop
        // would stay silent unless a caller reproduced the fixture's CLI by
        // hand. The record pass only stamps a module attribute, so the cost is
        // one walk.
        pm.addPass(createRecordMetadataPass());
        pm.addPass(createTileIRLoweringPass());
        pm.addPass(createVerifyMetadataObligationPass());
        pm.addPass(createControlFlowTargetGuardPass("nvidia_sm90"));
        pm.addPass(createWarpSpecializationPass());
        // C2/C3/C6 (2026-06-23): warp-spec legality gates run on the markers
        // WarpSpecialization now emits — phase asymmetry + barrier-kind (C3),
        // reuse hazards (C2), and structural invariants (C6). Pure checks.
        pm.addPass(
            createTileDataflowLegalityPass(TileRelationalStage::PreLowering));
        pm.addPass(createAsyncCopyLoweringPass());
        pm.addPass(createNVWGMMALoweringPass());
        pm.addNestedPass<func::FuncOp>(createNVTMADescriptorPass());
        // C3/C6 again — now over the typed #tile.barrier markers
        // NVTMADescriptor emits (kind consistency + arrival-count == init-count).
        // P1a (2026-08-15): derived sync legality over the retrofitted
        // barriers/tokens (arrive→wait pairing, barrier origin, ring
        // advancement, SSA-keyed expect agreement).
        pm.addPass(createTileDataflowLegalityPass(TileRelationalStage::Final));
        pm.addPass(createNVFlashAttnKernelEmitterPass());
        // C4 terminal storage-legalize (gated).
        if (storageLegalizationEnabled(opts, "nvidia_sm90")) {
          pm.addPass(createStorageLegalizePass("nvidia_sm90"));
          pm.addPass(createStoragePackConsumePass());
        }
      });

  // ── Sprint G-5 (2026-05-11) — NVIDIATargetPipeline ─────────────────────
  //
  // CUDA 13.3 pinned variant of `tessera-lower-to-gpu`.  The pass
  // order is identical (see normative reference above); this alias adds:
  //
  //   * Toolchain pin recorded as the pipeline description (lit fixtures
  //     and `tessera-mlir` introspection can verify the pin via the
  //     `--help` text).
  //   * Hardware-free target contract: every pass below emits IR that
  //     CUDA 13.3 `nvcc -ptx -arch=sm_90a` accepts — verified by
  //     Lane-2 compile-only checks (Sprint G-6/G-8).
  //   * Pre-canonical attention-family fusion (SwiGLU / MLA / NSA / hybrid
  //     / Lightning / Delta) so backend lowering sees the fused ops.
  //   * Final NVPTX descriptor + flash-attn kernel emission.
  //
  // Pipelines registered:
  //   - `tessera-nvidia-pipeline-sm90`   → SM_90 (Hopper)  : WGMMA + TMA
  //   - `tessera-nvidia-pipeline-sm100`  → SM_100 (Blackwell): + TCGEN05 + TMEM
  //   - `tessera-nvidia-pipeline-sm120`  → SM_120 (consumer Blackwell)
  //   - `tessera-nvidia-pipeline`        → default = SM_90 chain
  //
  // The graph-side builders stop at architecture-appropriate typed carriers.
  // Exact Tile-to-NVVM pipelines are registered by the NVIDIA backend.

  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    nvidiaPipeline("tessera-nvidia-pipeline",
                   "Sprint G-5: NVIDIATargetPipeline (CUDA 13.5, default SM_90) — "
                   "WarpSpec → AsyncCopy → WGMMA → TMA → NVPTXLowering. "
                   "Toolchain pin: nvcc 13.5, PTX ISA 9.5, NCCL 2.22.",
                   [](OpPassManager &pm,
                      const TesseraLoweringPipelineOptions &opts) {
                     addCUDA13PipelineForSM(pm, opts, 90, "nvidia_sm90");
                   });

  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    nvidiaPipelineSM90("tessera-nvidia-pipeline-sm90",
                       "Sprint G-5: NVIDIATargetPipeline pinned to SM_90 (Hopper) "
                       "under CUDA 13.5.  Emits WGMMA + TMA + mbarrier paths.",
                       [](OpPassManager &pm,
                          const TesseraLoweringPipelineOptions &opts) {
                         addCUDA13PipelineForSM(pm, opts, 90, "nvidia_sm90");
                       });

  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    nvidiaPipelineSM100("tessera-nvidia-pipeline-sm100",
                        "Sprint G-5: NVIDIATargetPipeline pinned to SM_100 (Blackwell) "
                        "under CUDA 13.5. Retains typed MMA/attention carriers "
                        "for the exact TCGEN05/TMEM backend pipeline.",
                        [](OpPassManager &pm,
                           const TesseraLoweringPipelineOptions &opts) {
                          addCUDA13PipelineForSM(pm, opts, 100, "nvidia_sm100");
                        });

  ::mlir::PassPipelineRegistration<TesseraLoweringPipelineOptions>
    nvidiaPipelineSM120("tessera-nvidia-pipeline-sm120",
                        "NVIDIA-E2E-2: pipeline pinned to SM_120 consumer "
                        "Blackwell under CUDA 13.5; retains typed warp-level "
                        "MMA carriers for the exact SM120 backend pipeline.",
                        [](OpPassManager &pm,
                           const TesseraLoweringPipelineOptions &opts) {
                          addCUDA13PipelineForSM(pm, opts, 120, "nvidia_sm120");
                        });
}
} // namespace tessera
