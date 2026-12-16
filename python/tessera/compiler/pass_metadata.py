"""Arch-6 (2026-05-22) — pass metadata layer (Layer B).

The companion to Arch-1 (diagnostic codes) and Arch-5 (pipelines).
Where Arch-1 catalogues the *errors* a pass can emit and Arch-5
catalogues the *named pipelines* a pass appears in, Arch-6 captures
metadata about each *individual pass*:

  * Input / output dialect requirements (what must be loaded
    before/after).
  * Required / preserved op attributes (e.g.,
    ``tessera.dim_bindings`` for SymbolicDimEquality).
  * Diagnostic codes the pass emits (cross-referenced into Arch-1).
  * Ordering constraints (``must_run_after`` / ``can_run_after``).

This is intentionally lighter than Arch-5: only the ~15 passes that
appear in named pipelines need entries here.  Most one-off
transformation passes don't need this metadata — their behavior is
captured by lit fixtures + the pipeline they're part of.

The drift gate at ``tests/unit/test_pass_metadata.py`` cross-checks:

  * Every diagnostic code referenced is in Arch-1's REGISTERED_CODES.
  * Every must_run_after / can_run_after target is itself a Layer-B
    pass.
  * Every input_dialect / output_dialect is in REGISTERED_DIALECTS
    (or a standard MLIR dialect).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PassMetadata:
    """Layer-B metadata for a single named MLIR pass.

    Fields
    ------
    name
        Pass name as registered via ``OPT_PASS_REGISTRATION`` (the
        string used in ``--pass-pipeline='builtin.module(name)'``).
    cpp_class
        The C++ class name (e.g., ``SymbolicDimEquality``).  Used by
        the drift gate to find the implementation.
    summary
        One-sentence description of what the pass does.
    input_dialects
        Dialect names that must be loaded before the pass runs.
    output_dialects
        Dialect names the pass produces.  Often the same as input
        for verifier-style passes.
    required_attrs
        Op-level attribute names the pass reads (e.g.,
        ``tessera.dim_bindings`` on ``func.func``).
    preserved_attrs
        Op-level attribute names the pass preserves (it doesn't
        rewrite or drop them).
    diagnostic_codes
        Diagnostic codes the pass can emit.  Each must be in
        :data:`tessera.compiler.diagnostic_codes.REGISTERED_CODES`.
    can_run_after
        Passes whose output is compatible input.  Empty tuple = no
        ordering constraint.
    must_run_after
        Passes that MUST have already run.  E.g.,
        ``DistributionLowering`` must precede ``SymbolicDimEquality``
        because the latter reads ``tessera.dim_sizes`` that the
        former injects.
    pass_kind
        ``"verifier"`` (read-only, emits diagnostics) /
        ``"transform"`` (mutates IR) / ``"lowering"`` (translates
        between dialects).
    sprint
        Sprint label for archaeology.
    """

    name: str
    cpp_class: str
    summary: str
    input_dialects: tuple[str, ...]
    output_dialects: tuple[str, ...]
    required_attrs: tuple[str, ...] = ()
    preserved_attrs: tuple[str, ...] = ()
    diagnostic_codes: tuple[str, ...] = ()
    can_run_after: tuple[str, ...] = ()
    must_run_after: tuple[str, ...] = ()
    pass_kind: str = "transform"
    sprint: str = ""


# ─────────────────────────────────────────────────────────────────────────
# Registry — keep alphabetised by pass name.
# ─────────────────────────────────────────────────────────────────────────


REGISTERED_PASSES: tuple[PassMetadata, ...] = (
    PassMetadata(
        name="declare-x86-pipeline-contract",
        cpp_class="DeclareX86PipelineContractPass",
        summary=(
            "Validates one closed x86 semantic-family plugin and stamps its "
            "Tile producer, tessera_x86 Target consumer, exact architecture, "
            "and prebuilt native-image boundary."
        ),
        input_dialects=("tile", "llvm", "arith"),
        output_dialects=("tile", "llvm", "arith"),
        required_attrs=("family",),
        preserved_attrs=("tessera.pipeline.family", "tessera.pipeline.arch"),
        pass_kind="verifier",
        sprint="X86-TYPED-FAMILY-PLUGIN-1",
    ),
    PassMetadata(
        name="generate-rocm-binary-kernel",
        cpp_class="GenerateROCMBinaryKernelPass",
        summary="Materializes ROCm scalar binary kernels, including typed SiLU gate-multiply with f32 computation and checked f32 or matching half stores; native scaled-program f32 sums project checked SSA buffer IDs, entry symbols, runtime counts and launch geometry.",
        input_dialects=("tessera_rocm",),
        output_dialects=("gpu", "arith", "memref", "math", "scf"),
        preserved_attrs=("tessera.autodiff.scaled_program_json", "tessera.rocm.program_member_json"),
        diagnostic_codes=(),
        pass_kind="lowering",
        sprint="FRONTEND-IR-MEDIUM-1",
    ),
    PassMetadata(
        name="generate-wmma-gemm-kernel",
        cpp_class="GenerateWMMAGemmKernelPass",
        summary="Materializes checked ROCm WMMA Target contracts as native GPU kernels with typed Tile views/fragments, predicated partial LDS copies, isolated FP8/fp32 or MXFP8/E8M0 K32 scale groups and full-K folded scale epilogues, including explicit gfx1201 K32 LDS/WMMA scheduling groups without added workgroup barriers; compiler-exported static scaled members carry native entry/scalar/grid ABI metadata.",
        input_dialects=("tessera_rocm", "tile", "arith", "func"),
        output_dialects=("tile", "gpu", "memref", "arith", "scf", "vector", "rocdl"),
        preserved_attrs=("tessera.autodiff.scaled_program_json", "tessera.rocm.program_member_json"),
        diagnostic_codes=("ROCM_FOLDED_NATIVE_CONTRACT", "ROCM_FP8_BLOCKSCALE_CONTRACT"),
        pass_kind="lowering",
        sprint="ROCM-MXFP4-W4A8-1",
    ),
    PassMetadata(
        name="lower-tessera-target-to-rocdl",
        cpp_class="LoweringPass",
        summary="Consumes executable ROCm Target primitives and materializes sealed gfx1201 K16 quantizer or parent-view scalar regions into a checked-count GPU wrapper. Numerical and addressing SSA are cloned from the native body; native export owns buffer bytes, read/write lifetimes and launch geometry. Also legalizes scalar FP32-to-E4M3 RNE casts inside exact gfx1201 GPU modules using the RDNA4 packed conversion. Host functions and directed rounding requests are unchanged. This does not enable public JIT admission or sibling physical schedules.",
        input_dialects=("tessera_rocm", "llvm", "arith", "math", "scf", "memref", "gpu"),
        output_dialects=("llvm", "rocdl", "arith", "math", "scf", "memref", "gpu"),
        preserved_attrs=("tessera.launch_bindings", "tessera.rocm.block_quant_source", "tessera.rocm.block_quant_program_json", "tessera.rocm.block_quant_member_json", "tessera.rocm.parent_view_source", "tessera.rocm.parent_view_program_json", "tessera.rocm.parent_view_member_json"),
        pass_kind="lowering", sprint="ROCM-NATIVE-GATE-UP-CONSUMER-20261016",
    ),
    PassMetadata(
        name="lower-tile-to-rocm",
        cpp_class="LowerTileToROCMPass",
        summary=(
            "Gfx1201 schema-2 parent-view regions preserve two reads from one typed read-only parent and one distinct f32 output store; typed memory operations materialize into sealed native LLVM addressing SSA. SM120 schema-1 regions are rejected at this architecture boundary. Replays sealed gfx1201 compact static f32 result permutations into native GPU load/store kernels with checked member bindings. Replays architecture-owned static f32 math Tile contracts into ROCm unary/binary/scan directives. Lowers Tessera Tile IR matmul/attention movement contracts to "
            "ROCm Target IR, including verified gfx1201 packed sparse MMA fragments with f32 or matching f16/bf16 accumulation, independently signed byte-addressable INT4/i8 with i32 accumulation, and independently typed FP8/BF8 operands with f32 accumulation. Typed `!tile.fragment` values go through a "
            "dialect conversion (fragment -> physical per-lane vector) so a "
            "K-loop accumulator, chained MMAs, and a non-zero accumulator all "
            "compose; the legacy bare `!tile.fragment` spelling still takes "
            "the single-shot whole-chain path. The typed full-K folded scale "
            "epilogue consumes f32 token scales and E8M0 column references, "
            "recovers zero/nonfinite scale products through ordered f64 multiplies "
            "and leaves final output rounding to the accumulator store. "
            "Full-panel bulk-N folded prefill carries a native-owned, image-keyed "
            "fragment read scheduling policy; short/ragged cases retain prior images. "
            "Standard E8M0 group scaling composes signed byte exponents into "
            "LLVM ldexp with explicit code-255 NaN propagation; its one f32 "
            "rounding matches the wide reference without intermediate "
            "scale-product underflow/overflow."
        ),
        input_dialects=("tile", "tessera_rocm", "func", "scf", "vector",
                        "memref", "arith", "gpu", "llvm", "math"),
        output_dialects=("tessera_rocm", "func", "scf", "vector", "memref",
                         "arith", "gpu", "llvm", "math"),
        required_attrs=("tile.layout", "tile.memory"),
        diagnostic_codes=(
            "ROCM_FRAGMENT_ILLEGAL_ARCH_DESCRIPTOR",
            "ROCM_FRAGMENT_MATERIALIZATION_GATED",
            "ROCM_FRAGMENT_MISSING_CONTRACT",
            "ROCM_FRAGMENT_SOURCE_RANK",
            "ROCM_FRAGMENT_SOURCE_TYPE",
            "ROCM_FRAGMENT_STORE_LAYOUT",
            "ROCM_FRAGMENT_STORE_TYPE",
            "ROCM_FRAGMENT_TYPE_DISAGREES",
            "ROCM_FRAGMENT_UNPACK_UNCONSUMED",
            "ROCM_FRAGMENT_UNSUPPORTED_SOURCE_LAYOUT",
            "ROCM_LOWERING_LAYOUT_NOT_LDS",
            # ROCM-SPLIT-K-1: tessera.split_k without its reduction order.
            "ROCM_SPLIT_K_UNSUPPORTED",
            "ROCM_LOWERING_UNCONSUMED_STORAGE_PACK",
            "ROCM_TILE_UNSUPPORTED_DTYPE",
            "ROCM_FRAGMENT_STORE_EPILOGUE",
            "ROCM_FRAGMENT_TRANSPOSE_UNSUPPORTED",
        ),
        pass_kind="lowering",
        sprint="ROCm Tile-IR convergence",
    ),
    PassMetadata(
        name="rocm-materialize-dynamic-lds",
        cpp_class="ROCMDynamicLDS",
        summary=(
            "Colors runtime-sized LLVM addrspace(3) byte arenas into "
            "SSA-lifetime interference slots backed by one launch-sized "
            "external ROCm LDS symbol."
        ),
        input_dialects=("llvm",),
        output_dialects=("llvm",),
        diagnostic_codes=("ROCM_DYNAMIC_LDS_SIZE_NOT_KERNEL_ARGUMENT",),
        pass_kind="lowering",
        sprint="CORE-COMPILER-CFG-MEMORY-BUDGETS-2026-07-24",
    ),
    PassMetadata(
        name="rocm-wave-lds-legality",
        cpp_class="ROCMWaveLdsLegalityPass",
        summary=(
            "ROCm Tile-IR legality gate: rejects NVIDIA-only TMA/TMEM/mbarrier "
            "semantics, missing waitcnt(vmcnt) before LDS-dependent matrix ops, "
            "and overlapping LDS writes without an intervening wait/barrier."
        ),
        input_dialects=("tile", "tessera_rocm", "func"),
        output_dialects=("tile", "tessera_rocm", "func"),
        required_attrs=("tile.layout", "tile.barrier"),
        diagnostic_codes=(
            "ROCM_WAVE_LDS_MISSING_WAITCNT",
            "ROCM_WAVE_LDS_OVERLAPPING_WRITE",
            "ROCM_WAVE_LDS_UNSUPPORTED_BARRIER_KIND",
            "ROCM_WAVE_LDS_ROLE_UNRESOLVED",
            "ROCM_WAVE_LDS_UNSUPPORTED_NV_CONSTRUCT",
        ),
        must_run_after=("rocm-wave-lds-pipeline",),
        pass_kind="verifier",
        sprint="ROCm Tile-IR convergence",
    ),
    PassMetadata(
        name="rocm-wave-lds-pipeline",
        cpp_class="ROCMWaveLdsPipelinePass",
        summary=(
            "ROCm planner marker pass: annotates shared Tile IR with AMD-native "
            "LDS buffer refs, lds/wave layouts, waitcnt intent, and candidate "
            "pipeline-depth metadata before lower-tile-to-rocm."
        ),
        input_dialects=("tile", "func"),
        output_dialects=("tile", "func"),
        preserved_attrs=("tessera.rocm.block_quant_source", "tessera.rocm.block_quant_program_json", "tessera.rocm.block_quant_member_json", "numeric_policy", "tessera.storage_pack"),
        pass_kind="transform",
        sprint="ROCm Tile-IR convergence",
    ),
    PassMetadata(
        name="tessera-activation-rematerialization",
        cpp_class="ActivationRematerializationPass",
        summary=(
            "Selects and clones pure activation producers at backward "
            "consumers under an explicit or model/device-derived memory budget."
        ),
        input_dialects=("func",),
        output_dialects=("func",),
        required_attrs=(
            "tessera.autodiff.phase",
            "tessera.device_memory_capacity_bytes",
            "tessera.device_memory_reserve_basis_points",
            "tessera.model.parameter",
            "tessera.model.parameter_bytes_bound",
            "tessera.model_gradient_copies",
            "tessera.model_optimizer_state_copies",
            "tessera.model_persistent_bytes",
            "tessera.remat_budget_mb",
            "tessera.remat_cost_ns",
            "tessera.backward_work_ns",
            "tessera.residual.retained_bytes",
        ),
        preserved_attrs=("tessera.autodiff.phase",),
        diagnostic_codes=(
            "REMAT_EFFECTFUL",
            "REMAT_MODEL_BUDGET_INVALID",
            "REMAT_NON_CLONABLE",
            "REMAT_PLAN_CLONE_BOUND",
        ),
        pass_kind="transform",
        sprint="CORE-COMPILER-CFG-MEMORY-BUDGETS-2026-07-24",
    ),
    PassMetadata(
        name="tessera-adjoint-collective-insertion",
        cpp_class="AdjointCollectiveInsertionPass",
        summary=(
            "Wraps active sharded cotangent SSA values in registered async "
            "reduce-scatter/all-gather/all-reduce operations and awaits the "
            "payloads before returning them."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "tessera_collective", "func"),
        required_attrs=(
            "tessera.autodiff.arg_cotangents",
            "tessera.weight_sharding",
        ),
        preserved_attrs=("tessera.effect",),
        diagnostic_codes=(
            "ADJOINT_COLLECTIVE_COTANGENT_ARITY",
            "ADJOINT_COLLECTIVE_COTANGENT_SLOT_COUNT",
            "ADJOINT_COLLECTIVE_MULTIPLE_RETURNS",
            "ADJOINT_COLLECTIVE_NO_RETURN",
        ),
        must_run_after=("tessera-autodiff",),
        pass_kind="transform",
        sprint="COLLECTIVE-ASYNC-UNIFY-2026-08-09",
    ),
    PassMetadata(
        name="tessera-apple-canonical-gemm",
        cpp_class="CanonicalGemmToAppleGPUPass",
        summary=(
            "APPLE-TILE-2: recognizes the shared canonical M/N/K GEMM "
            "reduction (three-deep scf.for with a loop-carried accumulator and "
            "staged !tile.pipeline_state) and re-forms it as one "
            "`tessera_apple.gpu.kernel_call` simdgroup_matrix dispatch whose "
            "`tessera_apple.accumulate` is read from that accumulator and "
            "cross-checked against numeric_policy.accum (APPLE-ACCUM-1), "
            "carrying the loop's own tile decision and ragged-zero-pad "
            "guarantee plus the compiler-owned Metal staging-byte contract. "
            "Recognition is not promotion: value-mode "
            "Accelerate/MPS remains the incumbent route."
        ),
        input_dialects=("tessera", "scf", "tensor", "func"),
        output_dialects=("tessera_apple", "func"),
        required_attrs=("tessera.canonical_k_step",),
        preserved_attrs=(
            "tessera_apple.canonical_k_loop",
            "tessera_apple.accumulate",
            "tessera_apple.ragged_zero_pad",
            "tessera_apple.staging_layout_owner",
            "tessera_apple.stage_depth",
            "tessera_apple.staged_a_bytes",
            "tessera_apple.staged_b_bytes",
            "tessera_apple.edge_scratch_bytes",
            "tessera_apple.threadgroup_arena_bytes",
            "tessera_apple.threadgroup_capacity_bytes",
        ),
        diagnostic_codes=(
            "APPLE_CANONICAL_GEMM_UNRECOGNIZED",
            "APPLE_CANONICAL_GEMM_SHAPE_UNSUPPORTED",
            "APPLE_CANONICAL_GEMM_DTYPE_UNSUPPORTED",
            "APPLE_CANONICAL_GEMM_ACCUM_UNSUPPORTED",
            "APPLE_SIMDGROUP_STORAGE_MISMATCH",
        ),
        pass_kind="lowering",
        sprint="APPLE-TILE-2",
    ),
    PassMetadata(
        name="tessera-apple-canonical-gemm-matmul2d",
        cpp_class="CanonicalGemmToAppleMatmul2dPass",
        summary=(
            "APPLE-MATMUL2D-1: re-forms the shared canonical M/N/K GEMM "
            "reduction as two `tessera_apple.gpu.tensor_view` bindings and one "
            "`tessera_apple.gpu.matmul2d` (storage pair, fp32 accumulator, "
            "Apple's MTLTensor layout quantum verified). Looks through the "
            "tiling pass's ragged zero-pad so operands bind at their true "
            "extents, folds static sub-block slices into view origins, and "
            "fails closed on layouts Metal cannot bind. `admit=lowp` (the "
            "default pipeline) re-forms only the 8/4-bit pairs, per the "
            "2026-09-15 paired corpus; f16/bf16 keep the incumbent."
        ),
        input_dialects=("tessera", "scf", "tensor", "func"),
        output_dialects=("tessera_apple", "func"),
        diagnostic_codes=(
            "APPLE_MATMUL2D_UNRECOGNIZED",
            "APPLE_MATMUL2D_SHAPE_UNSUPPORTED",
            "APPLE_MATMUL2D_PAIR_UNSUPPORTED",
            "APPLE_MATMUL2D_ACCUM_UNSUPPORTED",
            "APPLE_MATMUL2D_LAYOUT_UNSUPPORTED",
            "APPLE_MATMUL2D_RAGGED_UNSUPPORTED",
            "APPLE_MATMUL2D_ADMIT",
        ),
        pass_kind="lowering",
        sprint="APPLE-MATMUL2D-1",
    ),
    PassMetadata(
        name="tessera-apple-materialize-layout-casts",
        cpp_class="MaterializeGraphLayoutToApplePass",
        summary=(
            "Consumes row-major/BHSD/NHWC Graph layout casts as indexed "
            "Apple runtime operand-binding contracts and rejects unsupported "
            "physical reinterpretation."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.layout",),
        preserved_attrs=("tessera.source_layout",),
        diagnostic_codes=(),
        pass_kind="lowering",
        sprint="CORE-COMPILER-FOLLOWON",
    ),
    PassMetadata(
        name="tessera-apple-matmul2d-fuse-epilogue",
        cpp_class="FuseAppleMatmul2dEpiloguePass",
        summary=(
            "APPLE-MATMUL2D-1: fuses the per-column bias add (tessera.add "
            "against tessera.broadcast of a rank-1 f32 [N]) and/or the "
            "gelu/relu/silu consuming a `gpu.matmul2d` into "
            "`gpu.matmul2d_epilogue` (bias on the fp32 accumulator, activation "
            "in fp32, one store). Single-use chains only; recognition is not "
            "promotion."
        ),
        input_dialects=("tessera_apple", "tessera", "func"),
        output_dialects=("tessera_apple", "func"),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="APPLE-MATMUL2D-1",
    ),
    PassMetadata(
        name="tessera-apple-matmul2d-to-call",
        cpp_class="LowerAppleMatmul2dToCallPass",
        summary=(
            "APPLE-MATMUL2D-1: lowers `gpu.matmul2d` / `gpu.matmul2d_epilogue` "
            "to a value-producing `gpu.kernel_call` on the runtime's strided-view "
            "Metal 4 symbol (`tessera_apple_gpu_mtl4_matmul2d_view[_epilogue]`), "
            "carrying the pair code and every view parameter as attributes so "
            "the value lane projects the ABI from IR. One lowering path with "
            "Tier-3 implementations behind it (Decisions #28/#31)."
        ),
        input_dialects=("tessera_apple", "func"),
        output_dialects=("tessera_apple", "func"),
        diagnostic_codes=(
            "APPLE_MATMUL2D_OPERANDS",
            "APPLE_MATMUL2D_PAIR_UNSUPPORTED",
            "APPLE_MATMUL2D_EPILOGUE_ACT",
        ),
        pass_kind="lowering",
        sprint="APPLE-MATMUL2D-1",
    ),
    PassMetadata(
        name="tessera-apple-streaming-attention",
        cpp_class="StreamingAttentionToAppleGPUPass",
        summary=(
            "APPLE-ATTN-STREAM-1/2: recognizes the shared KV-block "
            "streaming-attention recurrence and re-forms it as one Apple "
            "flash-attention dispatch, carrying boundary semantics read off "
            "tessera_attn.boundary_mask. For rank-4 distribution it replaces "
            "the enclosing batch/query-head loops with the static f32 GQA ABI, "
            "while retaining rank-2 and unsupported modifier/LSE cases as "
            "fail-closed boundaries."
        ),
        # The tessera_attn.* ops are matched generically by name, so the
        # FA-4 Attn dialect need not be loaded for this pass to run.
        input_dialects=("tile", "scf", "tensor", "func"),
        output_dialects=("tessera_apple", "func"),
        required_attrs=("tessera.streaming_attention",),
        preserved_attrs=(
            "tessera_apple.streaming_recurrence",
            "tessera_apple.rank4_distribution",
            "tessera_apple.batch",
            "tessera_apple.q_heads",
            "tessera_apple.kv_heads",
            "tessera_apple.gqa_group_size",
            "tessera_apple.sq",
            "tessera_apple.sk",
            "tessera_apple.scale",
            "tessera_apple.causal",
            "tessera_apple.logical_sk",
            "tessera_apple.kv_block",
        ),
        diagnostic_codes=(
            "APPLE_STREAMING_ATTN_UNRECOGNIZED",
            "APPLE_STREAMING_ATTN_LSE_UNSUPPORTED",
            "APPLE_STREAMING_ATTN_DROPOUT_UNSUPPORTED",
            "APPLE_STREAMING_ATTN_SHAPE_UNSUPPORTED",
            "APPLE_STREAMING_ATTN_HEAD_DIM_UNSUPPORTED",
            "APPLE_STREAMING_ATTN_DTYPE_UNSUPPORTED",
            "APPLE_STREAMING_ATTN_RANK4_MODIFIER_UNSUPPORTED",
        ),
        pass_kind="lowering",
        sprint="APPLE-ATTN-STREAM-1",
    ),
    PassMetadata(
        name="tessera-apple-threadgroup-pipeline",
        cpp_class="AppleThreadgroupPipelinePass",
        summary=(
            "APPLE-PIPE-1: Apple consumption of the shared Tile "
            "physical-allocation / staged-pipeline SSA contract. Places "
            "`!tile.buffer` allocations into one 16-byte-aligned, "
            "capacity-bounded Metal threadgroup arena and claims "
            "`!tile.pipeline_state` rings as ping-pong staging. Rejects "
            "NVIDIA-only TMA/mbarrier/TMEM vocabulary and name-based "
            "`#tile.buffer_ref` identity."
        ),
        input_dialects=("tile", "func"),
        output_dialects=("tile", "func"),
        required_attrs=("space", "bytes"),
        preserved_attrs=(
            "tessera_apple.address_space",
            "tessera_apple.threadgroup_offset",
            "tessera_apple.threadgroup_arena_bytes",
            "tessera_apple.stage_buffering",
        ),
        diagnostic_codes=(
            "APPLE_THREADGROUP_SPACE_UNSUPPORTED",
            "APPLE_THREADGROUP_MEMORY_EXCEEDED",
            "APPLE_THREADGROUP_MALFORMED_ALLOC",
            "APPLE_THREADGROUP_LEGACY_METADATA",
            "APPLE_THREADGROUP_INVALID_OPTION",
            "APPLE_STAGE_DEPTH_UNSUPPORTED",
            "APPLE_STAGE_MALFORMED_INIT",
            "APPLE_STAGE_UNROOTED_ADVANCE",
            "APPLE_TILE_UNSUPPORTED_VOCABULARY",
            "APPLE_MMA_STORAGE_UNSUPPORTED",
        ),
        pass_kind="lowering",
        sprint="APPLE-PIPE-1",
    ),
    PassMetadata(
        name="tessera-autodiff",
        cpp_class="AutodiffPass",
        summary=(
            "Builds an in-place reverse program using Graph adjoint and "
            "linear-transposition interfaces with SSA activity propagation."
        ),
        input_dialects=("tessera", "func", "arith"),
        output_dialects=("tessera", "tessera_attn", "func", "arith"),
        required_attrs=("tessera.autodiff",),
        preserved_attrs=("tessera.autodiff.activity",),
        diagnostic_codes=("AUTODIFF_STOCHASTIC_EFFECT",),
        pass_kind="transform",
        sprint="AD-CORE-EFFECT-CONTROL-1",
    ),
    PassMetadata(
        name="tessera-autodiff-forward",
        cpp_class="AutodiffForwardPass",
        summary=(
            "A named SM120 source-attention reverse request retains the original static paired SSA witness and projects cloned RMSNorm, saved-LSE attention, optional row correction and source-pullback members into a separate bounded-sequence program. Additive source schemas v3/v4 retain logical/trace/capacity shapes, explicit input/seed/gradient roles and buffer lifetimes; artifact export is not public or portable execution proof. "
            "RMSNorm/LayerNorm derivatives preserve an explicitly wider accumulator in working Graph types, "
            "round only returned storage values and guard symbolic seed extents before reads. "
            "Direct rank-2 row normalization with fixed channel extent admits verified argument permutations; "
            "this is Graph differentiation proof, not new target execution admission. "
            "Emits a separate paired JVP function from compiler-owned Graph "
            "TangentInterface implementations and structured SCF products; native ReLU tangents reuse the strict-positive adjoint predicate with zero tangent at the kink for f16/bf16/f32/f64. Direct unencoded single-input ReLU also admits symbolic ranked shapes without widening compound dynamic programs. This is a Graph transformation contract, not a new native execution route. Tensor extraction propagates tangents and scalar comparisons retain primal predicates. HVP products capture primal and continuous residual tangents together. Optional export-hvp isolates the tensor entry with typed product ABI for CPU/GPU consumers. Includes dense f32 Q/K/V attention with same-generation O/LSE. Optional export-attention-jvp projects an isolated verified distinct Q/K/V argument permutation into a physical binding contract; frontend capture and requested tangent order follow the native role mapping; value-only exports bind their linear product to the primal O/LSE generation without changing the general TangentInterface recipe. Optional export-scaled-program outlines actual scaled-product/add SSA into private member functions and exports typed buffer IDs, logical byte extents, original argument attributes, returned ownership and first-write/last-read lifetimes; select-scaled-member projects an actual outlined member with its full program witness and input/output buffer IDs for native Schedule/Tile compilation; a machine-readable native SSA manifest binds the differentiated Graph witness, typed buffer storage and lifetimes for program packaging; this alone is not executable AD proof. Native gfx1201 NVFP4 bounded-row export retains original Graph intent and derives activation/scale/output capacity witnesses before outlining actual SSA members; the v2 capacity manifest feeds checked HIP active-row rebinding and portable replay without reconstructing Graph arithmetic. Bounded SM120 producer chains project every actual SSA result and export a v4 capacity/lifetime manifest; single-producer v2 and static-chain v3 replay remain compatible. Two-sided SM120 producer DAG export retains topological roots, per-operand capacity frames and checked lifetimes in v5/v6 manifests. Static RHS-linear paired SM120 export adds a v7 manifest from the actual native JVP SSA, retaining the shared producer edge through both matmul reads, two returned-output IDs, and original/paired Graph witnesses. Each native member still follows Schedule/Tile lowering; a distinct sealed C++ program owner binds the complete launch sequence and paired readback. These manifests bind independently compiled Schedule/Tile members to a checked C++ owner for both operand chains; runtime proof is scoped to normalized fp16/bf16 SM120 frames. Static computed broadcasts, byte-count-preserving f32 reshapes and their transpose carriers outline with a named one-input serial_tensor_carrier ABI. Continuous scaled products retain original floating roots through reshape/broadcast/permutation carriers; primal/JVP/reverse packages preserve result shape, scratch lifetime and strict f32 copies. Same-shaped Add semantics remain unchanged. Continuous gfx1201 f32 block-scaled product members expand natively into structured tensor/scf reductions while retaining the original Graph product witness; primal and multilinear JVP terms use an explicit generated-product ABI distinct from adjoint roles. Optional emit-storage-child scalarizes "
            "one rank-one f32 arithmetic/sigmoid/tanh/stop-gradient or power-of-two sum/mean pair into a native GPU storage child, preserving requested tangent argument order."
        ),
        input_dialects=("tessera", "func", "arith", "tensor", "scf"),
        output_dialects=("cf", "tessera", "tessera_attn", "func", "arith", "gpu", "llvm", "memref", "tile", "math", "scf", "tensor"),
        required_attrs=("tessera.autodiff",),
        preserved_attrs=("tessera.native.quantized_product", "tessera.native.quantized_product_json", "tessera.native.quantized_product_members", "tessera.native.quantized_product_member", "tessera.native.quantized_product_projection", "tessera.native.quantized_product_projection_name", "tessera.native.sm120_tensor_program", "tessera.native.sm120_tensor_program_json", "tessera.native.scaled_carrier", "tessera.autodiff.scaled_program_json", "tessera.autodiff.scaled_member", "tessera.autodiff.scaled_program_witness", "tessera.autodiff.scaled_program", "tessera.autodiff.product_abi", "tessera.autodiff.product_pair", "tessera.autodiff.attention_jvp_contract", "tessera.autodiff.jvp", "tessera.autodiff.role",
                         "tessera.native_jvp_pair", "tessera.native_jvp_inputs",
                         "tessera.native_jvp_input_widths", "tessera.native_jvp_output_widths",
                         "tessera.native_jvp_width", "tessera.native_jvp_output_width", "tessera.native_jvp_wrt"),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="AD-FWD-CORE-1",
    ),
    PassMetadata(
        name="tessera-autodiff-hvp-prepare",
        cpp_class="AutodiffHvpPreparePass",
        summary=(
            "Marks the paired reverse Graph program for exact "
            "forward-over-reverse differentiation with continuous residual directions and fixed output cotangents."
        ),
        input_dialects=("tessera", "func", "arith"),
        output_dialects=("tessera", "func", "arith"),
        required_attrs=("tessera.autodiff.role", "tessera.autodiff.forward", "tessera.autodiff.residual_sources"),
        preserved_attrs=(
            "tessera.autodiff.hvp",
            "tessera.autodiff.hvp_parent",
        ),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="AD-HIGHER-1",
    ),
    PassMetadata(
        name="tessera-autodiff-paired",
        cpp_class="AutodiffPairedPass",
        summary=(
            "RMSNorm/LayerNorm derivatives preserve an explicitly wider accumulator in working Graph types, "
            "round only returned storage values and guard symbolic seed extents before reads. "
            "Optional export-scaled-transpose outlines actual native static typed FP8/f32-scale and continuous four-f32 matrix/scale adjoint tensor/scf regions with verified captured input order, requested gradient order, immutable Graph witness and first-write/last-read buffer lifetimes. Native inverse output-cotangent transpose chains retain distinct private storage and seed lineage before the scale reductions. select-scaled-transpose-member projects the actual permutation or reduction for Schedule/Tile lowering; export alone is not execution proof. "
            "Public slice/dynamic_slice with static source bounds scatter cotangents into a zero source after runtime seed-extent guards; dynamic source transpose remains open. "
            "Index-only tensor.generate gathers transpose to serial accumulating scatters with exact cotangent-shape guards; nonlinear generator bodies remain unsupported. "
            "Optional normalize-counted-while converts proven counted whiles; normalize-data-while freezes data-dependent state after exit when an SSA counter guard proves the capacity, including nonnegative initial counters, positive constant strides, signed inclusive/exclusive upper bounds and false-else short-circuit scf.if/arith.select guards. box-product-scalars projects index/predicate residuals into i64/i8 tensor storage. "
            "Bounded pure native CFG replay accepts execute regions or bounded multi-block function bodies, supports typed cf.br, cf.cond_br and cf.switch edges, and promotes cross-block SSA definitions to distinct state slots. "
            "Optional prune-checkpoint-gradients derives requested checkpoint result roles from the native wrt request and verified forward SSA argument mapping, seals them in Schedule/Tile and skips inactive arithmetic while zero-filling complete physical ABI outputs. Optional compact-checkpoint-gradients exports only requested physical gradient pointers and packed or preserved logical launch ranges with verified 64- or 128-thread geometry after native activity verification; the complete logical Graph result contract remains retained. Optional export-product preserves full typed nested residual forward/backward ABIs and paired lineage without scalarization. Rank-preserving dynamic slice pullbacks assert exact cotangent extents before scatter. "
            "Emits paired forward and backward functions under the explicit "
            "residual ABI: recompute-all by default, SAVE state tapes for "
            "control_scan and generic multi-state counted loops, plus saved "
            "branch/trip identity for scf.if and canonical bounded scf.while. Optional "
            "emit-storage-child fuses one single-input rank-one f32 with explicit straight-line saved residuals or recomputation "
            "forward/backward pair with an explicit output cotangent into a native child, "
            "including scalar sum/mean VJP. Dense f32 attention reverse products use "
            "checkpoint forward/backward ops with rank-four broadcast bias and physical-shaped bias cotangents, with natural-log LSE returned by forward "
            "and consumed as an explicit backward residual. Optional checkpoint-product exports "
            "one generated forward/backward checkpoint with canonical physical argument order and a native-verified frontend argument permutation hashed into its Schedule contract, "
            "retaining requested Q/K/V and exact-shaped f32 score-bias cotangent selection/order in paired lineage while "
            "the native package exports the complete physical gradient product. "
            "Optional row_correction checkpoint export retains a static half tensor residual without rounded O, original argument properties, frontend/activity mappings and paired lineage. A distinct backward_rows product consumes that explicit FP32 residual without rounded O or a duplicate dLSE seed; compact physical gradients retain native requested activity. Export alone is not public prepared execution proof. A unit SM120 reverse request outlines the actual static RMSNorm/ReLU source pullback into a mixed contraction and one-result row member, with native SSA lifetimes; outline evidence alone is not composed execution."
        ),
        input_dialects=("tessera", "func", "arith", "scf", "tensor"),
        output_dialects=("cf", "tessera", "tessera_attn", "func", "arith", "scf", "tensor", "gpu", "llvm", "memref", "tile", "math"),
        required_attrs=("tessera.autodiff",),
        preserved_attrs=("tessera.native.source_attention_reverse_program_json", "tessera.attention_sequence_bounds",
            "tessera.native.sm120_reverse_program_json", "tessera.native.sm120_row_producer", "tessera.native.scaled_carrier", "tessera.autodiff.scaled_program", "tessera.autodiff.scaled_program_json",
            "tessera.autodiff.cotangent_capture", "tessera.autodiff.scale_adjoint",
            "tessera.autodiff.scaled_member", "tessera.autodiff.scaled_program_witness",
            "tessera.autodiff.product_abi", "tessera.autodiff.product_pair",
            "tessera.row_correction_gradient_activity", "tessera.layout", "tessera.attention_ad_pair", "tessera.native_vjp_pair", "tessera.native_vjp_inputs",
            "tessera.native_vjp_input_widths", "tessera.native_vjp_output_widths",
            "tessera.native_vjp_width", "tessera.native_vjp_output_width", "tessera.native_vjp_wrt",
            "tessera.autodiff.activity",
            "tessera.autodiff.residual_policy",
            "tessera.autodiff.residual_sources",
        ),
        # W4-EFFECTS-1 slice E2 split the blanket stochastic refusal, so this
        # pass no longer emits AUTODIFF_STOCHASTIC_EFFECT — a keyed draw
        # carrying a verified product is now ADMITTED. Listing a code the
        # pass cannot emit is a declaration with no producer, the mirror of
        # #29, and it tells a reader the family is still refused wholesale.
        # (The in-place `tessera-autodiff` pass still emits the old code and
        # keeps it.)
        diagnostic_codes=(
            "AUTODIFF_CONTROL_SCAN_UNSUPPORTED",
            "AUTODIFF_STOCHASTIC_NO_PRODUCT",
            "AUTODIFF_STOCHASTIC_UNKEYED",
            "AUTODIFF_STOP_GRADIENT_RESIDUAL_REQUIRED",
            "AUTODIFF_WHILE_DYNAMIC_STATE",
        ),
        pass_kind="transform",
        sprint="W4-STRUCTURED-AD-2026-08-11",
    ),
    PassMetadata(
        name="tessera-await-sinking",
        cpp_class="AwaitSinkingPass",
        summary=(
            "Sinks registered collective awaits to their first SSA consumer "
            "only across operations proven memory-effect-free, with regions, "
            "mutation, RNG, aliases, and ordered collectives as barriers."
        ),
        input_dialects=("tessera_collective", "func"),
        output_dialects=("tessera_collective", "func"),
        preserved_attrs=("tessera.effect",),
        can_run_after=("tessera-adjoint-collective-insertion",),
        pass_kind="transform",
        sprint="COMP-SCHED-OVERLAP-1-R1-2026-08-10",
    ),
    PassMetadata(
        name="tessera-canonicalize",
        cpp_class="Canon",
        summary="Canonicalizes native Tessera patterns with checked permutation composition, matrix-transpose-only flag folding, epilogue operand preservation, attribute-free identity casts, and fail-closed fusion policy handling; opt-in ann-reassociate composes single-use affine chains with finite frozen fp32 constants, bounded folding work, and no intervening activation or numeric-policy overrides. Also runs the composite rewrites (target_verify -> softmax, ntk_rope -> rope(x, theta / scale); CompositeDecomposition.h) and fails closed on a composite it cannot rewrite.",
        input_dialects=("tessera", "arith"),
        output_dialects=("tessera", "arith"),
        diagnostic_codes=("TESSERA_NTK_ROPE_THETA_UNREWRITABLE",),
        sprint="MSW-9",
    ),
    PassMetadata(
        name="tessera-compute-legalize",
        cpp_class="ComputeLegalize",
        summary=(
            "C4 (TIRx): stamps `numeric_policy.accum` (fp32, or int32 for "
            "int4/int8) on any op whose storage is reduced-precision and lacks "
            "an accumulator — Decision #15a as an early rewrite. Default-on "
            "for x86/NVIDIA and forced on by ROCm's owned backend pipeline; "
            "runs before IRContractLegality so the stamped accum passes the "
            "contract."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="C4 (TIRx)",
    ),
    PassMetadata(
        name="tessera-decompose-composite-ops",
        cpp_class="DecomposeCompositeOpsPass",
        summary=(
            "ODS triage WIRE slice 1: rewrites the frontend-emitted Graph "
            "composites onto the canonical ops their consumers lower -- "
            "tessera.target_verify(tokens, logits) -> tessera.softmax(logits) "
            "over the last axis, tessera.ntk_rope(x, theta){scale} -> "
            "tessera.rope(x, theta / scale) with a splat arith.constant divisor "
            "(no division at scale 1.0) -- and fails closed on a composite it "
            "cannot rewrite. Same pattern source as tessera-canonicalize; run "
            "by the Apple -runtime / -full pipelines and libtessera_jit."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera", "arith"),
        diagnostic_codes=("TESSERA_NTK_ROPE_THETA_UNREWRITABLE",),
        pass_kind="transform",
        sprint="GOV-ODS-CONSUMER-1 WIRE slice 1 (2026-09-27)",
    ),
    PassMetadata(
        name="tessera-device-clock-span",
        cpp_class="DeviceClockSpanPass",
        summary=(
            "Stamps each gpu.func kernel's execution span with the target's "
            "constant-rate device clock (rocm: llvm.readsteadycounter; nvidia: "
            "%globaltimer) into one appended !llvm.ptr<1> span-buffer argument: "
            "block leader atomic umin at entry then a barrier; a barrier then "
            "atomic umax before the single final gpu.return. The start stamp "
            "follows the entry block's last alloca and only constants, casts, "
            "undef/poison and descriptor construction may precede it. Its "
            "consumer is the empty device-clock marker kernel "
            "(tessera.compiler.native_device_clock); stamping a measured kernel "
            "was measured to change its codegen."
        ),
        input_dialects=("gpu", "llvm", "arith", "scf", "memref"),
        output_dialects=("gpu", "llvm", "arith", "scf"),
        preserved_attrs=("tessera.device_clock_span",),
        diagnostic_codes=(
            "TESSERA_DEVICE_CLOCK_ABI",
            "TESSERA_DEVICE_CLOCK_ALLOCA_AFTER_WORK",
            "TESSERA_DEVICE_CLOCK_ALREADY_INSTRUMENTED",
            "TESSERA_DEVICE_CLOCK_BACKEND",
            "TESSERA_DEVICE_CLOCK_NO_KERNEL",
            "TESSERA_DEVICE_CLOCK_UNSTRUCTURED",
        ),
        pass_kind="transform",
        sprint="DEVICE-CLOCK-MARKER-2026-09-26",
    ),
    PassMetadata(
        name="tessera-distribution-lower",
        cpp_class="DistributionLoweringPass",
        summary=(
            "Lowers `tessera.shard` into `schedule.mesh.define` + "
            "`schedule.mesh.region` ops and injects `tessera.dim_sizes` "
            "on func.func from the mesh dimensions."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera", "schedule.mesh"),
        required_attrs=(),
        preserved_attrs=(
            "tessera.presburger_constraints", "tessera.presburger_digest",
            "tessera.dim_bindings", "tessera.arg_dim_names",
        ),
        diagnostic_codes=(),
        must_run_after=("tessera-effect-annotate",),
        pass_kind="transform",
        sprint="Phase 2",
    ),
    PassMetadata(
        name="tessera-effect-annotate",
        cpp_class="EffectAnnotationPass",
        summary=(
            "Derives each func.func effect from registered Graph contracts "
            "and MLIR effect interfaces, propagating internal-call summaries "
            "to a fixed point and failing closed for unknown behavior."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        preserved_attrs=(
            "tessera.presburger_constraints", "tessera.presburger_digest",
            "tessera.dim_bindings", "tessera.arg_dim_names",
            "tessera.dim_sizes",
        ),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="Phase 2",
    ),
    PassMetadata(
        name="tessera-expand-lowp-conversions",
        cpp_class="LowpConversions",
        summary="Expands byte-backed scalar/vector E4M3FN and E5M2 conversions to f32 arithmetic and integer bit operations with nearest-even rounding, signed zero and format-specific overflow. Does not admit public dtypes or matrix instructions.",
        input_dialects=("arith",), output_dialects=("arith",),
        pass_kind="transform", sprint="NUMPOL-CARRIER-1",
    ),
    PassMetadata(
        name="tessera-gpu-collective-insertion",
        cpp_class="GPUCollectiveInsertionPass",
        summary=(
            "Inserts registered asynchronous reduce-scatter/all-gather Target "
            "operations at DP/TP boundaries and rewires downstream SSA users "
            "through explicit awaits."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "tessera_collective", "func"),
        required_attrs=("tessera.weight_sharding",),
        preserved_attrs=(
            "tessera.presburger_constraints", "tessera.presburger_digest",
            "tessera.dim_bindings", "tessera.arg_dim_names",
        ),
        must_run_after=("tessera-effect-annotate",),
        pass_kind="transform",
        sprint="COLLECTIVE-ASYNC-UNIFY-2026-08-09",
    ),
    PassMetadata(
        name="tessera-graph-dataflow",
        cpp_class="GraphDataflowAnnotationPass",
        summary=(
            "Materializes the W2.1 fail-closed Graph shape, alias, liveness, "
            "and activity product snapshot for inspection and Python parity."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        preserved_attrs=(
            "tessera.dataflow.shape",
            "tessera.dataflow.alias_roots",
            "tessera.dataflow.aliases_operands",
            "tessera.dataflow.live",
            "tessera.dataflow.activity",
            "tessera.dataflow.schema_version",
        ),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="COMP-GRAPH-DATAFLOW-W2.1-2026-08-11",
    ),
    PassMetadata(
        name="tessera-graph-div-to-apple_gpu",
        cpp_class="LowerGraphDivToAppleGPUPass",
        summary=(
            "Lowers equal static rank-2 f32 Graph division, including the "
            "scaled ntk_rope theta division, to the checked Metal MPSGraph "
            "binary ABI and asserts native execution status."
        ),
        input_dialects=("tessera", "func", "arith"),
        output_dialects=("func", "arith", "bufferization", "memref", "cf"),
        diagnostic_codes=(),
        pass_kind="lowering",
        sprint="ODS-WIRE-1-4",
    ),
    PassMetadata(
        name="tessera-graph-to-schedule",
        cpp_class="GraphToSchedulePass",
        summary="Compact SM120 independent-axis producer DAGs derive M/N/K identities from semantic SSA, preserve original-source replay and expose guarded compact active memory views through native capacity bindings. Static SM120 half producer DAGs outline original SSA into isolated Schedule members and a typed memref host program with effectful Tile invocations; this is compiler-route infrastructure, not retained runtime admission. Artifact-only native K16 quantization intent validates the original BF16 reshape/widen/max/FP32-scale/broadcast/E4M3 SSA, exact constants and declared outputs before creating a source-sealed Schedule artifact. Schedule admission itself creates no Tile kernel, runtime ABI or execution admission. Explicit gfx1201 parent-view intent validates the original complementary gate/up slices and SiLU SSA without constructing Tile during Schedule admission; its source-specific witness retains static shape and numerical policy. Native SM120 half row-correction producer and multi-result consumer residuals seal source-pair lineage, canonical argument roles, compact layouts, FP32 row bytes and launch geometry before Schedule export. Named static SM120 source-active RMSNorm/ReLU JVP producer members preserve actual two-result AD SSA in a content-sealed row Schedule artifact. SM120 ordinary attention seals matching f16/bf16 output storage into its native Schedule hash; legacy f32-result schedules remain distinct. Selects bounded native Schedule contracts from typed Graph IR, including sealed gfx1201 compact static f32 computed-result permutations with complete shape, axis and source-role replay, replay-sealed static ROCm f32 sqrt/exp/add/div/silu_mul/cumsum/cummax math with exact f16/bf16-to-f32 Graph widening cast fusion with original SSA roles and explicit host bindings, replay-sealed original SM120 recompute-backward Graph admission with f16/bf16/f32 storage, end-aligned window, softcap, seeded dropout and SSA roles; direct authored SM120 saved-LSE forward/backward import with policy validation and SSA argument-role bindings, hashed native requested-gradient activity for SM120 saved-output/LSE backward and replay-sealed SM120 static f32 saved-LSE JVP products with argument roles, inactive tangent slots and explicit paired dO/dLSE output selection, including value-only linear products that omit V/primal reads and use one native shared reduction, architecture-owned gfx1201 MXFP8 E8M0 K32 global/LDS profiles with explicit native auto/seed/lds module intent, native checked-2:4 and wave-uniform automatic sparse/dense gfx1201 half matmul packing, replay-bound x86 absolute/floor/ceil/trunc and physical batch/head attention bias broadcasting. Native continuous gfx1201 scaled-product members use serial structured reductions with original block-group semantics, logical A/B orientations and independently broadcast prefixes. Native scaled-adjoint members admit serial four-f32 coefficient/scale/cotangent storage with explicit matrix or scale roles; continuous matrix adjoints retain logical A/B transposes and ragged groups. Native scale-adjoint member dispatch preserves isolated Graph cotangent transposes for the result-permutation consumer before reduction admission. Native scale-adjoint regions admit an explicit experimental scale-transpose-wave option that partitions only additive outer reductions with a 32-lane XOR tree while preserving K-group dot products; serial remains the default. An explicit scale-transpose-auto policy chooses a wave only for byte-coefficient scale reductions with at most 128 outputs and native outer contribution span at least four; it derives the span from the actual scalar SSA column loop rather than logical N, retaining serial for continuous f32 adjoints or narrow groups. Named SM120 NVFP4 policy and scale-layout dictionaries retain the exact declared fields; additional fields require explicit native admission. Unsupported dtype/layout/policy envelopes refuse before artifact creation.",
        input_dialects=("tessera", "tessera_attn", "func", "tensor", "arith", "scf"),
        output_dialects=("tile", "tessera", "tessera_attn", "schedule", "func", "gpu", "arith", "scf", "memref", "vector", "tensor", "cf"),
        required_attrs=("tessera.target", "tessera.arch", "tessera.launch_bindings", "tessera.sparse_policy"),
        preserved_attrs=("tessera.native.tensor_program_shape_profile", "tessera.native.tensor_program_dimension_bindings", "tessera.native.tensor_program_capacity_types", "tessera.native.tensor_program_shape_bindings", "tessera.native.tensor_program_shape_variables", "tessera.native.tensor_program", "tessera.native.tensor_program_source", "tessera.native.block_quant", "tessera.native.sm120_row_producer", "numeric_policy", "tessera.launch_bindings", "tessera.dim_names", "tessera.rocm.mxfp8_schedule"),
        pass_kind="lowering", sprint="IR-NATIVE-FOUNDATION-1",
        # ROCM_SPLIT_K_NOT_APPLIED is a warning (ROCM-SPLIT-K-1): the
        # occupancy rule asked for split-K and no aligned split existed.
        # ROCM_FP8_BLOCKSCALE_LDS_NOT_APPLIED is a warning
        # (ROCM-FP8-BLOCKSCALE-1): no measured CU count for the W8A8 LDS rule.
        # SPECTRAL_JVP_SCHEDULE_REFUSED (ODS-WIRE-2): the tessera.istft_jvp arm
        # refuses a forward product it cannot bind to an exact profile.
        diagnostic_codes=("MATMUL_SCHEDULE_ACCUM_UNSUPPORTED", "ROCM_SPLIT_K_NOT_APPLIED",
                          "ROCM_FP8_BLOCKSCALE_LDS_NOT_APPLIED",
                          "SPECTRAL_JVP_SCHEDULE_REFUSED",
                          # APPLE-NTBI-2: a requested apple7 native tensor
                          # program outside the owner's profile.
                          "APPLE_TENSOR_PROGRAM_UNSUPPORTED",
                          # AR-DECODE-PROGRAM-1 S2a: a paged KV write/read
                          # chain the effectful native program refuses.
                          "PAGED_KV_PROGRAM_UNSUPPORTED"),
    ),
    PassMetadata(
        name="tessera-ir-contracts",
        cpp_class="IRContractLegality",
        summary=(
            "SM120 bounded-query schema-8 row members retain a dynamic logical query axis, checked sequence capacity and runtime row guards; existing static row schemas are unchanged. Native bounded-query RMSNorm members preserve fixed B/H/D, dynamic Sq, explicit capacity/prefix/column guards and immutable epsilon; static normalization recipes remain unchanged. "
            "IR contract legality — numeric_policy SCHEMA (legal key set, "
            "string-valued entries, known dtypes/modes, accumulator not "
            "narrower in significand bits than storage, math_mode actually "
            "reducing), the Decision #15a storage/accum coupling, aliasing, "
            "and buffer-binding contracts."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        # Registering these makes them cross-checked against the diagnostic
        # registry by test_diagnostic_codes_are_registered; the pass had no
        # metadata entry before NUMPOL-CARRIER-1, so its codes were unchecked.
        diagnostic_codes=(
            "NUMERIC_POLICY_ACCUM_UNREALIZABLE",
            "NUMERIC_POLICY_MATH_MODE_NOT_REDUCING",
            "NUMERIC_POLICY_NARROWING_ACCUM",
            "NUMERIC_POLICY_NOT_A_DICTIONARY",
            "NUMERIC_POLICY_NON_STRING_VALUE",
            "NUMERIC_POLICY_UNKNOWN_ACCUM",
            "NUMERIC_POLICY_UNKNOWN_KEY",
            "NUMERIC_POLICY_UNKNOWN_MATH_MODE",
            "NUMERIC_POLICY_UNKNOWN_ROUNDING_MODE",
        ),
        must_run_after=("tessera-compute-legalize",),
        pass_kind="verifier",
        sprint="NUMPOL-CARRIER-1",
    ),
    PassMetadata(
        name="tessera-layout-legality",
        cpp_class="LayoutLegalityPass",
        summary=(
            "Verifies `tessera.layout` string attributes are in the "
            "canonical 8-name accept-set and that GEMM, convolution, "
            "attention, and last-axis reduction operands are within their "
            "consumer-specific accept-sets."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        diagnostic_codes=(
            "LAYOUT_LEGALITY_UNKNOWN_LAYOUT",
            "LAYOUT_LEGALITY_PRODUCER_CONSUMER_MISMATCH",
            "LAYOUT_LEGALITY_SCALE_WITHOUT_LAYOUT",
        ),
        pass_kind="verifier",
        sprint="V2 + V4a",
    ),
    PassMetadata(
        name="tessera-lower-tile-collectives",
        cpp_class="LowerTileCollectivesPass",
        summary=(
            "Lowers the four typed Tile collectives to asynchronous portable "
            "tessera_collective Target IR plus explicit await dependencies."
        ),
        input_dialects=("tile", "func"),
        output_dialects=("tessera_collective", "func"),
        required_attrs=("mesh_axis", "tensor_axis", "reduction"),
        preserved_attrs=("world_size", "dtype", "chunk_bytes"),
        pass_kind="lowering",
        sprint="COLLECTIVE-TARGET-FUNCTIONAL-1",
    ),
    PassMetadata(
        name="tessera-matmul-to-apple-simdgroup",
        cpp_class="LowerMatmulToAppleSimdgroupPass",
        summary=(
            "Lowers `tessera.matmul` to the Apple GPU machine primitives "
            "(`simdgroup_fill/load/matmul/store`, staged threadgroup tiles, "
            "barriers). APPLE-ACCUM-1: the accumulator is read from the op's "
            "`numeric_policy.accum` -- fp32 or fp16, each measured bit-exact "
            "on the M1 Max -- and carried as the `simdgroup_matrix` element "
            "type; a missing accumulator, bf16/integer accumulators, "
            "double-rounding result conversions and a numeric_policy.storage "
            "that contradicts the operands are refused, named."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera_apple", "scf", "memref", "arith", "bufferization"),
        required_attrs=("numeric_policy",),
        diagnostic_codes=(
            "APPLE_SIMDGROUP_ACCUM_MISSING",
            "APPLE_SIMDGROUP_ACCUM_UNSUPPORTED",
            "APPLE_SIMDGROUP_STORAGE_MISMATCH",
        ),
        pass_kind="lowering",
        sprint="APPLE-ACCUM-1",
    ),
    PassMetadata(
        name="tessera-native-tape-to-gpu",
        cpp_class="NativeTapeToGPUPass",
        summary="Lowers isolated static floating/integer bufferized AD or source-bound ANN/SSD products to GPU entries, preserving full residual shapes. Optional parallel-ann-rows proves row-independent memory accesses and assigns one row per thread for batches 2 through 64. Proven entry-owned mutable row buffers reserve only one row per thread; constants and nested allocation generations retain their full storage and slot proofs. The default remains serial. Bounded for/if temporaries use dtype-sized slots and are limited to 4096 reserved bytes, with distinct slots per iteration path. The backend option selects NVVM generic or AMDGPU private allocation addressing; replay bounds derived from enclosing induction variables are supported, with SSA-bounded dynamic allocations retaining logical dimensions and capacity-sized slots. Dynamic copies require identical logical dimensions resolved from allocations or rank-preserving subview/reinterpret descriptors; exact dominating equality guards may prove differing dimension SSA operands, but capacity equality alone is insufficient. Optional status-buffer appends a guard-v1 i64 status result, propagates nested for/if assertion failures through region exits and later iterations. Optional input-status gates all body effects on incoming guard-v1 statuses; input-status-count from 1 through 8 conjunctively checks capture and bounded upstream derivative prerequisites, serialized as tessera.autodiff.input_status_count. Native rank-one public result programs project capacity/shape sidecars from typed result_shape argument attributes and validate returned extents before exposure. Optional public-result-capacity projects scalar through rank-four floating or i8/i64 AD residuals and serialized source-state returns into flat capacity storage and per-axis logical shape sidecars, checking both extents and total volume. Scalar results carry one physical storage element and a logical rank-zero marker. Optional host-results-only stops after checked result/status projection for the CPU companion; it emits no GPU artifact and supplies no GPU allocation or execution proof. Optional public-input-capacity binds dynamic AD inputs through guarded sidecars and contiguous native descriptors; bounded unsigned clamps participate in the allocation range proof. A dominating then-edge unsigned bound on the exact allocation dimension SSA product can tighten joint physical volume without changing logical shapes; unrelated products and else-edges cannot. Selects with bounded integer alternatives are supported. Nonnegative unsigned division with proven positive divisors may bound dynamic storage. Public-result writes resolve up to 32 known subview, cast and reinterpret-cast edges to private allocations or declared output roots; input-rooted and unknown write aliases refuse. Unbounded loaded extents, unknown dynamic aliases and while loops refuse.",
        input_dialects=("func", "arith", "math", "scf", "memref", "cf"),
        output_dialects=("gpu", "llvm", "arith", "math", "scf", "memref", "tile"),
        required_attrs=("tessera.source_state", "tessera.autodiff.product_abi", "tessera.autodiff.product_pair", "tessera.ann.source", "tessera.ssd.source", "tessera.native_result_program", "tessera.result_shape", "tessera.input_shape"),
        preserved_attrs=("tessera.source_state", "tessera.autodiff.product_abi", "tessera.autodiff.product_pair", "tessera.ann.source", "tessera.ssd.source", "tessera.autodiff.temporary_bytes", "tessera.autodiff.gpu_status", "tessera.autodiff.input_status", "tessera.autodiff.input_status_count", "tessera.native_result_program", "tessera.native_result_abi", "tessera.native_result_status"),
        diagnostic_codes=(), pass_kind="lowering", sprint="W2.4a",
    ),
    PassMetadata(
        name="tessera-newton-autodiff",
        cpp_class="NewtonAutodiffPass",
        summary=(
            "Validates the implicit residual function ABI and emits private "
            "value-producing IFT VJP/JVP functions over registered residual, "
            "matrix-free iterative GMRES/CG solve, and residual-adjoint "
            "operations with explicit convergence policy."
        ),
        input_dialects=("tessera_solver", "func"),
        output_dialects=("tessera_solver", "func"),
        required_attrs=("residual",),
        preserved_attrs=("residual",),
        pass_kind="transform",
        sprint="AD-SOLVER-IFT-1-2026-08-08",
    ),
    PassMetadata(
        name="tessera-nvidia-materialize-layout-casts",
        cpp_class="NVIDIAGraphLayoutMaterializationPass",
        summary=(
            "Consumes legal Graph layout casts as indexed NVIDIA binding "
            "contracts carried into Tile async-copy staging."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.layout",),
        preserved_attrs=("tessera.source_layout",),
        diagnostic_codes=(),
        must_run_after=("tessera-layout-legality",),
        pass_kind="lowering",
        sprint="CORE-COMPILER-FOLLOWON",
    ),
    PassMetadata(
        name="tessera-nvwgmma-lowering",
        cpp_class="NVWGMMALoweringPass",
        summary=(
            "Lowers tile.mma to a tessera_nvidia_wgmma_mma_async runtime call "
            "(SM>=90) or the WMMA path below it. Threads an optional third "
            "accumulator data operand and refuses extended data-operand forms "
            "that this compatibility boundary cannot represent."
        ),
        input_dialects=("tile", "func"),
        output_dialects=("func", "tile"),
        diagnostic_codes=("NVWGMMA_ACCUMULATOR_DROPPED",),
        pass_kind="lowering",
        sprint="NVWGMMA-ACCUMULATOR-GUARD-2026-08-03",
    ),
    PassMetadata(
        name="tessera-outline-source-program",
        cpp_class="OutlineSourceProgramPass",
        summary="Outlines original static SM120 half normalization-to-saved-LSE attention SSA into typed func.call members and source-sealed buffer/lifetime records. Artifact-only: this pass creates no Schedule, Tile, image or runtime execution admission.",
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.target", "tessera.arch"),
        preserved_attrs=("numeric_policy", "lse_checkpoint"),
        pass_kind="transform",
        sprint="NATIVE-COMPOSED-ATTENTION-PREFIX-20261018",
    ),
    PassMetadata(
        name="tessera-philox-langevin-to-apple_gpu",
        cpp_class="LowerPhiloxLangevinToAppleGPUPass",
        summary=(
            "Lowers static f32 Philox Langevin Graph programs with i64 seed "
            "and counter tensors to a checked Metal runtime call."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("func", "arith", "bufferization", "memref", "cf"),
        diagnostic_codes=(),
        pass_kind="lowering",
        sprint="ODS-WIRE-1-4",
    ),
    PassMetadata(
        name="tessera-pipeline-partition",
        cpp_class="PipelineStagePartitionPass",
        summary=(
            "Cost-balanced, program-order-monotonic partition of each function "
            "into num_stages pipeline stages (emits tessera.pp_stage) — the real "
            "stage partitioning the insertion pass previously required an "
            "external tagger for."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.schedule_digest", "tessera.pipeline_steps",
                        "tessera.pp_num_stages", "tessera.pp_stage"),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="Pipeline-PP",
    ),
    PassMetadata(
        name="tessera-pipeline-schedule-legality",
        cpp_class="PipelineScheduleLegalityPass",
        summary=(
            "Proves 1F1B micro-batch fill, stage occupancy, send/recv pairing, "
            "value-rewrite completeness, and the producer-materialized "
            "Schedule Object dependency carrier without scalar reconstruction."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.schedule_digest", "tessera.pipeline_steps",
                        "tessera.pp_num_stages", "tessera.pp_num_micro_batches",
                        "tessera.pp_stage"),
        diagnostic_codes=(
            "PP_EMPTY_STAGE",
            "PP_MICRO_BATCHES_TOO_FEW",
            "PP_RECV_WITHOUT_SEND",
            "PP_SEND_WITHOUT_RECV",
            "PP_UNROUTED_CROSS_STAGE_VALUE",
        ),
        pass_kind="transform",
        sprint="Pipeline-PP",
    ),
    PassMetadata(
        name="tessera-pipeline-stage-insertion",
        cpp_class="PipelineStageInsertionPass",
        summary=(
            "Consumes the digest-bound Schedule Object carrier, inserts "
            "tessera.pipeline.send/recv at cross-stage boundaries, stamps the "
            "digest on emitted IR, and rewires boundary uses to recv results."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.schedule_digest", "tessera.pipeline_steps",
                        "tessera.pp_num_stages", "tessera.pp_num_micro_batches",
                        "tessera.pp_stage", "tessera.layer"),
        preserved_attrs=("tessera.pp_stage",),
        diagnostic_codes=(),
        must_run_after=("tessera-pipeline-partition",),
        pass_kind="transform",
        sprint="Phase 5",
    ),
    PassMetadata(
        name="tessera-rocm-lower-vector-to-vector",
        cpp_class="LowerVectorToVectorForROCDLPass",
        summary=(
            "The vector-to-vector stage of upstream convert-vector-to-llvm "
            "(LLVM 23.1.1 defaults), including vector.create_mask "
            "materialization, run on each gpu.module ahead of "
            "convert-gpu-to-rocdl in tessera-rocm-executable. It omits the "
            "upstream pass's partial LLVM conversion, whose type converter "
            "has no GPU address-space mapping and printed a spurious "
            "workgroup-memref error on successful compiles; "
            "convert-gpu-to-rocdl performs that conversion."
        ),
        input_dialects=("gpu", "vector", "arith", "memref"),
        output_dialects=("gpu", "vector", "arith", "memref", "scf"),
        pass_kind="lowering",
        sprint="COMPILER-DEVEX-1",
    ),
    PassMetadata(
        name="tessera-rocm-project-kernel-identity",
        cpp_class="ProjectROCMKernelIdentityPass",
        summary="Validate the audited attribute-only ROCm Target directive and host scaffold, including sealed f16/bf16/f32 input-to-f32 unary/binary/scan math; remove only validated math launch bindings and static ownership metadata while retaining kind/storage/architecture, preserve all physical and module attributes, and derive the native image symbol independently of shape-bound host signatures. Matmul Schedule ancestry remains in the checked launch descriptor. Verified one-wave global gfx1201 W8A8 and MXFP8 directives project to an explicit runtime-shape Target contract; MXFP8 retains K32/per-column E8M0 bytes and the distinct wide-scale ABI under checked 16x16 one-wave global or NK 128x64/128 eight-wave LDS profiles; LDS projects runtime M/N while retaining static K and explicit whole/partial panel edge classes; raster geometry uses runtime bounds. The arbitrary-m option emits row guards for all positive runtime M in unbatched scaled/folded images, overriding capacity-derived whole-row assumptions while retaining N alignment. The runtime-k option derives LDS scale-group bounds and the final prefetch clamp from checked positive, scale-divisible runtime K. Folded full-K gfx1201 Target shares one strict native admission helper with the LDS generator and projects M/N with optional runtime K, retaining explicit whole/partial panel classes and every physical schedule key. Runtime folded K uses zero-valued k/scale_k/macro_k as the full runtime extent, retains K64 stages and full-K accumulation followed by one row-reference epilogue; the checked ABI admits only positive K64 multiples.",
        diagnostic_codes=("ROCM_FOLDED_NATIVE_CONTRACT", "ROCM_FP8_BLOCKSCALE_CONTRACT"),
        input_dialects=("tessera_rocm", "func", "arith", "bufferization", "memref", "llvm", "tensor"),
        output_dialects=("tessera_rocm",),
        preserved_attrs=("arch", "numeric_policy"),
        pass_kind="transform",
        sprint="E2E-REAL-6-ROCM-CACHE-KEYS",
    ),
    PassMetadata(
        name="tessera-schedule-to-tile",
        cpp_class="ScheduleToTilePass",
        summary="SM120 frame-v3 export composes selected typed member launch arithmetic with native root bounds and semantic equality checks into a pure MLIR host shape computation for LLVM compilation; public retained C++ execution consumes that separately bound companion. Native SM120 admission queries preserve the original Graph; complete Target program replay re-runs the original Graph through native Schedule/Tile/Target and compares all controller, member and policy structure. Native SM120 tensor programs retain member buffer types, allocation retirement, actual selected launch geometry and pointer/scalar ABI. The registered NVIDIA program_invoke Target command preserves typed ownership and native bindings through device NVVM lowering; pending AD intent is rejected before primal projection. The tensor-member option projects one verified Tile or Target member image; a native JSON frame transports actual buffer SSA without Python kernel synthesis. Retained execution and public packaging remain separate. Native gfx1201 K16 quantization replays its original source-sealed BF16/max/scale/normalize/E4M3 graph into a schema-4 typed three-view body with two serial K16 loops and FP32 scales. Logical intermediates allocate no storage; Native Target byte-backed E4M3 storage and checked three-buffer/two-output frame are consumed by the gfx1201 wrapper; public JIT/resident composition remains separate. Gfx1201 parent-view schema 2 replays the sealed source and Schedule into a runtime-row, M-independent typed two-view scalar body; source-specific package shape guards remain required. Native SM120 row-correction producer/consumer Schedule replay verifies retained Graph, complete multi-result SSA order and sealed contract before outlining distinct opaque-pointer Tile ABIs with per-role storage, FP32 residual workspace, requested compact gradients and launch capacity. Row producer/compact-consumer entry names encode storage, bias/seed, activity and thread geometry for the additive checked native owner. Content-sealed SM120 source-active row producers lower their actual AD body into a two-result scalar/reduction Tile kernel with four typed buffer views and source/artifact seals; bounds elimination requires dominating SSA evidence. SM120 ordinary attention replays sealed result storage into distinct half-output kernel symbols and typed Tile attributes, preserving FP32 accumulation and checked output ABI identities. Sealed gfx1201 result permutations replay their original Graph into a verified tile.transpose_kernel with pointer/pointer/count ABI. Native gfx1201 scale-adjoint regions retain sealed serial or experimental 32-lane outer reductions with proved accumulator lineage, K-group arithmetic and exact algorithm/thread ABI. Static ROCm f32 math replays its original Graph, complete contract and SSA roles into typed elementwise/scan Tile kernels, including binary_math SiLU with exact half-to-f32 input widening. SM120 recompute backward replays the native policy certificate into a storage-bearing launch symbol and typed Tile kernel; no Python Tile construction. SM120 saved-output/LSE backward prunes unrequested gradient arithmetic from native activity and zero-fills those complete ABI outputs. SM120 saved-LSE JVP lowers its verified paired Graph product into native cooperative GPU/Tile shared memory with checked scratch lifetime. Legacy one-result products retain their nine/eleven-pointer ABI; an explicit saved-LSE result selection hashes paired dO/dLSE outputs and emits ten/twelve-pointer manifests with native probability-weighted score directions and exact zero LSE direction for value-only activity. SM120 saved-output/LSE checkpoint backward emits a physical-shaped f32 bias gradient, with a deterministic lexicographic broadcast reduction in the native arithmetic core. Distinct checked broadcast ABIs bind physical bias extents, host copies and private saved-state allocations; public reverse execution has SM120 device proof. The existing full-shape route optionally emits a f32 bias gradient with one deterministic writer per element and a replay-bound fourth result. The checked eleven-buffer bias-gradient ABI and bounded public paired AD export have SM120 device proof. SM120 typed B fragment packing admits explicitly transposed row-major fp16/bf16 physical views through pitched scalar gathers; The static row-major RHS Schedule profile and checked RMSNorm RHS producer/consumer edge have SM120 exact-device proof; dynamic, fused and general producer integration remain separate. SM120 f16/bf16 matmul emits explicit typed fragment K loops and fp32 bias/activation/residual stores with final f16/f32 output conversion. Replays registered Schedule decisions, including gfx1201 packed sparse MMA fragments with f32 or matching f16/bf16 accumulation, independently signed byte-addressable INT4/i8 with i32 accumulation, and independently typed FP8/BF8 operands with f32 accumulation, into Tile carriers and structured SSD loops, including the x86 absolute/floor/ceil/trunc and inclusive trailing-axis cumsum contracts and SM120 physical batch/head bias broadcasting. The x86 u8s8 matmul recipe preserves unsigned A, signed B and modulo-i32 accumulation in the physical MMA descriptor. The opt-in ssd-gpu=nvidia/rocm mode accepts one isolated verified static f32 SSD entry, assigns a block to each head/value column and at most 256 state lanes, and uses shared-memory barriers with an ordered leader reduction. It emits a replay-bound GPU package input; device validation and performance admission remain separate.",
        input_dialects=("tile", "schedule", "func", "tessera", "tensor", "scf", "arith", "memref", "cf"),
        output_dialects=("tile", "gpu", "llvm", "arith", "scf", "tensor", "memref", "math", "func", "cf"),
        required_attrs=("chunk_size", "artifact_hash", "storage", "accum", "output", "a_layout", "b_layout", "contract", "bias_shape"),
        preserved_attrs=("tessera.native.program_shape_ir", "tessera.native.tensor_program_shape_profile", "tessera.native.tensor_program_dimension_bindings", "tessera.native.tensor_program_capacity_types", "tessera.native.tensor_program_shape_bindings", "tessera.native.tensor_program_shape_variables", "tessera.native.tensor_program", "tessera.native.tensor_program_source", "tessera.native.tensor_program_frame_json", "tessera.launch_bindings", "source_hash", "tessera.rocm.block_quant_source", "tessera.ssd.source", "tessera.ssd.cooperative", "tessera.autodiff.temporary_bytes", "tessera.schedule_hash", "numeric_policy", "tile.epilogue", "tile.residual", "tile.epilogue_order"),
        pass_kind="lowering", sprint="W5.2f",
    ),
    PassMetadata(
        name="tessera-storage-legalize",
        cpp_class="StorageLegalize",
        summary=(
            "SM120 bounded-query schema-8 row members retain a dynamic logical query axis, checked sequence capacity and runtime row guards; existing static row schemas are unchanged. Native bounded-query RMSNorm members preserve fixed B/H/D, dynamic Sq, explicit capacity/prefix/column guards and immutable epsilon; static normalization recipes remain unchanged. "
            "C4 (TIRx): terminal packing — stamps `tessera.storage_packed` + "
            "`tessera.storage_container` on sub-byte / block-scaled storage "
            "(fp4 / nvfp4 / fp6 / int4). Named targets gate this on the actual "
            "operation, structured physical descriptor, and complete def-use "
            "consumer (packed load/unpack, supported load/store round trip, "
            "packed matmul, or explicit conversion); runs last. An empty "
            "target remains an explicit inspection transform."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        diagnostic_codes=(),
        pass_kind="transform",
        sprint="C4 (TIRx)",
    ),
    PassMetadata(
        name="tessera-storage-pack-consume",
        cpp_class="StoragePackConsume",
        summary=(
            "C4 part 1 (TIRx): the first real consumer of the packing markers — "
            "reads tessera.storage_packed / storage_container + "
            "numeric_policy.storage and emits the structured "
            "#tile.packed_format logical/container/bits/factor/signedness/"
            "encoding/lane-order contract for a backend's packed load/store."
        ),
        input_dialects=("tessera",),
        output_dialects=("tessera",),
        required_attrs=("tessera.storage_packed", "tessera.storage_container"),
        diagnostic_codes=("DTYPE_PACK_BAD_WIDTHS",),
        must_run_after=("tessera-storage-legalize",),
        pass_kind="transform",
        sprint="C4 (TIRx)",
    ),
    PassMetadata(
        name="tessera-symdim-equality",
        cpp_class="SymbolicDimEquality",
        summary=(
            "Consumes typed coefficient-vector `tessera.presburger_constraints` "
            "through MLIR integer Presburger analysis; verifies compatibility "
            "`tessera.dim_bindings` equations + "
            "per-op dim-name contracts (reshape / transpose / matmul), "
            "with bounded native instantiation for rank-four attention (including divisible grouped heads) and matmul recipes, with SSA-value propagation seeded by frontend argument-local "
            "tessera.dim_names or legacy tessera.arg_dim_names, concrete sum-of-products witness "
            "checking, interprocedural cross-checks via func.call, and "
            "scf.for/scf.if/scf.while region recursion. Optional instantiate bindings "
            "specialize straight-line matmul/attention recipes only after complete shape "
            "transfer and concrete Presburger witness checks."
        ),
        input_dialects=("tessera", "func", "scf"),
        output_dialects=("tessera", "func", "scf"),
        required_attrs=(
            "tessera.dim_bindings",
            "tessera.dim_sizes",
            "tessera.dim_names",
            "tessera.arg_dim_names",
        ),
        preserved_attrs=(
            "tessera.presburger_constraints",
            "tessera.presburger_digest",
            "tessera.nonlinear_shape_guards",
            "tessera.nonlinear_shape_guard_digest",
            "tessera.dim_bindings",
            "tessera.dim_sizes",
            "tessera.dim_names",
            "tessera.arg_dim_names",
        ),
        diagnostic_codes=(
            "SYMDIM_BINDING_MALFORMED",
            "SYMDIM_BINDING_VIOLATION",
            "SYMDIM_CALL_ARG_MISMATCH",
            "SYMDIM_DIM_SIZES_MALFORMED",
            "SYMDIM_FLOW_INCONSISTENCY",
            "SYMDIM_IF_BRANCH_MISMATCH",
            "SYMDIM_LOOP_YIELD_MISMATCH",
            "SYMDIM_MATMUL_CONTRACT_VIOLATION",
            "SYMDIM_PRESBURGER_MALFORMED",
            "SYMDIM_PRESBURGER_UNSATISFIABLE",
            "SYMDIM_NONLINEAR_GUARD_MALFORMED",
            "SYMDIM_NONLINEAR_GUARD_INCOMPLETE",
            "SYMDIM_NONLINEAR_GUARD_VIOLATION",
            "SYMDIM_RESHAPE_VIOLATION",
            "SYMDIM_TRANSPOSE_VIOLATION",
        ),
        # V6b: inserted after DistributionLowering in the named
        # pipelines because the latter injects tessera.dim_sizes.
        must_run_after=("tessera-distribution-lower",),
        pass_kind="transform",
        sprint="V5 + V2-flow + V3a + V3b + V3c",
    ),
    PassMetadata(
        name="tessera-tile-barrier-reuse-legality",
        cpp_class="TileBarrierReuseLegality",
        summary=(
            "Allocation-scoped asynchronous completion and all pending storage "
            "footprints; may-live scf.if/scf.for and CFG joins reject reuse, "
            "premature deallocation and use-after-free. Unknown allocation "
            "provenance and unsupported region lifetimes fail closed. "
            "SSA edge renaming distinguishes loop/CFG token generations; static "
            "origin reachability alone never releases an access."
        ),
        input_dialects=("tessera", "tile", "func", "scf", "cf", "schedule"),
        output_dialects=("tessera", "tile", "func", "scf", "cf", "schedule"),
        required_attrs=(),
        diagnostic_codes=("TILE_BARRIER_REUSE_MISSING_BARRIER",),
        pass_kind="verifier",
        sprint="C2 (TIRx)",
    ),
    PassMetadata(
        name="tessera-tile-buffer-arena",
        cpp_class="TileBufferArena",
        summary="Recheck path-sensitive reuse lifetimes, GPU kernel scalar uniformity and private-call ownership before materializing workgroup arenas; uniform nested dynamic GPU arenas reserve group maxima and export a recoverable checked native host sizer and wire gpu.launch_func byte counts. Propagate view/cast address space and preserve call ABIs. NVGPU completion accepts unanimous branch and identity loop token forwarding; loop-external generation replacement requires a proven nonempty loop or a matching zero-trip seed; fixed-slot rotating generations require a seed, per-iteration wait/publication/read/release/refill recurrence and final drain. Bijective N-slot memref carries fully release each iteration; N-slot carries can retain one destination-matched pending token with seed, read/release/refill and final-drain proofs. Optional emit-apple-msl consumes a bounded typed dynamic arena and preserves the native sizing companion. Module-owned tessera.denormal_mode selects unspecified legacy behavior, integer-significand IEEE f32 add/sub/mul/div with gradual underflow and ties-to-even rounding, or explicit input/output FTZ around the same arithmetic core. Other floating operations and fast-math overrides refuse explicit policy.",
        input_dialects=("tile", "func", "memref", "arith", "gpu", "scf", "cf", "dlti", "nvgpu"),
        output_dialects=("tile", "func", "memref", "arith", "gpu", "scf", "cf", "nvgpu"),
        required_attrs=("tile.buffer_group", "stage", "tile.barrier_id", "callee", "sym_visibility", "kernel", "gpu.kernel", "sym_name", "dlti.dl_spec", "dynamicSharedMemorySize", "numGroups", "unsignedCmp", "tessera.denormal_mode"),
        preserved_attrs=("tessera.denormal_mode", "tessera.apple.denormal_mode"),
        diagnostic_codes=("TILE_BARRIER_REUSE_MISSING_BARRIER",),
        can_run_after=("tessera-tile-buffer-reuse",),
        sprint="W2.4a / CAKE / SO-2",
    ),
    PassMetadata(
        name="tessera-tile-buffer-reuse",
        cpp_class="TileBufferReuse",
        summary="Assign memref reuse groups in func.func and gpu.func using all-path completion, kernel scalar and induction uniformity, uniform branch exclusivity, released loop-local lifetimes and body-derived private-call borrowing summaries; NVGPU copy/group/drain plus a GPU barrier proves native async completion through unanimous branches and identity loop carries; loop-external replacement is generation-sensitive and preserves zero-trip seeds; fixed-slot rotating generations require a complete seed/iteration/final-drain ownership recurrence; bijective N-slot memref carries require per-iteration completion/release; N-slot single-pending carries require a coupled token/slot recurrence and final drain; uniform enclosing loops and branches preserve the proof; unknown ownership prevents reuse.",
        input_dialects=("tile", "func", "memref", "arith", "gpu", "scf", "cf", "nvgpu"),
        output_dialects=("tile", "func", "memref", "arith", "gpu", "scf", "cf", "nvgpu"),
        required_attrs=("stage", "tile.barrier_id", "callee", "sym_visibility", "kernel", "gpu.kernel", "sym_name", "numGroups", "unsignedCmp"),
        sprint="W2.4a / CAKE / SO-2",
    ),
    PassMetadata(
        name="tessera-tile-dataflow-legality",
        cpp_class="TileDataflowLegality",
        summary=(
            "P1a / CAKE §5.3 (W2.4's TileDataflowLegalityPass): derives — "
            "never name-matches — arrive→wait token pairing with slot "
            "identity, barrier origin, pipeline-ring advancement, and "
            "SSA-keyed TMA expect agreement, resolving across scf.for "
            "block-argument edges via the shared TileValueProvenance "
            "loop-carry resolver and failing closed on the underivable. "
            "Runs after the post-NVTMADescriptor C3/C6 blocks in both "
            "NVIDIA pipeline builders."
        ),
        input_dialects=("tessera", "tile", "func", "scf"),
        output_dialects=("tessera", "tile", "func", "scf"),
        required_attrs=("slot", "expect_tx", "tile.retire_all"),
        diagnostic_codes=(
            "TILE_WAIT_TOKEN_UNPAIRED",
            "TILE_WAIT_SLOT_MISMATCH",
            "TILE_WAIT_BARRIER_DISAGREES",
            "TILE_BARRIER_ORIGIN_UNRESOLVED",
            "TILE_PIPELINE_RING_STALE",
            "TILE_PIPELINE_RING_UNDERIVED",
            "TILE_TMA_EXPECT_MISMATCH",
            "TILE_TMA_DESC_ORIGIN_UNRESOLVED",
            "TILE_ROLE_RELATION_INVALID",
        ),
        pass_kind="verifier",
        sprint="TILE-SYNC-TYPED-2026-08-15",
    ),
    PassMetadata(
        name="tessera-tile-ir-lowering",
        cpp_class="TileIRLoweringPass",
        summary=(
            "Lowers legacy attention/control Tile entries. Standalone SM120 "
            "Graph matmul delegates to the registered Graph-to-Schedule and "
            "Schedule-to-Tile passes, preserving replay-verified pointer-backed "
            "views, typed fragments and accumulator lineage. Canonical tensor K "
            "reductions recover their Graph contraction only after whole-function "
            "semantic tiling replay verifies padding, accumulator and epilogue. "
            "The canonical-recovery-only stage runs before SM120 Graph prepasses "
            "and retains the recovered Graph contraction for normal scheduling. "
            "Explicit SM120 attention admits matching fp16/bf16 result storage, "
            "retaining FP32 streaming accumulation and LSE normalization before "
            "a final native result cast; sibling result-storage gates remain FP32."
        ),
        input_dialects=("tessera", "schedule", "func", "tessera_attn"),
        output_dialects=("tile", "llvm", "arith", "scf", "tensor", "tessera_attn"),
        preserved_attrs=("numeric_policy", "tessera.schedule_hash"),
        pass_kind="lowering",
        sprint="W1.1-SM120-LEGACY-SCHEDULE-2026-10-02",
    ),
    PassMetadata(
        name="tessera-tile-pipeline-legality",
        cpp_class="TilePipelineLegality",
        summary=(
            "C3 (TIRx): SSA pipeline legality — tile.pipeline_init producer "
            "phase=1 / consumer phase=0 asymmetry, rejection of annotation-only "
            "#tile.pipeline_state metadata, and per-tile.barrier_id barrier-kind "
            "consistency."
        ),
        input_dialects=("tessera", "tile", "func"),
        output_dialects=("tessera", "tile", "func"),
        required_attrs=("tile.barrier", "tile.barrier_id"),
        diagnostic_codes=(
            "TILE_PIPELINE_PHASE_ASYMMETRY",
            "TILE_PIPELINE_LEGACY_METADATA",
            "TILE_PIPELINE_BARRIER_KIND_MISMATCH",
        ),
        pass_kind="verifier",
        sprint="C3 (TIRx)",
    ),
    PassMetadata(
        name="tessera-tiling",
        cpp_class="TilingPassImpl",
        summary=(
            "Generic tensor M/N/K tiling and value carriers; explicit SM120 "
            "matmul instead produces the replay-bound native Schedule contract "
            "before K-reduction materialization at the Schedule-to-Tile boundary."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "schedule", "tile", "tensor", "arith", "scf"),
        preserved_attrs=("numeric_policy", "schedule.artifact_hash"),
        pass_kind="lowering",
        sprint="W1.1-SM120-NATIVE-K-SCHEDULE-2026-10-02",
    ),
    PassMetadata(
        name="tessera-to-linalg",
        cpp_class="TesseraToLinalgPass",
        summary=(
            "Lowers supported Tessera tensor math to upstream DPS Linalg. "
            "Dynamic same-rank binary operations guard operand/result extents; "
            "zeros_like adjoints allocate from logical primal dimensions. "
            "Static public slice/dynamic_slice normalize clipped Python bounds into tensor.extract_slice with preserved activity/effects. "
            "Matmul remains within its independently checked physical envelope."
        ),
        input_dialects=("tessera", "func", "tensor", "arith"),
        output_dialects=("linalg", "tensor", "arith", "math", "cf"),
        required_attrs=("numeric_policy",),
        diagnostic_codes=("NUMERIC_POLICY_ACCUM_UNREALIZABLE",),
        pass_kind="lowering",
        sprint="IR-NATIVE-FOUNDATION-1",
    ),
    PassMetadata(
        name="tessera-warpspec-legality",
        cpp_class="WarpSpecLegality",
        summary=(
            "C6 (TIRx): the 7 'Debugging Warp-Specialized Kernels' appendix "
            "invariants — init placement, collective-in-branch, loop-count "
            "agreement, TMA visibility fence, arrival-count==init-count, "
            "use-after-free. Runs after WarpSpecialization and again after "
            "NVTMADescriptor in the GPU / nvidia pipelines."
        ),
        input_dialects=("tessera", "tile", "func", "scf"),
        output_dialects=("tessera", "tile", "func", "scf"),
        required_attrs=("tile.warp_role", "tile.barrier", "tile.barrier_id",
                        "tile.pipeline", "tile.trip_count", "tile.buf"),
        diagnostic_codes=(
            "WARPSPEC_ARRIVAL_COUNT_MISMATCH",
            "WARPSPEC_COLLECTIVE_IN_DIVERGENT_BRANCH",
            "WARPSPEC_INIT_UNDER_GUARD",
            "WARPSPEC_LOOP_COUNT_DISAGREE",
            "WARPSPEC_MISSING_VISIBILITY_FENCE",
            "WARPSPEC_USE_AFTER_FREE",
            "WARPSPEC_MMA_NOT_TOKEN_SYNCED",
            "WARPSPEC_MMA_TOKEN_NOT_RETIRED",
        ),
        pass_kind="verifier",
        sprint="C6 (TIRx)",
    ),
    PassMetadata(
        name="tessera-x86-approximate-generated-math",
        cpp_class="X86ApproximateGeneratedMathPass",
        summary=(
            "Replaces transcendental math ops in generated x86 kernels with "
            "MLIR polynomial approximations so they vectorize at the declared "
            "level; refuses any math op left without one rather than a "
            "per-element libm call."
        ),
        input_dialects=("func", "llvm", "arith", "math", "scf"),
        output_dialects=("func", "llvm", "arith", "math", "scf", "vector"),
        required_attrs=("tessera_x86.generated",),
        preserved_attrs=("tessera_x86.level",),
        diagnostic_codes=(),
        must_run_after=("tessera-x86-keep-generated-kernels",),
        pass_kind="lowering",
        sprint="X86-ISA-TIER-1",
    ),
    PassMetadata(
        name="tessera-x86-generate-elementwise",
        cpp_class="X86GenerateElementwisePass",
        summary=(
            "X86-ISA-TIER-1 V2: with a declared x86-64 level, gives each x86 "
            "unary/binary f32 shim call a compiler-generated definition with "
            "the same C ABI (vector loop at the level's f32 width plus a "
            "scalar tail) and marks its tessera_x86.abi_call as generated."
        ),
        input_dialects=("tessera_x86", "func", "llvm", "arith"),
        output_dialects=("tessera_x86", "func", "llvm", "arith", "math", "scf"),
        required_attrs=(),
        preserved_attrs=(),
        diagnostic_codes=(),
        # Runs after tessera-tile-to-x86 (no Layer-B entry), which follows the contract pass.
        must_run_after=("declare-x86-pipeline-contract",),
        pass_kind="lowering",
        sprint="X86-ISA-TIER-1",
    ),
    PassMetadata(
        name="tessera-x86-keep-generated-kernels",
        cpp_class="X86KeepGeneratedKernelsPass",
        summary=(
            "Keeps only tessera_x86.generated kernel definitions so "
            "tessera-x86-generated-to-llvm can lower them to the LLVM dialect."
        ),
        input_dialects=("tessera_x86", "func", "llvm", "arith", "math", "scf"),
        output_dialects=("func", "llvm", "arith", "math", "scf"),
        required_attrs=("tessera_x86.generated",),
        preserved_attrs=("tessera_x86.level",),
        diagnostic_codes=(),
        must_run_after=("tessera-x86-generate-elementwise",),
        pass_kind="lowering",
        sprint="X86-ISA-TIER-1",
    ),
    PassMetadata(
        name="tessera-x86-materialize-layout-casts",
        cpp_class="X86GraphLayoutMaterializationPass",
        summary=(
            "Consumes row-major/BHSD/NHWC Graph layout casts as indexed x86 "
            "binding contracts backed by the generic emitter's physical "
            "C-order materializer."
        ),
        input_dialects=("tessera", "func"),
        output_dialects=("tessera", "func"),
        required_attrs=("tessera.layout",),
        preserved_attrs=("tessera.source_layout",),
        diagnostic_codes=(),
        must_run_after=("tessera-layout-legality",),
        pass_kind="lowering",
        sprint="CORE-COMPILER-TRAINING-SPINE",
    ),
    PassMetadata(
        name="verify-x86-executable",
        cpp_class="VerifyX86ExecutablePass",
        summary=(
            "Rejects surviving Tile family carriers and x86 packages that "
            "lack both a native ABI call and a registered tessera_x86 Target marker."
        ),
        input_dialects=("tessera_x86", "func", "llvm"),
        output_dialects=("tessera_x86", "func", "llvm"),
        required_attrs=("tessera.pipeline.family", "tessera.pipeline.arch"),
        pass_kind="verifier",
        sprint="X86-TYPED-FAMILY-PLUGIN-1",
    ),
)


# ─────────────────────────────────────────────────────────────────────────
# Public helpers
# ─────────────────────────────────────────────────────────────────────────


def all_pass_names() -> tuple[str, ...]:
    return tuple(sorted(p.name for p in REGISTERED_PASSES))


def pass_lookup(name: str) -> PassMetadata | None:
    for spec in REGISTERED_PASSES:
        if spec.name == name:
            return spec
    return None


def passes_emitting_code(code: str) -> tuple[PassMetadata, ...]:
    """Return passes that emit a given diagnostic code.  Cross-ref
    convenience for the diagnostic-code dashboard."""
    return tuple(p for p in REGISTERED_PASSES if code in p.diagnostic_codes)


__all__ = [
    "PassMetadata",
    "REGISTERED_PASSES",
    "all_pass_names",
    "pass_lookup",
    "passes_emitting_code",
]
