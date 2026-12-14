"""Shared compiler capability registry for targets, ops, and runtime status."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

from .nvidia_dtype_contract import sm120_supported_storage_dtypes
from .op_catalog import GRAPH_OP_TO_SPEC, LEGACY_GRAPH_OP_ALIASES, canonical_graph_op_name
from .rocm_exact_device_proofs import GFX1201_PUBLIC_PROOFS
from .x86_dtype_contract import x86_ready_storage_dtypes


CAPABILITY_REGISTRY_VERSION = "tessera.capabilities.v1"
RuntimeStatus = str


@dataclass(frozen=True)
class OpCapability:
    op_name: str
    runtime_status: RuntimeStatus
    dtypes: tuple[str, ...] = ()
    ranks: tuple[int, ...] = ()
    layouts: tuple[str, ...] = ("row_major",)
    reason: str = ""
    dtypes_derived: bool = False
    min_rank: int | None = None
    graph_only_dtypes: tuple[str, ...] = ()
    """Additional semantic Graph storage; no executable primal kernel claim."""
    """True when `dtypes` came from `policy accumulator ∩ target dtypes` rather
    than from an explicit backend declaration.

    LEGALITY and KERNEL EXISTENCE are different claims and this field keeps
    them apart. A derived set answers "can the type system express this here" --
    sm90 declares fp8 storage and `gelu` accumulates at f32, so `gelu(fp8)` is
    expressible. It does NOT mean an fp8 gelu kernel exists, and the backend
    manifest is a kernel claim. Without this distinction the sm90 dashboard
    would assert fp8 kernels for every activation, which is the same over-claim
    that put nine phantom FFT rows on the NVIDIA dashboard."""

    @property
    def executable(self) -> bool:
        return self.runtime_status == "ready"


@dataclass(frozen=True)
class TargetCapability:
    name: str
    aliases: tuple[str, ...]
    family: str
    runtime_backend: str
    default_runtime_status: RuntimeStatus
    supported_ops: Mapping[str, OpCapability] = field(default_factory=dict)
    supported_dtypes: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    reason: str = ""

    def op(self, op_name: str) -> OpCapability:
        canonical = canonical_op(op_name)
        return self.supported_ops.get(canonical, OpCapability(
            op_name=canonical,
            runtime_status=self.default_runtime_status,
            dtypes=self.supported_dtypes,
            reason=self.reason or f"{canonical} uses {self.default_runtime_status} on {self.name}",
        ))


@dataclass(frozen=True)
class CapabilityResult:
    target: str
    op_name: str
    supported: bool
    runtime_status: RuntimeStatus
    reason: str = ""
    capability_version: str = CAPABILITY_REGISTRY_VERSION


def canonical_op(op_name: str) -> str:
    if op_name.startswith("tessera.ops."):
        op_name = op_name.removeprefix("tessera.ops.")
    if not op_name.startswith("tessera."):
        spec = GRAPH_OP_TO_SPEC.get(op_name)
        if spec is not None:
            op_name = spec.graph_name
        else:
            from .op_catalog import graph_name_for
            op_name = graph_name_for(op_name) or op_name
    return canonical_graph_op_name(LEGACY_GRAPH_OP_ALIASES.get(op_name, op_name))


def normalize_target(target: object = "cpu") -> str:
    if target is None:
        return "cpu"
    if isinstance(target, str):
        normalized = target.lower().replace("-", "_")
        normalized = _ALIASES.get(normalized, normalized)
        if normalized not in TARGET_CAPABILITIES:
            allowed = sorted(TARGET_CAPABILITIES)
            raise ValueError(f"unsupported Tessera target {target!r}; expected one of {allowed}")
        return normalized
    from .gpu_target import GPUTargetProfile, ISA
    if isinstance(target, GPUTargetProfile):
        if target.isa >= ISA.SM_120:
            return "nvidia_sm120"
        if target.isa >= ISA.SM_100:
            return "nvidia_sm100"
        if target.isa >= ISA.SM_90:
            return "nvidia_sm90"
        return "nvidia_sm80"
    raise TypeError(f"unsupported Tessera target object {type(target)!r}")


def get_target_capability(target: object = "cpu") -> TargetCapability:
    return TARGET_CAPABILITIES[normalize_target(target)]


def supports_op(
    target: object,
    op: str,
    *,
    dtype: Optional[str] = None,
    rank: Optional[int] = None,
) -> CapabilityResult:
    target_name = normalize_target(target)
    cap = TARGET_CAPABILITIES[target_name]
    op_cap = cap.op(op)
    graph_only_dtype = dtype is not None and dtype in op_cap.graph_only_dtypes
    dtype_ok = dtype is None or not op_cap.dtypes or dtype in op_cap.dtypes or graph_only_dtype
    rank_ok = rank is None or (
        (not op_cap.ranks or rank in op_cap.ranks)
        and (op_cap.min_rank is None or rank >= op_cap.min_rank)
    )
    supported = op_cap.runtime_status != "unsupported" and dtype_ok and rank_ok
    reason = op_cap.reason
    if not dtype_ok:
        reason = f"dtype {dtype!r} is not supported for {op_cap.op_name} on {target_name}"
    elif not rank_ok:
        reason = f"rank {rank!r} is not supported for {op_cap.op_name} on {target_name}"
    return CapabilityResult(
        target=target_name,
        op_name=op_cap.op_name,
        supported=supported,
        runtime_status=("artifact_only" if graph_only_dtype else op_cap.runtime_status)
            if supported else "unsupported",
        reason=reason,
    )


def runtime_status(target: object, op: str | None = None) -> RuntimeStatus:
    cap = get_target_capability(target)
    if op is None:
        return cap.default_runtime_status
    return supports_op(target, op).runtime_status


def target_aliases() -> dict[str, str]:
    return dict(_ALIASES)


# ─────────────────────────────────────────────────────────────────────────────
# W2 — an op's dtype set is derived from its NUMERIC POLICY ∩ the target
#
# `_ops()` defaulted every op it enumerated to `("fp32", "f32")`. The
# consequence was not "conservative", it was wrong and inconsistent:
#
#     gelu(bf16)   cpu=n  x86=n  apple_cpu=n  sm90=n  gfx942=n  |  gfx1151=Y
#
# gfx1151 said yes only because it declares ONE op, so everything else fell
# through to the target's dtype tuple; gfx942 declares four and got the blanket
# default. The same op, opposite answers, decided by how many rows a target
# happened to enumerate rather than by anything architectural -- and CDNA3 is
# not worse at bf16 than RDNA 3.5.
#
# It also contradicted the reduced-precision work directly: the storage-dtype
# wrapper computes `gelu(bf16)` at f32 and stores back, while this gate said the
# backend could not do it. Two parts of the compiler answering one question
# differently is the thing the registry work exists to remove.
#
# The derivation: an op admits a target storage dtype when the op's declared
# ACCUMULATOR can hold it. `accum="fp32"` admits bf16/fp16/fp32 and excludes
# fp64; the decomposition kinds declare `accum="fp64"` and admit it, which is
# what "use f64 where the algorithm expects it" means concretely. Integer and
# sub-byte support stays an EXPLICIT per-op declaration -- an f32 accumulator
# says nothing about int8 matmul, and deriving it would be a guess.

_FLOAT_WIDTH = {
    "fp8_e4m3": 1, "fp8_e5m2": 1, "fp6_e2m3": 1, "fp6_e3m2": 1,
    "fp4_e2m1": 1, "nvfp4": 1,
    "bf16": 2, "fp16": 2,
    "fp32": 4, "f32": 4,
    "fp64": 8,
}


def _dtypes_from_policy(op_name: str, target_dtypes: tuple[str, ...]) -> tuple[str, ...]:
    """Target float dtypes the op's accumulator can hold, widest-first order kept."""
    try:
        from .primitive_coverage import _policy_for_name
    except Exception:  # pragma: no cover - bootstrap
        return ("fp32", "f32")
    public = op_name.removeprefix("tessera.")
    policy = _policy_for_name(public) or _policy_for_name(op_name)
    if policy is None:
        return ("fp32", "f32")
    ceiling = _FLOAT_WIDTH.get(str(policy.accum), 4)
    admitted = tuple(
        d for d in target_dtypes
        if d in _FLOAT_WIDTH and _FLOAT_WIDTH[d] <= ceiling
    )
    # A target that declares no float this op can hold still gets f32: the
    # reference lane is f32 and an empty dtype tuple would read as "this op is
    # unsupported here", which is a different and stronger claim.
    return admitted or ("fp32", "f32")


#: Sentinel marking "this op did not state its dtypes" -- resolved per target
#: by `_with_derived_dtypes` once the target's own tuple is known. Identity, not
#: equality: a backend that explicitly declares `("fp32", "f32")` because that
#: is genuinely all it proved must NOT be silently widened.
_DEFAULT_DTYPES: tuple[str, ...] = ("fp32", "f32")


def _ops(status: RuntimeStatus, names: tuple[str, ...], *, reason: str = "",
         dtypes: tuple[str, ...] | None = None) -> dict[str, OpCapability]:
    """Build per-op capabilities.

    `dtypes` is an explicit override and still wins -- a backend that has
    PROVEN a specific set (sm120's 13-dtype matmul) states it directly. When
    omitted the op is left on the sentinel and resolved from its numeric policy
    against the target's dtypes below.
    """
    resolved = _DEFAULT_DTYPES if dtypes is None else dtypes
    return {
        canonical_op(name): OpCapability(canonical_op(name), status, dtypes=resolved, reason=reason)
        for name in names
    }


def _with_derived_dtypes(target: TargetCapability) -> TargetCapability:
    """Resolve sentinel op dtypes from `policy accumulator ∩ target dtypes`.

    Done as a post-pass rather than threaded through 33 `_ops()` call sites --
    several of which are written before the target's own `supported_dtypes`
    literal, so they could not read it anyway.
    """
    import dataclasses

    ops = dict(target.supported_ops)
    changed = False
    for name, cap in list(ops.items()):
        if cap.dtypes is not _DEFAULT_DTYPES:
            continue  # explicitly declared -- leave it alone
        ops[name] = dataclasses.replace(
            cap, dtypes=_dtypes_from_policy(name, target.supported_dtypes),
            dtypes_derived=True)
        changed = True
    return dataclasses.replace(target, supported_ops=ops) if changed else target


_CPU_OPS = tuple(sorted(GRAPH_OP_TO_SPEC))
_APPLE_GPU_READY = ("tessera.matmul", "tessera.flash_attn", "tessera.softmax", "tessera.softmax_safe", "tessera.gelu", "tessera.rope")
# Stateful f32 optimizer kernel.  The p/g/m/v buffer ABI and update rules are
# deliberately shared with the x86 and ROCm optimizer lanes; non-f32 or
# non-contiguous calls are runtime reference overrides, not native support.
_APPLE_GPU_OPTIMIZER_READY = (
    "tessera.sgd", "tessera.momentum", "tessera.adam", "tessera.adamw",
    "tessera.lion",
)
_APPLE_GPU_SCATTER_READY = (
    "tessera.scatter", "tessera.scatter_add", "tessera.scatter_reduce",
)
_APPLE_GPU_SPMM_CSR_READY = ("tessera.spmm_csr",)
_APPLE_GPU_SPMM_COO_READY = ("tessera.spmm_coo",)
_APPLE_GPU_SDDMM_READY = ("tessera.sddmm",)
_APPLE_GPU_BSMM_READY = ("tessera.bsmm",)
_APPLE_GPU_MOE_COMPUTE_READY = ("tessera.moe",)
_APPLE_GPU_MOE_TRANSPORT_READY = (
    "tessera.moe_dispatch", "tessera.moe_combine",
)

# E1 (partial-ops uplift, 2026-05-20).  apple_gpu ships fused MSL kernels for
# all 17 GA primitives (12 GA3 core + 5 GA5 differential-form) and 9 EBM
# primitives.  This table mirrors ``backend_manifest._CLIFFORD_APPLE_GPU_FUSED``
# + ``_EBM_APPLE_GPU_FUSED`` so the e2e_coverage audit walker's ``runtime``
# axis resolves to ``fused`` (instead of ``unknown``) for these ops — that's
# what flips them from PARTIAL → COMPLETE.  Per-op dtype tuples reflect the
# actual kernel inventory: only geometric_product + rotor_sandwich ship
# fp16/bf16 ports today; the other 15 GA ops and every EBM op are fp32-only
# for v1.  Adding more dtype lanes is a backend-side change; this table just
# teaches the capability registry what the manifest already says.
_APPLE_GPU_FUSED_OPS: dict[str, tuple[str, ...]] = {
    # GA3 core (12 ops)
    "clifford_geometric_product": ("fp32", "fp16", "bf16"),
    "clifford_rotor_sandwich":    ("fp32", "fp16", "bf16"),
    "clifford_reverse":           ("fp32",),
    "clifford_grade_involution":  ("fp32",),
    "clifford_conjugate":         ("fp32",),
    "clifford_norm":              ("fp32",),
    "clifford_wedge":             ("fp32",),
    "clifford_left_contraction":  ("fp32",),
    "clifford_inner":             ("fp32",),
    "clifford_grade_projection":  ("fp32",),
    "clifford_exp":               ("fp32",),
    "clifford_log":               ("fp32",),
    # GA5 differential-form (5 ops)
    "clifford_hodge_star":        ("fp32",),
    "clifford_ext_deriv":         ("fp32",),
    "clifford_vec_deriv":         ("fp32",),
    "clifford_codiff":            ("fp32",),
    "clifford_integral":          ("fp32",),
    # EBM (9 ops with shipped MSL kernels)
    "ebm_inner_step":             ("fp32",),
    "ebm_refinement":             ("fp32",),
    "ebm_langevin_step":          ("fp32",),
    "ebm_decode_init":            ("fp32",),
    "ebm_bivector_langevin":      ("fp32",),
    "ebm_sphere_langevin":        ("fp32",),
    "ebm_self_verify":            ("fp32",),
    "ebm_energy":                 ("fp32",),
    "ebm_partition_exact":        ("fp32",),
    # E2 (partial-ops uplift, 2026-05-20) — M7 ``complex_*`` ops with
    # fused Apple GPU MSL kernels.  Keyed by the **public** name (the
    # backend manifest uses a ``complex_`` prefix on two of them —
    # ``mobius`` → ``complex_mobius``, ``stereographic`` →
    # ``complex_stereographic`` — but ``audit._axis_runtime`` looks the
    # capability registry up by the public name, not the backend alias).
    "complex_mul":                ("fp32",),
    "complex_exp":                ("fp32",),
    "mobius":                     ("fp32",),
    "stereographic":              ("fp32",),
}


def _apple_gpu_fused_caps() -> dict[str, OpCapability]:
    """Build per-op ``OpCapability(runtime_status='fused')`` entries from
    ``_APPLE_GPU_FUSED_OPS``.  Keyed by ``canonical_op(name)`` to match
    ``audit._axis_runtime``'s lookup path.
    """
    out: dict[str, OpCapability] = {}
    for name, dtypes in _APPLE_GPU_FUSED_OPS.items():
        key = canonical_op(name)
        out[key] = OpCapability(
            op_name=key,
            runtime_status="fused",
            dtypes=dtypes,
            reason=(
                f"Apple GPU ships a fused MSL kernel for {name} "
                f"(backend_manifest._{'CLIFFORD' if name.startswith('clifford_') else 'EBM'}_APPLE_GPU_FUSED)"
            ),
        )
    return out

# Sprint G-2 (2026-05-11): expanded to match the planned NVIDIA kernel
# inventory in `docs/backends/nvidia/kernel-inventory.md`.  Each entry
# here ships a Target IR artifact under CUDA 13.3.
# The `cuda_13_3` / `rocm_7_2_3` feature markers below are EVALUATION BASELINES,
# not toolchain pins: they say which toolkit the per-target feature matrix was
# derived under. The pins themselves live in gpu_target.py / rocm_target.py /
# cmake/TesseraToolchainPins.cmake (CUDA 13.4 since 2026-09-15, ROCm 10.2 since 2026-12-12) and
# are drift-gated by runtime_abi_audit.py. Rename a marker only when the matrix
# is actually re-evaluated under a newer toolkit.
_NVIDIA_ARTIFACT = (
    # Matmul / contraction family
    "tessera.matmul", "tessera.batched_gemm", "tessera.einsum",
    "tessera.linear_general", "tessera.qkv_projection",
    "tessera.fused_epilogue", "tessera.factorized_matmul",
    # Attention family
    "tessera.flash_attn",
    "tessera.multi_head_attention", "tessera.gqa_attention",
    "tessera.mqa_attention",
    "tessera.mla_decode", "tessera.mla_decode_fused",
    "tessera.deepseek_sparse_attention",
    "tessera.attn_top_k_blocks", "tessera.attn_compressed_blocks",
    "tessera.attn_sliding_window",
    "tessera.lightning_attention", "tessera.linear_attn",
    "tessera.gated_deltanet", "tessera.kimi_delta_attention",
    "tessera.modified_delta_attention", "tessera.gated_attention",
    "tessera.hybrid_attention",
    # Structured CUDA-kernel Target IR contracts. These are artifact-only:
    # lowering/verification is hardware-free; execution remains gated.
    "tessera.conv2d_nhwc", "tessera.kv_cache.read",
    # Normalization / activation / position encoding
    "tessera.layer_norm", "tessera.rmsnorm", "tessera.rmsnorm_safe",
    "tessera.softmax", "tessera.softmax_safe", "tessera.online_softmax",
    "tessera.gelu", "tessera.silu", "tessera.silu_mul",
    "tessera.rope", "tessera.alibi",
    # Composite helpers promoted during single-GPU closeout. CUDA carries
    # Target IR artifacts; executable smoke remains hardware-gated.
    "tessera.memory_index_score", "tessera.msa_index_scores",
    "tessera.varlen_sdpa", "tessera.score_combine",
)

# Sprint H-3 (2026-05-11): expanded to match the planned ROCm kernel
# inventory in `docs/backends/rocm/kernel-inventory.md`.
_ROCM_ARTIFACT = (
    "tessera.matmul", "tessera.batched_gemm", "tessera.einsum",
    "tessera.linear_general", "tessera.qkv_projection",
    "tessera.fused_epilogue", "tessera.factorized_matmul",
    "tessera.flash_attn",
    "tessera.multi_head_attention", "tessera.gqa_attention",
    "tessera.mqa_attention",
    "tessera.mla_decode", "tessera.mla_decode_fused",
    "tessera.deepseek_sparse_attention",
    "tessera.attn_sliding_window",
    "tessera.lightning_attention", "tessera.linear_attn",
    "tessera.gated_deltanet", "tessera.kimi_delta_attention",
    "tessera.modified_delta_attention", "tessera.gated_attention",
    "tessera.hybrid_attention",
    "tessera.layer_norm", "tessera.rmsnorm", "tessera.rmsnorm_safe",
    "tessera.softmax", "tessera.softmax_safe",
    "tessera.gelu", "tessera.silu", "tessera.silu_mul",
    "tessera.rope", "tessera.alibi",
    "tessera.memory_index_score", "tessera.msa_index_scores",
    "tessera.varlen_sdpa", "tessera.score_combine",
)


TARGET_CAPABILITIES: dict[str, TargetCapability] = {
    "cpu": TargetCapability(
        name="cpu",
        aliases=("cpu", "x86_64"),
        family="cpu",
        runtime_backend="numpy",
        default_runtime_status="ready",
        supported_ops={
            **_ops("ready", _CPU_OPS, reason="CPU reference/runtime path is available"),
            # Sprint 7 (2026-06-03): the numpy reference matmul executes f16/bf16
            # as well as f32, so the per-op dtype tuple is widened to match. The
            # target-agnostic Graph IR verifier consults the `cpu` capability
            # (it has no real-target context); the authoritative per-target gate
            # runs later in pipeline_gates. (batched_gemm stays fp32 — no batched
            # f16/bf16 yet.)
            canonical_op("tessera.matmul"): OpCapability(
                canonical_op("tessera.matmul"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16"),
                reason="CPU reference matmul executes f32/f16/bf16"),
            # Sprint 8 (2026-06-03): batched_gemm dtype tuple widened so f16/bf16
            # rank-3 batched matmul passes the target-agnostic Graph IR verifier
            # (which consults the `cpu` capability). The CPU value lane still
            # gates non-f32 batched in TileToApple; the GPU value lane executes
            # f16/bf16 batched via the bmm symbols.
            canonical_op("tessera.batched_gemm"): OpCapability(
                canonical_op("tessera.batched_gemm"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16"),
                reason="CPU reference batched matmul executes f32/f16/bf16; "
                       "CPU value lane is fp32-only, GPU value lane f32/f16/bf16"),
        },
        supported_dtypes=("fp32", "f32", "fp16", "bf16"),
        features=("reference_execution", "host_runtime"),
    ),
    # Native host lane. Keep this distinct from ``cpu`` so exact-target audit
    # rows cannot inherit reference execution or a numpy Target IR by alias.
    "x86": TargetCapability(
        name="x86",
        aliases=("x86",),
        family="x86",
        runtime_backend="native_cpu",
        default_runtime_status="ready",
        supported_ops={
            **_ops(
                "ready", _CPU_OPS,
                reason="x86 target contract is available; per-op native proof is manifest-gated",
            ),
            **_ops(
                "ready",
                ("tessera.logical_and", "tessera.logical_or", "tessera.logical_xor", "tessera.logical_not"),
                reason="x86 AVX-512 logical stable ABI executes bool storage",
                dtypes=("bool",),
            ),
            **_ops(
                "ready",
                ("tessera.bitwise_and", "tessera.bitwise_or", "tessera.bitwise_xor",
                 "tessera.bitwise_not", "tessera.popcount"),
                reason="x86 AVX-512 bitwise stable ABI executes int32 storage",
                dtypes=("int32",),
            ),
            **_ops(
                "ready", ("tessera.matmul", "tessera.gemm"),
                reason="x86 stable descriptors execute AVX-512 f32/f64, BF16-to-f32, and VNNI u8*s8-to-s32 matmul contracts",
                dtypes=("fp32", "f32", "fp64", "bf16", "int8", "uint8"),
            ),
            **_ops(
                "ready", ("tessera.where",),
                reason="x86 where stable ABI consumes bool condition storage and fp32 values",
                dtypes=("fp32", "f32", "bool"),
            ),
            **_ops(
                "ready", ("tessera.es_low_rank_correction",),
                reason=(
                    "Zen 5 AVX-512 rank-1 EGGROLL package consumes the typed "
                    "Schedule-to-Tile artifact with explicit member-RNG-v1 identity; "
                    "the integer VNNI lane remains fail-closed"
                ),
                dtypes=("fp32", "f32"),
            ),
            **_ops(
                "ready", ("tessera.stft", "tessera.istft"),
                reason=(
                    "x86 AVX-512 spectral package carries f16/bf16/f32 "
                    "storage through explicit two-byte ABIs with f32 accumulation"
                ),
                dtypes=("fp16", "bf16", "fp32", "f32"),
            ),
        },
        supported_dtypes=tuple(sorted(x86_ready_storage_dtypes())) + ("f32",),
        features=(
            "avx512f", "avx512dq", "avx512bw", "avx512vl",
            "avx512_vnni", "avx512_bf16", "fma", "native_cpu",
        ),
    ),
    # Sprint G-1 (2026-05-11): NVIDIA capability matrix pinned to
    # CUDA 13.3.  Each entry's `features` tuple records the
    # subset of `cuda_feature_set(isa)` flags that are functional under
    # 13.3; `supported_dtypes` mirrors `_TENSOR_CORE_DTYPES[isa]`
    # filtered to canonical Tessera dtype strings (TF32 is a math_mode,
    # not a storage dtype — see `tessera.dtype.canonicalize_dtype`).
    "nvidia_sm80": TargetCapability(
        name="nvidia_sm80",
        aliases=("sm80", "sm_80"),
        family="nvidia",
        runtime_backend="cuda",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", _NVIDIA_ARTIFACT, reason="NVIDIA Ampere artifact ships under CUDA 13.3; executable smoke is hardware-gated"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "int8"),
        features=("wmma", "cp_async", "mbarrier", "cuda_13_3"),
    ),
    "nvidia_sm90": TargetCapability(
        name="nvidia_sm90",
        aliases=("cuda", "nvidia", "gpu", "sm90", "sm_90", "sm90a", "sm_90a", "hopper"),
        family="nvidia",
        runtime_backend="cuda",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", _NVIDIA_ARTIFACT, reason="NVIDIA SM90 WGMMA/TMA artifact ships under CUDA 13.3; executable smoke is hardware-gated"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "fp8_e4m3", "fp8_e5m2", "int8"),
        features=(
            "wgmma", "wgmma_sparse", "tma", "tma_swizzle_128b",
            "cluster_launch", "mbarrier_arrive_tx", "cp_async_bulk",
            "async_proxy_fence", "cuda_13_3",
        ),
    ),
    "nvidia_sm100": TargetCapability(
        name="nvidia_sm100",
        aliases=("sm100", "sm_100", "sm100a", "sm_100a", "blackwell"),
        family="nvidia",
        runtime_backend="cuda",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", _NVIDIA_ARTIFACT, reason="Blackwell artifact ships under CUDA 13.3; executable smoke is hardware-gated"),
        supported_dtypes=(
            "bf16", "fp16", "fp32", "fp64",
            "fp8_e4m3", "fp8_e5m2",
            "fp6_e2m3", "fp6_e3m2",
            "fp4_e2m1", "nvfp4",
            "int8",
        ),
        features=(
            "wgmma", "wgmma_sparse", "tma", "tma_swizzle_128b",
            "cluster_launch", "mbarrier_arrive_tx",
            "tcgen05", "tcgen05_pair", "tmem", "block_scaled_mma",
            "cp_async_bulk", "async_proxy_fence", "cuda_13_3",
        ),
    ),
    "nvidia_sm120": TargetCapability(
        name="nvidia_sm120",
        aliases=("sm120", "sm_120", "blackwell_consumer", "rtx50", "gb20x"),
        family="nvidia",
        runtime_backend="cuda",
        default_runtime_status="artifact_only",
        supported_ops={
            **_ops("artifact_only", _NVIDIA_ARTIFACT, reason="SM120 Blackwell consumer (RTX 50-series / GB20x) artifact under CUDA 13.3; FP4 via mma.sync.block_scale (no tcgen05/TMEM — those are sm_100a); executable smoke is hardware-gated"),
            canonical_op("tessera.matmul"): OpCapability(
                canonical_op("tessera.matmul"),
                "artifact_only",
                dtypes=(
                    "fp64", "fp32", "f32", "bf16", "fp16",
                    "fp8_e4m3", "fp8_e5m2", "fp6_e2m3", "fp6_e3m2",
                    "fp4_e2m1", "int8", "int4", "nvfp4",
                ),
                reason="SM120 matmul has f32 artifacts and compiler-owned "
                       "TF32-math/bf16/fp16/FP8/FP6/MXFP4/NVFP4 native "
                       "descriptor paths plus a correctness-first signed-int4 "
                       "packed-storage descriptor consumer",
            ),
            canonical_op("tessera.flash_attn"): OpCapability(
                canonical_op("tessera.flash_attn"),
                "artifact_only",
                dtypes=("fp32", "f32", "fp16", "f16", "bf16"),
                reason="SM120 attention has a compiler-owned f16/bf16/f32 "
                       "canonical descriptor path with f32 accumulation/output; "
                       "optimized CUDA candidates remain separately selector-gated",
            ),
            **{
                canonical_op(op): OpCapability(
                    canonical_op(op),
                    "artifact_only",
                    dtypes=("fp32", "f32", "fp16", "f16", "bf16"),
                    reason="SM120 softmax has compiler-owned f16/bf16/f32 "
                           "storage paths with f32 accumulation",
                )
                for op in ("tessera.softmax", "tessera.softmax_safe")
            },
            **{
                canonical_op(op): OpCapability(
                    canonical_op(op),
                    "artifact_only",
                    dtypes=("fp32", "f32", "fp16", "f16", "bf16"),
                    reason="SM120 row normalization has compiler-owned "
                           "f16/bf16/f32 storage paths with f32 statistics "
                           "and accumulation",
                )
                for op in (
                    "tessera.rmsnorm",
                    "tessera.rmsnorm_safe",
                    "tessera.layer_norm",
                )
            },
            **{
                canonical_op(op): OpCapability(
                    canonical_op(op),
                    "artifact_only",
                    dtypes=("fp32", "f32", "fp16", "f16", "bf16"),
                    reason="SM120 compiler-owned CUDA/PTX training descriptor "
                           "with FP32 accumulation and exact-device "
                           "f32/f16/bf16 storage proof",
                )
                for op in (
                    "tessera.loss.mse", "tessera.loss.mae",
                    "tessera.loss.huber", "tessera.loss.smooth_l1",
                    "tessera.loss.binary_cross_entropy",
                    "tessera.loss.cross_entropy",
                    "tessera.loss.kl_divergence",
                    "tessera.loss.js_divergence",
                    "tessera.label_smoothed_cross_entropy",
                    "tessera.sgd", "tessera.momentum", "tessera.nesterov",
                    "tessera.adam", "tessera.adamw",
                    "tessera.training.loss_sgd",
                    "tessera.training.loss_adamw",
                )
            },
            **_ops(
                "ready",
                (
                    "tessera.fft", "tessera.ifft", "tessera.rfft",
                    "tessera.irfft", "tessera.dct", "tessera.stft",
                    "tessera.istft", "tessera.spectral_conv",
                    "tessera.spectral_filter",
                ),
                dtypes=("fp32", "f32"),
                reason=(
                    "Exact-device SM120 CUDA 13.3 cuFFT/spectral-policy ABI; "
                    "complex64 is logical interleaved fp32 storage and is "
                    "derived only for the transform operations that carry it"
                ),
            ),
        },
        supported_dtypes=sm120_supported_storage_dtypes(),
        features=(
            # Consumer Blackwell (RTX 50-series / GB20x) is NOT a superset of
            # datacenter sm_100: NO Hopper `wgmma`/`wgmma_sparse`, NO `tcgen05`/
            # `tcgen05_pair`/`tmem` (those are sm_100a only).  FP4 block-scaling
            # goes through warp-level `mma.sync.block_scale`.  Mirrors the
            # `cuda_feature_set(SM_120)` "ready" flags (guarded by
            # test_compiler_capabilities.py::test_nvidia_features_match_cuda_matrix).
            "tma", "tma_swizzle_128b", "cluster_launch", "mbarrier_arrive_tx",
            "block_scaled_mma", "cp_async_bulk", "async_proxy_fence", "cuda_13_3",
        ),
    ),
    # Sprint H-1 (2026-05-11): ROCm 7.2.4 capability matrix.  Per-arch
    # entries replace the single proof-bearing "rocm" alias. The legacy
    # "rocm" name is a family-level compilation selector only; generated audit
    # maps derive exact gfx* proof rows separately. Each entry's
    # `features` reflects `rocm_feature_set(arch)` from `rocm_target.py`.
    "rocm": TargetCapability(
        name="rocm",
        aliases=("rocm", "amd", "hip"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        # Sprint H-3 (2026-05-11): full planned kernel set from
        # `docs/backends/rocm/kernel-inventory.md`.
        supported_ops=_ops("artifact_only", _ROCM_ARTIFACT, reason="ROCm 7.2.4 MFMA artifact exists; HIP execution remains gated"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "fp8_e4m3", "fp8_e5m2", "int8"),
        features=(
            "mfma", "mfma_f8", "mfma_xf32",
            "lds_async_copy", "buffer_load_lds", "global_load_lds",
            "xnack", "sram_ecc", "rocm_7_2_3",
        ),
    ),
    "rocm_gfx90a": TargetCapability(
        name="rocm_gfx90a",
        aliases=("gfx90a", "mi250", "mi250x"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", ("tessera.matmul",), reason="ROCm 7.2.4 CDNA 2 baseline MFMA artifact"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "int8"),
        features=("mfma", "buffer_load_lds", "xnack", "sram_ecc", "rocm_7_2_3"),
    ),
    "rocm_gfx940": TargetCapability(
        name="rocm_gfx940",
        aliases=("gfx940", "mi300a"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", ("tessera.matmul", "tessera.gelu", "tessera.softmax"), reason="ROCm 7.2.4 CDNA 3 unified-APU artifact; HIP execution gated"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "fp8_e4m3", "fp8_e5m2", "int8"),
        features=(
            "mfma", "mfma_f8", "mfma_xf32",
            "lds_async_copy", "buffer_load_lds", "global_load_lds",
            "xnack", "sram_ecc", "rocm_7_2_3",
        ),
    ),
    "rocm_gfx942": TargetCapability(
        name="rocm_gfx942",
        aliases=("gfx942", "mi300x", "mi325x"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", ("tessera.matmul", "tessera.gelu", "tessera.softmax", "tessera.flash_attn"), reason="ROCm 7.2.4 CDNA 3 discrete MI300X MFMA artifact; HIP execution gated"),
        supported_dtypes=("bf16", "fp16", "fp32", "fp64", "fp8_e4m3", "fp8_e5m2", "int8"),
        features=(
            "mfma", "mfma_f8", "mfma_xf32",
            "lds_async_copy", "buffer_load_lds", "global_load_lds",
            "xnack", "sram_ecc", "rocm_7_2_3",
        ),
    ),
    "rocm_gfx950": TargetCapability(
        name="rocm_gfx950",
        aliases=("gfx950", "mi350x", "mi355x", "mi350p"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", ("tessera.matmul", "tessera.gelu", "tessera.softmax", "tessera.flash_attn"), reason="ROCm 7.2.4 CDNA 4 MI350-series MFMA artifact (with FP4/FP6 lanes); exact-device execution gated"),
        supported_dtypes=(
            "bf16", "fp16", "fp32", "fp64",
            "fp8_e4m3", "fp8_e5m2",
            "fp6_e2m3", "fp6_e3m2",
            "fp4_e2m1",
            "int8",
        ),
        features=(
            "mfma", "mfma_f8", "mfma_xf32", "mfma_f4", "mfma_f6",
            "lds_async_copy", "buffer_load_lds", "global_load_lds",
            "cluster_mode", "xnack", "sram_ecc", "rocm_7_2_3",
        ),
    ),
    "rocm_gfx1100": TargetCapability(
        name="rocm_gfx1100",
        aliases=("gfx1100", "rdna3", "rx7900"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops("artifact_only", ("tessera.matmul",), reason="ROCm 7.2.4 RDNA 3 WMMA artifact (prosumer line)"),
        supported_dtypes=("bf16", "fp16", "fp32", "int8"),
        features=("wmma_f16", "wmma_bf16", "buffer_load_lds", "rocm_7_2_3"),
    ),
    "rocm_gfx1151": TargetCapability(
        name="rocm_gfx1151",
        aliases=("gfx1151", "rdna35", "strixhalo", "radeon8060s", "ryzenaimax395"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops={
            "tessera.silu_mul": OpCapability(
                "tessera.silu_mul", "ready", dtypes=("fp32", "fp16", "bf16"), ranks=(1,2,3),
                reason="Isolated static compact same-shape inputs use native Graph/Schedule/Tile "
                       "SiLU with f32 computation and a final f32 or matching-half store; "
                       "exact-device gfx1151 proof in tests/device/rocm/test_native_silu_math_jit.py "
                       "(20261122). Broadcast, mixed-storage, dynamic shapes and full MLP "
                       "composition require separate proof."),
            "tessera.cast": OpCapability(
                "tessera.cast","ready",dtypes=("fp16","bf16"),ranks=(1,2,3),
                reason="Exact widening to fp32 feeding one native math consumer; "
                       "original Graph casts are verified and fused into loads. "
                       "Rank one is proved only as a SiLU producer (20261122). "
                       "General standalone cast/layout/AD routes remain separate."),
            **{
                "tessera."+kind: OpCapability(
                    "tessera."+kind, "ready", dtypes=("fp32",), ranks=(2,3),
                    reason="Isolated static compact row-major f32 Graph/Schedule/Tile "
                           "math consumer; exact gfx1151 native image oracle and IEEE "
                           "proof in rocm_native_math_20261006. Composed, dynamic "
                           "and narrow-storage routes require separate proof")
                for kind in ("sqrt","exp","add","div","cumsum","cummax")
            },
            "tessera.softmax": OpCapability(
                "tessera.softmax","ready",dtypes=("fp32","fp16"),ranks=(1,2,3),
                reason="Static f32/f16 last-axis softmax uses the canonical native "
                       "Graph/Schedule/Tile descriptor with f32 accumulation; "
                       "owning gfx1151 differential checks cover both storage types. "
                       "Other layouts/AD remain gated"),

            "tessera.kv_cache.read": OpCapability(
                "tessera.kv_cache.read", "ready", dtypes=("fp32",), ranks=(4,),
                reason="Named static PLHD pages + i32 logical page table, valid contiguous "
                       "start/end; exact gfx1151 native Schedule package. General layouts remain gated"),
            "tessera.moe_dispatch": OpCapability(
                "tessera.moe_dispatch", "ready", dtypes=("fp32",), ranks=(2,),
                reason="Named static f32[T,H] plus explicit i32[S] token-of-slot gather; "
                       "native Graph/Schedule/Tile and exact gfx1151 oracle. Plan objects and "
                       "distributed transport require their separate routes"),
            **_ops(
                "artifact_only",
                ("tessera.matmul",),
                # Declared, not derived: the derivation admits floats only,
                # and the IU8/IU4 integer WMMA contract (int8/int4 storage,
                # int32 accumulate) lowers on the typed route since
                # GFX1201-PARITY slice 1b (2026-09-18).
                dtypes=("bf16", "fp16", "fp32", "int8", "int32", "int4"),
                reason=(
                    "Broad storage declarations retain artifact-only status. The named "
                    "static compact fp16/bf16-to-f32 native package has an exact "
                    "gfx1151 manifest/execute-compare fixture; that scoped proof "
                    "does not promote general fp32/integer/layout/AD execution"
                ),
            ),
            **_ops(
                "ready",
                (
                    "tessera.fft", "tessera.ifft", "tessera.rfft",
                    "tessera.irfft", "tessera.es_low_rank_correction",
                ),
                dtypes=("fp32",),
                reason=(
                    "Exact-device gfx1151 compiler package with a checked "
                    "numerical fixture; operation-specific manifests identify "
                    "the FFT and EGGROLL execution boundaries"
                ),
            ),
            **_ops(
                "ready",
                (
                    "tessera.dct", "tessera.stft", "tessera.istft",
                    "tessera.spectral_conv",
                ),
                dtypes=("bf16", "fp16", "fp32"),
                reason=(
                    "Exact-device gfx1151 content-addressed compound spectral "
                    "package with reduced-storage conversion into f32 accumulation"
                ),
            ),
            **_ops(
                "ready",
                ("tessera.spectral_filter",),
                dtypes=("fp32",),
                reason=(
                    "Exact-device gfx1151 interleaved-complex-f32 spectral "
                    "filter package"
                ),
            ),
        },
        # ISA §7.9 Table 33: F16/BF16/IU8 executable surface; no FP8 WMMA on
        # RDNA 3.5 (the load-bearing difference from gfx1200). The int32
        # accumulator of the integer matmul contract (slice 1b) is declared on
        # the matmul row above, matching `rocm_dtype_contract`'s ready rows.
        supported_dtypes=("bf16", "fp16", "fp32", "int8", "int4"),
        features=("wmma_f16", "wmma_bf16", "buffer_load_lds", "rocm_7_2_3"),
    ),
    "rocm_gfx1200": TargetCapability(
        name="rocm_gfx1200",
        aliases=(
            "gfx1200",
            "rx9050", "rx9060", "rx9060xt", "rx9060xtlp",
            "radeon_rx_9050", "radeon_rx_9060",
            "radeon_rx_9060_xt", "radeon_rx_9060_xt_lp",
            "radeon rx 9050", "radeon rx 9060",
            "radeon rx 9060 xt", "radeon rx 9060 xt lp",
        ),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops(
            "artifact_only",
            ("tessera.matmul",),
            reason=(
                "ROCm 7.2.4 GFX12/RDNA 4 WMMA artifact planning target; "
                "HIP execution remains gated"
            ),
        ),
        supported_dtypes=(
            "bf16", "fp16", "fp32",
            "fp8_e4m3", "fp8_e5m2",
            "int8", "int32", "int4",
        ),
        features=("wmma_f16", "wmma_bf16", "wmma_f8", "buffer_load_lds", "rocm_7_2_3"),
    ),
    "rocm_gfx1201": TargetCapability(
        name="rocm_gfx1201",
        aliases=(
            "gfx1201",
            "rx9070", "rx9070gre", "rx9070xt",
            "radeon_rx_9070", "radeon_rx_9070_gre", "radeon_rx_9070_xt",
            "radeon rx 9070", "radeon rx 9070 gre", "radeon rx 9070 xt",
            "r9600d", "r9700", "r9700s",
            "radeon_ai_pro_r9600d", "radeon_ai_pro_r9700",
            "radeon_ai_pro_r9700s",
            "radeon ai pro r9600d", "radeon ai pro r9700",
            "radeon ai pro r9700s",
        ),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops={
            "tessera.silu_mul": OpCapability(
                "tessera.silu_mul", "ready", dtypes=("fp32", "fp16", "bf16"), ranks=(1,2,3),
                reason="Isolated static compact same-shape inputs use native Graph/Schedule/Tile "
                       "SiLU with f32 computation and a final f32 or matching-half store. "
                       "Exact widening casts are fused into loads. Broadcast, mixed-storage, "
                       "dynamic shapes and full MLP composition require separate proof."),
            "tessera.cast": OpCapability(
                "tessera.cast","ready",dtypes=("fp16","bf16"),ranks=(1,2,3),
                graph_only_dtypes=("fp32",),
                reason="FP32-source casts are semantic Graph storage only until a named native consumer proves the narrowing policy. "
                       "Exact widening to fp32 feeding one native math consumer; "
                       "original Graph casts are verified and fused into loads. "
                       "General standalone cast/layout/AD routes remain separate."),
            **{
                "tessera."+kind: OpCapability(
                    "tessera."+kind, "ready", dtypes=("fp32",), ranks=((2,3,4) if kind=="add" else (2,3)),
                    reason=("Static compact row-major f32 product/sum add, ranks 2..4; "
                            "owning mapped primal/JVP/VJP proof in gfx1201_composed_scaled_maps_20261008. "
                            "Dynamic/nonleading and narrow-storage composition require separate proof"
                            if kind=="add" else
                            "Isolated static compact row-major f32 Graph/Schedule/Tile math consumer; "
                            "exact gfx1201 native image oracle and IEEE proof in rocm_native_math_20261006. "
                            "Composed, dynamic and narrow-storage routes require separate proof"))
                for kind in ("sqrt","exp","add","div","cumsum","cummax")
            },
            "tessera.kv_cache.read": OpCapability(
                "tessera.kv_cache.read", "ready", dtypes=("fp32",), ranks=(4,),
                reason="Named static PLHD f32 pages plus i32 logical page table and "
                       "explicit contiguous valid start/end; native Graph/Schedule/Tile "
                       "package and exact gfx1201 oracle. General cache layouts remain gated"),
            "tessera.scaled_matmul": OpCapability(
                "tessera.scaled_matmul","ready",dtypes=("uint8","fp8_e4m3"),min_rank=2,
                graph_only_dtypes=("fp32",),
                reason="Named static packed folded gfx1201 checkpoint consumer; typed E4M3FN "
                       "exact fp32 block-scale products, static shared-RHS/independent-RHS/shared-LHS leading-prefix batches "
                       "and f32 scale JVP native programs. Named rank-two E4M3 tensor gates execute "
                       "native primal/JVP/VJP for continuous fp32 scales/gates, with E8M0 "
                       "gate-only derivatives; encoded storage derivatives are refused. "
                       "Conformance: tests/device/rocm/test_native_encoded_scaled_gate_execution.py. "
                       "f32 matrices remain typed Graph storage for named native primal/JVP/reverse "
                       "programs; generic dispatch requires its own proof. "
                       "Other dtype/layout/dynamic and general AD profiles require separate proof"),
            "tessera.mxfp4_folded_storage": OpCapability(
                "tessera.mxfp4_folded_storage","ready",dtypes=("uint8",),ranks=(2,),
                reason="Named static lossless checkpoint-to-fragment storage bridge uses canonical "
                       "Graph/Schedule/Tile JIT and checked replay on exact gfx1201; "
                       "general uint8 remains planned/gated"),
            "tessera.nvfp4_requantize": OpCapability(
                "tessera.nvfp4_requantize","ready",dtypes=("uint8",),ranks=(2,),
                reason="Isolated static checkpoint @jit uses checked native Graph/Schedule/Tile "
                       "conversion on exact gfx1201, with ordered projection boundaries and "
                       "explicit lossy policy; general uint8 remains planned/gated"),

            **{
                canonical_op(proof.op_name): OpCapability(
                    canonical_op(proof.op_name), "ready",
                    dtypes=proof.dtypes,
                    graph_only_dtypes=("fp32",) if canonical_op(proof.op_name) == "tessera.matmul" else (),
                    reason=proof.reason + (
                        " FP32 Graph operands are admitted for the named native scalar "
                        "contraction; this adds no FP32 WMMA instruction or general execution promise."
                        if canonical_op(proof.op_name) == "tessera.matmul" else ""),
                )
                for proof in GFX1201_PUBLIC_PROOFS
            },
            # GFX1201-PARITY slice 4 (2026-09-17): the spectral families on
            # gfx1201 through the same content-addressed packages as gfx1151,
            # with the composite hook compiled for gfx1201 on the box
            # (Tajasarus, RX 9070 XT); the per-op rows mirror gfx1151's.
            **_ops(
                "ready",
                (
                    "tessera.fft", "tessera.ifft", "tessera.rfft",
                    "tessera.irfft", "tessera.es_low_rank_correction",
                ),
                dtypes=("fp32",),
                reason=(
                    "Exact-device gfx1201 compiler package with a checked "
                    "numerical fixture (engineering loops, 2026-09-17)"
                ),
            ),
            **_ops(
                "ready",
                (
                    "tessera.dct", "tessera.stft", "tessera.istft",
                    "tessera.spectral_conv",
                ),
                dtypes=("bf16", "fp16", "fp32"),
                reason=(
                    "Exact-device gfx1201 content-addressed compound spectral "
                    "package (composite hook compiled for gfx1201) with "
                    "reduced-storage conversion into f32 accumulation"
                ),
            ),
            **_ops(
                "ready",
                ("tessera.spectral_filter",),
                dtypes=("fp32",),
                reason=(
                    "Exact-device gfx1201 interleaved-complex-f32 spectral "
                    "filter package"
                ),
            ),
        },
        supported_dtypes=(
            "bf16", "fp16", "fp32", "fp8_e4m3", "fp8_e5m2",
            "int8", "int32", "int4",
        ),
        features=("wmma_f16", "wmma_bf16", "wmma_f8", "buffer_load_lds", "rocm_7_2_3"),
    ),
    "rocm_gfx1250": TargetCapability(
        name="rocm_gfx1250",
        aliases=("gfx1250", "mi455x"),
        family="rocm",
        runtime_backend="hip",
        default_runtime_status="artifact_only",
        supported_ops=_ops(
            "artifact_only", ("tessera.matmul",),
            reason=(
                "AMD Instinct MI455X / gfx1250 Wave32 WMMA-v2 artifact target; "
                "exact-device execution proof remains gated"
            ),
        ),
        supported_dtypes=("bf16", "fp16", "fp32", "int8"),
        features=(
            "cdna5", "wmma_v2", "wmma_f8", "swmmac", "microscaling",
            "wave32", "lds_async_copy", "buffer_load_lds", "cluster_mode",
            "xnack", "sram_ecc", "rocm_7_2_3",
        ),
    ),
    "apple_cpu": TargetCapability(
        name="apple_cpu",
        aliases=("macos_cpu", "m_series_cpu"),
        family="apple",
        runtime_backend="accelerate",
        default_runtime_status="ready",
        supported_ops={
            **_ops("ready", _CPU_OPS, reason="Apple CPU uses Accelerate where available and reference fallback otherwise"),
            # Sprint 7 (2026-06-03): rank-2 matmul executes in the value lane for
            # f32 (cblas_sgemm) + f16/bf16 (BNNS). The per-op dtype tuple is
            # widened so f16/bf16 rank-2 matmul reaches the value lane instead of
            # being rejected by the frontend capability gate. Rank-2 / no-transpose
            # / no-dynamic is enforced downstream in TilingPass; batched_gemm stays
            # fp32-only (no batched f16/bf16 yet).
            canonical_op("tessera.matmul"): OpCapability(
                canonical_op("tessera.matmul"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16"),
                reason="Apple CPU rank-2 matmul: f32 via cblas_sgemm, f16/bf16 via BNNS"),
        },
        supported_dtypes=("fp32", "f32", "bf16", "fp16"),
        features=("accelerate", "reference_fallback"),
    ),
    "apple_gpu": TargetCapability(
        name="apple_gpu",
        aliases=("apple", "mac", "macos_gpu", "m_series_gpu"),
        family="apple",
        runtime_backend="metal",
        default_runtime_status="artifact_only",
        # C-fix (Apple plan, 2026-05-20): expand the target-level
        # dtype tuple so it matches what per-op manifest entries
        # actually advertise.  Previously this said only
        # ("fp32", "f32"), but shipped MSL kernels for matmul /
        # softmax / gelu / rope / flash_attn carry fp16 + bf16 ports
        # (mixed precision: half I/O + fp32 accumulators).  Honest
        # tuple = union of dtypes any apple_gpu kernel supports.
        # Per-op truth still lives in ``backend_manifest._APPLE_GPU_KERNELS``
        # / ``_CLIFFORD_APPLE_GPU_FUSED`` / ``_EBM_APPLE_GPU_FUSED``
        # / ``_COMPLEX_APPLE_GPU_FUSED`` and remains the source of
        # truth for "does this specific op support this dtype today".
        supported_ops={
            **_ops("ready", _APPLE_GPU_READY, reason="Apple GPU runtime shim supports this single-op smoke path"),
            canonical_op("tessera.matmul"): OpCapability(
                canonical_op("tessera.matmul"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"),
                reason=("Apple GPU rank-2 matmul executes f32 through MPS, "
                        "f16/bf16 through the Tile simdgroup value ABI, and the "
                        "8/4-bit storage pairs (incl. f16 x fp8/fp4 weight-only) "
                        "through the Metal 4 MPP matmul2d strided-view lane with "
                        "an fp32 result (macOS 27, APPLE-MATMUL2D-1)"),
            ),
            canonical_op("tessera.batched_gemm"): OpCapability(
                canonical_op("tessera.batched_gemm"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16"),
                reason=("Apple GPU static rank-3 batched GEMM packages a "
                        "hash-bound runtime dylib and launches through the "
                        "canonical descriptor ABI"),
            ),
            canonical_op("tessera.gelu"): OpCapability(
                canonical_op("tessera.gelu"), "ready",
                dtypes=("fp32", "f32", "fp16", "bf16"),
                reason=("Apple GPU static and dynamic rank-2 GELU descriptors "
                        "use raw f16/bf16 storage with fp32 evaluation"),
            ),
            canonical_op("tessera.popcount"): OpCapability(
                canonical_op("tessera.popcount"), "ready", dtypes=("int32",),
                reason="Apple GPU MSL popcount i32 ABI with dynamic Elements descriptor contract",
            ),
            **_ops(
                "ready", _APPLE_GPU_OPTIMIZER_READY,
                reason=("Apple GPU fused Metal f32 optimizer ABI; shares p/g/m/v "
                        "semantics with x86 and ROCm"),
            ),
            **_ops(
                "ready", _APPLE_GPU_SCATTER_READY,
                reason="Apple GPU deterministic Metal f32 row-scatter ABI",
            ),
            **_ops(
                "ready", _APPLE_GPU_SPMM_CSR_READY,
                reason=("Apple GPU direct Metal f32 CSR SpMM; contiguous i64 "
                        "CSR structure and row-major f32 RHS"),
            ),
            **_ops(
                "ready", _APPLE_GPU_SPMM_COO_READY,
                reason=("Apple GPU COO-to-CSR host canonicalization plus direct "
                        "Metal f32 CSR SpMM"),
            ),
            **_ops(
                "ready", _APPLE_GPU_SDDMM_READY,
                reason=("Apple GPU direct Metal f32 sampled dense-dense "
                        "multiplication with an explicit f32 mask contract"),
            ),
            **_ops(
                "ready", _APPLE_GPU_BSMM_READY,
                reason=("Apple GPU native f32 dense-block BSMM through the "
                        "rank-2 MPS matmul ABI; no BSR metadata contract"),
            ),
            **_ops(
                "ready", _APPLE_GPU_MOE_COMPUTE_READY,
                reason=("Apple GPU local top-1 f32 MoE compute: host route grouping "
                        "and native MPS expert-block matmuls"),
            ),
            **_ops(
                "ready", _APPLE_GPU_MOE_TRANSPORT_READY,
                reason="Apple GPU local f32 MoE dispatch gather and combine scatter-add",
            ),
            **_ops("artifact_only", ("tessera.add", "tessera.mul"), reason="Apple GPU target contract exists but native execution is not wired for this op"),
            # E1 (2026-05-20) — 26 fused GA + EBM MSL kernels.  These are
            # the same kernels documented in ``backend_manifest`` and
            # benchmarked end-to-end by ``benchmarks/apple_gpu/benchmark_ga_ebm.py``.
            **_apple_gpu_fused_caps(),
        },
        # fp8/fp4 storage (macOS 27, APPLE-MATMUL2D-1): rank-2 matmul only today.
        supported_dtypes=("fp32", "f32", "fp16", "bf16", "int32", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"),
        features=("metal", "mps", "msl"),
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Complex storage — derived from each target's REAL dtypes, in one place
#
# W1.3. No target's `supported_dtypes` listed a complex spelling, so the moment
# the spectral shape rules started reporting `fft(f32) -> complex64` honestly,
# the legality gate rejected the whole FFT chain on every backend. The gate was
# right and the rules are right; the capability table was the thing that had
# never had to answer the question, because the old rule returned the operand's
# dtype and a `f32 -> f32` FFT passes any dtype check vacuously.
#
# The answer is NOT to make complex a first-class storage dtype on four
# backends. It is already `planned_gated` in `tessera.dtype`, and no target ISA
# here has a native complex type: CUDA's `cuComplex` is a `float2` struct,
# Metal has `float2`, x86 SIMD interleaves, and Tessera's own ROCm ODS declares
# its FFT over "a batch of interleaved-complex rows". The existing capability
# entries agree -- `complex_mul` and `complex_exp` declare dtype `("fp32",)`,
# not `("complex64",)`.
#
# So complex is a LOGICAL dtype carried in an interleaved pair of reals, which
# is precisely Decision #15a's storage-versus-policy split. A target supports
# `complex64` exactly when it supports `fp32`, and `complex128` when it
# supports `fp64` -- derived here rather than written out 18 times, so a
# backend cannot gain or lose complex support by an edit that forgets one.
_COMPLEX_FROM_REAL = (("fp32", "complex64"), ("fp64", "complex128"))

#: Ops that CARRY complex values. Scoped deliberately: `_ops()` defaults every
#: op to `("fp32", "f32")`, and widening that default would declare complex
#: `matmul` and complex `flash_attn` on every backend, which is false. Only the
#: transform family produces or consumes a spectrum.
#:
#: `irfft` is here as a CONSUMER -- it takes complex and returns real, the
#: mirror of `rfft`. Omitting it would break the round trip at exactly the
#: point the shape rules now describe correctly.
_COMPLEX_CARRYING_OPS = frozenset({
    "tessera.fft", "tessera.ifft", "tessera.rfft", "tessera.irfft",
    "tessera.dct", "tessera.stft", "tessera.istft", "tessera.spectral_conv",
    "tessera.spectral_filter",
})


def _complex_for(dtypes: tuple[str, ...]) -> tuple[str, ...]:
    """The complex spellings implied by a set of real dtypes."""
    present = set(dtypes)
    return tuple(
        complex_name for real, complex_name in _COMPLEX_FROM_REAL
        if real in present and complex_name not in present
    )


def _with_complex_storage(target: TargetCapability) -> TargetCapability:
    """Widen the transform family's dtypes, NOT the target's storage tuple.

    The target-level `supported_dtypes` is owned by the per-backend storage
    contracts -- `x86_ready_storage_dtypes()`,
    `sm120_supported_storage_dtypes()`, the ROCm gfx tables -- each of which is
    gated by its own test asserting the registry matches the contract exactly.
    A first cut appended complex there too and broke five of those gates. They
    were right to fail: those tuples answer "what STORAGE has this backend
    proven", and complex is not a storage format any of these ISAs has. It is a
    logical dtype carried in an interleaved real pair, so it belongs to the ops
    that carry it, not to the backend's storage contract.

    Widens ops that ALREADY have an entry; it never creates one. Synthesising
    entries for absent ops looked like the tidier fix and was a false claim: an
    absent op produces no backend-manifest row, so creating one made the NVIDIA
    dashboard assert `fp8_e4m3` and `int8` FFT kernels on sm_90 -- nine new
    `artifact_only` rows for a backend where zero source files so much as
    mention FFT. A target that has no entry for `fft` is stating it has no
    `fft`, and rejecting a complex FFT there is the correct answer, not a gap
    to paper over.
    """
    import dataclasses

    ops = dict(target.supported_ops)
    changed = False
    for name in _COMPLEX_CARRYING_OPS:
        canonical = canonical_op(name)
        cap = ops.get(canonical)
        if cap is None:
            continue
        added = _complex_for(cap.dtypes)
        if not added:
            continue
        ops[canonical] = dataclasses.replace(cap, dtypes=cap.dtypes + added)
        changed = True
    if not changed:
        return target
    return dataclasses.replace(target, supported_ops=ops)


def _with_nvfp4_ingest_state(target: TargetCapability) -> TargetCapability:
    # The catalog name alone must not inherit an unrelated backend's ready
    # default when no dtype was supplied by a dashboard/selector query.
    if target.name == "rocm_gfx1201":
        from dataclasses import replace
        ops = dict(target.supported_ops)
        ops["tessera.nvfp4_expand"] = OpCapability(
            "tessera.nvfp4_expand", "ready",
            dtypes=("uint8",), ranks=(2,),
            reason="Exact gfx1201 K16 expansion outputs are bitwise device-proved; "
                   "checked five-buffer JIT/replay integration; resident composition remains open")
        return replace(target, supported_ops=ops)
    from dataclasses import replace
    ops=dict(target.supported_ops)
    ops["tessera.nvfp4_expand"] = OpCapability(
        "tessera.nvfp4_expand", "unsupported",
        dtypes=("uint8", "nvfp4", "fp8_e4m3", "fp32", "fp64"), ranks=(2,),
        reason="This sibling backend requires its own physical producer and device proof")
    ops["tessera.scaled_matmul"]=OpCapability(
        "tessera.scaled_matmul","artifact_only",dtypes=("uint8",),ranks=(2,),
        reason="Scaled Graph dialect is available; this public resident JIT profile requires "
               "a sibling physical layout/program and exact-device proof")
    if target.name == "nvidia_sm120":
        ops["tessera.scaled_matmul"] = OpCapability(
            "tessera.scaled_matmul", "artifact_only",
            dtypes=("uint8", "nvfp4", "fp6_e2m3", "fp6_e3m2", "fp4_e2m1"), min_rank=2,
            reason="SM120 named NVFP4 K16 block-scale Graph/Schedule/Tile contract; "
                   "native verification requires static logical NVFP4 A/B, UE4M3 scales, "
                   "fp32 accumulation/output and exact_per_block policy. "
                   "Named static shared-RHS/independent-RHS/shared-LHS leading-prefix batching only; native verification preserves exact logical prefixes before Schedule flattening. "
                   "SM120 named OCP MX contract (nvidia_sm120_mx_blockscale_v1, E2E-REAL-6 2026-11-04): "
                   "static rank-2 row-major FP6 E2M3/E3M2 or MXFP4 E2M1 A/B of one dtype, UE8M0 "
                   "scales per 32 K, fp32 accumulation/output, exact_per_block; no batching or transpose. "
                   "No generic scaled or sibling-target execution claim")
    # SM120-SAVED-LSE-SCALED-FP8-KV-20261025: FP8 codes x broadcast f32 scale.
    ops["tessera.dequantize_scaled"] = OpCapability(
        "tessera.dequantize_scaled", "unsupported", dtypes=("fp8_e4m3", "fp8_e5m2", "fp32"),
        reason="Native execution exists only fused into the SM120 saved-LSE checkpoint; "
               "this backend requires its own physical consumer and device proof")
    if target.name == "nvidia_sm120":
        ops["tessera.dequantize_scaled"] = OpCapability(
            "tessera.dequantize_scaled", "artifact_only", dtypes=("fp8_e4m3", "fp8_e5m2", "fp32"),
            ranks=(2, 4),
            reason="Executes only fused: into tessera_attn.checkpoint_forward_scaled_kv "
                   "(rank-4 K and V feeding one saved-LSE flash_attn), or as the rank-2 "
                   "row-major B of one SM120 half matmul with a per-tensor scale "
                   "(SM120-W11-FP8-RHS-20261026); no standalone SM120 kernel")
    # SM120-W11-FP8-RHS-20261026: values / broadcast f32 scale to FP8 codes.
    ops["tessera.quantize_scaled"] = OpCapability(
        "tessera.quantize_scaled", "unsupported", dtypes=("fp16", "bf16", "fp32", "fp8_e4m3", "fp8_e5m2"),
        reason="No standalone native kernel; this backend requires its own physical "
               "consumer and device proof")
    if target.name == "nvidia_sm120":
        ops["tessera.quantize_scaled"] = OpCapability(
            "tessera.quantize_scaled", "artifact_only", dtypes=("fp16", "bf16", "fp32", "fp8_e4m3", "fp8_e5m2"),
            ranks=(2,),
            reason="Executes only fused into an SM120 native RMSNorm/LayerNorm whose only use "
                   "it is, with a per-tensor f32 scale; no standalone SM120 kernel")
    ops["tessera.mxfp4_folded_storage"]=OpCapability(
        "tessera.mxfp4_folded_storage","unsupported",dtypes=("uint8",),ranks=(2,),
        reason="Native lossless storage bridge is gfx1201-only; sibling physical proof required")
    ops["tessera.nvfp4_requantize"]=OpCapability(
        "tessera.nvfp4_requantize","unsupported",dtypes=("uint8",),ranks=(2,),
        reason="Native checkpoint conversion package is gfx1201-only; "
               "this backend requires its own physical lowering and device evidence")
    return replace(target,supported_ops=ops)


TARGET_CAPABILITIES = {
    name: _with_nvfp4_ingest_state(_with_complex_storage(_with_derived_dtypes(target)))
    for name, target in TARGET_CAPABILITIES.items()
}


_ALIASES = {
    alias: target.name
    for target in TARGET_CAPABILITIES.values()
    for alias in target.aliases
}


__all__ = [
    "CAPABILITY_REGISTRY_VERSION",
    "CapabilityResult",
    "OpCapability",
    "TargetCapability",
    "canonical_op",
    "get_target_capability",
    "normalize_target",
    "runtime_status",
    "supports_op",
    "target_aliases",
]
