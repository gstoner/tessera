// Shipped NVIDIA PTX launch bridge (COMPILER_REFACTOR_PLAN C2 tail).
//
// Promotes the throwaway inline launcher in
// tests/unit/test_conformance_execute_compare_nvidia.py into a shipped, cached
// runtime component — the NVIDIA counterpart to Apple's apple_gpu_runtime.mm.
// It driver-JITs Tessera's *emitted* PTX (ptx_emit.py) and launches it on the
// GPU; nothing else launches the emit-path PTX today (the shipped
// libtessera_nvidia_gemm.so is a separate NVRTC'd CUDA-C GEMM).
//
// Design mirrors the shipped GEMM lib: host compiler + CUDA driver (libcuda)
// only, no nvcc device pass — the PTX is JIT'd by the driver at first launch.
// The per-kernel ABI (buffer sizes / directions / launch config) is keyed by
// kernel name, exactly as the Apple launcher maps a name to its native symbol;
// the table is seeded with the one on-silicon-proven kernel
// (tessera_mma_m16n8k16_bf16) and is the extension point for the next.

#include "tessera_nvidia_ptx_launch.h"

#include <climits>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include <cuda.h>

// The core-runtime seam (tsrGpuLauncherFn / tsrRegisterGpuLauncher / TsrStatus /
// tsrGpuLaunchParams). Only tessera_nvidia_register_ptx_launcher references the
// tsrRegisterGpuLauncher symbol, so the direct register/invoke path links (and
// dlopens) without the core runtime present.
#include "tessera/tessera_runtime.h"

// Weakly reference the core-runtime seam so the shipped .so dlopens standalone
// (the direct register/invoke path — Python/ctypes, live tests) even when
// libtessera_runtime is not in the load. When a hosting binary provides the
// symbol it binds normally; when it does not, tessera_nvidia_register_ptx_launcher
// reports that cleanly instead of failing the whole dlopen (Decision #21).
extern "C" __attribute__((weak)) TsrStatus
tsrRegisterGpuLauncher(tsrGpuLauncherFn fn, void* user);

namespace {

// ── per-kernel ABIs, keyed by entry name (extension point per Apple pattern) ───
// The single on-silicon-proven m16n8k16 tile ...
constexpr const char* kMmaEntry = "tessera_mma_m16n8k16_bf16";
constexpr int kMmaM = 16, kMmaN = 8, kMmaK = 16;
// ... and the general aligned mma.sync GEMM (K-loop + grid-tiled), bf16/f16.
// Same 16-bit operand ABI (2-byte A/B, f32 D), grid derived from M/N.
constexpr const char* kGemmBf16 = "tessera_mma_gemm_bf16";
constexpr const char* kGemmF16 = "tessera_mma_gemm_f16";
constexpr const char* kTileDirectF16 = "tessera_tile_matmul_direct_f16";
constexpr const char* kTileDirectBf16 = "tessera_tile_matmul_direct_bf16";
constexpr const char* kTileSharedF16 = "tessera_tile_matmul_shared_f16";
constexpr const char* kTileSharedBf16 = "tessera_tile_matmul_shared_bf16";
// Canonical Schedule->Tile SM120 kernels retain their content-addressed
// compiler-owned symbol, but use the established f16 A/B/D/M/N/K launch ABI.
constexpr const char* kScheduledSm120MatmulPrefix =
    "nvidia_sm120_scheduled_matmul_";
constexpr const char* kTileDirectTf32 = "tessera_tile_matmul_direct_tf32";
constexpr const char* kTileDirectE4m3 = "tessera_tile_matmul_direct_e4m3";
constexpr const char* kTileDirectE5m2 = "tessera_tile_matmul_direct_e5m2";
constexpr const char* kTileDirectS8 = "tessera_tile_matmul_direct_s8";
constexpr const char* kTileInt4 = "tessera_tile_matmul_int4";
constexpr const char* kTileCudaIntrinsic = "tessera_tile_cuda_intrinsic_";
constexpr const char* kTilePackedDecode = "tessera_tile_packed_decode_";
constexpr const char* kTileDirectF64 = "tessera_tile_matmul_direct_f64";
constexpr const char* kTileNvfp4 = "tessera_tile_matmul_nvfp4";
constexpr const char* kTileNvfp4Batched = "tessera_tile_matmul_nvfp4_batched";
// The compiler-EMITTED sm_120a NVFP4 block-scale warp tile
// (ptx_emit.emit_nvfp4_block_scale_mma_ptx): one warp, m16n8k64, operands
// already laid out per lane in the PTX ISA fragment order. Five fixed-size
// buffers, no runtime dims -- the packer (compiler/nvfp4_fragments.py) owns
// the layout; this entry only moves the words. Before 2026-09-18 the entry
// had no ABI case here, so registering the emitted kernel answered rc=5.
constexpr const char* kNvfp4Emitted = "tessera_nvfp4_mma_m16n8k64";
// The compiler-EMITTED general-shape NVFP4 GEMM (ptx_emit.emit_nvfp4_gemm_ptx)
// on the same buffer/dim contract as the Tile NVFP4 kernel, so `invokeNvfp4`
// launches it and `benchmarkNvfp4` times both under one ABI (2026-09-18).
constexpr const char* kNvfp4GemmEmitted = "tessera_nvfp4_gemm_emitted";
constexpr const char* kTileMxE2m3 = "tessera_tile_matmul_mx_e2m3";
constexpr const char* kTileMxE3m2 = "tessera_tile_matmul_mx_e3m2";
constexpr const char* kTileMxFp4 = "tessera_tile_matmul_mx_fp4_e2m1";
constexpr const char* kTileSoftmaxF16 = "tessera_tile_softmax_f16";
constexpr const char* kTileSoftmaxBf16 = "tessera_tile_softmax_bf16";
constexpr const char* kTileSoftmaxF32 = "tessera_tile_softmax_f32";
// Exact compiler-owned symbols; argument ABI is identical for both schedules.
size_t softmaxElementBytes(const char* name) {
    if (std::strcmp(name, kTileSoftmaxF16) == 0 ||
        std::strcmp(name, kTileSoftmaxBf16) == 0 ||
        std::strcmp(name, "tessera_tile_softmax_f16_cooperative_128") == 0 ||
        std::strcmp(name, "tessera_tile_softmax_bf16_cooperative_128") == 0) return 2;
    if (std::strcmp(name, kTileSoftmaxF32) == 0 ||
        std::strcmp(name, "tessera_tile_softmax_f32_cooperative_128") == 0) return 4;
    return 0;
}
constexpr const char* kTileReducePrefix = "tessera_tile_reduce_";
constexpr const char* kTileNormPrefix = "tessera_tile_norm_";
// The activation shares only the four-argument row launch, never norm arithmetic.
bool isTileActivation(const char* name) {
    if (!name) return false;
    for (const char* prefix : {"tessera_tile_activation_relu_f32_",
                               "tessera_tile_activation_relu_f32_flat_128_",
                               "tessera_tile_activation_relu_f16_",
                               "tessera_tile_activation_relu_bf16_",
                               "tessera_tile_activation_relu_f16_flat_128_",
                               "tessera_tile_activation_relu_bf16_flat_128_"}) {
        const size_t n = std::strlen(prefix);
        if (std::strncmp(name, prefix, n) != 0 || std::strlen(name + n) != 10) continue;
        bool valid = true;
        for (const char* p = name + n; *p; ++p)
            valid &= (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f');
        if (valid) return true;
    }
    return false;
}

constexpr const char* kTileAttentionPrefix = "tessera_tile_attention_";
constexpr const char* kTileAttentionBackwardPrefix =
    "tessera_tile_attention_backward_";
constexpr const char* kTilePagedKV = "tessera_tile_paged_kv_read_f32_direct";
constexpr const char* kTilePagedKVWrite = "tessera_tile_paged_kv_write_f32_direct";
// AR-DECODE-PROGRAM-1 S1b: `tessera_tile_argreduce_{argmax,argmin}_f32_<hash10>`.
constexpr const char* kTileArgReducePrefix = "tessera_tile_argreduce_";
constexpr const char* kTileEmbeddingGatherPrefix = "tessera_tile_embedding_gather_f32_";
// Compiler-owned static FP4 expansion image (SM120-FP4-EXPAND-NATIVE-20261103):
// entry `tessera_nvfp4_expand_<schedule hash prefix>`.
constexpr const char* kNvfp4ExpandPrefix = "tessera_nvfp4_expand_";
constexpr const char* kTilePagedAttentionPrefix = "tessera_tile_paged_attention_f32_fused_";
constexpr const char* kTileMoEDispatch = "tessera_tile_moe_dispatch_";
constexpr const char* kTileMoECombine = "tessera_tile_moe_combine_";
constexpr const char* kTileGroupedGemm = "tessera_tile_grouped_gemm_";
constexpr const char* kTrainingPrefix = "tessera_cuda_training_";
constexpr const char* kDynamicSharedPrefix =
    "tessera_cuda_dynamic_smem_";

std::mutex g_mu;
std::map<std::string, std::string> g_ptx;           // kernel name -> PTX text
// JIT'd modules and entry functions belong to the context that was current
// when they were loaded. Keying them by kernel name alone let a function loaded
// while a caller's own context was current be reused after that context was
// destroyed, and every later launch of that kernel failed with
// CUDA_ERROR_INVALID_HANDLE (sm_120 device suite, 2026-12-16). The key carries
// cuCtxGetId, which is unique for the life of the process; a raw CUcontext
// pointer is not, since a new context may reuse a destroyed one's address.
using KernelKey = std::pair<unsigned long long, std::string>;
std::map<KernelKey, CUmodule>   g_modules;        // (context, kernel) -> JIT'd module
std::map<KernelKey, CUfunction> g_funcs;          // (context, kernel) -> entry fn
bool g_ctx_ready = false;
CUcontext g_primary = nullptr;

// What the last nonzero rc actually was. Every public entry clears it and
// every driver-call check below records the call name and its CUresult, so a
// caller that sees `rc=3` can ask which of the ~200 CUDA calls behind that code
// failed and why -- the sm_120 Lion lane returned an opaque rc=3 for a week
// (docs/audit/backend/nvidia/todo.md, 2026-09-17) because nothing here said.
// Per thread: the bridge is serialized under g_mu for launches, but
// ensureContext runs outside it.
thread_local std::string g_last_error;

void noteFailure(const char* what, const char* detail) {
    if (!g_last_error.empty()) return;  // keep the first failure of this call
    g_last_error = what;
    if (detail && *detail) {
        g_last_error += ": ";
        g_last_error += detail;
    }
}

bool cuOk(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return true;
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &text);
    std::string detail = name ? name : "CUDA_ERROR_?";
    detail += " (" + std::to_string(static_cast<int>(result)) + ")";
    if (text && *text) { detail += ": "; detail += text; }
    noteFailure(what, detail.c_str());
    return false;
}

// The bridge retains device 0's primary context and serializes every invoke
// under g_mu through cuCtxSynchronize. A single grow-only staging region is
// therefore safe for the synchronous host-buffer GEMM ABIs below. This is not
// a CUDA async mempool: streams and concurrent leases need a different
// ownership contract before they can share this storage.
//
// One arena per CUDA context (keyed by cuCtxGetId, which is never reused):
// ensureContext leaves a caller's own current context in place, so a region
// allocated under a caller-created context dies with that context. A single
// process-global arena would keep its freed base and capacity, and the next
// invoke in another context would reuse the freed pointers. An entry for a
// destroyed context is never looked up again; its memory went with it.
unsigned long long currentContextId();
constexpr size_t kStagingAlignment = 256;
struct StagingArena {
    CUdeviceptr base = 0;
    size_t capacity = 0;
};
std::map<unsigned long long, StagingArena> g_staging;

// Assign aligned slices of the current context's staging region. Caller holds
// g_mu and has called ensureContext. Prefer retaining the old arena
// until growth succeeds. If that transient double-residency is the only reason
// an allocation reports OOM, release the idle old arena and retry once.
bool stagingPointersLocked(const size_t* sizes, size_t count,
                           CUdeviceptr* pointers) {
    if (!sizes || !pointers || count == 0) return false;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0 || total > SIZE_MAX - (kStagingAlignment - 1))
            return false;
        const size_t offset =
            (total + kStagingAlignment - 1) & ~(kStagingAlignment - 1);
        if (sizes[i] > SIZE_MAX - offset) return false;
        total = offset + sizes[i];
    }
    const unsigned long long context = currentContextId();
    if (!context) return false;
    StagingArena& arena = g_staging[context];
    if (!arena.base || arena.capacity < total) {
        CUdeviceptr replacement = 0;
        const CUdeviceptr previous = arena.base;
        CUresult allocation = cuMemAlloc(&replacement, total);
        if (allocation == CUDA_ERROR_OUT_OF_MEMORY && previous) {
            if (!cuOk(cuMemFree(previous), "cuMemFree")) return false;
            arena = {};
            allocation = cuMemAlloc(&replacement, total);
        }
        if (!cuOk(allocation, "cuMemAlloc(staging arena)")) return false;
        if (previous && arena.base &&
            !cuOk(cuMemFree(previous), "cuMemFree")) {
            cuMemFree(replacement);
            return false;
        }
        arena.base = replacement;
        arena.capacity = total;
    }
    total = 0;
    for (size_t i = 0; i < count; ++i) {
        total = (total + kStagingAlignment - 1) & ~(kStagingAlignment - 1);
        pointers[i] = arena.base + total;
        total += sizes[i];
    }
    return true;
}

// Ensure a current CUDA context on device 0 (lazy, once). Returns false when no
// usable GPU is present — the caller maps that to rc 2 (skip-clean upstream).
// The primary context is retained once per process, but "current" is per
// thread: a thread with no current context is bound to it on every call, not
// only on the first call the process ever made. A caller's own current context
// is left in place, because the resident entry points take its device pointers.
bool ensureContext() {
    if (!g_ctx_ready) {
        if (!cuOk(cuInit(0), "cuInit")) return false;
        int n = 0;
        if (!cuOk(cuDeviceGetCount(&n), "cuDeviceGetCount") || n < 1) return false;
        CUdevice dev;
        if (!cuOk(cuDeviceGet(&dev, 0), "cuDeviceGet")) return false;
        CUcontext ctx;
        if (!cuOk(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain")) return false;
        g_primary = ctx;
        g_ctx_ready = true;
    }
    CUcontext current = nullptr;
    if (!cuOk(cuCtxGetCurrent(&current), "cuCtxGetCurrent")) return false;
    if (!current && !cuOk(cuCtxSetCurrent(g_primary), "cuCtxSetCurrent")) return false;
    return true;
}

// cuCtxGetId of the calling thread's current context, or 0 with the failure
// recorded when there is none.
unsigned long long currentContextId() {
    CUcontext current = nullptr;
    if (!cuOk(cuCtxGetCurrent(&current), "cuCtxGetCurrent")) return 0;
    if (!current) {
        noteFailure("kernel lookup", "no current CUDA context");
        return 0;
    }
    unsigned long long id = 0;
    if (!cuOk(cuCtxGetId(current, &id), "cuCtxGetId")) return 0;
    return id;
}

// Get-or-JIT the module + entry function for kernel_name (cached). Caller holds
// g_mu. Returns nullptr if no PTX is registered or the JIT/lookup fails.
CUfunction getFunctionLocked(const std::string& name) {
    const unsigned long long context = currentContextId();
    if (!context) return nullptr;
    const KernelKey key{context, name};
    auto cached = g_funcs.find(key);
    if (cached != g_funcs.end()) return cached->second;
    auto ptx = g_ptx.find(name);
    if (ptx == g_ptx.end()) return nullptr;

    char log[8192];
    log[0] = 0;
    CUjit_option opt[2] = {CU_JIT_ERROR_LOG_BUFFER,
                           CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* optv[2] = {(void*)log, (void*)(size_t)sizeof(log)};
    CUmodule mod = nullptr;
    if (!cuOk(cuModuleLoadDataEx(&mod, ptx->second.c_str(), 2, opt, optv), "cuModuleLoadDataEx")) {
        if (log[0]) { g_last_error += " -- JIT log: "; g_last_error += log; }
        return nullptr;
    }
    CUfunction fn = nullptr;
    if (!cuOk(cuModuleGetFunction(&fn, mod, name.c_str()), "cuModuleGetFunction")) {
        cuModuleUnload(mod);
        return nullptr;
    }
    g_modules[key] = mod;
    g_funcs[key] = fn;
    return fn;
}

// Launch the mma.sync m16n8k16 bf16 kernel: buffers {A bf16, B bf16, D f32},
// dims {M,N,K} == {16,8,16}; one warp (grid 1, block 32). Returns the C-ABI rc.
int invokeMma(CUfunction fn, void** buffers, size_t nbuf,
              const int64_t* dims, size_t ndim) {
    if (nbuf != 3 || ndim != 3) return 5;
    if (dims[0] != kMmaM || dims[1] != kMmaN || dims[2] != kMmaK) return 5;
    const void* A = buffers[0];
    const void* B = buffers[1];
    void* D = buffers[2];
    const size_t sA = (size_t)kMmaM * kMmaK * 2;   // bf16
    const size_t sB = (size_t)kMmaK * kMmaN * 2;   // bf16
    const size_t sD = (size_t)kMmaM * kMmaN * 4;   // f32
    CUdeviceptr device[3] = {};
    const size_t sizes[] = {sA, sB, sD};
    if (!stagingPointersLocked(sizes, 3, device)) return 3;
    CUdeviceptr dA = device[0], dB = device[1], dD = device[2];
    int rc = 0;
    do {
        if (!cuOk(cuMemcpyHtoD(dA, A, sA), "cuMemcpyHtoD")) { rc = 3; break; }
        if (!cuOk(cuMemcpyHtoD(dB, B, sB), "cuMemcpyHtoD")) { rc = 3; break; }
        void* args[] = {&dA, &dB, &dD};
        if (!cuOk(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0), "cuLaunchKernel")) {
            rc = 3; break;
        }
        if (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) { rc = 3; break; }
        if (!cuOk(cuMemcpyDtoH(D, dD, sD), "cuMemcpyDtoH")) { rc = 3; break; }
    } while (0);
    return rc;
}

// Launch the general aligned mma.sync 16-bit GEMM: buffers {A 16b, B 16b, D f32},
// dims {M,N,K} (M%16,N%8,K%16); grid (M/16, N/8), block 32 (one warp per 16x8
// tile); runtime M/N/K params. bf16 and f16 share this ABI (only the JIT'd PTX
// differs). Returns the C-ABI rc.
int copyLogicalRowsDtoH(void* host, CUdeviceptr device, long long rows,
                       long long columns, long long leadingDimension,
                       size_t elementBytes) {
    if (!host || !device || rows <= 0 || columns <= 0 ||
        leadingDimension < columns || elementBytes == 0)
        return 5;
    auto* hostBytes = static_cast<unsigned char*>(host);
    const size_t rowBytes = static_cast<size_t>(columns) * elementBytes;
    if (leadingDimension == columns)
        return cuOk(cuMemcpyDtoH(host, device,
                           static_cast<size_t>(rows) * rowBytes), "cuMemcpyDtoH")
            ? 0 : 3;
    const size_t pitchBytes = static_cast<size_t>(leadingDimension) * elementBytes;
    for (long long row = 0; row < rows; ++row) {
        if (!cuOk(cuMemcpyDtoH(hostBytes + static_cast<size_t>(row) * pitchBytes,
                         device + static_cast<CUdeviceptr>(row) * pitchBytes,
                         rowBytes), "cuMemcpyDtoH"))
            return 3;
    }
    return 0;
}

int invokeMmaGemm16(CUfunction fn, void** buffers, size_t nbuf,
                    const int64_t* dims, size_t ndim, int tileM = 16,
                    int tileN = 8, int threads = 32, bool ragged = false,
                    bool columnMajorGrid = false, bool dimensions64 = false,
                    size_t elementBytes = 2, size_t outputBytes = 4,
                    bool requiresEvenK = false, bool rowB = false) {
    if (nbuf != 3 || (ndim != 3 && ndim != 6)) return 5;
    const long long M64 = dims[0], N64 = dims[1], K64 = dims[2];
    const long long LDA64 = ndim == 6 ? dims[3] : K64;
    const long long LDB64 = ndim == 6 ? dims[4] : K64;
    const long long LDD64 = ndim == 6 ? dims[5] : N64;
    if (M64 <= 0 || N64 <= 0 || K64 <= 0) return 5;
    if (LDA64 < K64 || LDB64 < (rowB ? N64 : K64) || LDD64 < N64) return 5;
    if (!ragged && (M64 % 16 || N64 % 8 || K64 % 16)) return 5;
    // `requiresEvenK` belongs to the ptx_emit fragment layout, NOT to ragged
    // shapes in general: `ld.global.b32` needs a 4-byte-aligned address and
    // the fragments address 2-byte elements, so `row*K + k` must be even. With
    // K odd every odd row starts misaligned and the load faults
    // (CUDA_ERROR_MISALIGNED_ADDRESS, measured on sm_120) -- in the main loop,
    // not just the tail. Rejecting here keeps that a diagnosable rc rather
    // than a device fault that poisons the context for the rest of the
    // process. The Tile kernels mask their own boundaries and have no such
    // constraint, so they must not inherit it.
    if (requiresEvenK && (K64 % 2)) return 5;
    // The emitted PTX addresses elements with 32-bit signed indices, so an
    // operand's LARGEST index (element count - 1) must fit INT32_MAX. Reject only
    // shapes whose element count EXCEEDS 2^31 (a count of exactly 2^31 has max
    // index 2^31-1 == INT32_MAX, which is representable) — Decision #21: honest
    // invalid-args, never silent corruption. 64-bit index math in the emitter is
    // the follow-on that lifts this cap.
    const long long kMaxElems = 1LL << 31;           // max operand element count
    // Each dim < 2^31 keeps the int (int32) cast below well-defined and the int64
    // products overflow-free (no valid shape reaches a dim of 2^31 anyway).
    if (M64 >= kMaxElems || N64 >= kMaxElems || K64 >= kMaxElems) return 5;
    const __int128 aSpan = (__int128)(M64 - 1) * LDA64 + K64;
    const __int128 bSpan = rowB ? (__int128)(K64 - 1) * LDB64 + N64
                                : (__int128)(N64 - 1) * LDB64 + K64;
    const __int128 dSpan = (__int128)(M64 - 1) * LDD64 + N64;
    if (aSpan > kMaxElems || bSpan > kMaxElems || dSpan > kMaxElems) return 5;
    const long long aElems = (long long)aSpan;
    const long long bElems = (long long)bSpan;
    const long long dElems = (long long)dSpan;
    int M = (int)M64, N = (int)N64, K = (int)K64;
    const void* A = buffers[0];
    const void* B = buffers[1];
    void* D = buffers[2];
    const size_t sA = (size_t)aElems * elementBytes;
    const size_t sB = (size_t)bElems * elementBytes;  // B is col-major
    const size_t sD = (size_t)dElems * outputBytes;
    CUdeviceptr device[3] = {};
    const size_t sizes[] = {sA, sB, sD};
    if (!stagingPointersLocked(sizes, 3, device)) return 3;
    CUdeviceptr dA = device[0], dB = device[1], dD = device[2];
    int rc = 0;
    do {
        if (!cuOk(cuMemcpyHtoD(dA, A, sA), "cuMemcpyHtoD")) { rc = 3; break; }
        if (!cuOk(cuMemcpyHtoD(dB, B, sB), "cuMemcpyHtoD")) { rc = 3; break; }
        long long MArg = M64, NArg = N64, KArg = K64;
        long long LDAArg = LDA64, LDBArg = LDB64, LDDArg = LDD64;
        void* args32[] = {&dA, &dB, &dD, &M, &N, &K};
        void* args64[] = {&dA, &dB, &dD, &MArg, &NArg, &KArg};
        void* argsStrided64[] = {&dA, &dB, &dD, &MArg, &NArg, &KArg,
                                 &LDAArg, &LDBArg, &LDDArg};
        void** args = ndim == 6 ? argsStrided64
                                : (dimensions64 ? args64 : args32);
        unsigned gx = columnMajorGrid
            ? (unsigned)((N + tileN - 1) / tileN)
            : (unsigned)((M + tileM - 1) / tileM);
        unsigned gy = columnMajorGrid
            ? (unsigned)((M + tileM - 1) / tileM)
            : (unsigned)((N + tileN - 1) / tileN);
        if (!cuOk(cuLaunchKernel(fn, gx, gy, 1, (unsigned)threads, 1, 1,
                           0, 0, args, 0), "cuLaunchKernel")) {
            rc = 3; break;
        }
        if (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) { rc = 3; break; }
        rc = copyLogicalRowsDtoH(D, dD, M64, N64, LDD64, outputBytes);
        if (rc) break;
    } while (0);
    return rc;
}

// Compiler-owned launch-level NVFP4 ABI: packed E2M1 A[M,ceil(K/2)] and
// B[ceil(K/2),N], logical UE4M3 scale views SFa[M,ceil(K/16)] and
// SFb[ceil(K/16),N], f32 D[M,N], and runtime i64 M/N/K.
// Independent RHS batches have a distinct ten-argument kernel ABI. Grid Y
// reserves whole 16-row tiles per batch; ragged rows never select another RHS.
struct Nvfp4LaunchLayout {
    long long m, n, k, rows, batches;
    size_t sizes[5];
    unsigned gx, gy;
};

bool nvfp4LaunchLayout(const int64_t* dims, size_t ndim, bool batched,
                       Nvfp4LaunchLayout& layout) {
    if (!dims || ndim != (batched ? 5u : 3u)) return false;
    const long long m = dims[0], n = dims[1], k = dims[2];
    const long long rows = batched ? dims[3] : m;
    const long long batches = batched ? dims[4] : 1;
    if (m <= 0 || n <= 0 || k <= 0 || rows <= 0 || batches <= 0 ||
        m >= (1LL << 31) || n >= (1LL << 31) || k >= (1LL << 31) ||
        rows > m || batches > m || rows > LLONG_MAX / batches ||
        rows * batches != m) return false;
    const size_t packedK = static_cast<size_t>(k / 2 + (k % 2 != 0));
    const size_t scaleK = static_cast<size_t>(k / 16 + (k % 16 != 0));
    const size_t rhsRows = static_cast<size_t>(batches);
    if (static_cast<size_t>(m) > SIZE_MAX / packedK ||
        packedK > SIZE_MAX / static_cast<size_t>(n) / rhsRows ||
        static_cast<size_t>(m) > SIZE_MAX / scaleK ||
        scaleK > SIZE_MAX / static_cast<size_t>(n) / rhsRows ||
        static_cast<size_t>(m) > SIZE_MAX / static_cast<size_t>(n) / sizeof(float))
        return false;
    const long long tilesPerBatch = rows / 16 + (rows % 16 != 0);
    // CUDA grid Y has a 65535-block limit. Validate before allocation or copies.
    if (batched && tilesPerBatch > 65535 / batches) return false;
    layout = {m, n, k, rows, batches,
        {static_cast<size_t>(m) * packedK, rhsRows * packedK * static_cast<size_t>(n),
         static_cast<size_t>(m) * scaleK, rhsRows * scaleK * static_cast<size_t>(n),
         static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float)},
        static_cast<unsigned>(n / 8 + (n % 8 != 0)),
        static_cast<unsigned>(tilesPerBatch * batches)};
    return true;
}

int invokeNvfp4(CUfunction fn, void** buffers, size_t nbuf,
                const int64_t* dims, size_t ndim, bool batched = false) {
    Nvfp4LaunchLayout layout;
    if (nbuf != 5 || !buffers || !nvfp4LaunchLayout(dims, ndim, batched, layout))
        return 5;
    const auto& sizes = layout.sizes;
    CUdeviceptr device[5] = {};
    int rc = 0;
    for (int i = 0; i < 5; ++i) {
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3;
            break;
        }
    }
    if (!rc) {
        for (int i = 0; i < 4; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        long long MArg = layout.m, NArg = layout.n, KArg = layout.k;
        long long rowsArg = layout.rows, batchesArg = layout.batches;
        void* args[] = {&device[0], &device[1], &device[2], &device[3],
                        &device[4], &MArg, &NArg, &KArg, &rowsArg, &batchesArg};
        unsigned gx = layout.gx;
        unsigned gy = layout.gy;
        if (!cuOk(cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0), "cuLaunchKernel") || !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[4], device[4], sizes[4]), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

// The emitted one-warp NVFP4 tile: A = 32 lanes x 4 words, B = 32 x 2,
// SFa/SFb = 32 x 1 (four ue4m3 bytes per word), D = 32 lanes x 4 f32. Lane
// order is the PTX ISA m16n8k64 fragment layout the Python packer produces.
int invokeNvfp4Emitted(CUfunction fn, void** buffers, size_t nbuf,
                       size_t ndim) {
    if (nbuf != 5 || ndim != 0) return 5;
    const size_t sizes[] = {32 * 4 * sizeof(uint32_t), 32 * 2 * sizeof(uint32_t),
                            32 * sizeof(uint32_t), 32 * sizeof(uint32_t),
                            32 * 4 * sizeof(float)};
    CUdeviceptr device[5] = {};
    int rc = 0;
    for (int i = 0; i < 5; ++i) {
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3;
            break;
        }
    }
    if (!rc) {
        for (int i = 0; i < 4; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        void* args[] = {&device[0], &device[1], &device[2], &device[3], &device[4]};
        if (!cuOk(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[4], device[4], sizes[4]), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int invokeInt4(CUfunction fn, void** buffers, size_t nbuf,
               const int64_t* dims, size_t ndim) {
    if (nbuf != 3 || ndim != 3) return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31)) return 5;
    const size_t packedK = ((size_t)K + 1) / 2;
    if ((size_t)M > SIZE_MAX / packedK ||
        packedK > SIZE_MAX / (size_t)N ||
        (size_t)M > SIZE_MAX / (size_t)N / sizeof(int32_t)) return 5;
    const size_t sizes[] = {
        (size_t)M * packedK,
        packedK * (size_t)N,
        (size_t)M * (size_t)N * sizeof(int32_t),
    };
    CUdeviceptr device[3] = {};
    int rc = 0;
    for (int i = 0; i < 3; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3; break;
        }
    if (!rc &&
        (!cuOk(cuMemcpyHtoD(device[0], buffers[0], sizes[0]), "cuMemcpyHtoD") ||
         !cuOk(cuMemcpyHtoD(device[1], buffers[1], sizes[1]), "cuMemcpyHtoD")))
        rc = 3;
    if (!rc) {
        long long MArg = M, NArg = N, KArg = K;
        void* args[] = {
            &device[0], &device[1], &device[2], &MArg, &NArg, &KArg,
        };
        const unsigned gx = (unsigned)((N + 31) / 32);
        const unsigned gy = (unsigned)((M + 7) / 8);
        if (!cuOk(cuLaunchKernel(fn, gx, gy, 1, 32, 8, 1, 0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[2], device[2], sizes[2]), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int invokeCudaIntrinsic(CUfunction fn, void** buffers, size_t nbuf,
                        const int64_t* dims, size_t ndim) {
    if (nbuf != 4 || ndim != 1 || dims[0] <= 0) return 5;
    const size_t n = (size_t)dims[0];
    if (n > SIZE_MAX / sizeof(int32_t)) return 5;
    const size_t bytes = n * sizeof(int32_t);
    CUdeviceptr device[4] = {};
    int rc = 0;
    for (int i = 0; i < 4; ++i)
        if (!cuOk(cuMemAlloc(&device[i], bytes), "cuMemAlloc")) {
            rc = 3; break;
        }
    if (!rc)
        for (int i = 0; i < 3; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], bytes), "cuMemcpyHtoD")) {
                rc = 3; break;
            }
    if (!rc) {
        long long nArg = (long long)n;
        void* args[] = {
            &device[0], &device[1], &device[2], &device[3], &nArg,
        };
        const unsigned grid = (unsigned)((n + 127) / 128);
        if (!cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[3], device[3], bytes), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int invokePackedDecode(CUfunction fn, void** buffers, size_t nbuf,
                       const int64_t* dims, size_t ndim) {
    if (nbuf != 3 || ndim != 6) return 5;
    const long long row = dims[0], col = dims[1];
    const long long rows = dims[2], columns = dims[3];
    const long long sourceBytes = dims[4], scaleBytes = dims[5];
    if (row < 0 || col < 0 || rows <= 0 || columns <= 0 ||
        sourceBytes <= 0 || scaleBytes <= 0 ||
        (size_t)rows > SIZE_MAX / (size_t)columns ||
        (size_t)rows * (size_t)columns > SIZE_MAX / sizeof(float))
        return 5;
    const size_t outputBytes =
        (size_t)rows * (size_t)columns * sizeof(float);
    CUdeviceptr device[3] = {};
    const size_t sizes[] = {
        (size_t)sourceBytes, (size_t)scaleBytes, outputBytes,
    };
    int rc = 0;
    for (int i = 0; i < 3; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3; break;
        }
    if (!rc &&
        (!cuOk(cuMemcpyHtoD(device[0], buffers[0], sizes[0]), "cuMemcpyHtoD") ||
         !cuOk(cuMemcpyHtoD(device[1], buffers[1], sizes[1]), "cuMemcpyHtoD")))
        rc = 3;
    if (!rc) {
        long long rowArg = row, colArg = col;
        long long rowsArg = rows, columnsArg = columns;
        long long sourceBytesArg = sourceBytes, scaleBytesArg = scaleBytes;
        void* args[] = {
            &device[0], &device[1], &device[2],
            &rowArg, &colArg, &rowsArg, &columnsArg,
            &sourceBytesArg, &scaleBytesArg,
        };
        const unsigned grid =
            (unsigned)(((size_t)rows * (size_t)columns + 127) / 128);
        if (!cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[2], device[2], outputBytes), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int benchmarkPackedDecode(CUfunction fn, void** buffers, size_t nbuf,
                          const int64_t* dims, size_t ndim, int warmup,
                          int repetitions, float* latencyMs) {
    if (nbuf != 3 || ndim != 6 || !latencyMs || warmup < 0 ||
        repetitions <= 0)
        return 5;
    const long long row = dims[0], col = dims[1];
    const long long rows = dims[2], columns = dims[3];
    const long long sourceBytes = dims[4], scaleBytes = dims[5];
    if (row < 0 || col < 0 || rows <= 0 || columns <= 0 ||
        sourceBytes <= 0 || scaleBytes <= 0 ||
        (size_t)rows > SIZE_MAX / (size_t)columns ||
        (size_t)rows * (size_t)columns > SIZE_MAX / sizeof(float))
        return 5;
    const size_t outputBytes =
        (size_t)rows * (size_t)columns * sizeof(float);
    const size_t sizes[] = {
        (size_t)sourceBytes, (size_t)scaleBytes, outputBytes,
    };
    CUdeviceptr device[3] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (int i = 0; i < 3; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3; break;
        }
    if (!rc &&
        (!cuOk(cuMemcpyHtoD(device[0], buffers[0], sizes[0]), "cuMemcpyHtoD") ||
         !cuOk(cuMemcpyHtoD(device[1], buffers[1], sizes[1]), "cuMemcpyHtoD")))
        rc = 3;
    if (!rc) {
        long long rowArg = row, colArg = col;
        long long rowsArg = rows, columnsArg = columns;
        long long sourceBytesArg = sourceBytes, scaleBytesArg = scaleBytes;
        void* args[] = {
            &device[0], &device[1], &device[2],
            &rowArg, &colArg, &rowsArg, &columnsArg,
            &sourceBytesArg, &scaleBytesArg,
        };
        const unsigned grid =
            (unsigned)(((size_t)rows * (size_t)columns + 127) / 128);
        auto launch = [&]() {
            return cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                    !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate")))
            rc = 3;
        if (!rc && !cuOk(cuEventRecord(start, 0), "cuEventRecord")) rc = 3;
        for (int i = 0; !rc && i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
        if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                    !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")))
            rc = 3;
        float totalMs = 0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))
            rc = 3;
        if (!rc) *latencyMs = totalMs / (float)repetitions;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

// OCP MX block-scaled ABI. FP6 uses one byte per logical value; MXFP4 packs
// two E2M1 nibbles per byte. Both use one UE8M0 scale per 32 logical values.
int invokeMx(CUfunction fn, void** buffers, size_t nbuf,
             const int64_t* dims, size_t ndim, bool packedFp4) {
    if (nbuf != 5 || ndim != 3) return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31)) return 5;
    const size_t physicalK = packedFp4 ? ((size_t)K + 1) / 2 : (size_t)K;
    const size_t scaleK = ((size_t)K + 31) / 32;
    if ((size_t)M > SIZE_MAX / physicalK ||
        physicalK > SIZE_MAX / (size_t)N ||
        (size_t)M > SIZE_MAX / scaleK ||
        scaleK > SIZE_MAX / (size_t)N ||
        (size_t)M > SIZE_MAX / (size_t)N / sizeof(float)) return 5;
    const size_t sizes[] = {
        (size_t)M * physicalK, physicalK * (size_t)N,
        (size_t)M * scaleK, scaleK * (size_t)N,
        (size_t)M * (size_t)N * sizeof(float),
    };
    CUdeviceptr device[5] = {};
    int rc = 0;
    for (int i = 0; i < 5; ++i) {
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3;
            break;
        }
    }
    if (!rc) {
        for (int i = 0; i < 4; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        long long MArg = M, NArg = N, KArg = K;
        void* args[] = {&device[0], &device[1], &device[2], &device[3],
                        &device[4], &MArg, &NArg, &KArg};
        const unsigned gx = (unsigned)((N + 7) / 8);
        const unsigned gy = (unsigned)((M + 15) / 16);
        if (!cuOk(cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0), "cuLaunchKernel") || !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[4], device[4], sizes[4]), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int invokeFusedMatmul16(CUfunction fn, const char* name, void** buffers,
                        size_t nbuf, const int64_t* dims, size_t ndim) {
    if (ndim != 3 && ndim != 6) return 5;
    const bool hasBias = std::strstr(name, "_b1_r") != nullptr;
    const bool hasResidual = std::strstr(name, "_r1") != nullptr;
    const size_t expected = 3 + (hasBias ? 1 : 0) + (hasResidual ? 1 : 0);
    if (nbuf != expected) return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    const bool rowB = std::strstr(name, "_row_rhs_kernel") != nullptr;
    const long long LDA = ndim == 6 ? dims[3] : K;
    const long long LDB = ndim == 6 ? dims[4] : (rowB ? N : K);
    const long long LDD = ndim == 6 ? dims[5] : N;
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31) ||
        LDA < K || LDB < (rowB ? N : K) || LDD < N) return 5;
    const __int128 aSpan = (__int128)(M - 1) * LDA + K;
    const __int128 bSpan = rowB ? (__int128)(K - 1) * LDB + N
                               : (__int128)(N - 1) * LDB + K;
    const __int128 dSpan = (__int128)(M - 1) * LDD + N;
    if (aSpan > (1LL << 31) || bSpan > (1LL << 31) ||
        dSpan > (1LL << 31)) return 5;
    const bool direct = std::strstr(name, "_tf32_") != nullptr ||
                        std::strstr(name, "_e4m3_") != nullptr ||
                        std::strstr(name, "_e5m2_") != nullptr;
    const bool scheduled =
        std::strncmp(name, kScheduledSm120MatmulPrefix,
                     std::strlen(kScheduledSm120MatmulPrefix)) == 0;
    const bool scheduledMacro =
        scheduled && std::strstr(name, "_macro_kernel") != nullptr;
    const size_t inputBytes = std::strstr(name, "_tf32_") ? 4 :
                              (direct ? 1 : 2);
    const size_t outputBytes = std::strstr(name, "_outf16") ? 2 : 4;
    size_t sizes[5] = {};
    size_t sizeIndex = 0;
    sizes[sizeIndex++] = static_cast<size_t>(aSpan) * inputBytes;
    sizes[sizeIndex++] = static_cast<size_t>(bSpan) * inputBytes;
    if (hasBias) sizes[sizeIndex++] = (size_t)N * 4;
    if (hasResidual) sizes[sizeIndex++] = static_cast<size_t>(dSpan) * 4;
    sizes[sizeIndex++] = static_cast<size_t>(dSpan) * outputBytes;
    if (sizeIndex != nbuf) return 5;
    CUdeviceptr device[5] = {};
    int rc = stagingPointersLocked(sizes, nbuf, device) ? 0 : 3;
    const size_t outputIndex = nbuf - 1;
    if (!rc) {
        for (size_t i = 0; i < outputIndex; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        long long MArg = M, NArg = N, KArg = K;
        long long LDAArg = LDA, LDBArg = LDB, LDDArg = LDD;
        void* args[11] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        args[arg++] = &MArg; args[arg++] = &NArg; args[arg++] = &KArg;
        if (ndim == 6) {
            args[arg++] = &LDAArg;
            args[arg++] = &LDBArg;
            args[arg++] = &LDDArg;
        }
        const unsigned tileN = direct || (scheduled && !scheduledMacro) ? 8 : 32;
        const unsigned tileM = direct || (scheduled && !scheduledMacro) ? 16 : 32;
        const unsigned threads = direct || (scheduled && !scheduledMacro) ? 32 : 128;
        if (!cuOk(cuLaunchKernel(fn, (unsigned)((N + tileN - 1) / tileN),
                           (unsigned)((M + tileM - 1) / tileM), 1,
                           threads, 1, 1,
                           0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize"))
            rc = 3;
        if (!rc)
            rc = copyLogicalRowsDtoH(
                buffers[outputIndex], device[outputIndex], M, N, LDD,
                outputBytes);
    }
    return rc;
}

// Compiler-owned stable row-softmax ABI: host f16/bf16/f32 X/O and flattened
// {rows, K}. The kernel maps 128 independent rows per CTA; each thread owns a
// complete row, matching the typed Tile schedule recorded in the descriptor.
int invokeSoftmax(CUfunction fn, void** buffers, size_t nbuf,
                  const int64_t* dims, size_t ndim, size_t elementBytes, bool cooperative = false, bool flat = false) {
    if (nbuf != 2 || ndim != 2) return 5;
    const long long rows = dims[0], K = dims[1];
    if (rows <= 0 || K <= 0 || rows >= (1LL << 31) || K >= (1LL << 31) ||
        rows > (1LL << 31) / K) return 5;
    const size_t elements = (size_t)rows * (size_t)K;
    if (elementBytes == 0 || elements > SIZE_MAX / elementBytes) return 5;
    const size_t bytes = elements * elementBytes;
    // invokeImpl holds g_mu until synchronous completion, so the existing
    // retained arena is leased exclusively for both compiler-owned bindings.
    if (!buffers[0] || !buffers[1]) return 5;
    const size_t sizes[] = {bytes, bytes};
    CUdeviceptr device[2] = {};
    if (!stagingPointersLocked(sizes, 2, device)) return 3;
    CUdeviceptr dx = device[0], dout = device[1];
    int rc = 0;
    do {
        if (!cuOk(cuMemcpyHtoD(dx, buffers[0], bytes), "cuMemcpyHtoD")) {
            rc = 3;
            break;
        }
        long long rowsArg = rows, kArg = K;
        void* args[] = {&dx, &dout, &rowsArg, &kArg};
        unsigned grid = (unsigned)(cooperative ? rows : ((flat ? rows * K : rows) + 127) / 128);
        if (!cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") || !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[1], dout, bytes), "cuMemcpyDtoH"))
            rc = 3;
    } while (0);
    return rc;
}

// SM120-W11-FP8-RHS-20261026: a norm fused with quantize_scaled names its FP8
// destination as `_to_fp8_`; it takes source, per-tensor f32 scale, codes.
bool isScaledFp8Norm(const char* name) {
    if (std::strncmp(name, kTileNormPrefix, std::strlen(kTileNormPrefix)) != 0) return false;
    return std::strstr(name, "_to_fp8_e4m3_") != nullptr ||
           std::strstr(name, "_to_fp8_e5m2_") != nullptr;
}

// Source element bytes of a scaled FP8 norm: the storage token precedes `_to_`.
size_t scaledNormSourceBytes(const char* name) {
    return std::strstr(name, "_f16_to_") || std::strstr(name, "_bf16_to_") ? 2 : 4;
}

int invokeScaledNorm(CUfunction fn, const char* name, void** buffers, size_t nbuf,
                     const int64_t* dims, size_t ndim) {
    if (nbuf != 3 || ndim != 2 || !buffers[0] || !buffers[1] || !buffers[2]) return 5;
    const long long rows = dims[0], columns = dims[1];
    if (rows <= 0 || columns <= 0 || rows >= (1LL << 31) || columns >= (1LL << 31) ||
        rows > (1LL << 31) / columns) return 5;
    const size_t elements = (size_t)rows * (size_t)columns;
    const size_t sizes[] = {elements * scaledNormSourceBytes(name), sizeof(float), elements};
    CUdeviceptr device[3] = {};
    if (!stagingPointersLocked(sizes, 3, device)) return 3;
    long long rowsArg = rows, columnsArg = columns;
    void* args[] = {&device[0], &device[1], &device[2], &rowsArg, &columnsArg};
    const bool cooperative = std::strstr(name, "_cooperative_128_") != nullptr;
    const unsigned grid = (unsigned)(cooperative ? rows : (rows + 127) / 128);
    if (!cuOk(cuMemcpyHtoD(device[0], buffers[0], sizes[0]), "cuMemcpyHtoD") ||
        !cuOk(cuMemcpyHtoD(device[1], buffers[1], sizes[1]), "cuMemcpyHtoD") ||
        !cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
        !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
        !cuOk(cuMemcpyDtoH(buffers[2], device[2], sizes[2]), "cuMemcpyDtoH"))
        return 3;
    return 0;
}

// SM120-W11-FP8-RHS-20261026: a scheduled matmul whose row-major B is FP8
// codes decoded in its B gather, with a per-tensor f32 scale on the f32
// accumulator. ABI: A (half), B codes (1 byte), scale (f32), D (f32), M, N, K.
bool isScaledFp8RhsMatmul(const char* name) {
    if (std::strncmp(name, kScheduledSm120MatmulPrefix,
                     std::strlen(kScheduledSm120MatmulPrefix)) != 0) return false;
    return std::strstr(name, "_rhs_fp8_e4m3_scaled_kernel") != nullptr ||
           std::strstr(name, "_rhs_fp8_e5m2_scaled_kernel") != nullptr;
}

bool scaledFp8RhsExtents(const int64_t* dims, size_t ndim) {
    return ndim == 3 && dims[0] > 0 && dims[1] > 0 && dims[2] > 0 &&
           dims[0] < (1LL << 31) && dims[1] < (1LL << 31) && dims[2] < (1LL << 31) &&
           (__int128)dims[0] * dims[2] < (1LL << 31) && (__int128)dims[2] * dims[1] < (1LL << 31) &&
           (__int128)dims[0] * dims[1] < (1LL << 31);
}

int invokeScaledFp8RhsMatmul(CUfunction fn, void** buffers, size_t nbuf,
                             const int64_t* dims, size_t ndim) {
    if (nbuf != 4 || !scaledFp8RhsExtents(dims, ndim)) return 5;
    for (size_t i = 0; i < 4; ++i) if (!buffers[i]) return 5;
    const long long m = dims[0], n = dims[1], k = dims[2];
    const size_t sizes[] = {(size_t)m * (size_t)k * 2, (size_t)k * (size_t)n,
                            sizeof(float), (size_t)m * (size_t)n * sizeof(float)};
    CUdeviceptr device[4] = {};
    if (!stagingPointersLocked(sizes, 4, device)) return 3;
    long long mArg = m, nArg = n, kArg = k;
    void* args[] = {&device[0], &device[1], &device[2], &device[3], &mArg, &nArg, &kArg};
    const unsigned gx = (unsigned)((n + 7) / 8), gy = (unsigned)((m + 15) / 16);
    for (size_t i = 0; i < 3; ++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) return 3;
    if (!cuOk(cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
        !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
        !cuOk(cuMemcpyDtoH(buffers[3], device[3], sizes[3]), "cuMemcpyDtoH"))
        return 3;
    return 0;
}

int invokeReduce(CUfunction fn, void** buffers, size_t nbuf,
                 const int64_t* dims, size_t ndim, size_t elementBytes,
                 bool cooperative) {
    if (nbuf != 2 || ndim != 3) return 5;
    const long long outer=dims[0], axis=dims[1], inner=dims[2];
    if (outer<=0||axis<=0||inner<=0||outer>=(1LL<<31)||axis>=(1LL<<31)||
        inner>=(1LL<<31)||outer>(1LL<<31)/axis||outer*axis>(1LL<<31)/inner) return 5;
    const size_t outputs=(size_t)outer*(size_t)inner;
    const size_t inputBytes=outputs*(size_t)axis*elementBytes;
    const size_t outputBytes=outputs*sizeof(float);
    CUdeviceptr dx = 0, dout = 0;
    if (!cuOk(cuMemAlloc(&dx, inputBytes), "cuMemAlloc")) return 3;
    if (!cuOk(cuMemAlloc(&dout, outputBytes), "cuMemAlloc")) {
        cuMemFree(dx);
        return 3;
    }
    int rc = 0;
    do {
        if (!cuOk(cuMemcpyHtoD(dx, buffers[0], inputBytes), "cuMemcpyHtoD")) {
            rc = 3;
            break;
        }
        long long outerArg=outer,axisArg=axis,innerArg=inner;
        void* args[] = {&dx,&dout,&outerArg,&axisArg,&innerArg};
        unsigned grid=cooperative?(unsigned)outputs:(unsigned)((outputs+127)/128);
        if (!cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") || !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[1], dout, outputBytes), "cuMemcpyDtoH"))
            rc = 3;
    } while (0);
    cuMemFree(dx);
    cuMemFree(dout);
    return rc;
}

int invokeMoe(CUfunction fn, const char* name, void** buffers, size_t nbuf,
              const int64_t* dims, size_t ndim) {
    const bool dispatch = std::strncmp(name,kTileMoEDispatch,std::strlen(kTileMoEDispatch)) == 0;
    const bool combine = std::strncmp(name,kTileMoECombine,std::strlen(kTileMoECombine)) == 0;
    const bool grouped = std::strncmp(name,kTileGroupedGemm,std::strlen(kTileGroupedGemm)) == 0;
    const size_t elementBytes = (std::strstr(name,"_f16") ||
                                 std::strstr(name,"_bf16")) ? 2 : 4;
    if ((!dispatch && !combine && !grouped) ||
        (grouped ? (nbuf != 4 || ndim != 4)
                 : (nbuf != (dispatch ? 3u : 4u) || ndim != 3))) return 5;
    for (size_t i = 0; i < ndim; ++i)
        if (dims[i] <= 0 || dims[i] >= (1LL << 31)) return 5;
    size_t sizes[4] = {};
    unsigned threads = 256, grid = 0;
    if (dispatch) {
        const size_t T=dims[0], S=dims[1], H=dims[2];
        if (T > SIZE_MAX/H/elementBytes || S > SIZE_MAX/H/elementBytes) return 5;
        sizes[0]=T*H*elementBytes; sizes[1]=S*4; sizes[2]=S*H*elementBytes;
        grid=(unsigned)((S*H+threads-1)/threads);
    } else if (combine) {
        const size_t T=dims[0], S=dims[1], H=dims[2];
        if (T > SIZE_MAX/H/elementBytes || S > SIZE_MAX/H/elementBytes) return 5;
        sizes[0]=S*H*elementBytes; sizes[1]=S*4; sizes[2]=S*4; sizes[3]=T*H*elementBytes;
        grid=(unsigned)((T*H+threads-1)/threads);
    } else {
        const size_t T=dims[0], K=dims[1], N=dims[2], E=dims[3];
        if (T > SIZE_MAX/K/elementBytes || E > SIZE_MAX/K ||
            E*K > SIZE_MAX/N/elementBytes || T > SIZE_MAX/N/elementBytes || E == SIZE_MAX) return 5;
        sizes[0]=T*K*elementBytes; sizes[1]=E*K*N*elementBytes;
        sizes[2]=(E+1)*4; sizes[3]=T*N*elementBytes;
        grid=(unsigned)((T*N+threads-1)/threads);
    }
    CUdeviceptr device[4]={}; int rc=0;
    for(size_t i=0;i<nbuf;++i)
        if(!cuOk(cuMemAlloc(&device[i],sizes[i]), "cuMemAlloc")){rc=3;break;}
    const size_t outputIndex=nbuf-1;
    for(size_t i=0;!rc&&i<outputIndex;++i)
        if(!cuOk(cuMemcpyHtoD(device[i],buffers[i],sizes[i]), "cuMemcpyHtoD")) rc=3;
    long long args64[4]={};
    for(size_t i=0;i<ndim;++i) args64[i]=dims[i];
    void* args[8]={}; size_t arg=0;
    for(size_t i=0;i<nbuf;++i) args[arg++]=&device[i];
    for(size_t i=0;i<ndim;++i) args[arg++]=&args64[i];
    if(!rc&&(!cuOk(cuLaunchKernel(fn,grid,1,1,threads,1,1,0,0,args,0), "cuLaunchKernel")||
             !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")||
             !cuOk(cuMemcpyDtoH(buffers[outputIndex],device[outputIndex],sizes[outputIndex]), "cuMemcpyDtoH"))) rc=3;
    for(CUdeviceptr ptr:device) if(ptr) cuMemFree(ptr);
    return rc;
}

bool attentionBiasExtents(const int64_t* dims, size_t ndim, bool hasBias,
                          size_t& biasB, size_t& biasH, size_t& biasQ, size_t& biasK) {
    if (!dims || (ndim != 7 && ndim != 9 && ndim != 11)) return false;
    const int64_t logical[4] = {dims[0], dims[1], dims[3], dims[4]};
    size_t* physical[4] = {&biasB, &biasH, &biasQ, &biasK};
    if (ndim != 7 && !hasBias) return false;
    for (size_t axis=0; axis<4; ++axis) {
        const int64_t extent = ndim == 11 || (ndim == 9 && axis < 2)
            ? dims[7+axis] : logical[axis];
        if (extent <= 0 || extent >= (1LL<<31) ||
            (extent != 1 && extent != logical[axis])) return false;
        *physical[axis] = static_cast<size_t>(extent);
    }
    return true;
}

bool attentionStoragePrefix(const char* name, bool saved, bool bf16) {
    const char* prefix = saved
        ? (bf16 ? "tessera_tile_attention_lse_bf16_" : "tessera_tile_attention_lse_f16_")
        : (bf16 ? "tessera_tile_attention_bf16_" : "tessera_tile_attention_f16_");
    return name && std::strncmp(name, prefix, std::strlen(prefix)) == 0;
}

// Saved-LSE forward entries name a distinct K/V storage as `_kv_<storage>_`
// after Q's storage; absent, K/V share Q's width.
bool attentionKeyValueWidth(const char* name, bool saved, size_t queryWidth, size_t &width) {
    width = queryWidth;
    const bool f16 = std::strstr(name, "_kv_f16_") != nullptr;
    const bool bf16 = std::strstr(name, "_kv_bf16_") != nullptr;
    const bool f32 = std::strstr(name, "_kv_f32_") != nullptr;
    const bool fp8 = std::strstr(name, "_kv_fp8_e4m3_") != nullptr ||
                     std::strstr(name, "_kv_fp8_e5m2_") != nullptr;
    if (unsigned(f16) + unsigned(bf16) + unsigned(f32) + unsigned(fp8) > 1) return false;
    if (!f16 && !bf16 && !f32 && !fp8) return true;
    if (!saved) return false;
    width = f32 ? sizeof(float) : fp8 ? 1 : 2;
    return true;
}

bool attentionResultWidth(const char* name,bool saved,size_t &width) {
    width=sizeof(float);
    bool f16=std::strstr(name,"_out_f16_")!=nullptr;
    bool bf16=std::strstr(name,"_out_bf16_")!=nullptr;
    if (f16 && bf16) return false;
    if (f16 && !attentionStoragePrefix(name, saved, false)) return false;
    if (bf16 && !attentionStoragePrefix(name, saved, true)) return false;
    if (f16 || bf16) width=2;
    else if (std::strstr(name,"_out_")) return false;
    return true;
}

// SM120-SAVED-LSE-SCALED-FP8-KV-20261025. Buffers Q, K codes, V codes,
// [bias], K scale, V scale, O, row LSE. Dims: the seven logical extents, the
// four physical bias extents when bias is present, then the eight K/V scale
// extents. The kernel reads only the first seven; the rest size host copies.
// With latencyMs, times `repetitions` launches after `warmup` (benchmark).
int invokeScaledKVAttention(CUfunction fn, const char* name, void** buffers,
                            size_t nbuf, const int64_t* dims, size_t ndim,
                            int warmup, int repetitions, float* latencyMs) {
    const bool hasBias = nbuf == 8;
    if (!name || (nbuf != 7 && nbuf != 8) || ndim != (hasBias ? 19u : 15u) ||
        !std::strstr(name, "_lse_") || (!std::strstr(name, "_kv_fp8_e4m3_") &&
        !std::strstr(name, "_kv_fp8_e5m2_"))) return 5;
    for (size_t i = 0; i < ndim; ++i)
        if (dims[i] <= 0 || dims[i] >= (1LL << 31)) return 5;
    const size_t B = (size_t)dims[0], Hq = (size_t)dims[1], Hkv = (size_t)dims[2];
    const size_t Sq = (size_t)dims[3], Sk = (size_t)dims[4], D = (size_t)dims[5], Dv = (size_t)dims[6];
    if (Hq % Hkv) return 5;
    size_t BiasB = 0, BiasH = 0, BiasQ = 0, BiasK = 0;
    if (hasBias && !attentionBiasExtents(dims, 11, true, BiasB, BiasH, BiasQ, BiasK)) return 5;
    const int64_t* scale = dims + (hasBias ? 11 : 7);
    const size_t keyShape[4] = {B, Hkv, Sk, D}, valueShape[4] = {B, Hkv, Sk, Dv};
    for (size_t axis = 0; axis < 4; ++axis)
        if ((size_t)scale[axis] != 1 && (size_t)scale[axis] != keyShape[axis]) return 5;
    for (size_t axis = 0; axis < 4; ++axis)
        if ((size_t)scale[4 + axis] != 1 && (size_t)scale[4 + axis] != valueShape[axis]) return 5;
    const size_t queryWidth = attentionStoragePrefix(name, true, false) ||
                              attentionStoragePrefix(name, true, true) ? 2 : 4;
    size_t outputBytes = 0;
    if (!attentionResultWidth(name, true, outputBytes)) return 5;
    auto product = [](std::initializer_list<size_t> values, size_t& out) {
        out = 1;
        for (size_t value : values) {
            if (value && out > SIZE_MAX / value) return false;
            out *= value;
        }
        return true;
    };
    size_t q, k, v, o, rows, bias = 0, ks, vs;
    if (!product({B, Hq, Sq, D}, q) || !product({B, Hkv, Sk, D}, k) ||
        !product({B, Hkv, Sk, Dv}, v) || !product({B, Hq, Sq, Dv}, o) ||
        !product({B, Hq, Sq}, rows) ||
        (hasBias && !product({BiasB, BiasH, BiasQ, BiasK}, bias)) ||
        !product({(size_t)scale[0], (size_t)scale[1], (size_t)scale[2], (size_t)scale[3]}, ks) ||
        !product({(size_t)scale[4], (size_t)scale[5], (size_t)scale[6], (size_t)scale[7]}, vs)) return 5;
    if (q > SIZE_MAX / queryWidth || o > SIZE_MAX / outputBytes || rows > SIZE_MAX / 4 ||
        bias > SIZE_MAX / 4 || ks > SIZE_MAX / 4 || vs > SIZE_MAX / 4) return 5;
    const size_t scaleIndex = 3 + unsigned(hasBias), outputIndex = scaleIndex + 2;
    size_t sizes[8] = {q * queryWidth, k, v, 0, 0, 0, 0, 0};
    if (hasBias) sizes[3] = bias * 4;
    sizes[scaleIndex] = ks * 4;
    sizes[scaleIndex + 1] = vs * 4;
    sizes[outputIndex] = o * outputBytes;
    sizes[outputIndex + 1] = rows * 4;
    CUdeviceptr device[8] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (size_t i = 0; i < nbuf; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc = 3; break; }
    for (size_t i = 0; !rc && i < outputIndex; ++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) rc = 3;
    if (!rc) {
        long long args64[7];
        for (int i = 0; i < 7; ++i) args64[i] = dims[i];
        void* args[15] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        for (int i = 0; i < 7; ++i) args[arg++] = &args64[i];
        unsigned grid = (unsigned)((o + 127) / 128);
        auto launch = [&]() { return cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0); };
        if (grid == 0 || grid > 0x7fffffffU) rc = 5;
        if (!rc && latencyMs) {
            for (int i = 0; !rc && i < warmup; ++i)
                if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
            if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                        !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                        !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
                        !cuOk(cuEventRecord(start, 0), "cuEventRecord"))) rc = 3;
            for (int i = 0; !rc && i < repetitions; ++i)
                if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
            float totalMs = 0.0f;
            if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                        !cuOk(cuEventSynchronize(stop), "cuEventSynchronize") ||
                        !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))) rc = 3;
            if (!rc) *latencyMs = totalMs / (float)repetitions;
        } else if (!rc && (!cuOk(launch(), "cuLaunchKernel") ||
                           !cuOk(cuCtxSynchronize(), "cuCtxSynchronize"))) {
            rc = 3;
        }
        for (size_t i = outputIndex; !rc && i < nbuf; ++i)
            if (!cuOk(cuMemcpyDtoH(buffers[i], device[i], sizes[i]), "cuMemcpyDtoH")) rc = 3;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device) if (ptr) cuMemFree(ptr);
    return rc;
}

int invokeAttention(CUfunction fn, const char* name, void** buffers,
                    size_t nbuf, const int64_t* dims, size_t ndim) {
    // 7 dims: full-shape bias (or none); 9: batch/head-broadcast bias (BiasB,
    // BiasH); 11: every bias axis physical (BiasB, BiasH, BiasQ, BiasK). The
    // static kernel bakes physical extents in; bounded kernels also consume
    // these scalar arguments for runtime physical-bias indexing.
    if (name && std::strstr(name, "_scaled_"))
        return invokeScaledKVAttention(fn, name, buffers, nbuf, dims, ndim, 0, 0, nullptr);
    if ((ndim != 7 && ndim != 9 && ndim != 11) || !name) return 5;
    const bool hasSavedLse = std::strstr(name, "_lse_") != nullptr;
    if ((!hasSavedLse && nbuf != 4 && nbuf != 5) ||
        (hasSavedLse && nbuf != 5 && nbuf != 6)) return 5;
    const bool hasBias = hasSavedLse ? nbuf == 6 : nbuf == 5;
    const size_t outputIndex = hasBias ? 4 : 3;
    const size_t lseIndex = outputIndex + 1;
    for (size_t i = 0; i < ndim; ++i)
        if (dims[i] <= 0 || dims[i] >= (1LL << 31)) return 5;
    const size_t B = (size_t)dims[0], Hq = (size_t)dims[1];
    const size_t Hkv = (size_t)dims[2], Sq = (size_t)dims[3];
    const size_t Sk = (size_t)dims[4], D = (size_t)dims[5], Dv = (size_t)dims[6];
    if (Hq % Hkv) return 5;
    const size_t BiasB = ndim >= 9 ? (size_t)dims[7] : B;
    const size_t BiasH = ndim >= 9 ? (size_t)dims[8] : Hq;
    const size_t BiasQ = ndim == 11 ? (size_t)dims[9] : Sq;
    const size_t BiasK = ndim == 11 ? (size_t)dims[10] : Sk;
    if (ndim >= 9 && (!hasBias || (hasSavedLse && ndim != 11) ||
        (BiasB != 1 && BiasB != B) || (BiasH != 1 && BiasH != Hq) ||
        (BiasQ != 1 && BiasQ != Sq) || (BiasK != 1 && BiasK != Sk))) return 5;
    auto product = [](std::initializer_list<size_t> values, size_t& out) {
        out = 1;
        for (size_t value : values) {
            if (value && out > SIZE_MAX / value) return false;
            out *= value;
        }
        return true;
    };
    size_t qElements, kElements, vElements, oElements, rowElements = 0, biasElements = 0;
    if (!product({B, Hq, Sq, D}, qElements) ||
        !product({B, Hkv, Sk, D}, kElements) ||
        !product({B, Hkv, Sk, Dv}, vElements) ||
        !product({B, Hq, Sq, Dv}, oElements) ||
        (hasSavedLse && !product({B, Hq, Sq}, rowElements)) ||
        (hasBias && !product({BiasB, BiasH, BiasQ, BiasK}, biasElements))) return 5;
    const bool narrow = attentionStoragePrefix(name, hasSavedLse, false) ||
                        attentionStoragePrefix(name, hasSavedLse, true);
    const size_t elementBytes = narrow ? 2 : 4;
    size_t outputBytes=0, kvBytes=0;
    if (!attentionResultWidth(name,hasSavedLse,outputBytes) ||
        !attentionKeyValueWidth(name,hasSavedLse,elementBytes,kvBytes)) return 5;
    if (qElements > SIZE_MAX / elementBytes || kElements > SIZE_MAX / kvBytes ||
        vElements > SIZE_MAX / kvBytes || oElements > SIZE_MAX / outputBytes ||
        (hasSavedLse && rowElements > SIZE_MAX / sizeof(float)) ||
        (hasBias && biasElements > SIZE_MAX / sizeof(float))) return 5;
    size_t sizes[6] = {qElements * elementBytes, kElements * kvBytes,
                       vElements * kvBytes, 0, 0, 0};
    if (hasBias) sizes[3] = biasElements * sizeof(float);
    sizes[outputIndex] = oElements * outputBytes;
    if (hasSavedLse) sizes[lseIndex] = rowElements * sizeof(float);
    CUdeviceptr device[6] = {};
    int rc = 0;
    for (size_t i = 0; i < nbuf; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc = 3; break; }
    if (!rc)
        for (size_t i = 0; i < outputIndex; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) { rc = 3; break; }
    if (!rc) {
        long long args64[11];
        for (size_t i = 0; i < ndim; ++i) args64[i] = dims[i];
        void* args[17] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        for (size_t i = 0; i < ndim; ++i) args[arg++] = &args64[i];
        unsigned grid = (unsigned)((oElements + 127) / 128);
        if (grid == 0 || grid > 0x7fffffffU ||
            !cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[outputIndex], device[outputIndex],
                         sizes[outputIndex]), "cuMemcpyDtoH") ||
            (hasSavedLse && !cuOk(cuMemcpyDtoH(buffers[lseIndex], device[lseIndex],
                                         sizes[lseIndex]), "cuMemcpyDtoH")))
            rc = 3;
    }
    for (CUdeviceptr ptr : device) if (ptr) cuMemFree(ptr);
    return rc;
}

// Five buffers: packed codes [N,K/2] u8, source scales [N,K/G] u8 (G = 16 for
// E4M3, 32 for E8M0), projection globals [P] f64, E4M3 values [N,K] u8 and the
// f32 scale plane [K/16,N]. dims = (N, K, G, P). The kernel's extents are
// static; dims size the copies and the (N*K/16)/256 grid, which must match the
// image (the Python boundary checks the descriptor before calling).
int invokeNvfp4Expand(CUfunction fn, void** buffers, size_t nbuf,
                      const int64_t* dims, size_t ndim) {
    if (nbuf != 5 || ndim != 4) return 5;
    const long long n = dims[0], k = dims[1], group = dims[2], projections = dims[3];
    if (n <= 0 || k <= 0 || (group != 16 && group != 32) || k % group ||
        projections <= 0 || projections > n ||
        (size_t)n > SIZE_MAX / (size_t)k / sizeof(float))
        return 5;
    const size_t values = (size_t)n * (size_t)k;
    const size_t groups = values / 16;
    if (groups > (size_t)0x7fffffffU * 256) return 5;
    const size_t sizes[5] = {values / 2, values / (size_t)group,
                             (size_t)projections * sizeof(double), values,
                             groups * sizeof(float)};
    CUdeviceptr device[5] = {};
    int rc = 0;
    for (int i = 0; i < 5; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc = 3; break; }
    for (int i = 0; !rc && i < 3; ++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) rc = 3;
    if (!rc) {
        void* args[] = {&device[0], &device[1], &device[2], &device[3], &device[4]};
        if (!cuOk(cuLaunchKernel(fn, (unsigned)((groups + 255) / 256), 1, 1, 256, 1, 1,
                                 0, 0, args, 0), "cuLaunchKernel(nvfp4 expand)") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[3], device[3], sizes[3]), "cuMemcpyDtoH") ||
            !cuOk(cuMemcpyDtoH(buffers[4], device[4], sizes[4]), "cuMemcpyDtoH"))
            rc = 3;
    }
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int invokePagedKV(CUfunction fn, void** buffers, size_t nbuf,
                  const int64_t* dims, size_t ndim) {
    if (nbuf != 3 || ndim != 7) return 5;
    const long long P=dims[0], LP=dims[1], PS=dims[2], H=dims[3], D=dims[4];
    const long long start=dims[5], tokens=dims[6];
    if (P<=0 || LP<=0 || PS<=0 || H<=0 || D<=0 || start<0 || tokens<=0 ||
        start+tokens > LP*PS) return 5;
    size_t pages=(size_t)P*PS*H*D*4, table=(size_t)LP*4;
    size_t output=(size_t)tokens*H*D*4;
    CUdeviceptr device[3] = {};
    size_t sizes[3] = {pages, table, output};
    int rc = 0;
    for (int i=0;i<3;++i) if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc=3; break; }
    if (!rc && (!cuOk(cuMemcpyHtoD(device[0], buffers[0], pages), "cuMemcpyHtoD") ||
                !cuOk(cuMemcpyHtoD(device[1], buffers[1], table), "cuMemcpyHtoD"))) rc=3;
    if (!rc) {
        long long args64[7]; for(int i=0;i<7;++i) args64[i]=dims[i];
        void* args[] = {&device[0],&device[1],&device[2],&args64[0],&args64[1],
                        &args64[2],&args64[3],&args64[4],&args64[5],&args64[6]};
        size_t count=(size_t)tokens*H*D;
        if (!cuOk(cuLaunchKernel(fn,(unsigned)((count+255)/256),1,1,256,1,1,0,0,args,0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(buffers[2],device[2],output), "cuMemcpyDtoH")) rc=3;
    }
    for(CUdeviceptr ptr:device) if(ptr) cuMemFree(ptr);
    return rc;
}

// AR-DECODE-PROGRAM-1 S1a. Buffers: pages (in/out), table, values, position,
// status (out). The kernel checks every data-dependent bound and reports a
// refusal in status[0]; on refusal the host pages are left untouched (rc 6),
// so a refused write is atomic from the caller's view.
int invokePagedKVWrite(CUfunction fn, void** buffers, size_t nbuf,
                       const int64_t* dims, size_t ndim) {
    if (nbuf != 5 || ndim != 6) return 5;
    const long long P=dims[0], LP=dims[1], PS=dims[2], H=dims[3], D=dims[4], T=dims[5];
    if (P<=0 || LP<=0 || PS<=0 || H<=0 || D<=0 || T<=0 || T > LP*PS) return 5;
    auto checkedBytes=[](std::initializer_list<size_t> extents,size_t width,size_t& out) {
        out=width; for(size_t extent:extents){if(extent && out>SIZE_MAX/extent)return false;out*=extent;} return true;
    };
    size_t pageBytes=0, tableBytes=0, valueBytes=0;
    if (!checkedBytes({(size_t)P,(size_t)PS,(size_t)H,(size_t)D},4,pageBytes) ||
        !checkedBytes({(size_t)LP},4,tableBytes) ||
        !checkedBytes({(size_t)T,(size_t)H,(size_t)D},4,valueBytes)) return 5;
    const size_t count = valueBytes / 4;
    if (count == 0 || count > (size_t)0x7fffffffU * 256) return 5;
    size_t sizes[5] = {pageBytes, tableBytes, valueBytes, 4, 4};
    CUdeviceptr device[5] = {};
    int rc = 0;
    for (int i=0;i<5;++i) if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc=3; break; }
    if (!rc) for (int i=0;i<4;++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) { rc=3; break; }
    if (!rc && !cuOk(cuMemsetD32(device[4], 0, 1), "cuMemsetD32")) rc=3;
    int status = 0;
    if (!rc) {
        long long args64[6]; for(int i=0;i<6;++i) args64[i]=dims[i];
        void* args[11]; size_t arg=0;
        for (int i=0;i<5;++i) args[arg++]=&device[i];
        for (int i=0;i<6;++i) args[arg++]=&args64[i];
        if (!cuOk(cuLaunchKernel(fn,(unsigned)((count+255)/256),1,1,256,1,1,0,0,args,0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(&status, device[4], 4), "cuMemcpyDtoH")) rc=3;
    }
    if (!rc) {
        std::memcpy(buffers[4], &status, 4);
        if (status != 0) {
            g_last_error = "paged KV write refused: position or physical page out of range, or two written pages alias one physical page";
            rc = 6;
        } else if (!cuOk(cuMemcpyDtoH(buffers[0], device[0], pageBytes), "cuMemcpyDtoH")) {
            rc = 3;
        }
    }
    for (CUdeviceptr ptr:device) if (ptr) cuMemFree(ptr);
    return rc;
}

// AR-DECODE-PROGRAM-1 S1b. Buffers: x [rows, columns] f32 (in), indices
// [rows] i32 (out). One 128-thread CTA per row; the i32 index ABI bounds both
// extents, and the compiler refused larger shapes before packaging.
int invokeArgReduce(CUfunction fn, void** buffers, size_t nbuf,
                    const int64_t* dims, size_t ndim) {
    if (nbuf != 2 || ndim != 2) return 5;
    const long long rows=dims[0], columns=dims[1];
    if (rows<=0 || columns<=0 || rows>INT32_MAX || columns>INT32_MAX ||
        rows>INT32_MAX/columns) return 5;
    const size_t inputBytes=(size_t)rows*(size_t)columns*4, outputBytes=(size_t)rows*4;
    CUdeviceptr dx=0, dout=0;
    if (!cuOk(cuMemAlloc(&dx, inputBytes), "cuMemAlloc")) return 3;
    if (!cuOk(cuMemAlloc(&dout, outputBytes), "cuMemAlloc")) { cuMemFree(dx); return 3; }
    int rc=0;
    long long rowsArg=rows, columnsArg=columns;
    void* args[] = {&dx,&dout,&rowsArg,&columnsArg};
    if (!cuOk(cuMemcpyHtoD(dx, buffers[0], inputBytes), "cuMemcpyHtoD") ||
        !cuOk(cuLaunchKernel(fn,(unsigned)rows,1,1,128,1,1,0,0,args,0), "cuLaunchKernel") ||
        !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
        !cuOk(cuMemcpyDtoH(buffers[1], dout, outputBytes), "cuMemcpyDtoH")) rc=3;
    cuMemFree(dx);
    cuMemFree(dout);
    return rc;
}

// AR-DECODE-PROGRAM-1 S1c. Buffers: table [V, H] f32 (in), tokens [B] i32
// (in), out [B, H] f32 (out), status [1] i32 (out, launch-owned). One
// 128-thread CTA per token row. The kernel bounds-checks every token on the
// device; a nonzero status refuses the call and nothing is copied back.
int invokeEmbeddingGather(CUfunction fn, void** buffers, size_t nbuf,
                          const int64_t* dims, size_t ndim) {
    if (nbuf != 4 || ndim != 3) return 5;
    const long long V=dims[0], H=dims[1], B=dims[2];
    if (V<=0 || H<=0 || B<=0 || V>INT32_MAX || B>INT32_MAX) return 5;
    auto checkedBytes=[](std::initializer_list<size_t> extents,size_t width,size_t& out) {
        out=width; for(size_t extent:extents){if(extent && out>SIZE_MAX/extent)return false;out*=extent;} return true;
    };
    size_t tableBytes=0, tokenBytes=0, outBytes=0;
    if (!checkedBytes({(size_t)V,(size_t)H},4,tableBytes) ||
        !checkedBytes({(size_t)B},4,tokenBytes) ||
        !checkedBytes({(size_t)B,(size_t)H},4,outBytes)) return 5;
    size_t sizes[4] = {tableBytes, tokenBytes, outBytes, 4};
    CUdeviceptr device[4] = {};
    int rc = 0;
    for (int i=0;i<4;++i) if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc=3; break; }
    if (!rc) for (int i=0;i<2;++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) { rc=3; break; }
    if (!rc && !cuOk(cuMemsetD32(device[3], 0, 1), "cuMemsetD32")) rc=3;
    int status = 0;
    if (!rc) {
        long long args64[3] = {V, H, B};
        void* args[7] = {&device[0], &device[1], &device[2], &device[3],
                         &args64[0], &args64[1], &args64[2]};
        if (!cuOk(cuLaunchKernel(fn,(unsigned)B,1,1,128,1,1,0,0,args,0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuMemcpyDtoH(&status, device[3], 4), "cuMemcpyDtoH")) rc=3;
    }
    if (!rc) {
        std::memcpy(buffers[3], &status, 4);
        if (status != 0) {
            g_last_error = "embedding gather refused: a token is outside [0, vocab)";
            rc = 6;
        } else if (!cuOk(cuMemcpyDtoH(buffers[2], device[2], outBytes), "cuMemcpyDtoH")) {
            rc = 3;
        }
    }
    for (CUdeviceptr ptr:device) if (ptr) cuMemFree(ptr);
    return rc;
}

int invokePagedAttention(CUfunction fn, void** buffers, size_t nbuf,
                         const int64_t* dims, size_t ndim) {
    if (nbuf != 6 || ndim != 8) return 5;
    const long long P=dims[0], LP=dims[1], PS=dims[2], H=dims[3];
    const long long Q=dims[4], T=dims[5], D=dims[6], offset=dims[7];
    if (P<=0 || LP<=0 || PS<=0 || H<=0 || Q<=0 || T<=0 || D<=0 ||
        offset<0 || T>LP*PS || offset+Q>T) return 5;
    const int* table = static_cast<const int*>(buffers[3]);
    const long long* indices = static_cast<const long long*>(buffers[4]);
    for (long long i=0;i<LP;++i) if (table[i]<0 || table[i]>=P) return 5;
    for (long long i=0;i<T;++i) if (indices[i]<0 || indices[i]>=LP*PS) return 5;
    auto checkedBytes=[](std::initializer_list<size_t> extents,size_t width,size_t& out) {
        out=width; for(size_t extent:extents){if(extent && out>SIZE_MAX/extent)return false;out*=extent;} return true;
    };
    size_t qBytes=0,pageBytes=0,tableBytes=0,indexBytes=0,outBytes=0;
    if(!checkedBytes({(size_t)H,(size_t)Q,(size_t)D},4,qBytes) ||
       !checkedBytes({(size_t)P,(size_t)PS,(size_t)H,(size_t)D},4,pageBytes) ||
       !checkedBytes({(size_t)LP},4,tableBytes) ||
       !checkedBytes({(size_t)T},8,indexBytes) ||
       !checkedBytes({(size_t)H,(size_t)Q,(size_t)D},4,outBytes)) return 5;
    size_t sizes[6]={qBytes,pageBytes,pageBytes,tableBytes,indexBytes,outBytes};
    CUdeviceptr device[6]={}; int rc=0;
    for(int i=0;i<6;++i) if(!cuOk(cuMemAlloc(&device[i],sizes[i]), "cuMemAlloc")){rc=3;break;}
    if(!rc) for(int i=0;i<5;++i)
        if(!cuOk(cuMemcpyHtoD(device[i],buffers[i],sizes[i]), "cuMemcpyHtoD")){rc=3;break;}
    if(!rc){
        long long args64[8]; for(int i=0;i<8;++i)args64[i]=dims[i];
        void* args[14]; size_t arg=0;
        for(int i=0;i<6;++i)args[arg++]=&device[i];
        for(int i=0;i<8;++i)args[arg++]=&args64[i];
        size_t count=(size_t)H*Q*D;
        if(count==0 || count>(size_t)0x7fffffffU*128 ||
           !cuOk(cuLaunchKernel(fn,(unsigned)((count+127)/128),1,1,128,1,1,0,0,args,0), "cuLaunchKernel") ||
           !cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
           !cuOk(cuMemcpyDtoH(buffers[5],device[5],outBytes), "cuMemcpyDtoH")) rc=3;
    }
    for(CUdeviceptr ptr:device)if(ptr)cuMemFree(ptr);
    return rc;
}


int invokeCompactAttentionBackward(CUfunction fn, const char* name, void** buffers,
                                   size_t nbuf, const int64_t* dims, size_t ndim,
                                   void* stream, bool resident, int warmup,
                                   int repetitions, float* latencyMs) {
    // Native Schedule encodes this static physical ABI in the exported symbol.
    // Logical gradients remain in Graph IR; only active pointers exist here.
    const char* prefix = "tessera_tile_attention_backward_lse_output_compact_m";
    unsigned mask=0, bias=0, biasGradient=0, logicalLaunch=0, threads=0;
    const bool hasLseCotangent = name && std::strstr(name, "_cotangent_");
    if (!name || !buffers || !dims || (resident && !stream) ||
        (ndim != 7 && ndim != 11) || warmup < 0 || repetitions <= 0 ||
        std::strncmp(name, prefix, std::strlen(prefix))) return 5;
    const char* cursor=name+std::strlen(prefix);
    // This canonical native symbol is not a general formatted-input language.
    // Avoid scanf's locale/format machinery on every prepared resident launch.
    if (*cursor < '1' || *cursor > '9') return 5;
    while (*cursor >= '0' && *cursor <= '9') {
        mask=mask*10+unsigned(*cursor++-'0');
        if (mask>15) return 5;
    }
    auto flag=[&](const char* tag,unsigned& value) {
        if (std::strncmp(cursor,tag,2)) return false;
        cursor+=2;
        if (*cursor != '0' && *cursor != '1') return false;
        value=unsigned(*cursor++-'0');
        return true;
    };
    if (!flag("_b",bias) || !flag("_g",biasGradient) ||
        !flag("_l",logicalLaunch) || std::strncmp(cursor,"_t",2)) return 5;
    cursor+=2;
    while (*cursor >= '0' && *cursor <= '9') {
        threads=threads*10+unsigned(*cursor++-'0');
        if (threads>128) return 5;
    }
    if ((threads != 64 && threads != 128) || *cursor++ != '_' ||
        std::strlen(cursor) != (hasLseCotangent ? 21u : 10u) || mask > (biasGradient ? 15u : 7u) ||
        (biasGradient && !bias)) return 5;
    if (hasLseCotangent && std::strcmp(cursor+10,"_cotangent_")) return 5;
    for (const char* p=cursor; p<cursor+10; ++p)
        if (!(*p >= '0' && *p <= '9') && !(*p >= 'a' && *p <= 'f')) return 5;
    unsigned active=0;
    for (unsigned role=0;role<4;++role) active += bool(mask & (1u<<role));
    const size_t inputCount=6+bias+size_t(hasLseCotangent);
    if (nbuf != inputCount+active || nbuf > 12) return 5;
    for (size_t i=0;i<nbuf;++i) if (!buffers[i]) return 5;
    for (size_t i=0;i<7;++i) if (dims[i] <= 0 || dims[i] >= (1LL<<31)) return 5;
    if (dims[1] % dims[2]) return 5;
    size_t BiasB=0,BiasH=0,BiasQ=0,BiasK=0;
    if (!attentionBiasExtents(dims,ndim,bias,BiasB,BiasH,BiasQ,BiasK)) return 5;
    auto bytes=[](std::initializer_list<size_t> shape,size_t& result) {
        result=4;
        for (size_t n:shape) {
            if (!n || result>SIZE_MAX/n) return false;
            result*=n;
        }
        return true;
    };
    size_t sizes[12]={}, q=0,k=0,v=0,o=0,lse=0,b=0;
    if (!bytes({(size_t)dims[0],(size_t)dims[1],(size_t)dims[3],(size_t)dims[5]},q) ||
        !bytes({(size_t)dims[0],(size_t)dims[2],(size_t)dims[4],(size_t)dims[5]},k) ||
        !bytes({(size_t)dims[0],(size_t)dims[2],(size_t)dims[4],(size_t)dims[6]},v) ||
        !bytes({(size_t)dims[0],(size_t)dims[1],(size_t)dims[3],(size_t)dims[6]},o) ||
        !bytes({(size_t)dims[0],(size_t)dims[1],(size_t)dims[3]},lse) ||
        (bias && !bytes({BiasB,BiasH,BiasQ,BiasK},b))) return 5;
    sizes[0]=o;sizes[1]=q;sizes[2]=k;sizes[3]=v;sizes[4]=o;
    if (bias) sizes[5]=b;
    sizes[5+bias]=lse;
    if (hasLseCotangent) sizes[6+bias]=lse;
    const size_t gradientBytes[4]={q,k,v,b};
    size_t slot=inputCount;
    __uint128_t elements=0;
    for (unsigned role=0;role<4;++role)
        if (mask & (1u<<role)) {
            sizes[slot++]=gradientBytes[role];
            elements+=gradientBytes[role]/4;
        }
    if (logicalLaunch)
        elements=(__uint128_t)(q/4)+k/4+v/4+(biasGradient ? b/4 : 0);
    if (!elements || elements>(size_t)0x7fffffffU*threads) return 5;
    const unsigned grid=(unsigned)(((size_t)elements+threads-1)/threads);
    CUdeviceptr device[12]={};
    CUevent begin=nullptr,end=nullptr;
    int rc=0;
    if (resident) {
        for (size_t i=0;i<nbuf;++i) device[i]=reinterpret_cast<CUdeviceptr>(buffers[i]);
    } else {
        for (size_t i=0;i<nbuf;++i)
            if (!cuOk(cuMemAlloc(&device[i],sizes[i]),"cuMemAlloc(compact attention)")) {rc=3;break;}
        for (size_t i=0;!rc && i<inputCount;++i)
            if (!cuOk(cuMemcpyHtoD(device[i],buffers[i],sizes[i]),"cuMemcpyHtoD(compact attention)")) rc=3;
    }
    long long args64[11];
    for (size_t i=0;i<ndim;++i) args64[i]=dims[i];
    void* args[23]={};
    size_t arg=0;
    for (size_t i=0;i<nbuf;++i) args[arg++]=&device[i];
    for (size_t i=0;i<ndim;++i) args[arg++]=&args64[i];
    auto launch=[&]() {
        return cuOk(cuLaunchKernel(fn,grid,1,1,threads,1,1,0,
            static_cast<CUstream>(stream),args,0),"cuLaunchKernel(compact attention)");
    };
    if (latencyMs) {
        for (int i=0;!rc && i<warmup;++i) if (!launch()) rc=3;
        if (!rc && (!cuOk(cuCtxSynchronize(),"cuCtxSynchronize") ||
            !cuOk(cuEventCreate(&begin,CU_EVENT_DEFAULT),"cuEventCreate") ||
            !cuOk(cuEventCreate(&end,CU_EVENT_DEFAULT),"cuEventCreate") ||
            !cuOk(cuEventRecord(begin,static_cast<CUstream>(stream)),"cuEventRecord"))) rc=3;
        for (int i=0;!rc && i<repetitions;++i) if (!launch()) rc=3;
        if (!rc && (!cuOk(cuEventRecord(end,static_cast<CUstream>(stream)),"cuEventRecord") ||
            !cuOk(cuEventSynchronize(end),"cuEventSynchronize"))) rc=3;
        float elapsed=0;
        if (!rc && !cuOk(cuEventElapsedTime(&elapsed,begin,end),"cuEventElapsedTime")) rc=3;
        if (!rc) *latencyMs=elapsed/repetitions;
    } else if (!rc && !launch()) rc=3;
    if (!resident && !rc) {
        if (!cuOk(cuCtxSynchronize(),"cuCtxSynchronize(compact attention)")) rc=3;
        for (size_t i=inputCount;!rc && i<nbuf;++i)
            if (!cuOk(cuMemcpyDtoH(buffers[i],device[i],sizes[i]),"cuMemcpyDtoH(compact attention)")) rc=3;
    }
    if (begin) cuEventDestroy(begin);
    if (end) cuEventDestroy(end);
    if (!resident) for (CUdeviceptr ptr:device) if (ptr) cuMemFree(ptr);
    return rc;
}

int invokeAttentionBackward(CUfunction fn, const char* kernelName,
                            void** buffers, size_t nbuf,
                            const int64_t* dims, size_t ndim) {
    const bool hasLseCotangent = kernelName &&
        std::strstr(kernelName, "_cotangent_") != nullptr;
    if (!buffers || !dims) return 5;

    if (kernelName && std::strstr(kernelName, "_compact_m"))
        return invokeCompactAttentionBackward(fn,kernelName,buffers,nbuf,dims,ndim,nullptr,false,0,1,nullptr);
    if ((ndim != 7 && ndim != 11) || !kernelName) return 5;
    const bool hasSavedOutput = std::strstr(kernelName, "_lse_output_") != nullptr;
    const bool hasSavedLse = std::strstr(kernelName, "_lse_") != nullptr;
    const bool hasBiasGradient = std::strstr(kernelName, "_bias_gradient_") != nullptr;
    if (hasLseCotangent && (!hasSavedOutput || !hasSavedLse)) return 5;
    if (nbuf < size_t(hasLseCotangent)) return 5;
    const size_t legacyBuffers = nbuf - size_t(hasLseCotangent);
    if (hasBiasGradient && (!hasSavedOutput || !hasSavedLse || legacyBuffers != 11)) return 5;
    if ((!hasSavedLse && legacyBuffers != 7 && legacyBuffers != 8) ||
        (hasSavedLse && !hasSavedOutput && legacyBuffers != 8 && legacyBuffers != 9) ||
        (hasSavedOutput && !hasBiasGradient && legacyBuffers != 9 && legacyBuffers != 10)) return 5;
    const bool hasBias = hasSavedOutput ? legacyBuffers >= 10 :
                         hasSavedLse ? legacyBuffers == 9 : legacyBuffers == 8;
    const size_t savedOutputIndex = 4;
    const size_t biasIndex = 4 + size_t(hasSavedOutput);
    const size_t lseIndex = biasIndex + size_t(hasBias);
    const size_t seedIndex = lseIndex + size_t(hasSavedLse);
    const size_t outputBase = seedIndex + size_t(hasLseCotangent);
    size_t BiasB=0, BiasH=0, BiasQ=0, BiasK=0;
    if (!attentionBiasExtents(dims, ndim, hasSavedOutput ? legacyBuffers >= 10 : legacyBuffers == 8 || legacyBuffers == 9,
                              BiasB, BiasH, BiasQ, BiasK) ||
        (ndim == 11 && !hasSavedOutput)) return 5;
    const long long B=dims[0], Hq=dims[1], Hkv=dims[2], Sq=dims[3];
    const long long Sk=dims[4], D=dims[5], Dv=dims[6];
    if (B<=0 || Hq<=0 || Hkv<=0 || Sq<=0 || Sk<=0 || D<=0 || Dv<=0 ||
        Hq%Hkv) return 5;
    const bool narrow =
        std::strstr(kernelName, "attention_backward_f16_") != nullptr ||
        std::strstr(kernelName, "attention_backward_bf16_") != nullptr;
    if (hasLseCotangent && narrow) return 5;
    const size_t elementBytes = narrow ? 2 : 4;
    auto bytes = [](std::initializer_list<size_t> values, size_t width, size_t& out) {
        out = width;
        for (size_t value : values) {
            if (value && out > SIZE_MAX / value) return false;
            out *= value;
        }
        return true;
    };
    size_t doBytes=0, qBytes=0, kBytes=0, vBytes=0, lseBytes=0, biasBytes=0;
    if (!bytes({(size_t)B,(size_t)Hq,(size_t)Sq,(size_t)Dv},elementBytes,doBytes) ||
        !bytes({(size_t)B,(size_t)Hq,(size_t)Sq,(size_t)D},elementBytes,qBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)D},elementBytes,kBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)Dv},elementBytes,vBytes) ||
        (hasSavedLse && !bytes({(size_t)B,(size_t)Hq,(size_t)Sq},4,lseBytes)) ||
        (hasBias && !bytes({BiasB,BiasH,BiasQ,BiasK},4,biasBytes)))
        return 5;
    size_t sizes[12] = {doBytes,qBytes,kBytes,vBytes,0,0,0,0,0,0};
    if (hasSavedOutput) sizes[savedOutputIndex] = doBytes;
    if (hasBias) sizes[biasIndex] = biasBytes;
    if (hasSavedLse) sizes[lseIndex] = lseBytes;
    if (hasLseCotangent) sizes[seedIndex] = lseBytes;
    sizes[outputBase] = qBytes;
    sizes[outputBase+1] = kBytes;
    sizes[outputBase+2] = vBytes;
    if (hasBiasGradient) sizes[outputBase+3] = biasBytes;
    for (size_t i=0;i<nbuf;++i) if (!buffers[i]) return 5;
    CUdeviceptr device[12] = {};
    int rc = 0;
    for (size_t i=0;i<nbuf;++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc=3; break; }
    if (!rc)
        for (size_t i=0;i<outputBase;++i)
            if (!cuOk(cuMemcpyHtoD(device[i],buffers[i],sizes[i]), "cuMemcpyHtoD")) { rc=3; break; }
    if (!rc) {
        long long args64[11]; for(size_t i=0;i<ndim;++i) args64[i]=dims[i];
        void* args[23] = {};
        size_t arg=0;
        for(size_t i=0;i<nbuf;++i) args[arg++]=&device[i];
        for(size_t i=0;i<ndim;++i) args[arg++]=&args64[i];
        const __uint128_t wideElements = (__uint128_t)(qBytes/elementBytes) + kBytes/elementBytes + vBytes/elementBytes + (hasBiasGradient ? biasBytes/4 : 0);
    if (wideElements > (size_t)0x7fffffffU*128) return 5;
    const size_t elements = (size_t)wideElements;
        if (elements==0 || elements > (size_t)0x7fffffffU*128 ||
            !cuOk(cuLaunchKernel(fn,(unsigned)((elements+127)/128),1,1,128,1,1,0,0,args,0), "cuLaunchKernel") ||
            !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc=3;
        for(size_t i=outputBase;!rc && i<nbuf;++i)
            if(!cuOk(cuMemcpyDtoH(buffers[i],device[i],sizes[i]), "cuMemcpyDtoH")) rc=3;
    }
    for(CUdeviceptr ptr:device) if(ptr) cuMemFree(ptr);
    return rc;
}

int invokeAttentionBackwardResident(CUfunction fn, const char* kernelName,
                                    void** buffers, size_t nbuf,
                                    const int64_t* dims, size_t ndim,
                                    void* stream) {
    const bool hasLseCotangent = kernelName &&
        std::strstr(kernelName, "_cotangent_") != nullptr;
    if (!buffers || !dims) return 5;

    if (kernelName && std::strstr(kernelName, "_compact_m"))
        return invokeCompactAttentionBackward(fn,kernelName,buffers,nbuf,dims,ndim,stream,true,0,1,nullptr);
    if (!kernelName || !buffers || !dims || !stream || (ndim != 7 && ndim != 11)) return 5;
    const bool hasSavedOutput = std::strstr(kernelName, "_lse_output_") != nullptr;
    const bool hasSavedLse = std::strstr(kernelName, "_lse_") != nullptr;
    const bool hasBiasGradient = std::strstr(kernelName, "_bias_gradient_") != nullptr;
    if (hasLseCotangent && (!hasSavedOutput || !hasSavedLse)) return 5;
    if (nbuf < size_t(hasLseCotangent)) return 5;
    const size_t legacyBuffers = nbuf - size_t(hasLseCotangent);
    if (hasBiasGradient && (!hasSavedOutput || !hasSavedLse || legacyBuffers != 11)) return 5;
    if ((!hasSavedLse && legacyBuffers != 7 && legacyBuffers != 8) ||
        (hasSavedLse && !hasSavedOutput && legacyBuffers != 8 && legacyBuffers != 9) ||
        (hasSavedOutput && !hasBiasGradient && legacyBuffers != 9 && legacyBuffers != 10)) return 5;
    size_t BiasB=0, BiasH=0, BiasQ=0, BiasK=0;
    if (!attentionBiasExtents(dims, ndim, hasSavedOutput ? legacyBuffers >= 10 : legacyBuffers == 8 || legacyBuffers == 9,
                              BiasB, BiasH, BiasQ, BiasK) ||
        (ndim == 11 && !hasSavedOutput)) return 5;
    const long long B=dims[0], Hq=dims[1], Hkv=dims[2], Sq=dims[3];
    const long long Sk=dims[4], D=dims[5], Dv=dims[6];
    const long long limit=1LL<<31;
    if (B<=0 || Hq<=0 || Hkv<=0 || Sq<=0 || Sk<=0 || D<=0 || Dv<=0 ||
        B>=limit || Hq>=limit || Hkv>=limit || Sq>=limit || Sk>=limit ||
        D>=limit || Dv>=limit || Hq%Hkv || B>limit/Hq ||
        B*Hq>limit/Sq || B*Hq*Sq>limit/Dv)
        return 5;
    const bool narrow =
        std::strstr(kernelName, "attention_backward_f16_") != nullptr ||
        std::strstr(kernelName, "attention_backward_bf16_") != nullptr;
    if (hasLseCotangent && narrow) return 5;
    const size_t elementBytes=narrow ? 2 : 4;
    auto bytes = [](std::initializer_list<size_t> values, size_t width,
                    size_t& out) {
        out=width;
        for (size_t value : values) {
            if (value && out>SIZE_MAX/value) return false;
            out*=value;
        }
        return true;
    };
    size_t qBytes=0, kBytes=0, vBytes=0, biasBytes=0;
    if (!bytes({(size_t)B,(size_t)Hq,(size_t)Sq,(size_t)D},elementBytes,qBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)D},elementBytes,kBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)Dv},elementBytes,vBytes) ||
        (hasBiasGradient && !bytes({BiasB,BiasH,BiasQ,BiasK},4,biasBytes)))
        return 5;
    for (size_t i=0;i<nbuf;++i)
        if (!buffers[i]) return 5;
    CUdeviceptr device[12] = {};
    for (size_t i=0;i<nbuf;++i)
        device[i]=reinterpret_cast<CUdeviceptr>(buffers[i]);
    long long args64[11];
    for (size_t i=0;i<ndim;++i) args64[i]=dims[i];
    void* args[23] = {};
    size_t arg=0;
    for (size_t i=0;i<nbuf;++i) args[arg++]=&device[i];
    for (size_t i=0;i<ndim;++i) args[arg++]=&args64[i];
    const __uint128_t wideElements = (__uint128_t)(qBytes/elementBytes) + kBytes/elementBytes + vBytes/elementBytes + (hasBiasGradient ? biasBytes/4 : 0);
    if (wideElements > (size_t)0x7fffffffU*128) return 5;
    const size_t elements = (size_t)wideElements;
    if (elements==0 || elements>(size_t)0x7fffffffU*128) return 5;
    return cuOk(cuLaunchKernel(fn,(unsigned)((elements+127)/128),1,1,
                               128,1,1,0,static_cast<CUstream>(stream),args,0),
                "cuLaunchKernel(resident attention backward)") ? 0 : 3;
}

// `columnMajorGrid` mirrors the parameter of the same name on
// `invokeMmaGemm16`: true maps blockIdx.x to N (the Tile lowering's
// convention, `NVIDIALowering.cpp`: mt = blockY*16, nt = blockX*8), false maps
// blockIdx.x to M (what `ptx_emit` and the shipped AOT kernel do:
// mt = ctaid.x*16, nt = ctaid.y*8).
//
// The benchmark path previously hardcoded the column-major mapping, so it
// could only time kernels that used it. That is why `tessera_mma_gemm_f16`
// returned rc=5 and the emitted GEMM had no device latency at all: registering
// its geometry without this flag would have launched a transposed grid --
// at 512x512, rows to 1024 and columns only to 256, half the output unwritten,
// with a plausible-looking number.
bool tileLaunchConfig(const char* name, int& tileM, int& tileN, int& threads,
                      bool& columnMajorGrid, bool* ragged, bool* requiresEvenK) {
    columnMajorGrid = true;
    // Ragged M/N is the NORM here, not the exception. Every entry the invoke
    // dispatch routes through `invokeMmaGemm16` passes `ragged=true` -- the
    // Tile-direct, Tile-shared and scheduled-SM120 kernels have masked their
    // out-of-bounds loads and stores in `NVIDIALowering.cpp` since they were
    // written. Defaulting to false here (as this did on first landing) told
    // the benchmark path they were aligned-only, so `rc=5` came back for every
    // ragged device measurement and BOTH live Tile candidates returned None --
    // an incomplete field, which is the exact autotune bias
    // `_record_raced_the_live_field` exists to refuse. Review finding on #675.
    if (ragged) *ragged = true;
    if (requiresEvenK) *requiresEvenK = false;
    if (std::strcmp(name, kGemmF16) == 0 || std::strcmp(name, kGemmBf16) == 0) {
        tileM = 16; tileN = 8; threads = 32;
        columnMajorGrid = false;   // ptx_emit maps blockIdx.x to M
        // These two -- and only these two -- carry the b32 fragment-alignment
        // constraint: `ld.global.b32` needs a 4-byte-aligned address and the
        // fragments address 2-byte elements, so `row*K + k` must be even.
        // It is a property of THIS emitter's fragment layout, not of ragged
        // shapes in general, which is why it is a separate flag: folding it
        // into `ragged` would have imposed an odd-K refusal on Tile kernels
        // that have no such limit.
        if (requiresEvenK) *requiresEvenK = true;
        return true;
    }
    if (std::strncmp(name, kScheduledSm120MatmulPrefix,
                     std::strlen(kScheduledSm120MatmulPrefix)) == 0) {
        const bool macro = std::strstr(name, "_macro_kernel") != nullptr;
        tileM = macro ? 32 : 16;
        tileN = macro ? 32 : 8;
        threads = macro ? 128 : 32;
        return true;
    }
    if (std::strcmp(name, kTileDirectF16) == 0 ||
        std::strcmp(name, kTileDirectBf16) == 0 ||
        std::strcmp(name, kTileDirectTf32) == 0 ||
        std::strcmp(name, kTileDirectE4m3) == 0 ||
        std::strcmp(name, kTileDirectE5m2) == 0 ||
        std::strcmp(name, kTileDirectS8) == 0 ||
        std::strcmp(name, kTileDirectF64) == 0) {
        tileM = std::strcmp(name, kTileDirectF64) == 0 ? 8 : 16;
        tileN = 8; threads = 32;
        return true;
    }
    if (std::strncmp(name, kTileSharedF16, std::strlen(kTileSharedF16)) == 0 ||
        std::strncmp(name, kTileSharedBf16, std::strlen(kTileSharedBf16)) == 0) {
        tileM = 32; tileN = 32; threads = 128;
        return true;
    }
    return false;
}

int benchmarkTileGemm16(CUfunction fn, const char* name, void** buffers,
                        size_t nbuf, const int64_t* dims, size_t ndim,
                        int warmup, int repetitions, float* latencyMs) {
    if (nbuf != 3 || ndim != 3 || !latencyMs || warmup < 0 || repetitions <= 0)
        return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31)) return 5;
    if (M * K > (1LL << 31) || K * N > (1LL << 31) ||
        M * N > (1LL << 31)) return 5;
    int tileM = 0, tileN = 0, threads = 0;
    bool columnMajorGrid = true;
    bool ragged = true, requiresEvenK = false;
    if (!tileLaunchConfig(name, tileM, tileN, threads, columnMajorGrid, &ragged,
                          &requiresEvenK))
        return 5;
    // The same shape contract the invoke path enforces, so a measurement can
    // never fault a device the dispatch would have served -- and, just as
    // importantly, can never REFUSE a shape the dispatch would have served,
    // which silently shrinks the field an autotune race sees.
    if (!ragged && (M % 16 || N % 8 || K % 16)) return 5;
    if (requiresEvenK && (K % 2)) return 5;

    size_t elementBytes = 2;
    if (std::strcmp(name, kTileDirectTf32) == 0) elementBytes = 4;
    if (std::strcmp(name, kTileDirectF64) == 0) elementBytes = 8;
    if (std::strcmp(name, kTileDirectE4m3) == 0 ||
        std::strcmp(name, kTileDirectE5m2) == 0 ||
        std::strcmp(name, kTileDirectS8) == 0) elementBytes = 1;
    const size_t sA = (size_t)M * K * elementBytes;
    const size_t sB = (size_t)K * N * elementBytes;
    const size_t outputBytes =
        std::strcmp(name, kTileDirectF64) == 0 ? 8 : 4;
    const size_t sD = (size_t)M * N * outputBytes;
    CUdeviceptr dA = 0, dB = 0, dD = 0;
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    if (!cuOk(cuMemAlloc(&dA, sA), "cuMemAlloc")) return 3;
    if (!cuOk(cuMemAlloc(&dB, sB), "cuMemAlloc")) { cuMemFree(dA); return 3; }
    if (!cuOk(cuMemAlloc(&dD, sD), "cuMemAlloc")) {
        cuMemFree(dA); cuMemFree(dB); return 3;
    }
    do {
        if (!cuOk(cuMemcpyHtoD(dA, buffers[0], sA), "cuMemcpyHtoD") ||
            !cuOk(cuMemcpyHtoD(dB, buffers[1], sB), "cuMemcpyHtoD")) { rc = 3; break; }
        long long MArg = M, NArg = N, KArg = K;
        void* args[] = {&dA, &dB, &dD, &MArg, &NArg, &KArg};
        unsigned gx = columnMajorGrid
            ? (unsigned)((N + tileN - 1) / tileN)
            : (unsigned)((M + tileM - 1) / tileM);
        unsigned gy = columnMajorGrid
            ? (unsigned)((M + tileM - 1) / tileM)
            : (unsigned)((N + tileN - 1) / tileN);
        auto launch = [&]() {
            return cuLaunchKernel(fn, gx, gy, 1, (unsigned)threads, 1, 1,
                                  0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (rc) break;
        if (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
            !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate")) {
            rc = 3; break;
        }
        if (!cuOk(cuEventRecord(start, 0), "cuEventRecord")) { rc = 3; break; }
        for (int i = 0; i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (rc) break;
        if (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
            !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")) { rc = 3; break; }
        float totalMs = 0.0f;
        if (!cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime")) {
            rc = 3; break;
        }
        *latencyMs = totalMs / (float)repetitions;
    } while (0);
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    cuMemFree(dA); cuMemFree(dB); cuMemFree(dD);
    return rc;
}

int benchmarkMx(CUfunction fn, const char* name, void** buffers,
                size_t nbuf, const int64_t* dims, size_t ndim,
                int warmup, int repetitions, float* latencyMs) {
    if (nbuf != 5 || ndim != 3 || !latencyMs || warmup < 0 || repetitions <= 0)
        return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31)) return 5;
    const bool packedFp4 = std::strcmp(name, kTileMxFp4) == 0;
    if (!packedFp4 && std::strcmp(name, kTileMxE2m3) != 0 &&
        std::strcmp(name, kTileMxE3m2) != 0) return 5;
    const size_t physicalK = packedFp4 ? ((size_t)K + 1) / 2 : (size_t)K;
    const size_t scaleK = ((size_t)K + 31) / 32;
    if ((size_t)M > SIZE_MAX / physicalK ||
        physicalK > SIZE_MAX / (size_t)N ||
        (size_t)M > SIZE_MAX / scaleK ||
        scaleK > SIZE_MAX / (size_t)N ||
        (size_t)M > SIZE_MAX / (size_t)N / sizeof(float)) return 5;
    const size_t sizes[] = {
        (size_t)M * physicalK, physicalK * (size_t)N,
        (size_t)M * scaleK, scaleK * (size_t)N,
        (size_t)M * (size_t)N * sizeof(float),
    };
    CUdeviceptr device[5] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (int i = 0; i < 5; ++i) {
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3;
            break;
        }
    }
    if (!rc) {
        for (int i = 0; i < 4; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        long long MArg = M, NArg = N, KArg = K;
        void* args[] = {&device[0], &device[1], &device[2], &device[3],
                        &device[4], &MArg, &NArg, &KArg};
        const unsigned gx = (unsigned)((N + 7) / 8);
        const unsigned gy = (unsigned)((M + 15) / 16);
        auto launch = [&]() {
            return cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                    !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate")))
            rc = 3;
        if (!rc && !cuOk(cuEventRecord(start, 0), "cuEventRecord")) rc = 3;
        for (int i = 0; !rc && i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
        if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                    !cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc = 3;
        float totalMs = 0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))
            rc = 3;
        if (!rc) *latencyMs = totalMs / (float)repetitions;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

// Device-event timing for the general NVFP4 ABI (the Tile kernel and the
// emitted GEMM share it): packed E2M1 A[M,ceil(K/2)] / B[ceil(K/2),N], UE4M3
// SFa[M,ceil(K/16)] / SFb[ceil(K/16),N], f32 D, grid ceil(N/8) x ceil(M/16).
int benchmarkNvfp4(CUfunction fn, void** buffers, size_t nbuf,
                   const int64_t* dims, size_t ndim, int warmup,
                   int repetitions, float* latencyMs, bool batched = false) {
    Nvfp4LaunchLayout layout;
    if (nbuf != 5 || !buffers || !latencyMs || warmup < 0 || repetitions <= 0 ||
        !nvfp4LaunchLayout(dims, ndim, batched, layout)) return 5;
    const auto& sizes = layout.sizes;
    CUdeviceptr device[5] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (int i = 0; i < 5; ++i) {
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) {
            rc = 3;
            break;
        }
    }
    if (!rc) {
        for (int i = 0; i < 4; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    }
    if (!rc) {
        long long MArg = layout.m, NArg = layout.n, KArg = layout.k;
        long long rowsArg = layout.rows, batchesArg = layout.batches;
        void* args[] = {&device[0], &device[1], &device[2], &device[3],
                        &device[4], &MArg, &NArg, &KArg, &rowsArg, &batchesArg};
        const unsigned gx = layout.gx;
        const unsigned gy = layout.gy;
        auto launch = [&]() {
            return cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                    !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate")))
            rc = 3;
        if (!rc && !cuOk(cuEventRecord(start, 0), "cuEventRecord")) rc = 3;
        for (int i = 0; !rc && i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
        if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                    !cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc = 3;
        float totalMs = 0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))
            rc = 3;
        if (!rc) *latencyMs = totalMs / (float)repetitions;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int benchmarkUnary(CUfunction fn, const char* name, void** buffers,
                   size_t nbuf, const int64_t* dims, size_t ndim,
                   int warmup, int repetitions, float* latencyMs) {
    if (nbuf != 2 || !latencyMs || warmup < 0 || repetitions <= 0)
        return 5;
    const bool softmax = softmaxElementBytes(name) != 0;
    const bool norm =
        std::strncmp(name, kTileNormPrefix, std::strlen(kTileNormPrefix)) == 0;
    const bool rowwise = softmax || norm || isTileActivation(name);
    if ((rowwise && ndim != 2) || (!rowwise && ndim != 3)) return 5;
    const bool narrow = std::strcmp(name, kTileSoftmaxF16) == 0 ||
        std::strcmp(name, kTileSoftmaxBf16) == 0 ||
        std::strstr(name, "_f16_") != nullptr ||
        std::strstr(name, "_bf16_") != nullptr;
    long long outer=dims[0],axis=dims[1],inner=rowwise?1:dims[2];
    if(outer<=0||axis<=0||inner<=0||outer>=(1LL<<31)||axis>=(1LL<<31)||
       inner>=(1LL<<31)||outer>(1LL<<31)/axis||outer*axis>(1LL<<31)/inner) return 5;
    const size_t outputs=(size_t)outer*(size_t)inner;
    const size_t inputBytes=outputs*(size_t)axis*(narrow?2:4);
    const size_t outputBytes=rowwise?inputBytes:outputs*4;
    CUdeviceptr dx = 0, dout = 0;
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    if (!cuOk(cuMemAlloc(&dx, inputBytes), "cuMemAlloc")) return 3;
    if (!cuOk(cuMemAlloc(&dout, outputBytes), "cuMemAlloc")) {
        cuMemFree(dx);
        return 3;
    }
    do {
        if (!cuOk(cuMemcpyHtoD(dx, buffers[0], inputBytes), "cuMemcpyHtoD")) {
            rc = 3;
            break;
        }
        long long outerArg=outer,axisArg=axis,innerArg=inner;
        void* softmaxArgs[]={&dx,&dout,&outerArg,&axisArg};
        void* reduceArgs[]={&dx,&dout,&outerArg,&axisArg,&innerArg};
        void** args=rowwise?softmaxArgs:reduceArgs;
        const bool cooperative=std::strstr(name,"_cooperative_128")!=nullptr;
        const size_t launchElements = isTileActivation(name) && std::strstr(name,"_flat_128_") ? outputs * size_t(axis) : outputs;
        const unsigned grid=cooperative?(unsigned)outputs:(unsigned)((launchElements+127)/128);
        auto launch = [&]() {
            return cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (rc) break;
        if (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
            !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
            !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
            !cuOk(cuEventRecord(start, 0), "cuEventRecord")) { rc = 3; break; }
        for (int i = 0; i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (rc || !cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
            !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")) { rc = 3; break; }
        float totalMs = 0.0f;
        if (!cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime")) {
            rc = 3;
            break;
        }
        *latencyMs = totalMs / (float)repetitions;
    } while (0);
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    cuMemFree(dx);
    cuMemFree(dout);
    return rc;
}

int benchmarkAttention(CUfunction fn, const char* name, void** buffers,
                       size_t nbuf, const int64_t* dims, size_t ndim,
                       int warmup, int repetitions, float* latencyMs) {
    if (name && latencyMs && warmup >= 0 && repetitions > 0 && std::strstr(name, "_scaled_"))
        return invokeScaledKVAttention(fn, name, buffers, nbuf, dims, ndim, warmup, repetitions, latencyMs);
    if ((ndim != 7 && ndim != 11) || !name || !latencyMs || warmup < 0 || repetitions <= 0)
        return 5;
    const bool hasSavedLse = std::strstr(name, "_lse_") != nullptr;
    if ((!hasSavedLse && nbuf != 4 && nbuf != 5) ||
        (hasSavedLse && nbuf != 5 && nbuf != 6)) return 5;
    const bool hasBias = hasSavedLse ? nbuf == 6 : nbuf == 5;
    size_t BiasB=0, BiasH=0, BiasQ=0, BiasK=0;
    if (!attentionBiasExtents(dims, ndim, hasBias, BiasB, BiasH, BiasQ, BiasK)) return 5;
    const size_t outputIndex = hasBias ? 4 : 3;
    const size_t lseIndex = outputIndex + 1;
    for (size_t i = 0; i < ndim; ++i)
        if (dims[i] <= 0 || dims[i] >= (1LL << 31)) return 5;
    const size_t B = (size_t)dims[0], Hq = (size_t)dims[1], Hkv = (size_t)dims[2];
    const size_t Sq = (size_t)dims[3], Sk = (size_t)dims[4];
    const size_t D = (size_t)dims[5], Dv = (size_t)dims[6];
    if (Hq % Hkv) return 5;
    auto product = [](std::initializer_list<size_t> values, size_t& out) {
        out = 1;
        for (size_t value : values) {
            if (value && out > SIZE_MAX / value) return false;
            out *= value;
        }
        return true;
    };
    size_t counts[6] = {};
    if (!product({B, Hq, Sq, D}, counts[0]) ||
        !product({B, Hkv, Sk, D}, counts[1]) ||
        !product({B, Hkv, Sk, Dv}, counts[2]) ||
        !product({B, Hq, Sq, Dv}, counts[outputIndex]) ||
        (hasSavedLse && !product({B, Hq, Sq}, counts[lseIndex])) ||
        (hasBias && !product({BiasB, BiasH, BiasQ, BiasK}, counts[3]))) return 5;
    const bool narrow = attentionStoragePrefix(name, hasSavedLse, false) ||
                        attentionStoragePrefix(name, hasSavedLse, true);
    const size_t elementBytes = narrow ? 2 : 4;
    size_t outputBytes=0, kvBytes=0;
    if (!attentionResultWidth(name,hasSavedLse,outputBytes) ||
        !attentionKeyValueWidth(name,hasSavedLse,elementBytes,kvBytes)) return 5;
    size_t sizes[6] = {};
    for (int i = 0; i < 3; ++i) {
        const size_t width = i == 0 ? elementBytes : kvBytes;
        if (counts[i] > SIZE_MAX / width) return 5;
        sizes[i] = counts[i] * width;
    }
    if (hasBias && counts[3] > SIZE_MAX / sizeof(float)) return 5;
    if (hasBias) sizes[3] = counts[3] * sizeof(float);
    if (counts[outputIndex] > SIZE_MAX / outputBytes) return 5;
    sizes[outputIndex] = counts[outputIndex] * outputBytes;
    if (hasSavedLse) {
        if (counts[lseIndex] > SIZE_MAX / sizeof(float)) return 5;
        sizes[lseIndex] = counts[lseIndex] * sizeof(float);
    }
    CUdeviceptr device[6] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (size_t i = 0; i < nbuf; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc = 3; break; }
    if (!rc)
        for (size_t i = 0; i < outputIndex; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) { rc = 3; break; }
    if (!rc) {
        long long args64[7];
        for (int i = 0; i < 7; ++i) args64[i] = dims[i];
        void* args[13] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        for (int i = 0; i < 7; ++i) args[arg++] = &args64[i];
        unsigned grid = (unsigned)((counts[outputIndex] + 127) / 128);
        auto launch = [&]() {
            return cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                    !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventRecord(start, 0), "cuEventRecord"))) rc = 3;
        for (int i = 0; !rc && i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
        if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                    !cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc = 3;
        float totalMs = 0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime")) rc = 3;
        if (!rc) *latencyMs = totalMs / (float)repetitions;
    }
    // Read back the final timed output after the stop event. Transfers are
    // excluded from latencyMs; callers can now verify the actual event arm.
    if (!rc)
        for (size_t i = outputIndex; i < nbuf; ++i)
            if (!cuOk(cuMemcpyDtoH(buffers[i], device[i], sizes[i]),
                      "cuMemcpyDtoH(attention benchmark)")) { rc = 3; break; }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device) if (ptr) cuMemFree(ptr);
    return rc;
}

int benchmarkAttentionBackward(CUfunction fn, const char* name, void** buffers,
                               size_t nbuf, const int64_t* dims, size_t ndim,
                               int warmup, int repetitions, float* latencyMs) {
    const bool hasLseCotangent = name &&
        std::strstr(name, "_cotangent_") != nullptr;
    if (!buffers || !dims) return 5;

    if (name && std::strstr(name, "_compact_m"))
        return invokeCompactAttentionBackward(fn,name,buffers,nbuf,dims,ndim,nullptr,false,warmup,repetitions,latencyMs);
    if ((ndim != 7 && ndim != 11) || !name || !latencyMs || warmup < 0 || repetitions <= 0)
        return 5;
    const bool hasSavedOutput = std::strstr(name, "_lse_output_") != nullptr;
    const bool hasSavedLse = std::strstr(name, "_lse_") != nullptr;
    const bool hasBiasGradient = std::strstr(name, "_bias_gradient_") != nullptr;
    if (hasLseCotangent && (!hasSavedOutput || !hasSavedLse)) return 5;
    if (nbuf < size_t(hasLseCotangent)) return 5;
    const size_t legacyBuffers = nbuf - size_t(hasLseCotangent);
    if (hasBiasGradient && (!hasSavedOutput || !hasSavedLse || legacyBuffers != 11)) return 5;
    if ((!hasSavedLse && legacyBuffers != 7 && legacyBuffers != 8) ||
        (hasSavedLse && !hasSavedOutput && legacyBuffers != 8 && legacyBuffers != 9) ||
        (hasSavedOutput && !hasBiasGradient && legacyBuffers != 9 && legacyBuffers != 10)) return 5;
    const bool hasBias = hasSavedOutput ? legacyBuffers >= 10 :
                         hasSavedLse ? legacyBuffers == 9 : legacyBuffers == 8;
    const size_t savedOutputIndex = 4;
    const size_t biasIndex = 4 + size_t(hasSavedOutput);
    const size_t lseIndex = biasIndex + size_t(hasBias);
    const size_t seedIndex = lseIndex + size_t(hasSavedLse);
    const size_t outputBase = seedIndex + size_t(hasLseCotangent);
    size_t BiasB=0, BiasH=0, BiasQ=0, BiasK=0;
    if (!attentionBiasExtents(dims, ndim, hasSavedOutput ? legacyBuffers >= 10 : legacyBuffers == 8 || legacyBuffers == 9,
                              BiasB, BiasH, BiasQ, BiasK) ||
        (ndim == 11 && !hasSavedOutput)) return 5;
    const long long B=dims[0], Hq=dims[1], Hkv=dims[2], Sq=dims[3];
    const long long Sk=dims[4], D=dims[5], Dv=dims[6];
    if (B<=0 || Hq<=0 || Hkv<=0 || Sq<=0 || Sk<=0 || D<=0 || Dv<=0 || Hq%Hkv)
        return 5;
    const bool narrow = std::strstr(name, "attention_backward_f16_") != nullptr ||
                        std::strstr(name, "attention_backward_bf16_") != nullptr;
    if (hasLseCotangent && narrow) return 5;
    const size_t elementBytes = narrow ? 2 : 4;
    auto bytes = [](std::initializer_list<size_t> values, size_t width, size_t& out) {
        out = width;
        for (size_t value : values) { if (value && out > SIZE_MAX / value) return false; out *= value; }
        return true;
    };
    size_t doBytes=0, qBytes=0, kBytes=0, vBytes=0, lseBytes=0, biasBytes=0;
    if (!bytes({(size_t)B,(size_t)Hq,(size_t)Sq,(size_t)Dv},elementBytes,doBytes) ||
        !bytes({(size_t)B,(size_t)Hq,(size_t)Sq,(size_t)D},elementBytes,qBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)D},elementBytes,kBytes) ||
        !bytes({(size_t)B,(size_t)Hkv,(size_t)Sk,(size_t)Dv},elementBytes,vBytes) ||
        (hasSavedLse && !bytes({(size_t)B,(size_t)Hq,(size_t)Sq},4,lseBytes)) ||
        (hasBias && !bytes({BiasB,BiasH,BiasQ,BiasK},4,biasBytes))) return 5;
    size_t sizes[12] = {doBytes,qBytes,kBytes,vBytes,0,0,0,0,0,0};
    if (hasSavedOutput) sizes[savedOutputIndex] = doBytes;
    if (hasBias) sizes[biasIndex] = biasBytes;
    if (hasSavedLse) sizes[lseIndex] = lseBytes;
    if (hasLseCotangent) sizes[seedIndex] = lseBytes;
    sizes[outputBase] = qBytes; sizes[outputBase+1] = kBytes; sizes[outputBase+2] = vBytes;
    if (hasBiasGradient) sizes[outputBase+3] = biasBytes;
    for (size_t i=0;i<nbuf;++i) if (!buffers[i]) return 5;
    CUdeviceptr device[12] = {}; CUevent start=nullptr, stop=nullptr; int rc=0;
    for (size_t i=0; i<nbuf; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc=3; break; }
    if (!rc) for (size_t i=0; i<outputBase; ++i)
        if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) { rc=3; break; }
    if (!rc) {
        long long args64[7]; for (int i=0;i<7;++i) args64[i]=dims[i];
        void* args[19] = {}; size_t arg=0;
        for (size_t i=0;i<nbuf;++i) args[arg++]=&device[i];
        for (int i=0;i<7;++i) args[arg++]=&args64[i];
        const __uint128_t wideElements = (__uint128_t)(qBytes/elementBytes) + kBytes/elementBytes + vBytes/elementBytes + (hasBiasGradient ? biasBytes/4 : 0);
    if (wideElements > (size_t)0x7fffffffU*128) return 5;
    const size_t elements = (size_t)wideElements;
        unsigned grid=(unsigned)((elements+127)/128);
        auto launch = [&]() { return cuLaunchKernel(fn, grid,1,1,128,1,1,0,0,args,0); };
        for (int i=0;i<warmup;++i) if (!cuOk(launch(), "cuLaunchKernel")) { rc=3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") || !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") || !cuOk(cuEventRecord(start,0), "cuEventRecord"))) rc=3;
        for (int i=0;!rc && i<repetitions;++i) if (!cuOk(launch(), "cuLaunchKernel")) rc=3;
        if (!rc && (!cuOk(cuEventRecord(stop,0), "cuEventRecord") || !cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc=3;
        float totalMs=0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs,start,stop), "cuEventElapsedTime")) rc=3;
        if (!rc) *latencyMs=totalMs/(float)repetitions;
    }
    // Preserve final timed gradients for independent numerical validation.
    // The stop event has completed, so D2H is outside the reported interval.
    if (!rc)
        for (size_t i = outputBase; i < nbuf; ++i)
            if (!cuOk(cuMemcpyDtoH(buffers[i], device[i], sizes[i]),
                      "cuMemcpyDtoH(attention backward benchmark)")) { rc = 3; break; }
    if (start) cuEventDestroy(start); if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr:device) if (ptr) cuMemFree(ptr);
    return rc;
}

int benchmarkFusedMatmul16(CUfunction fn, const char* name, void** buffers,
                           size_t nbuf, const int64_t* dims, size_t ndim,
                           int warmup, int repetitions, float* latencyMs) {
    if (ndim != 3 || !latencyMs || warmup < 0 || repetitions <= 0) return 5;
    const bool hasBias = std::strstr(name, "_b1_r") != nullptr;
    const bool hasResidual = std::strstr(name, "_r1") != nullptr;
    const size_t expected = 3 + (hasBias ? 1 : 0) + (hasResidual ? 1 : 0);
    if (nbuf != expected) return 5;
    const long long M = dims[0], N = dims[1], K = dims[2];
    if (M <= 0 || N <= 0 || K <= 0 || M >= (1LL << 31) ||
        N >= (1LL << 31) || K >= (1LL << 31)) return 5;
    const bool direct = std::strstr(name, "_tf32_") != nullptr ||
                        std::strstr(name, "_e4m3_") != nullptr ||
                        std::strstr(name, "_e5m2_") != nullptr;
    const size_t inputBytes = std::strstr(name, "_tf32_") ? 4 :
                              (direct ? 1 : 2);
    size_t sizes[5] = {(size_t)M * (size_t)K * inputBytes,
                       (size_t)K * (size_t)N * inputBytes, 0, 0, 0};
    size_t index = 2;
    if (hasBias) sizes[index++] = (size_t)N * 4;
    if (hasResidual) sizes[index++] = (size_t)M * (size_t)N * 4;
    sizes[index++] = (size_t)M * (size_t)N * 4;
    CUdeviceptr device[5] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (size_t i = 0; i < nbuf; ++i)
        if (!cuOk(cuMemAlloc(&device[i], sizes[i]), "cuMemAlloc")) { rc = 3; break; }
    const size_t outputIndex = nbuf - 1;
    if (!rc)
        for (size_t i = 0; i < outputIndex; ++i)
            if (!cuOk(cuMemcpyHtoD(device[i], buffers[i], sizes[i]), "cuMemcpyHtoD")) {
                rc = 3;
                break;
            }
    if (!rc) {
        long long MArg = M, NArg = N, KArg = K;
        void* args[8] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        args[arg++] = &MArg; args[arg++] = &NArg; args[arg++] = &KArg;
        auto launch = [&]() {
            return cuLaunchKernel(fn,
                                  (unsigned)((N + (direct ? 7 : 31)) / (direct ? 8 : 32)),
                                  (unsigned)((M + (direct ? 15 : 31)) / (direct ? 16 : 32)),
                                  1, direct ? 32 : 128, 1, 1,
                                  0, 0, args, 0);
        };
        for (int i = 0; i < warmup; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) { rc = 3; break; }
        if (!rc && (!cuOk(cuCtxSynchronize(), "cuCtxSynchronize") ||
                    !cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
                    !cuOk(cuEventRecord(start, 0), "cuEventRecord"))) rc = 3;
        for (int i = 0; !rc && i < repetitions; ++i)
            if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
        if (!rc && (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
                    !cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc = 3;
        float totalMs = 0.0f;
        if (!rc && !cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))
            rc = 3;
        if (!rc) *latencyMs = totalMs / (float)repetitions;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

int benchmarkPagedKV(CUfunction fn, void** buffers, size_t nbuf,
                     const int64_t* dims, size_t ndim, int warmup,
                     int repetitions, float* latencyMs) {
    if (nbuf!=3 || ndim!=7 || !latencyMs || warmup<0 || repetitions<=0) return 5;
    const long long P=dims[0],LP=dims[1],PS=dims[2],H=dims[3],D=dims[4];
    const long long startToken=dims[5],tokens=dims[6];
    if(P<=0||LP<=0||PS<=0||H<=0||D<=0||startToken<0||tokens<=0||
       startToken+tokens>LP*PS) return 5;
    size_t pages=(size_t)P*PS*H*D*4,table=(size_t)LP*4,output=(size_t)tokens*H*D*4;
    CUdeviceptr device[3]={}; int rc=0; CUevent start=nullptr,stop=nullptr;
    size_t sizes[3]={pages,table,output};
    for(int i=0;i<3;++i) if(!cuOk(cuMemAlloc(&device[i],sizes[i]), "cuMemAlloc")){rc=3;break;}
    if(!rc&&(!cuOk(cuMemcpyHtoD(device[0],buffers[0],pages), "cuMemcpyHtoD")||
             !cuOk(cuMemcpyHtoD(device[1],buffers[1],table), "cuMemcpyHtoD"))) rc=3;
    long long args64[7]; for(int i=0;i<7;++i) args64[i]=dims[i];
    void* args[]={&device[0],&device[1],&device[2],&args64[0],&args64[1],
                  &args64[2],&args64[3],&args64[4],&args64[5],&args64[6]};
    size_t count=(size_t)tokens*H*D; unsigned grid=(unsigned)((count+255)/256);
    for(int i=0;!rc&&i<warmup;++i)
        if(!cuOk(cuLaunchKernel(fn,grid,1,1,256,1,1,0,0,args,0), "cuLaunchKernel")) rc=3;
    if(!rc&&(!cuOk(cuCtxSynchronize(), "cuCtxSynchronize")||!cuOk(cuEventCreate(&start,0), "cuEventCreate")||
             !cuOk(cuEventCreate(&stop,0), "cuEventCreate"))) rc=3;
    if(!rc&&!cuOk(cuEventRecord(start,0), "cuEventRecord")) rc=3;
    for(int i=0;!rc&&i<repetitions;++i)
        if(!cuOk(cuLaunchKernel(fn,grid,1,1,256,1,1,0,0,args,0), "cuLaunchKernel")) rc=3;
    if(!rc&&(!cuOk(cuEventRecord(stop,0), "cuEventRecord")||!cuOk(cuEventSynchronize(stop), "cuEventSynchronize"))) rc=3;
    float total=0.0f;
    if(!rc&&(!cuOk(cuEventElapsedTime(&total,start,stop), "cuEventElapsedTime")||
             !cuOk(cuMemcpyDtoH(buffers[2],device[2],output), "cuMemcpyDtoH"))) rc=3;
    if(!rc)*latencyMs=total/(float)repetitions;
    if(start)cuEventDestroy(start); if(stop)cuEventDestroy(stop);
    for(CUdeviceptr ptr:device)if(ptr)cuMemFree(ptr);
    return rc;
}

int benchmarkMoe(CUfunction fn, const char* name, void** buffers, size_t nbuf,
                 const int64_t* dims, size_t ndim, int warmup,
                 int repetitions, float* latencyMs) {
    const bool dispatch = std::strncmp(name,kTileMoEDispatch,std::strlen(kTileMoEDispatch)) == 0;
    const bool combine = std::strncmp(name,kTileMoECombine,std::strlen(kTileMoECombine)) == 0;
    const bool grouped = std::strncmp(name,kTileGroupedGemm,std::strlen(kTileGroupedGemm)) == 0;
    const size_t elementBytes = (std::strstr(name,"_f16") ||
                                 std::strstr(name,"_bf16")) ? 2 : 4;
    if (!latencyMs || warmup < 0 || repetitions <= 0 ||
        (!dispatch && !combine && !grouped) ||
        (grouped ? (nbuf != 4 || ndim != 4)
                 : (nbuf != (dispatch ? 3u : 4u) || ndim != 3))) return 5;
    for (size_t i=0;i<ndim;++i)
        if (dims[i] <= 0 || dims[i] >= (1LL << 31)) return 5;
    size_t sizes[4]={}; unsigned threads=256,grid=0;
    if (dispatch) {
        const size_t T=dims[0],S=dims[1],H=dims[2];
        if(T>SIZE_MAX/H/elementBytes||S>SIZE_MAX/H/elementBytes)return 5;
        sizes[0]=T*H*elementBytes;sizes[1]=S*4;sizes[2]=S*H*elementBytes;
        grid=(unsigned)((S*H+threads-1)/threads);
    } else if (combine) {
        const size_t T=dims[0],S=dims[1],H=dims[2];
        if(T>SIZE_MAX/H/elementBytes||S>SIZE_MAX/H/elementBytes)return 5;
        sizes[0]=S*H*elementBytes;sizes[1]=S*4;sizes[2]=S*4;sizes[3]=T*H*elementBytes;
        grid=(unsigned)((T*H+threads-1)/threads);
    } else {
        const size_t T=dims[0],K=dims[1],N=dims[2],E=dims[3];
        if(T>SIZE_MAX/K/elementBytes||E>SIZE_MAX/K||
           E*K>SIZE_MAX/N/elementBytes||T>SIZE_MAX/N/elementBytes||E==SIZE_MAX)return 5;
        sizes[0]=T*K*elementBytes;sizes[1]=E*K*N*elementBytes;
        sizes[2]=(E+1)*4;sizes[3]=T*N*elementBytes;
        grid=(unsigned)((T*N+threads-1)/threads);
    }
    CUdeviceptr device[4]={}; CUevent start=nullptr,stop=nullptr; int rc=0;
    for(size_t i=0;i<nbuf;++i)
        if(!cuOk(cuMemAlloc(&device[i],sizes[i]), "cuMemAlloc")){rc=3;break;}
    const size_t outputIndex=nbuf-1;
    for(size_t i=0;!rc&&i<outputIndex;++i)
        if(!cuOk(cuMemcpyHtoD(device[i],buffers[i],sizes[i]), "cuMemcpyHtoD"))rc=3;
    long long args64[4]={};for(size_t i=0;i<ndim;++i)args64[i]=dims[i];
    void* args[8]={};size_t arg=0;
    for(size_t i=0;i<nbuf;++i)args[arg++]=&device[i];
    for(size_t i=0;i<ndim;++i)args[arg++]=&args64[i];
    for(int i=0;!rc&&i<warmup;++i)
        if(!cuOk(cuLaunchKernel(fn,grid,1,1,threads,1,1,0,0,args,0), "cuLaunchKernel"))rc=3;
    if(!rc&&(!cuOk(cuCtxSynchronize(), "cuCtxSynchronize")||!cuOk(cuEventCreate(&start,0), "cuEventCreate")||
             !cuOk(cuEventCreate(&stop,0), "cuEventCreate")))rc=3;
    if(!rc&&!cuOk(cuEventRecord(start,0), "cuEventRecord"))rc=3;
    for(int i=0;!rc&&i<repetitions;++i)
        if(!cuOk(cuLaunchKernel(fn,grid,1,1,threads,1,1,0,0,args,0), "cuLaunchKernel"))rc=3;
    if(!rc&&(!cuOk(cuEventRecord(stop,0), "cuEventRecord")||!cuOk(cuEventSynchronize(stop), "cuEventSynchronize")))rc=3;
    float total=0.0f;
    if(!rc&&(!cuOk(cuEventElapsedTime(&total,start,stop), "cuEventElapsedTime")||
             !cuOk(cuMemcpyDtoH(buffers[outputIndex],device[outputIndex],sizes[outputIndex]), "cuMemcpyDtoH")))rc=3;
    if(!rc)*latencyMs=total/(float)repetitions;
    if(start)cuEventDestroy(start);if(stop)cuEventDestroy(stop);
    for(CUdeviceptr ptr:device)if(ptr)cuMemFree(ptr);
    return rc;
}

struct TrainingLayout {
    size_t sizes[16] = {};
    bool outputs[16] = {};
    unsigned grid = 0;
};

bool checkedBytes(long long count, size_t elementBytes, size_t& result) {
    if (count <= 0 || static_cast<unsigned long long>(count) >
                          SIZE_MAX / elementBytes)
        return false;
    result = static_cast<size_t>(count) * elementBytes;
    return true;
}

size_t trainingStorageBytes(const char* name) {
    if (std::strstr(name, "_bf16") || std::strstr(name, "_f16"))
        return sizeof(unsigned short);
    return sizeof(float);
}

bool trainingLayout(const char* name, size_t nbuf, const int64_t* dims,
                    size_t ndim, TrainingLayout& layout) {
    if (std::strncmp(name, kTrainingPrefix, std::strlen(kTrainingPrefix)) != 0)
        return false;
    long long work = 0;
    bool oneBlockPerWork = false;
    if (std::strncmp(name, "tessera_cuda_training_norm_", 27) == 0) {
        if (nbuf != 6 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[0] > LLONG_MAX / dims[1])
            return false;
        const long long rows = dims[0], columns = dims[1];
        size_t matrixBytes = 0, vectorBytes = 0;
        const size_t storageBytes = trainingStorageBytes(name);
        if (!checkedBytes(rows * columns, storageBytes, matrixBytes) ||
            !checkedBytes(columns, storageBytes, vectorBytes))
            return false;
        layout.sizes[0] = matrixBytes;
        layout.sizes[1] = vectorBytes;
        layout.sizes[2] = matrixBytes;
        layout.sizes[3] = matrixBytes;
        if (!checkedBytes(columns, sizeof(float), layout.sizes[4]) ||
            !checkedBytes(columns, sizeof(float), layout.sizes[5]))
            return false;
        layout.outputs[3] = layout.outputs[4] = layout.outputs[5] = true;
        work = rows > columns ? rows : columns;
    } else if (std::strncmp(name, "tessera_cuda_training_loss_", 27) == 0) {
        if (nbuf != 5 || ndim != 1) return false;
        size_t bytes = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), bytes))
            return false;
        for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
        if (std::strstr(name, "_sum") || std::strstr(name, "_mean"))
            layout.sizes[2] = trainingStorageBytes(name);
        layout.outputs[3] = layout.outputs[4] = true;
        work = dims[0];
    } else if (std::strncmp(name, "tessera_cuda_training_class_", 28) == 0) {
        if (nbuf != 4 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[0] > LLONG_MAX / dims[1])
            return false;
        size_t matrixBytes = 0, rowBytes = 0, labelBytes = 0;
        const size_t storageBytes = trainingStorageBytes(name);
        if (!checkedBytes(dims[0] * dims[1], storageBytes, matrixBytes) ||
            !checkedBytes(dims[0], storageBytes, rowBytes) ||
            !checkedBytes(dims[0], sizeof(int64_t), labelBytes))
            return false;
        layout.sizes[0] = matrixBytes;
        layout.sizes[1] = labelBytes;
        layout.sizes[2] = rowBytes;
        if (std::strstr(name, "_sum_") || std::strstr(name, "_mean_"))
            layout.sizes[2] = storageBytes;
        layout.sizes[3] = matrixBytes;
        layout.outputs[3] = true;
        work = dims[0];
    } else if (std::strncmp(
                   name, "tessera_cuda_training_broadcast_reduce_", 39) == 0) {
        if (nbuf != 2 || ndim != 2) return false;
        if (!checkedBytes(
                dims[0], trainingStorageBytes(name), layout.sizes[0]) ||
            !checkedBytes(
                dims[1], trainingStorageBytes(name), layout.sizes[1]))
            return false;
        layout.outputs[1] = true;
        work = dims[1];
    } else if (std::strncmp(
                   name, "tessera_cuda_training_optvjp_",
                   std::strlen("tessera_cuda_training_optvjp_")) == 0) {
        if (ndim != 1) return false;
        size_t bytes = 0;
        if (!checkedBytes(dims[0], sizeof(float), bytes)) return false;
        if (std::strstr(name, "optvjp_sgd_")) {
            if (nbuf != 5) return false;
            for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
            layout.outputs[3] = layout.outputs[4] = true;
        } else if (std::strstr(name, "optvjp_momentum_") ||
                   std::strstr(name, "optvjp_nesterov_")) {
            if (nbuf != 8) return false;
            for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
            layout.outputs[5] = layout.outputs[6] = layout.outputs[7] = true;
        } else if (std::strstr(name, "optvjp_adam_") ||
                   std::strstr(name, "optvjp_adamw_")) {
            if (nbuf != 11) return false;
            for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
            for (size_t i = 7; i < 11; ++i) layout.outputs[i] = true;
        } else {
            return false;
        }
        work = dims[0];
    } else if (std::strncmp(
                   name, "tessera_cuda_training_adafactorvjp_",
                   std::strlen("tessera_cuda_training_adafactorvjp_")) == 0) {
        if (std::strstr(name, "adafactorvjp_full_")) {
            if (nbuf != 7 || ndim != 1) return false;
            size_t bytes = 0;
            if (!checkedBytes(dims[0], sizeof(float), bytes)) return false;
            for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
            layout.outputs[4] = layout.outputs[5] = layout.outputs[6] = true;
            work = dims[0];
        } else if (std::strstr(name, "adafactorvjp_factored_")) {
            if (nbuf != 9 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
                dims[0] > LLONG_MAX / dims[1]) return false;
            size_t matrix = 0, rows = 0, columns = 0;
            if (!checkedBytes(dims[0] * dims[1], sizeof(float), matrix) ||
                !checkedBytes(dims[0], sizeof(float), rows) ||
                !checkedBytes(dims[1], sizeof(float), columns)) return false;
            layout.sizes[0] = layout.sizes[1] = layout.sizes[4] =
                layout.sizes[5] = layout.sizes[6] = matrix;
            layout.sizes[2] = layout.sizes[7] = rows;
            layout.sizes[3] = layout.sizes[8] = columns;
            for (size_t i = 5; i < 9; ++i) layout.outputs[i] = true;
            work = 1;
        } else {
            return false;
        }
    } else if (std::strncmp(name, "tessera_cuda_training_optimizer_sgd_", 36) == 0) {
        if (nbuf != 3 || ndim != 1) return false;
        size_t bytes = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), bytes))
            return false;
        for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = bytes;
        layout.outputs[2] = true;
        work = dims[0];
    } else if (std::strncmp(name, "tessera_cuda_training_optimizer_momentum_", 41) == 0 ||
               std::strncmp(name, "tessera_cuda_training_optimizer_nesterov_", 41) == 0) {
        if (nbuf != 5 || ndim != 1) return false;
        size_t storage = 0, state = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), storage) ||
            !checkedBytes(dims[0], sizeof(float), state))
            return false;
        layout.sizes[0] = layout.sizes[1] = layout.sizes[3] = storage;
        layout.sizes[2] = layout.sizes[4] = state;
        layout.outputs[3] = layout.outputs[4] = true;
        work = dims[0];
    } else if (std::strncmp(name, "tessera_cuda_training_optimizer_adam_", 37) == 0 ||
               std::strncmp(name, "tessera_cuda_training_optimizer_adamw_", 38) == 0) {
        if (nbuf != 7 || ndim != 1) return false;
        size_t storage = 0, state = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), storage) ||
            !checkedBytes(dims[0], sizeof(float), state))
            return false;
        layout.sizes[0] = layout.sizes[1] = layout.sizes[4] = storage;
        layout.sizes[2] = layout.sizes[3] =
            layout.sizes[5] = layout.sizes[6] = state;
        layout.outputs[4] = layout.outputs[5] = layout.outputs[6] = true;
        work = dims[0];
    } else if (std::strncmp(
                   name, "tessera_cuda_training_lion_backward_", 36) == 0) {
        // Lion's stop-sign VJP retains p/g/m for operation ownership, carries
        // two output cotangents, and returns f32 dp/dg/dm.
        if (nbuf != 8 || ndim != 1) return false;
        size_t storage = 0, state = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), storage) ||
            !checkedBytes(dims[0], sizeof(float), state))
            return false;
        layout.sizes[0] = layout.sizes[1] = storage;
        for (size_t i = 2; i < nbuf; ++i) layout.sizes[i] = state;
        layout.outputs[5] = layout.outputs[6] = layout.outputs[7] = true;
        work = dims[0];
    } else if (std::strncmp(
                   name, "tessera_cuda_training_deltanet_backward_", 40) == 0) {
        // Versioned four-stage ABI: Q/K, V/gate/dO, beta/decay, and all VJPs.
        if (nbuf != 13 || ndim != 10 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[2] <= 0 || dims[3] <= 0 || dims[4] <= 0 ||
            dims[5] < 0 || dims[5] > 1 || dims[6] < 0 || dims[6] > 1 ||
            dims[7] < 0 || dims[7] > 1 || dims[8] < 0 || dims[8] > 1 ||
            dims[9] < 0 || dims[9] > 1 ||
            dims[0] > LLONG_MAX / dims[1] ||
            dims[0] * dims[1] > LLONG_MAX / dims[2]) return false;
        const long long bh = dims[0] * dims[1];
        const long long bhs = bh * dims[2];
        size_t qBytes = 0, vBytes = 0, scalarBytes = 0;
        if (!checkedBytes(bhs * dims[3], sizeof(float), qBytes) ||
            !checkedBytes(bhs * dims[4], sizeof(float), vBytes) ||
            !checkedBytes(bhs, sizeof(float), scalarBytes)) return false;
        layout.sizes[0] = layout.sizes[1] = layout.sizes[7] = layout.sizes[8] = qBytes;
        layout.sizes[2] = layout.sizes[3] = layout.sizes[6] = layout.sizes[9] = layout.sizes[10] = vBytes;
        layout.sizes[4] = layout.sizes[5] = layout.sizes[11] = layout.sizes[12] = scalarBytes;
        for (size_t i = 7; i < nbuf; ++i) layout.outputs[i] = true;
        work = bh;
        // The recurrence kernel uses only thread zero and maps blockIdx.x to
        // one (batch, head) trajectory.  Do not apply the elementwise /128
        // grid rule here or all but the first 128 trajectories are skipped.
        oneBlockPerWork = true;
    } else if (std::strncmp(name, "tessera_cuda_training_fused_", 28) == 0) {
        if (ndim != 1 || (nbuf != 6 && nbuf != 10)) return false;
        size_t storage = 0, state = 0;
        if (!checkedBytes(dims[0], trainingStorageBytes(name), storage) ||
            !checkedBytes(dims[0], sizeof(float), state))
            return false;
        for (size_t i = 0; i < nbuf; ++i) layout.sizes[i] = storage;
        if (std::strstr(name, "_sum_") || std::strstr(name, "_mean_"))
            layout.sizes[2] = trainingStorageBytes(name);
        if (nbuf == 6) {
            layout.outputs[4] = layout.outputs[5] = true;
        } else {
            layout.sizes[4] = layout.sizes[5] =
                layout.sizes[7] = layout.sizes[8] = state;
            layout.outputs[6] = layout.outputs[7] =
                layout.outputs[8] = layout.outputs[9] = true;
        }
        work = dims[0];
    } else {
        return false;
    }
    const unsigned long long blocks = oneBlockPerWork
        ? static_cast<unsigned long long>(work)
        : (static_cast<unsigned long long>(work) + 127ULL) / 128ULL;
    if (blocks == 0 || blocks > UINT_MAX) return false;
    layout.grid = static_cast<unsigned>(blocks);
    return true;
}

int runTraining(CUfunction fn, const char* name, void** buffers, size_t nbuf,
                const int64_t* dims, size_t ndim, int warmup,
                int repetitions, float* latencyMs) {
    if (!buffers || !dims || nbuf > 16 || ndim > 10 || warmup < 0 ||
        repetitions <= 0)
        return 5;
    TrainingLayout layout;
    if (!trainingLayout(name, nbuf, dims, ndim, layout)) return 5;
    CUdeviceptr device[16] = {};
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    for (size_t i = 0; i < nbuf; ++i) {
        if (!buffers[i]) {
            noteFailure("training launch", ("host buffer " + std::to_string(i) + " is null").c_str());
            rc = 3;
            break;
        }
        if (!cuOk(cuMemAlloc(&device[i], layout.sizes[i]), "cuMemAlloc")) {
            g_last_error += " (training buffer " + std::to_string(i) + ", " +
                            std::to_string(layout.sizes[i]) + " bytes)";
            rc = 3;
            break;
        }
    }
    for (size_t i = 0; !rc && i < nbuf; ++i) {
        if (!layout.outputs[i] &&
            !cuOk(cuMemcpyHtoD(device[i], buffers[i], layout.sizes[i]), "cuMemcpyHtoD"))
            rc = 3;
    }
    long long args64[10] = {};
    void* args[26] = {};
    size_t arg = 0;
    for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
    for (size_t i = 0; i < ndim; ++i) {
        args64[i] = dims[i];
        args[arg++] = &args64[i];
    }
    auto launch = [&]() {
        return cuLaunchKernel(fn, layout.grid, 1, 1, 128, 1, 1, 0, 0, args, 0);
    };
    for (int i = 0; !rc && i < warmup; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventRecord(start, 0), "cuEventRecord")))
        rc = 3;
    for (int i = 0; !rc && i < repetitions; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
         !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")))
        rc = 3;
    if (!rc && !latencyMs && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs) {
        float totalMs = 0.0f;
        if (!cuOk(cuEventElapsedTime(&totalMs, start, stop), "cuEventElapsedTime"))
            rc = 3;
        else
            *latencyMs = totalMs / static_cast<float>(repetitions);
    }
    for (size_t i = 0; !rc && i < nbuf; ++i) {
        if (layout.outputs[i] &&
            !cuOk(cuMemcpyDtoH(buffers[i], device[i], layout.sizes[i]), "cuMemcpyDtoH"))
            rc = 3;
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    for (CUdeviceptr ptr : device)
        if (ptr) cuMemFree(ptr);
    return rc;
}

size_t align16(size_t value) {
    return (value + 15u) & ~size_t(15u);
}

int runDynamicSharedProbe(CUfunction fn, void** buffers, size_t nbuf,
                          const int64_t* dims, size_t ndim,
                          size_t dynamicSharedBytes, int warmup,
                          int repetitions, float* latencyMs) {
    if (!buffers || !buffers[0] || !dims || nbuf != 1 || ndim != 3 ||
        dims[0] <= 0 || dims[1] <= 0 || (dims[2] != 0 && dims[2] != 1) ||
        dynamicSharedBytes > UINT_MAX || warmup < 0 || repetitions <= 0)
        return 5;
    const auto thenBytes = static_cast<unsigned long long>(dims[0]);
    const auto elseBytes = static_cast<unsigned long long>(dims[1]);
    if (thenBytes > SIZE_MAX - 15u || elseBytes > SIZE_MAX - 15u)
        return 5;
    const size_t required = align16(static_cast<size_t>(
        thenBytes > elseBytes ? thenBytes : elseBytes));
    if (dynamicSharedBytes != required) return 5;
    CUdeviceptr output = 0;
    CUevent start = nullptr, stop = nullptr;
    int rc = cuOk(cuMemAlloc(&output, 2 * sizeof(float)), "cuMemAlloc") ? 0 : 3;
    long long args64[3] = {dims[0], dims[1], dims[2]};
    void* args[] = {&output, &args64[0], &args64[1], &args64[2]};
    auto launch = [&]() {
        return cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1,
                              static_cast<unsigned>(dynamicSharedBytes),
                              0, args, 0);
    };
    for (int i = 0; !rc && i < warmup; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventRecord(start, 0), "cuEventRecord")))
        rc = 3;
    for (int i = 0; !rc && i < repetitions; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
         !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")))
        rc = 3;
    if (!rc && !latencyMs && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs) {
        float total = 0.0f;
        if (!cuOk(cuEventElapsedTime(&total, start, stop), "cuEventElapsedTime"))
            rc = 3;
        else
            *latencyMs = total / static_cast<float>(repetitions);
    }
    if (!rc && !cuOk(cuMemcpyDtoH(buffers[0], output, 2 * sizeof(float)), "cuMemcpyDtoH"))
        rc = 3;
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    if (output) cuMemFree(output);
    return rc;
}

int runDynamicSharedExpressionProbe(
    CUfunction fn, void** buffers, size_t nbuf, const int64_t* dims,
    size_t ndim, size_t dynamicSharedBytes, int warmup, int repetitions,
    float* latencyMs) {
    if (!buffers || !buffers[0] || !dims || nbuf != 1 || ndim != 5 ||
        dims[0] < 0 || dims[1] < 0 || dims[2] < 0 || dims[3] <= 0 ||
        (dims[4] != 0 && dims[4] != 1) ||
        dynamicSharedBytes > UINT_MAX || warmup < 0 || repetitions <= 0)
        return 5;
    const auto base = static_cast<unsigned long long>(dims[0]);
    const auto factor = static_cast<unsigned long long>(dims[1]);
    const auto bias = static_cast<unsigned long long>(dims[2]);
    const auto fallback = static_cast<unsigned long long>(dims[3]);
    if (base > SIZE_MAX || factor > SIZE_MAX || bias > SIZE_MAX ||
        fallback > SIZE_MAX - 15u)
        return 5;
    if (factor && base > (SIZE_MAX - bias) / factor)
        return 5;
    const size_t computed =
        static_cast<size_t>(base * factor + bias);
    if (computed < 2 || computed > SIZE_MAX - 15u)
        return 5;
    const size_t required = align16(
        computed > fallback ? computed : static_cast<size_t>(fallback));
    if (dynamicSharedBytes != required)
        return 5;

    CUdeviceptr output = 0;
    CUevent start = nullptr, stop = nullptr;
    int rc = cuOk(cuMemAlloc(&output, 2 * sizeof(float)), "cuMemAlloc") ? 0 : 3;
    long long args64[5] = {
        dims[0], dims[1], dims[2], dims[3], dims[4]};
    void* args[] = {
        &output, &args64[0], &args64[1], &args64[2], &args64[3],
        &args64[4]};
    auto launch = [&]() {
        return cuLaunchKernel(
            fn, 1, 1, 1, 1, 1, 1,
            static_cast<unsigned>(dynamicSharedBytes), 0, args, 0);
    };
    for (int i = 0; !rc && i < warmup; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
         !cuOk(cuEventRecord(start, 0), "cuEventRecord")))
        rc = 3;
    for (int i = 0; !rc && i < repetitions; ++i)
        if (!cuOk(launch(), "cuLaunchKernel")) rc = 3;
    if (!rc && latencyMs &&
        (!cuOk(cuEventRecord(stop, 0), "cuEventRecord") ||
         !cuOk(cuEventSynchronize(stop), "cuEventSynchronize")))
        rc = 3;
    if (!rc && !latencyMs && !cuOk(cuCtxSynchronize(), "cuCtxSynchronize")) rc = 3;
    if (!rc && latencyMs) {
        float total = 0.0f;
        if (!cuOk(cuEventElapsedTime(&total, start, stop), "cuEventElapsedTime"))
            rc = 3;
        else
            *latencyMs = total / static_cast<float>(repetitions);
    }
    if (!rc &&
        !cuOk(cuMemcpyDtoH(buffers[0], output, 2 * sizeof(float)), "cuMemcpyDtoH"))
        rc = 3;
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    if (output) cuMemFree(output);
    return rc;
}

// Shared launch body behind both the direct C-ABI and the tsrGpuLauncherFn.
int invokeImpl(const char* kernel_name, void** buffers, size_t nbuf,
               const int64_t* dims, size_t ndim,
               size_t dynamicSharedBytes = 0) {
    g_last_error.clear();
    if (!kernel_name || !buffers || !dims) return 5;
    if (!ensureContext()) return 2;
    std::lock_guard<std::mutex> lock(g_mu);
    CUfunction fn = getFunctionLocked(kernel_name);
    if (fn == nullptr)
        return g_ptx.count(kernel_name) ? 3 : 4;   // JIT failure vs no PTX
    if (std::strcmp(kernel_name, kMmaEntry) == 0)
        return invokeMma(fn, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kNvfp4Emitted) == 0)
        return invokeNvfp4Emitted(fn, buffers, nbuf, ndim);
    if (std::strcmp(kernel_name, kGemmBf16) == 0 ||
        std::strcmp(kernel_name, kGemmF16) == 0)
        // ragged=true: these two entries are the general mma.sync GEMM, whose
        // kernel now predicates its own boundaries -- M/N by clamping the load
        // and suppressing the store, K by a predicated remainder slab. The
        // `ragged` parameter has existed since this function was written and
        // no caller had ever passed it true, so the M%16/N%8/K%16 guard below
        // rejected every unaligned shape with rc=5 and dispatch fell to the
        // reference.
        //
        // Correction (review on #675): an earlier version of this comment said
        // "the Tile-direct and scheduled kernels are still aligned-only". They
        // never were -- every one of them passes `ragged=true` below, having
        // masked its boundaries in NVIDIALowering.cpp since it was written.
        // What IS specific to these two entries is `requiresEvenK`.
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               /*tileM=*/16, /*tileN=*/8, /*threads=*/32,
                               /*ragged=*/true, /*columnMajorGrid=*/false,
                               /*dimensions64=*/false, /*elementBytes=*/2,
                               /*outputBytes=*/4, /*requiresEvenK=*/true);
    if (std::strcmp(kernel_name, kTileDirectF16) == 0 ||
        std::strcmp(kernel_name, kTileDirectBf16) == 0)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               16, 8, 32, true, true, true);
    if (std::strcmp(kernel_name, kTileDirectTf32) == 0)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               16, 8, 32, true, true, true, 4);
    if (std::strcmp(kernel_name, kTileDirectF64) == 0)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               8, 8, 32, true, true, true, 8, 8);
    if (std::strcmp(kernel_name, kTileDirectE4m3) == 0 ||
        std::strcmp(kernel_name, kTileDirectE5m2) == 0 ||
        std::strcmp(kernel_name, kTileDirectS8) == 0)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               16, 8, 32, true, true, true, 1);
    if ((std::strncmp(kernel_name, kTileSharedF16,
                      std::strlen(kTileSharedF16)) == 0 ||
         std::strncmp(kernel_name, kTileSharedBf16,
                      std::strlen(kTileSharedBf16)) == 0) &&
        std::strstr(kernel_name, "_outf16") != nullptr)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               32, 32, 128, true, true, true, 2, 2);
    if (std::strcmp(kernel_name, kTileSharedF16) == 0 ||
        std::strcmp(kernel_name, kTileSharedBf16) == 0)
        return invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                               32, 32, 128, true, true, true);
    if (isScaledFp8RhsMatmul(kernel_name))
        return invokeScaledFp8RhsMatmul(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kScheduledSm120MatmulPrefix,
                     std::strlen(kScheduledSm120MatmulPrefix)) == 0) {
        if (std::strstr(kernel_name, "_fused_") != nullptr)
            return invokeFusedMatmul16(fn, kernel_name, buffers, nbuf, dims, ndim);
        const size_t outputBytes =
            std::strstr(kernel_name, "_outf16") != nullptr ? 2 : 4;
        return std::strstr(kernel_name, "_macro_kernel") != nullptr
            ? invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                              32, 32, 128, true, true, true, 2, outputBytes)
            : invokeMmaGemm16(fn, buffers, nbuf, dims, ndim,
                              16, 8, 32, true, true, true, 2, outputBytes, false,
                              std::strstr(kernel_name, "_row_rhs_kernel") != nullptr);
    }
    if (std::strncmp(kernel_name, "tessera_tile_matmul_fused_", 26) == 0)
        return invokeFusedMatmul16(fn, kernel_name, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kTileNvfp4Batched) == 0)
        return invokeNvfp4(fn, buffers, nbuf, dims, ndim, true);
    if (std::strcmp(kernel_name, kTileNvfp4) == 0 ||
        std::strcmp(kernel_name, kNvfp4GemmEmitted) == 0)
        return invokeNvfp4(fn, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kTileInt4) == 0)
        return invokeInt4(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTileCudaIntrinsic,
                     std::strlen(kTileCudaIntrinsic)) == 0)
        return invokeCudaIntrinsic(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTilePackedDecode,
                     std::strlen(kTilePackedDecode)) == 0)
        return invokePackedDecode(fn, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kTileMxE2m3) == 0 ||
        std::strcmp(kernel_name, kTileMxE3m2) == 0)
        return invokeMx(fn, buffers, nbuf, dims, ndim, false);
    if (std::strcmp(kernel_name, kTileMxFp4) == 0)
        return invokeMx(fn, buffers, nbuf, dims, ndim, true);
    if (size_t width = softmaxElementBytes(kernel_name))
        return invokeSoftmax(fn, buffers, nbuf, dims, ndim, width,
            std::strstr(kernel_name, "_cooperative_128") != nullptr);
    if (std::strncmp(kernel_name, kTileReducePrefix,
                     std::strlen(kTileReducePrefix)) == 0) {
        const bool narrow = std::strstr(kernel_name, "_f16_") != nullptr ||
                            std::strstr(kernel_name, "_bf16_") != nullptr;
        return invokeReduce(
            fn, buffers, nbuf, dims, ndim, narrow ? 2 : 4,
            std::strstr(kernel_name, "_cooperative_128") != nullptr);
    }
    if (isScaledFp8Norm(kernel_name))
        return invokeScaledNorm(fn, kernel_name, buffers, nbuf, dims, ndim);
    if (isTileActivation(kernel_name) ||
        std::strncmp(kernel_name, kTileNormPrefix,
                     std::strlen(kTileNormPrefix)) == 0) {
        const bool narrow = std::strstr(kernel_name, "_f16_") != nullptr ||
                            std::strstr(kernel_name, "_bf16_") != nullptr;
        return invokeSoftmax(fn, buffers, nbuf, dims, ndim, narrow ? 2 : 4,
            std::strstr(kernel_name, "_cooperative_128_") != nullptr,
            isTileActivation(kernel_name) && std::strstr(kernel_name, "_flat_128_"));
    }
    if (std::strncmp(kernel_name, kTileAttentionBackwardPrefix,
                     std::strlen(kTileAttentionBackwardPrefix)) == 0)
        return invokeAttentionBackward(fn, kernel_name, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTileAttentionPrefix,
                     std::strlen(kTileAttentionPrefix)) == 0)
        return invokeAttention(fn, kernel_name, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kTilePagedKV) == 0)
        return invokePagedKV(fn, buffers, nbuf, dims, ndim);
    if (std::strcmp(kernel_name, kTilePagedKVWrite) == 0)
        return invokePagedKVWrite(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTileArgReducePrefix,
                     std::strlen(kTileArgReducePrefix)) == 0)
        return invokeArgReduce(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTileEmbeddingGatherPrefix,
                     std::strlen(kTileEmbeddingGatherPrefix)) == 0)
        return invokeEmbeddingGather(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kNvfp4ExpandPrefix,
                     std::strlen(kNvfp4ExpandPrefix)) == 0)
        return invokeNvfp4Expand(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTilePagedAttentionPrefix,
                     std::strlen(kTilePagedAttentionPrefix)) == 0)
        return invokePagedAttention(fn, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name,kTileMoEDispatch,std::strlen(kTileMoEDispatch)) == 0 ||
        std::strncmp(kernel_name,kTileMoECombine,std::strlen(kTileMoECombine)) == 0 ||
        std::strncmp(kernel_name,kTileGroupedGemm,std::strlen(kTileGroupedGemm)) == 0)
        return invokeMoe(fn, kernel_name, buffers, nbuf, dims, ndim);
    if (std::strncmp(kernel_name, kTrainingPrefix,
                     std::strlen(kTrainingPrefix)) == 0)
        return runTraining(fn, kernel_name, buffers, nbuf, dims, ndim,
                           0, 1, nullptr);
    if (std::strncmp(kernel_name, kDynamicSharedPrefix,
                     std::strlen(kDynamicSharedPrefix)) == 0) {
        if (std::strstr(kernel_name, "_local_expr_"))
            return runDynamicSharedExpressionProbe(
                fn, buffers, nbuf, dims, ndim, dynamicSharedBytes,
                0, 1, nullptr);
        return runDynamicSharedProbe(fn, buffers, nbuf, dims, ndim,
                                     dynamicSharedBytes, 0, 1, nullptr);
    }
    return 5;                                        // unknown kernel ABI
}


// Resident package launch seam for the bounded RMSNorm -> scheduled matmul edge.
// Unlike invokeImpl this accepts CUDA device addresses, performs no allocation
// or copies, and queues both kernels on the caller-owned stream.
int invokeResident(const char* name, void** buffers, size_t nbuf,
                  const int64_t* dims, size_t ndim, void* stream) {
    if (!name || !buffers || !dims || !stream || !ensureContext()) return 5;
    std::lock_guard<std::mutex> lock(g_mu);
    CUfunction fn = getFunctionLocked(name);
    if (!fn) return g_ptx.count(name) ? 3 : 4;
    if (isScaledFp8Norm(name)) {
        if (nbuf != 3 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[0] >= (1LL << 31) || dims[1] >= (1LL << 31) ||
            dims[0] > (1LL << 31) / dims[1]) return 5;
        CUdeviceptr x = reinterpret_cast<CUdeviceptr>(buffers[0]);
        CUdeviceptr scale = reinterpret_cast<CUdeviceptr>(buffers[1]);
        CUdeviceptr codes = reinterpret_cast<CUdeviceptr>(buffers[2]);
        long long rows = dims[0], columns = dims[1];
        void* args[] = {&x, &scale, &codes, &rows, &columns};
        const unsigned grid = static_cast<unsigned>(
            std::strstr(name, "_cooperative_128_") != nullptr ? rows : (rows + 127) / 128);
        return cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0,
                                   static_cast<CUstream>(stream), args, 0),
                    "cuLaunchKernel(resident scaled fp8 norm)") ? 0 : 3;
    }
    if (isTileActivation(name) ||
        std::strncmp(name, kTileNormPrefix, std::strlen(kTileNormPrefix)) == 0) {
        if (nbuf != 2 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[0] >= (1LL << 31) || dims[1] >= (1LL << 31) ||
            dims[0] > (1LL << 31) / dims[1]) return 5;
        CUdeviceptr x = reinterpret_cast<CUdeviceptr>(buffers[0]);
        CUdeviceptr y = reinterpret_cast<CUdeviceptr>(buffers[1]);
        long long rows = dims[0], columns = dims[1];
        void* args[] = {&x, &y, &rows, &columns};
        const bool flat = isTileActivation(name) && std::strstr(name, "_flat_128_");
        const unsigned grid = static_cast<unsigned>(std::strstr(name, "_cooperative_128_") != nullptr ? rows : ((flat ? rows * columns : rows) + 127) / 128);
        return cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0,
                                   static_cast<CUstream>(stream), args, 0),
                    "cuLaunchKernel(resident rmsnorm)") ? 0 : 3;
    }
    if (softmaxElementBytes(name)) {
        if (nbuf != 2 || ndim != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            dims[0] >= (1LL << 31) || dims[1] >= (1LL << 31) ||
            dims[0] > (1LL << 31) / dims[1]) return 5;
        CUdeviceptr x = reinterpret_cast<CUdeviceptr>(buffers[0]);
        CUdeviceptr y = reinterpret_cast<CUdeviceptr>(buffers[1]);
        long long rows = dims[0], columns = dims[1];
        void* args[] = {&x, &y, &rows, &columns};
        const unsigned grid = static_cast<unsigned>(std::strstr(name, "_cooperative_128") ? rows : (rows + 127) / 128);
        return cuOk(cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0,
                                   static_cast<CUstream>(stream), args, 0),
                    "cuLaunchKernel(resident softmax)") ? 0 : 3;
    }
    if (isScaledFp8RhsMatmul(name)) {
        if (nbuf != 4 || !scaledFp8RhsExtents(dims, ndim)) return 5;
        CUdeviceptr device[4] = {};
        for (size_t i = 0; i < 4; ++i)
            device[i] = reinterpret_cast<CUdeviceptr>(buffers[i]);
        long long mArg = dims[0], nArg = dims[1], kArg = dims[2];
        void* args[] = {&device[0], &device[1], &device[2], &device[3], &mArg, &nArg, &kArg};
        const unsigned gx = static_cast<unsigned>((dims[1] + 7) / 8);
        const unsigned gy = static_cast<unsigned>((dims[0] + 15) / 16);
        return cuOk(cuLaunchKernel(fn, gx, gy, 1, 32, 1, 1, 0,
                                   static_cast<CUstream>(stream), args, 0),
                    "cuLaunchKernel(resident scaled fp8 rhs matmul)") ? 0 : 3;
    }
    if (std::strncmp(name, kScheduledSm120MatmulPrefix,
                     std::strlen(kScheduledSm120MatmulPrefix)) == 0) {
        const bool hasBias = std::strstr(name, "_b1_r") != nullptr;
        const bool hasResidual = std::strstr(name, "_r1") != nullptr;
        if (nbuf != 3 + size_t(hasBias) + size_t(hasResidual) || (ndim != 3 && ndim != 6) || dims[0] <= 0 ||
            dims[1] <= 0 || dims[2] <= 0 || dims[0] >= (1LL << 31) ||
            dims[1] >= (1LL << 31) || dims[2] >= (1LL << 31)) return 5;
        const long long m = dims[0], n = dims[1], k = dims[2];
        const bool rowB = std::strstr(name, "_row_rhs_kernel") != nullptr;
        const long long lda = ndim == 6 ? dims[3] : k;
        const long long ldb = ndim == 6 ? dims[4] : (rowB ? n : k);
        const long long ldd = ndim == 6 ? dims[5] : n;
        if (lda < k || ldb < (rowB ? n : k) || ldd < n || lda >= (1LL << 31) ||
            ldb >= (1LL << 31) || ldd >= (1LL << 31)) return 5;
        const __int128 aSpan = (__int128)(m - 1) * lda + k;
        const __int128 bSpan = rowB ? (__int128)(k - 1) * ldb + n
                                   : (__int128)(n - 1) * ldb + k;
        const __int128 dSpan = (__int128)(m - 1) * ldd + n;
        if (aSpan > (1LL << 31) || bSpan > (1LL << 31) ||
            dSpan > (1LL << 31)) return 5;
        CUdeviceptr device[5] = {};
        for (size_t i = 0; i < nbuf; ++i)
            device[i] = reinterpret_cast<CUdeviceptr>(buffers[i]);
        long long mArg = m, nArg = n, kArg = k;
        long long ldaArg = lda, ldbArg = ldb, lddArg = ldd;
        void* args[11] = {};
        size_t arg = 0;
        for (size_t i = 0; i < nbuf; ++i) args[arg++] = &device[i];
        args[arg++] = &mArg; args[arg++] = &nArg; args[arg++] = &kArg;
        if (ndim == 6) {
            args[arg++] = &ldaArg; args[arg++] = &ldbArg; args[arg++] = &lddArg;
        }
        const bool macro = std::strstr(name, "_macro_kernel") != nullptr;
        const unsigned tileM = macro ? 32 : 16;
        const unsigned tileN = macro ? 32 : 8;
        const unsigned threads = macro ? 128 : 32;
        const unsigned gx = static_cast<unsigned>((n + tileN - 1) / tileN);
        const unsigned gy = static_cast<unsigned>((m + tileM - 1) / tileM);
        return cuOk(cuLaunchKernel(fn, gx, gy, 1, threads, 1, 1, 0,
                                   static_cast<CUstream>(stream), args, 0),
                    "cuLaunchKernel(resident matmul)") ? 0 : 3;
    }
    if (std::strncmp(name, kTileAttentionBackwardPrefix,
                     std::strlen(kTileAttentionBackwardPrefix)) == 0)
        return invokeAttentionBackwardResident(fn, name, buffers, nbuf,
                                               dims, ndim, stream);
    if (std::strncmp(name, kTileAttentionPrefix,
                     std::strlen(kTileAttentionPrefix)) == 0) {
        const bool hasSavedLse=std::strstr(name,"_lse_")!=nullptr;
        const size_t baseBuffers = hasSavedLse ? 5u : 4u;
        if ((nbuf != baseBuffers && nbuf != baseBuffers + 1) || (ndim != 7 && ndim != 11)) return 5;
        const bool hasBias = nbuf == baseBuffers + 1;
        size_t BiasB=0, BiasH=0, BiasQ=0, BiasK=0;
        if (!attentionBiasExtents(dims, ndim, hasBias, BiasB, BiasH, BiasQ, BiasK)) return 5;
        const long long B=dims[0], Hq=dims[1], Hkv=dims[2], Sq=dims[3];
        const long long Sk=dims[4], D=dims[5], Dv=dims[6];
        const long long limit=1LL<<31;
        if (B<=0 || Hq<=0 || Hkv<=0 || Sq<=0 || Sk<=0 || D<=0 || Dv<=0 ||
            B>=limit || Hq>=limit || Hkv>=limit || Sq>=limit || Sk>=limit ||
            D>=limit || Dv>=limit || Hq%Hkv ||
            B>limit/Hq || B*Hq>limit/Sq || B*Hq*Sq>limit/Dv)
            return 5;
        CUdeviceptr q=reinterpret_cast<CUdeviceptr>(buffers[0]);
        CUdeviceptr k=reinterpret_cast<CUdeviceptr>(buffers[1]);
        CUdeviceptr v=reinterpret_cast<CUdeviceptr>(buffers[2]);
        CUdeviceptr bias=hasBias ? reinterpret_cast<CUdeviceptr>(buffers[3]) : CUdeviceptr{};
        CUdeviceptr o=reinterpret_cast<CUdeviceptr>(buffers[3 + size_t(hasBias)]);
        CUdeviceptr lse=hasSavedLse
            ? reinterpret_cast<CUdeviceptr>(buffers[4 + size_t(hasBias)]) : CUdeviceptr{};
        long long args64[11] = {};
        for (size_t i=0;i<ndim;++i) args64[i]=dims[i];
        void* args[17]={&q,&k,&v};
        size_t arg=3;
        if(hasBias) args[arg++]=&bias;
        args[arg++]=&o;
        if(hasSavedLse) args[arg++]=&lse;
        for(size_t i=0;i<ndim;++i) args[arg++]=&args64[i];
        const size_t outputs=(size_t)B*(size_t)Hq*(size_t)Sq*(size_t)Dv;
        const unsigned grid=(unsigned)((outputs+127)/128);
        return cuOk(cuLaunchKernel(fn,grid,1,1,128,1,1,0,
                                   static_cast<CUstream>(stream),args,0),
                    hasSavedLse ? "cuLaunchKernel(resident saved-LSE attention)"
                                : "cuLaunchKernel(resident attention)") ? 0 : 3;
    }
    return 5;
}

// tsrGpuLauncherFn: the backend-agnostic seam. Maps a launch rc to a TsrStatus,
// declining (NOT_FOUND) for non-nvidia targets or unbridged kernels so the core
// runtime still reports honestly (Decision #21).
TsrStatus gpuLauncher(const char* target, const char* kernel_name,
                      const tsrGpuLaunchParams* p, void* /*user*/) {
    if (!target || std::strncmp(target, "nvidia", 6) != 0) return TSR_STATUS_NOT_FOUND;
    if (!kernel_name || !p) return TSR_STATUS_INVALID_ARGUMENT;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (!g_ptx.count(kernel_name)) return TSR_STATUS_NOT_FOUND;  // unbridged
    }
    int rc = invokeImpl(kernel_name, p->buffers, p->num_buffers,
                        p->dims, p->num_dims);
    switch (rc) {
        case 0: return TSR_STATUS_SUCCESS;
        case 4: return TSR_STATUS_NOT_FOUND;         // no PTX (race) — unbridged
        case 5: return TSR_STATUS_INVALID_ARGUMENT;  // bad shape / unknown ABI
        default: return TSR_STATUS_INTERNAL;         // 2 (no GPU) / 3 (device op)
    }
}

}  // namespace

extern "C" {

int tessera_nvidia_ptx_register(const char* kernel_name, const char* ptx) {
    if (!kernel_name || !ptx) return 1;
    std::lock_guard<std::mutex> lock(g_mu);
    auto existing = g_ptx.find(kernel_name);
    if (existing != g_ptx.end() && existing->second == ptx)
        return 0;  // Preserve the driver-JIT module/function cache on warm hits.
    g_ptx[kernel_name] = ptx;
    // Invalidate every cached module of this kernel so a re-register
    // recompiles the new PTX in each context. Only a module of the current
    // context can be unloaded here; another context's module is released with
    // that context, and unloading one whose context was destroyed is invalid.
    CUcontext current = nullptr;
    unsigned long long currentId = 0;
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current)
        cuCtxGetId(current, &currentId);
    for (auto m = g_modules.begin(); m != g_modules.end();) {
        if (m->first.second != kernel_name) { ++m; continue; }
        if (currentId && m->first.first == currentId) cuModuleUnload(m->second);
        g_funcs.erase(m->first);
        m = g_modules.erase(m);
    }
    return 0;
}

int tessera_nvidia_ptx_invoke_resident(const char* kernel_name, void** device_buffers, size_t num_buffers, const int64_t* dims, size_t num_dims, void* stream);

int tessera_nvidia_ptx_benchmark_resident(const char* kernel_name,
                                          void** device_buffers,
                                          size_t num_buffers,
                                          const int64_t* dims,
                                          size_t num_dims,
                                          void* stream,
                                          int warmup, int repetitions,
                                          float* latency_ms) {
    if (!kernel_name || !device_buffers || !dims || !stream || !latency_ms ||
        warmup < 0 || repetitions <= 0) return 5;
    for (int i = 0; i < warmup; ++i) {
        int rc = invokeResident(kernel_name, device_buffers, num_buffers,
                                dims, num_dims, stream);
        if (rc) return rc;
    }
    if (!cuOk(cuStreamSynchronize(static_cast<CUstream>(stream)),
              "cuStreamSynchronize(resident warmup)")) return 3;
    CUevent start = nullptr, stop = nullptr;
    int rc = 0;
    if (!cuOk(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") ||
        !cuOk(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate") ||
        !cuOk(cuEventRecord(start, static_cast<CUstream>(stream)),
              "cuEventRecord(resident start)")) {
        rc = 3;
    }
    for (int i = 0; !rc && i < repetitions; ++i)
        rc = invokeResident(kernel_name, device_buffers, num_buffers,
                            dims, num_dims, stream);
    if (!rc && (!cuOk(cuEventRecord(stop, static_cast<CUstream>(stream)),
                       "cuEventRecord(resident stop)") ||
                !cuOk(cuEventSynchronize(stop),
                       "cuEventSynchronize(resident stop)")))
        rc = 3;
    if (!rc) {
        float total = 0.0f;
        if (!cuOk(cuEventElapsedTime(&total, start, stop),
                  "cuEventElapsedTime(resident)"))
            rc = 3;
        else
            *latency_ms = total / static_cast<float>(repetitions);
    }
    if (start) cuEventDestroy(start);
    if (stop) cuEventDestroy(stop);
    return rc;
}

int tessera_nvidia_ptx_invoke_resident(const char* kernel_name,
                                       void** device_buffers,
                                       size_t num_buffers,
                                       const int64_t* dims,
                                       size_t num_dims,
                                       void* stream) {
    g_last_error.clear();
    return invokeResident(kernel_name, device_buffers, num_buffers, dims,
                          num_dims, stream);
}

int tessera_nvidia_ptx_invoke(const char* kernel_name, void** buffers,
                              size_t num_buffers, const int64_t* dims,
                              size_t num_dims) {
    return invokeImpl(kernel_name, buffers, num_buffers, dims, num_dims);
}

int tessera_nvidia_ptx_invoke_v2(const char* kernel_name, void** buffers,
                                 size_t num_buffers, const int64_t* dims,
                                 size_t num_dims,
                                 size_t dynamic_shared_bytes) {
    return invokeImpl(kernel_name, buffers, num_buffers, dims, num_dims,
                      dynamic_shared_bytes);
}

int tessera_nvidia_ptx_benchmark(const char* kernel_name, void** buffers,
                                 size_t num_buffers, const int64_t* dims,
                                 size_t num_dims, int warmup, int repetitions,
                                 float* latency_ms) {
    g_last_error.clear();
    if (!kernel_name || !buffers || !dims || !latency_ms) return 5;
    if (!ensureContext()) return 2;
    std::lock_guard<std::mutex> lock(g_mu);
    CUfunction fn = getFunctionLocked(kernel_name);
    if (!fn) return g_ptx.count(kernel_name) ? 3 : 4;
    if (std::strncmp(kernel_name, kDynamicSharedPrefix,
                     std::strlen(kDynamicSharedPrefix)) == 0)
        return 5;  // dynamic kernels require benchmark_v2.
    if (std::strcmp(kernel_name, kTileMxE2m3) == 0 ||
        std::strcmp(kernel_name, kTileMxE3m2) == 0 ||
        std::strcmp(kernel_name, kTileMxFp4) == 0)
        return benchmarkMx(fn, kernel_name, buffers, num_buffers, dims,
                           num_dims, warmup, repetitions, latency_ms);
    if (std::strcmp(kernel_name, kTileNvfp4Batched) == 0)
        return benchmarkNvfp4(fn, buffers, num_buffers, dims, num_dims,
                              warmup, repetitions, latency_ms, true);
    if (std::strcmp(kernel_name, kTileNvfp4) == 0 ||
        std::strcmp(kernel_name, kNvfp4GemmEmitted) == 0)
        return benchmarkNvfp4(fn, buffers, num_buffers, dims, num_dims,
                              warmup, repetitions, latency_ms);
    if (isTileActivation(kernel_name) ||
        std::strncmp(kernel_name, "tessera_tile_softmax_", 21) == 0 ||
        std::strncmp(kernel_name, "tessera_tile_reduce_", 20) == 0 ||
        std::strncmp(kernel_name, kTileNormPrefix,
                     std::strlen(kTileNormPrefix)) == 0)
        return benchmarkUnary(fn, kernel_name, buffers, num_buffers, dims,
                              num_dims, warmup, repetitions, latency_ms);
    if (std::strncmp(kernel_name, kTileAttentionBackwardPrefix,
                     std::strlen(kTileAttentionBackwardPrefix)) == 0)
        return benchmarkAttentionBackward(fn, kernel_name, buffers, num_buffers,
                                          dims, num_dims, warmup, repetitions,
                                          latency_ms);
    if (std::strncmp(kernel_name, kTileAttentionPrefix,
                     std::strlen(kTileAttentionPrefix)) == 0)
        return benchmarkAttention(fn, kernel_name, buffers, num_buffers, dims,
                                  num_dims, warmup, repetitions, latency_ms);
    if (std::strncmp(kernel_name, "tessera_tile_matmul_fused_", 26) == 0)
        return benchmarkFusedMatmul16(fn, kernel_name, buffers, num_buffers,
                                     dims, num_dims, warmup, repetitions,
                                     latency_ms);
    if (std::strcmp(kernel_name, kTilePagedKV) == 0)
        return benchmarkPagedKV(fn, buffers, num_buffers, dims, num_dims,
                                warmup, repetitions, latency_ms);
    if (std::strncmp(kernel_name,kTileMoEDispatch,std::strlen(kTileMoEDispatch)) == 0 ||
        std::strncmp(kernel_name,kTileMoECombine,std::strlen(kTileMoECombine)) == 0 ||
        std::strncmp(kernel_name,kTileGroupedGemm,std::strlen(kTileGroupedGemm)) == 0)
        return benchmarkMoe(fn, kernel_name, buffers, num_buffers, dims,
                            num_dims, warmup, repetitions, latency_ms);
    if (std::strncmp(kernel_name, kTrainingPrefix,
                     std::strlen(kTrainingPrefix)) == 0)
        return runTraining(fn, kernel_name, buffers, num_buffers, dims,
                           num_dims, warmup, repetitions, latency_ms);
    if (std::strncmp(kernel_name, kTilePackedDecode,
                     std::strlen(kTilePackedDecode)) == 0)
        return benchmarkPackedDecode(
            fn, buffers, num_buffers, dims, num_dims, warmup, repetitions,
            latency_ms);
    return benchmarkTileGemm16(fn, kernel_name, buffers, num_buffers, dims,
                               num_dims, warmup, repetitions, latency_ms);
}

int tessera_nvidia_ptx_benchmark_v2(const char* kernel_name, void** buffers,
                                    size_t num_buffers, const int64_t* dims,
                                    size_t num_dims,
                                    size_t dynamic_shared_bytes, int warmup,
                                    int repetitions, float* latency_ms) {
    g_last_error.clear();
    if (!kernel_name || !buffers || !dims || !latency_ms) return 5;
    if (!ensureContext()) return 2;
    std::lock_guard<std::mutex> lock(g_mu);
    CUfunction fn = getFunctionLocked(kernel_name);
    if (!fn) return g_ptx.count(kernel_name) ? 3 : 4;
    if (std::strncmp(kernel_name, kDynamicSharedPrefix,
                     std::strlen(kDynamicSharedPrefix)) != 0)
        return 5;
    if (std::strstr(kernel_name, "_local_expr_"))
        return runDynamicSharedExpressionProbe(
            fn, buffers, num_buffers, dims, num_dims, dynamic_shared_bytes,
            warmup, repetitions, latency_ms);
    return runDynamicSharedProbe(
        fn, buffers, num_buffers, dims, num_dims, dynamic_shared_bytes,
        warmup, repetitions, latency_ms);
}

int tessera_nvidia_ptx_resources(const char* kernel_name, int block_size,
                                 size_t dynamic_shared_bytes,
                                 int* registers_per_thread,
                                 int* static_shared_bytes,
                                 int* local_bytes,
                                 int* active_blocks_per_sm) {
    if (!kernel_name || block_size <= 0 || dynamic_shared_bytes > UINT_MAX ||
        !registers_per_thread || !static_shared_bytes || !local_bytes ||
        !active_blocks_per_sm)
        return 5;
    if (!ensureContext()) return 2;
    std::lock_guard<std::mutex> lock(g_mu);
    CUfunction fn = getFunctionLocked(kernel_name);
    if (!fn) return g_ptx.count(kernel_name) ? 3 : 4;
    if (!cuOk(cuFuncGetAttribute(registers_per_thread, CU_FUNC_ATTRIBUTE_NUM_REGS,
                           fn), "cuFuncGetAttribute") ||
        !cuOk(cuFuncGetAttribute(static_shared_bytes,
                           CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                           fn), "cuFuncGetAttribute") ||
        !cuOk(cuFuncGetAttribute(local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                           fn), "cuFuncGetAttribute") ||
        !cuOk(cuOccupancyMaxActiveBlocksPerMultiprocessor(
            active_blocks_per_sm, fn, block_size,
            dynamic_shared_bytes), "cuOccupancyMaxActiveBlocksPerMultiprocessor"))
        return 3;
    return 0;
}

const char* tessera_nvidia_ptx_last_error(void) {
    return g_last_error.c_str();
}

int tessera_nvidia_ptx_device_memory(size_t* total_bytes, size_t* free_bytes) {
    g_last_error.clear();
    if (!total_bytes || !free_bytes) return 5;
    if (!ensureContext()) return 2;
    size_t total = 0;
    size_t free = 0;
    if (!cuOk(cuMemGetInfo(&free, &total), "cuMemGetInfo")) return 3;
    *total_bytes = total;
    *free_bytes = free;
    return 0;
}

int tessera_nvidia_register_ptx_launcher(void) {
    if (tsrRegisterGpuLauncher == nullptr) return 2;  // core runtime not in the load
    return tsrRegisterGpuLauncher(gpuLauncher, nullptr) == TSR_STATUS_SUCCESS ? 0 : 1;
}

}  // extern "C"
