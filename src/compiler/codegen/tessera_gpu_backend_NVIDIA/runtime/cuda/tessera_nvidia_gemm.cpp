// Shipped NVIDIA mma.sync GEMM runtime symbols (consumer Blackwell, CC 12.0+).
//
// The NVIDIA analog of src/.../Tessera_ROCM_Backend/runtime/hip/tessera_rocm_gemm.cpp.
// Exports C-ABI symbols tessera_nvidia_mma_gemm_{bf16,f16,tf32,e4m3,e5m2,nvfp4}
// that run
// a general tiled/K-looped warp-level mma.sync GEMM on the GPU:
//
//     D[M,N] f32 = A[M,K] @ B[K,N]   (row-major; ragged M/N/K zero-padded)
//
// The f16 kernel first tries a versioned, adjacent SM120 cubin.  Its source is
// also compiled through NVRTC if the artifact is absent, stale, incompatible, or
// explicitly disabled.  The remaining dtypes currently use NVRTC directly.
// This is the shipped symbol the backend_manifest `hardware_verified` contract
// requires; the execute_compare_fixture (tests/unit/test_nvidia_mma_runtime_symbol.py)
// dlopens it and numerically validates each dtype against a numpy reference.
//
// Proven on-silicon 2026-06-25 (RTX 5070 Ti). Each dtype uses its documented MMA
// shape: 16-bit (bf16/f16) m16n8k16, tf32 m16n8k8, fp8 (e4m3/e5m2) m16n8k32.
// Return codes: 0 ok, 1 bad shape, 2 no usable GPU/NVRTC or required AOT
// artifact unavailable, 3 device op failed.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <cuda.h>
#include <nvrtc.h>

namespace {

// ── kernel templates (TYPE substituted per dtype) ────────────────────────────
// 16-bit operands (bf16/f16): m16n8k16, each .b32 packs 2 contiguous elems.
const char* kSrc16 = R"NVRTC(
extern "C" __global__ void gemm(const unsigned short* A, const unsigned short* B,
                                float* D, int M, int N, int K) {
  int mt=blockIdx.x*16, nt=blockIdx.y*8, lane=threadIdx.x, gid=lane>>2, tig=lane&3;
  float d0=0,d1=0,d2=0,d3=0;
  for (int k0=0;k0<K;k0+=16){
    auto la=[&](int r,int c)->unsigned{int rr=mt+r,cc=k0+c;
      unsigned lo=(rr<M&&cc<K)?A[rr*K+cc]:0u, hi=(rr<M&&cc+1<K)?A[rr*K+cc+1]:0u; return (hi<<16)|lo;};
    auto lb=[&](int r,int c)->unsigned{int rr=k0+r,cc=nt+c;
      unsigned lo=(rr<K&&cc<N)?B[rr*N+cc]:0u, hi=(rr+1<K&&cc<N)?B[(rr+1)*N+cc]:0u; return (hi<<16)|lo;};
    unsigned a0=la(gid,2*tig),a1=la(gid+8,2*tig),a2=la(gid,2*tig+8),a3=la(gid+8,2*tig+8);
    unsigned b0=lb(2*tig,gid),b1=lb(2*tig+8,gid);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.TYPE.TYPE.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  auto st=[&](int r,int c,float v){int rr=mt+r,cc=nt+c;if(rr<M&&cc<N)D[rr*N+cc]=v;};
  st(gid,2*tig,d0);st(gid,2*tig+1,d1);st(gid+8,2*tig,d2);st(gid+8,2*tig+1,d3);
}
)NVRTC";

// tf32: m16n8k8, A holds 4 tf32 (one f32-bit pattern per .b32), B holds 2.
const char* kSrcTf32 = R"NVRTC(
extern "C" __global__ void gemm(const float* A, const float* B,
                                float* D, int M, int N, int K) {
  int mt=blockIdx.x*16, nt=blockIdx.y*8, lane=threadIdx.x, gid=lane>>2, tig=lane&3;
  float d0=0,d1=0,d2=0,d3=0;
  for (int k0=0;k0<K;k0+=8){
    auto la=[&](int r,int c)->unsigned{int rr=mt+r,cc=k0+c; float v=(rr<M&&cc<K)?A[rr*K+cc]:0.f; unsigned u; memcpy(&u,&v,4); return u;};
    auto lb=[&](int r,int c)->unsigned{int rr=k0+r,cc=nt+c; float v=(rr<K&&cc<N)?B[rr*N+cc]:0.f; unsigned u; memcpy(&u,&v,4); return u;};
    unsigned a0=la(gid,tig),a1=la(gid+8,tig),a2=la(gid,tig+4),a3=la(gid+8,tig+4);
    unsigned b0=lb(tig,gid),b1=lb(tig+4,gid);
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  auto st=[&](int r,int c,float v){int rr=mt+r,cc=nt+c;if(rr<M&&cc<N)D[rr*N+cc]=v;};
  st(gid,2*tig,d0);st(gid,2*tig+1,d1);st(gid+8,2*tig,d2);st(gid+8,2*tig+1,d3);
}
)NVRTC";

// fp8 (e4m3/e5m2): m16n8k32, each .b32 packs 4 fp8 bytes.
const char* kSrcF8 = R"NVRTC(
extern "C" __global__ void gemm(const unsigned char* A, const unsigned char* B,
                                float* D, int M, int N, int K) {
  int mt=blockIdx.x*16, nt=blockIdx.y*8, lane=threadIdx.x, gid=lane>>2, tig=lane&3;
  float d0=0,d1=0,d2=0,d3=0;
  for (int k0=0;k0<K;k0+=32){
    auto la=[&](int r,int c)->unsigned{int rr=mt+r; unsigned w=0;
      for(int j=0;j<4;j++){int cc=k0+c+j; unsigned b=(rr<M&&cc<K)?A[rr*K+cc]:0u; w|=b<<(8*j);} return w;};
    auto lb=[&](int r,int c)->unsigned{int cc=nt+c; unsigned w=0;
      for(int j=0;j<4;j++){int rr=k0+r+j; unsigned b=(rr<K&&cc<N)?B[rr*N+cc]:0u; w|=b<<(8*j);} return w;};
    unsigned a0=la(gid,4*tig),a1=la(gid+8,4*tig),a2=la(gid,4*tig+16),a3=la(gid+8,4*tig+16);
    unsigned b0=lb(4*tig,gid),b1=lb(4*tig+16,gid);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.TYPE.TYPE.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  auto st=[&](int r,int c,float v){int rr=mt+r,cc=nt+c;if(rr<M&&cc<N)D[rr*N+cc]=v;};
  st(gid,2*tig,d0);st(gid,2*tig+1,d1);st(gid+8,2*tig,d2);st(gid+8,2*tig+1,d3);
}
)NVRTC";

// NVFP4: m16n8k64 block-scaled MMA. A and B are packed E2M1 (two logical
// contraction-axis values per byte). SFa[M,ceil(K/16)] and
// SFb[ceil(K/16),N] hold raw UE4M3 scale bytes. The kernel constructs the
// architecture-owned per-lane fragments and loops over K64 tiles; ragged M/N/K
// values are zero-filled before the instruction and guarded at the store.
const char* kSrcNvfp4 = R"NVRTC(
extern "C" __global__ void gemm(const unsigned char* A,
                                const unsigned char* B,
                                const unsigned char* SFa,
                                const unsigned char* SFb,
                                float* D, int M, int N, int K) {
  int mt=blockIdx.x*16, nt=blockIdx.y*8;
  int lane=threadIdx.x, gid=lane>>2, tig=lane&3;
  int packedK=(K+1)/2, scaleK=(K+15)/16;
  float d0=0,d1=0,d2=0,d3=0;
  for (int k0=0;k0<K;k0+=64) {
    auto acode=[&](int r,int k)->unsigned {
      if(r>=M || k>=K) return 0u;
      unsigned byte=A[r*packedK+(k>>1)];
      return (byte >> ((k&1)*4)) & 15u;
    };
    auto bcode=[&](int k,int c)->unsigned {
      if(k>=K || c>=N) return 0u;
      unsigned byte=B[(k>>1)*N+c];
      return (byte >> ((k&1)*4)) & 15u;
    };
    auto la=[&](int r,int c)->unsigned {
      unsigned w=0; for(int j=0;j<8;j++) w|=acode(mt+r,k0+c+j)<<(4*j);
      return w;
    };
    auto lb=[&](int r,int c)->unsigned {
      unsigned w=0; for(int j=0;j<8;j++) w|=bcode(k0+r+j,nt+c)<<(4*j);
      return w;
    };
    auto sa=[&](int r)->unsigned {
      if(mt+r>=M) return 0u;
      unsigned w=0; for(int j=0;j<4;j++) { int kb=k0/16+j;
        unsigned v=kb<scaleK?SFa[(mt+r)*scaleK+kb]:0u; w|=v<<(8*j); }
      return w;
    };
    auto sb=[&](int c)->unsigned {
      if(nt+c>=N) return 0u;
      unsigned w=0; for(int j=0;j<4;j++) { int kb=k0/16+j;
        unsigned v=kb<scaleK?SFb[kb*N+nt+c]:0u; w|=v<<(8*j); }
      return w;
    };
    unsigned a0=la(gid,8*tig), a1=la(gid+8,8*tig);
    unsigned a2=la(gid,8*tig+32), a3=la(gid+8,8*tig+32);
    unsigned b0=lb(8*tig,gid), b1=lb(8*tig+32,gid);
    unsigned sfa=tig==0?sa(gid):(tig==1?sa(gid+8):0u);
    unsigned sfb=tig==0?sb(gid):0u;
    asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X."
      "f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},"
      "{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),
        "r"(sfa),"n"(0),"n"(0),"r"(sfb),"n"(0),"n"(0));
  }
  auto st=[&](int r,int c,float v){int rr=mt+r,cc=nt+c;
    if(rr<M&&cc<N)D[rr*N+cc]=v;};
  st(gid,2*tig,d0); st(gid,2*tig+1,d1);
  st(gid+8,2*tig,d2); st(gid+8,2*tig+1,d3);
}
)NVRTC";

// Generated at configure time from aot/tessera_nvidia_mma_f16_sm120_v1.cu.
// It is intentionally included inside this anonymous namespace.
#include "tessera_nvidia_mma_f16_sm120_v1_source.h"

constexpr char kSm120F16AotArtifactName[] =
    "tessera_nvidia_mma_f16_sm120_v1.cubin";
constexpr char kSm120F16AotFatbinName[] =
    "tessera_nvidia_mma_f16_sm120_v1.fatbin";
constexpr int kSm120F16AotVersion = 1;
constexpr int kSm120F16AotAbiVersion = 1;
constexpr int kSm120F16AotMinDriver = 13000;

std::once_flag g_ctx_once;
bool g_ctx_ok = false;
CUdevice g_dev = 0;
CUcontext g_primary = nullptr;

// Retain device 0's primary context once per process. Binding it is per
// thread and per call (ensureCtx): binding it only on the process's first call
// left every later thread with no current context, so its allocations and
// launches returned rc=3 (sm_120 device suite, 2026-12-16).
void initCtxOnce() {
  if (cuInit(0) != CUDA_SUCCESS) return;
  int n = 0;
  if (cuDeviceGetCount(&n) != CUDA_SUCCESS || n < 1) return;
  if (cuDeviceGet(&g_dev, 0) != CUDA_SUCCESS) return;
  CUcontext ctx;
  if (cuDevicePrimaryCtxRetain(&ctx, g_dev) != CUDA_SUCCESS) return;
  g_primary = ctx;
  g_ctx_ok = true;
}

// A caller's own current context is left in place, because the device entry
// points take its pointers and stream; a thread with none gets the primary.
bool ensureCtx() {
  std::call_once(g_ctx_once, initCtxOnce);
  if (!g_ctx_ok) return false;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) return false;
  return current || cuCtxSetCurrent(g_primary) == CUDA_SUCCESS;
}

// cuCtxGetId of the current context (unique for the life of the process, where
// a CUcontext address may be reused), or 0 when there is none.
unsigned long long currentCtxId() {
  CUcontext current = nullptr;
  unsigned long long id = 0;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetId(current, &id) != CUDA_SUCCESS)
    return 0;
  return id;
}

// NVRTC-compile one kernel template (TYPE substituted) for the live device arch.
bool compileKernel(const char* src_tmpl, const char* type, CUfunction* out,
                   bool architectureSpecific = false) {
  std::string src(src_tmpl);
  if (type) {
    for (size_t p; (p = src.find("TYPE")) != std::string::npos;)
      src.replace(p, 4, type);
  }
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, src.c_str(), "tessera_nvidia_gemm.cu", 0, nullptr,
                         nullptr) != NVRTC_SUCCESS)
    return false;
  int maj = 0, min = 0;
  cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_dev);
  cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_dev);
  char arch[40];
  std::snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%d%d%s", maj, min,
                architectureSpecific ? "a" : "");
  const char* opts[] = {arch};
  nvrtcResult cr = nvrtcCompileProgram(prog, 1, opts);
  if (cr != NVRTC_SUCCESS) { nvrtcDestroyProgram(&prog); return false; }
  size_t psz = 0;
  if (nvrtcGetPTXSize(prog, &psz) != NVRTC_SUCCESS) { nvrtcDestroyProgram(&prog); return false; }
  std::vector<char> ptx(psz);
  nvrtcGetPTX(prog, ptx.data());
  nvrtcDestroyProgram(&prog);
  CUmodule mod;
  CUresult load = cuModuleLoadData(&mod, ptx.data());
  // The driver's JIT is one release behind the toolkit on this fleet: NVRTC
  // 13.4 stamps `.version 9.4` on every module whatever the kernel uses, and
  // driver 610.88 (CUDA 13.3 API) refuses any header newer than 9.3 before
  // reading an instruction -- CUDA_ERROR_UNSUPPORTED_PTX_VERSION, which this
  // function then reported as "no sm_120a-capable device". Measured
  // 2026-09-18 on The-Super-Bear: compute_120 and compute_120a alike.
  //
  // `.version` is a language-level claim, so lowering it is sound exactly when
  // the body needs nothing newer -- and when it does, the driver rejects the
  // INSTRUCTION, by name, with a different error, which stops this loop. The
  // driver is therefore the authority and no version table is needed here
  // (Python's `gpu_target.ptx_for_driver_jit` does the same for the emitted
  // lane, against a table it must keep in sync with the pins).
  if (load == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
    const std::string text(ptx.data(), psz ? psz - 1 : 0);
    const size_t at = text.find(".version ");
    int major = 0, minor = 0;
    if (at != std::string::npos &&
        std::sscanf(text.c_str() + at, ".version %d.%d", &major, &minor) == 2) {
      for (int step = 0; step < 16 && load == CUDA_ERROR_UNSUPPORTED_PTX_VERSION;
           ++step) {
        if (minor > 0) {
          --minor;
        } else if (major > 1) {
          --major;
          minor = 9;
        } else {
          break;
        }
        char stamp[32];
        std::snprintf(stamp, sizeof(stamp), ".version %d.%d", major, minor);
        std::string lowered = text;
        const size_t end = lowered.find('\n', at);
        lowered.replace(at, (end == std::string::npos ? lowered.size() : end) - at,
                        stamp);
        load = cuModuleLoadData(&mod, lowered.c_str());
      }
    }
  }
  if (load != CUDA_SUCCESS) return false;
  return cuModuleGetFunction(out, mod, "gemm") == CUDA_SUCCESS;
}

enum class AotMode { kAuto, kDisable, kRequire };
enum class AotState {
  kUninitialized,
  kAot,
  kNvrtcDisabled,
  kNvrtcIncompatible,
  kNvrtcMissing,
  kNvrtcStale,
  kNvrtcLoadFailed,
  kRequiredUnavailable,
};

AotMode aotMode() {
  const char* value = std::getenv("TESSERA_NVIDIA_AOT_MODE");
  if (value && std::strcmp(value, "disable") == 0) return AotMode::kDisable;
  if (value && std::strcmp(value, "require") == 0) return AotMode::kRequire;
  return AotMode::kAuto;
}

const char* aotStateName(AotState state) {
  switch (state) {
    case AotState::kUninitialized: return "uninitialized";
    case AotState::kAot: return "aot";
    case AotState::kNvrtcDisabled: return "nvrtc_disabled";
    case AotState::kNvrtcIncompatible: return "nvrtc_incompatible";
    case AotState::kNvrtcMissing: return "nvrtc_missing";
    case AotState::kNvrtcStale: return "nvrtc_stale";
    case AotState::kNvrtcLoadFailed: return "nvrtc_load_failed";
    case AotState::kRequiredUnavailable: return "required_unavailable";
  }
  return "unknown";
}

bool sm120F16AotCompatible() {
  int maj = 0, min = 0, driver = 0;
  if (cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           g_dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           g_dev) != CUDA_SUCCESS ||
      cuDriverGetVersion(&driver) != CUDA_SUCCESS)
    return false;
  // A cubin is not forward-compatible across SMs.  Do not let a future
  // consumer part accidentally select an SM120 binary merely because it is
  // numerically close in the capability table.
  return maj == 12 && min == 0 && driver >= kSm120F16AotMinDriver;
}

enum class AotFormat { kNone, kFatbin, kCubin };

const char* aotFormatName(AotFormat format) {
  switch (format) {
    case AotFormat::kNone: return "none";
    case AotFormat::kFatbin: return "fatbin";
    case AotFormat::kCubin: return "cubin";
  }
  return "none";
}

std::string sm120F16AotPackageDir() {
#if defined(__linux__) || defined(__APPLE__)
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&sm120F16AotPackageDir), &info) &&
      info.dli_fname) {
    std::string image(info.dli_fname);
    const size_t slash = image.find_last_of('/');
    if (slash != std::string::npos) return image.substr(0, slash);
  }
#endif
  return ".";
}

struct AotCandidate {
  std::string path;
  AotFormat format;
};

std::vector<AotCandidate> sm120F16AotCandidates() {
  if (const char* exact = std::getenv("TESSERA_NVIDIA_AOT_ARTIFACT")) {
    const std::string path(exact);
    const bool fatbin = path.size() >= 7 &&
                        path.compare(path.size() - 7, 7, ".fatbin") == 0;
    return {{path, fatbin ? AotFormat::kFatbin : AotFormat::kCubin}};
  }
  const char* configured = std::getenv("TESSERA_NVIDIA_AOT_ARTIFACT_DIR");
  const std::string dir = configured ? configured : sm120F16AotPackageDir();
  return {{dir + "/" + kSm120F16AotFatbinName, AotFormat::kFatbin},
          {dir + "/" + kSm120F16AotArtifactName, AotFormat::kCubin}};
}

bool loadBinary(const AotCandidate& candidate, std::vector<char>* bytes) {
  const std::string& path = candidate.path;
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) return false;
  const std::streamsize size = input.tellg();
  if (size < 4) return false;
  input.seekg(0, std::ios::beg);
  bytes->resize(static_cast<size_t>(size));
  if (!input.read(bytes->data(), size)) return false;
  if (candidate.format == AotFormat::kCubin) {
    // CUDA cubins are ELF images.
    return (*bytes)[0] == '\x7f' && (*bytes)[1] == 'E' &&
           (*bytes)[2] == 'L' && (*bytes)[3] == 'F';
  }
  // nvcc's raw fatbin container uses 0xba55ed50; CUDA also exposes the
  // embedded fatBinaryHeader form (0x466243b1). Accept only those two package
  // signatures before asking the driver to load the image.
  const unsigned char b0 = static_cast<unsigned char>((*bytes)[0]);
  const unsigned char b1 = static_cast<unsigned char>((*bytes)[1]);
  const unsigned char b2 = static_cast<unsigned char>((*bytes)[2]);
  const unsigned char b3 = static_cast<unsigned char>((*bytes)[3]);
  return (b0 == 0x50 && b1 == 0xed && b2 == 0x55 && b3 == 0xba) ||
         (b0 == 0xb1 && b1 == 0x43 && b2 == 0x62 && b3 == 0x46);
}

bool moduleIntEquals(CUmodule module, const char* symbol, int expected) {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  int actual = 0;
  return cuModuleGetGlobal(&ptr, &bytes, module, symbol) == CUDA_SUCCESS &&
         bytes == sizeof(actual) &&
         cuMemcpyDtoH(&actual, ptr, sizeof(actual)) == CUDA_SUCCESS &&
         actual == expected;
}

bool moduleSourceMatches(CUmodule module) {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  if (cuModuleGetGlobal(&ptr, &bytes, module, "tessera_aot_source_sha256") !=
          CUDA_SUCCESS ||
      bytes != std::strlen(kSm120F16AotSourceSha256) + 1)
    return false;
  std::vector<char> actual(bytes);
  return cuMemcpyDtoH(actual.data(), ptr, bytes) == CUDA_SUCCESS &&
         std::strcmp(actual.data(), kSm120F16AotSourceSha256) == 0;
}

bool moduleMetadataMatches(CUmodule module) {
  return moduleIntEquals(module, "tessera_aot_artifact_version",
                         kSm120F16AotVersion) &&
         moduleIntEquals(module, "tessera_aot_abi_version",
                         kSm120F16AotAbiVersion) &&
         moduleSourceMatches(module);
}

// Per-dtype kernel cache. A module and its function belong to the context
// that was current when they were loaded, so each is cached per context
// (cuCtxGetId). One cache entry per kernel let a function loaded under a
// caller's context be launched after that context was destroyed
// (CUDA_ERROR_INVALID_HANDLE, rc=3). A loaded module stays owned by the cache
// for the process lifetime, or until its context is destroyed.
struct Loaded {
  bool ok = false;
  CUfunction fn = nullptr;
  CUmodule module = nullptr;
};
struct Kernel {
  std::mutex mu;
  std::map<unsigned long long, Loaded> loaded;
  std::atomic<AotState> aot_state{AotState::kUninitialized};
  std::atomic<AotFormat> aot_format{AotFormat::kNone};
};
Kernel g_k16bf, g_k16f, g_ktf32, g_ke4, g_ke5, g_knvfp4;

// Returns the cached entry for the current context, or the empty entry to fill
// with `*created` set. Caller holds k->mu; nullptr when there is no context.
Loaded* kernelEntryLocked(Kernel* k, bool* created) {
  const unsigned long long id = currentCtxId();
  if (!id) return nullptr;
  auto found = k->loaded.find(id);
  *created = found == k->loaded.end();
  return *created ? &k->loaded[id] : &found->second;
}

CUfunction getKernel(Kernel* k, const char* tmpl, const char* type) {
  std::lock_guard<std::mutex> lock(k->mu);
  bool created = false;
  Loaded* entry = kernelEntryLocked(k, &created);
  if (!entry) return nullptr;
  if (created) entry->ok = compileKernel(tmpl, type, &entry->fn);
  return entry->ok ? entry->fn : nullptr;
}

CUfunction getF16Kernel() {
  std::lock_guard<std::mutex> lock(g_k16f.mu);
  bool created = false;
  Loaded* entry = kernelEntryLocked(&g_k16f, &created);
  if (!entry) return nullptr;
  if (created) [entry] {
    const AotMode mode = aotMode();
    if (mode != AotMode::kDisable && sm120F16AotCompatible()) {
      bool stale = false;
      bool load_failed = false;
      for (const AotCandidate& candidate : sm120F16AotCandidates()) {
        std::vector<char> image;
        if (!loadBinary(candidate, &image)) continue;
        CUmodule module = nullptr;
        CUfunction function = nullptr;
        if (cuModuleLoadData(&module, image.data()) == CUDA_SUCCESS) {
          if (!moduleMetadataMatches(module)) {
            stale = true;
            cuModuleUnload(module);
            continue;
          }
          if (cuModuleGetFunction(&function, module, "gemm") == CUDA_SUCCESS) {
            entry->module = module;
            entry->fn = function;
            entry->ok = true;
            g_k16f.aot_state = AotState::kAot;
            g_k16f.aot_format = candidate.format;
            return;
          }
        }
        if (module) cuModuleUnload(module);
        load_failed = true;
      }
      g_k16f.aot_state = stale ? AotState::kNvrtcStale
                               : (load_failed ? AotState::kNvrtcLoadFailed
                                              : AotState::kNvrtcMissing);
    } else if (mode == AotMode::kDisable) {
      g_k16f.aot_state = AotState::kNvrtcDisabled;
    } else {
      g_k16f.aot_state = AotState::kNvrtcIncompatible;
    }
    if (mode == AotMode::kRequire) {
      g_k16f.aot_state = AotState::kRequiredUnavailable;
      return;
    }
    // Fallback source is generated from the exact .cu that built the cubin.
    entry->ok = compileKernel(kSrcF16Aot, nullptr, &entry->fn);
  }();
  return entry->ok ? entry->fn : nullptr;
}

CUfunction getNvfp4Kernel() {
  std::lock_guard<std::mutex> lock(g_knvfp4.mu);
  bool created = false;
  Loaded* entry = kernelEntryLocked(&g_knvfp4, &created);
  if (!entry) return nullptr;
  if (created) entry->ok = compileKernel(kSrcNvfp4, nullptr, &entry->fn, true);
  return entry->ok ? entry->fn : nullptr;
}

// elemSize: bytes per A/B element (2 bf16/f16, 4 tf32, 1 fp8).
int runGemm(CUfunction fn, const void* A, const void* B, void* D,
            int M, int N, int K, int elemSize) {
  if (M <= 0 || N <= 0 || K <= 0) return 1;
  if (fn == nullptr) return 2;
  size_t sA = (size_t)M * K * elemSize, sB = (size_t)K * N * elemSize, sD = (size_t)M * N * 4;
  CUdeviceptr dA = 0, dB = 0, dD = 0;
  if (cuMemAlloc(&dA, sA) != CUDA_SUCCESS) return 3;
  if (cuMemAlloc(&dB, sB) != CUDA_SUCCESS) { cuMemFree(dA); return 3; }
  if (cuMemAlloc(&dD, sD) != CUDA_SUCCESS) { cuMemFree(dA); cuMemFree(dB); return 3; }
  int rc = 0;
  do {
    if (cuMemcpyHtoD(dA, A, sA) != CUDA_SUCCESS) { rc = 3; break; }
    if (cuMemcpyHtoD(dB, B, sB) != CUDA_SUCCESS) { rc = 3; break; }
    int mt = (M + 15) / 16, nt = (N + 7) / 8;
    void* args[] = {&dA, &dB, &dD, &M, &N, &K};
    if (cuLaunchKernel(fn, mt, nt, 1, 32, 1, 1, 0, 0, args, 0) != CUDA_SUCCESS) { rc = 3; break; }
    if (cuCtxSynchronize() != CUDA_SUCCESS) { rc = 3; break; }
    if (cuMemcpyDtoH(D, dD, sD) != CUDA_SUCCESS) { rc = 3; break; }
  } while (0);
  cuMemFree(dA); cuMemFree(dB); cuMemFree(dD);
  return rc;
}

int runGemmDevice(CUfunction fn, const void* A, const void* B, void* D,
                  int M, int N, int K, void* stream) {
  if (M <= 0 || N <= 0 || K <= 0 || A == nullptr || B == nullptr || D == nullptr)
    return 1;
  if (fn == nullptr) return 2;
  CUdeviceptr dA = reinterpret_cast<CUdeviceptr>(A);
  CUdeviceptr dB = reinterpret_cast<CUdeviceptr>(B);
  CUdeviceptr dD = reinterpret_cast<CUdeviceptr>(D);
  CUstream st = reinterpret_cast<CUstream>(stream);
  int mt = (M + 15) / 16, nt = (N + 7) / 8;
  void* args[] = {&dA, &dB, &dD, &M, &N, &K};
  return cuLaunchKernel(fn, mt, nt, 1, 32, 1, 1, 0, st, args, nullptr)
             == CUDA_SUCCESS ? 0 : 3;
}

int runNvfp4(CUfunction fn, const void* A, const void* B, const void* SFa,
             const void* SFb, void* D, int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !SFa || !SFb || !D) return 1;
  if (fn == nullptr) return 2;
  size_t packedK = ((size_t)K + 1) / 2;
  size_t scaleK = ((size_t)K + 15) / 16;
  size_t sA = (size_t)M * packedK, sB = packedK * (size_t)N;
  size_t sSFa = (size_t)M * scaleK, sSFb = scaleK * (size_t)N;
  size_t sD = (size_t)M * N * 4;
  CUdeviceptr dA=0,dB=0,dSFa=0,dSFb=0,dD=0;
  int rc=0;
  if (cuMemAlloc(&dA,sA)!=CUDA_SUCCESS || cuMemAlloc(&dB,sB)!=CUDA_SUCCESS ||
      cuMemAlloc(&dSFa,sSFa)!=CUDA_SUCCESS ||
      cuMemAlloc(&dSFb,sSFb)!=CUDA_SUCCESS ||
      cuMemAlloc(&dD,sD)!=CUDA_SUCCESS) { rc=3; goto done; }
  if (cuMemcpyHtoD(dA,A,sA)!=CUDA_SUCCESS || cuMemcpyHtoD(dB,B,sB)!=CUDA_SUCCESS ||
      cuMemcpyHtoD(dSFa,SFa,sSFa)!=CUDA_SUCCESS ||
      cuMemcpyHtoD(dSFb,SFb,sSFb)!=CUDA_SUCCESS) { rc=3; goto done; }
  {
    void* args[]={&dA,&dB,&dSFa,&dSFb,&dD,&M,&N,&K};
    if (cuLaunchKernel(fn,(M+15)/16,(N+7)/8,1,32,1,1,0,0,args,0)!=CUDA_SUCCESS ||
        cuCtxSynchronize()!=CUDA_SUCCESS ||
        cuMemcpyDtoH(D,dD,sD)!=CUDA_SUCCESS) rc=3;
  }
done:
  if(dA)cuMemFree(dA); if(dB)cuMemFree(dB); if(dSFa)cuMemFree(dSFa);
  if(dSFb)cuMemFree(dSFb); if(dD)cuMemFree(dD);
  return rc;
}

int dispatch(Kernel* k, const char* tmpl, const char* type,
             const void* A, const void* B, void* D, int M, int N, int K, int esz) {
  if (!ensureCtx()) return 2;
  return runGemm(getKernel(k, tmpl, type), A, B, D, M, N, K, esz);
}

int dispatchDevice(Kernel* k, const char* tmpl, const char* type,
                   const void* A, const void* B, void* D,
                   int M, int N, int K, void* stream) {
  if (!ensureCtx()) return 2;
  return runGemmDevice(
      getKernel(k, tmpl, type), A, B, D, M, N, K, stream);
}

int dispatchF16(const void* A, const void* B, void* D, int M, int N, int K) {
  if (!ensureCtx()) return 2;
  return runGemm(getF16Kernel(), A, B, D, M, N, K, 2);
}

int dispatchF16Device(const void* A, const void* B, void* D,
                      int M, int N, int K, void* stream) {
  if (!ensureCtx()) return 2;
  return runGemmDevice(getF16Kernel(), A, B, D, M, N, K, stream);
}

}  // namespace

extern "C" {

int tessera_nvidia_mma_gemm_bf16(const void* A, const void* B, void* D, int M, int N, int K) {
  return dispatch(&g_k16bf, kSrc16, "bf16", A, B, D, M, N, K, 2);
}
int tessera_nvidia_mma_gemm_f16(const void* A, const void* B, void* D, int M, int N, int K) {
  return dispatchF16(A, B, D, M, N, K);
}
int tessera_nvidia_mma_gemm_tf32(const void* A, const void* B, void* D, int M, int N, int K) {
  return dispatch(&g_ktf32, kSrcTf32, nullptr, A, B, D, M, N, K, 4);
}
int tessera_nvidia_mma_gemm_e4m3(const void* A, const void* B, void* D, int M, int N, int K) {
  return dispatch(&g_ke4, kSrcF8, "e4m3", A, B, D, M, N, K, 1);
}
int tessera_nvidia_mma_gemm_e5m2(const void* A, const void* B, void* D, int M, int N, int K) {
  return dispatch(&g_ke5, kSrcF8, "e5m2", A, B, D, M, N, K, 1);
}
int tessera_nvidia_mma_gemm_nvfp4(const void* A, const void* B,
                                  const void* SFa, const void* SFb, void* D,
                                  int M, int N, int K) {
  if (!ensureCtx()) return 2;
  return runNvfp4(getNvfp4Kernel(), A, B, SFa, SFb, D, M, N, K);
}

#define TESSERA_DEVICE_GEMM(name, kernel, source, type)                         \
int name(const void* A, const void* B, void* D, int M, int N, int K,           \
         void* stream) {                                                        \
  return dispatchDevice(kernel, source, type, A, B, D, M, N, K, stream);       \
}

TESSERA_DEVICE_GEMM(tessera_nvidia_mma_gemm_bf16_device,
                    &g_k16bf, kSrc16, "bf16")
int tessera_nvidia_mma_gemm_f16_device(const void* A, const void* B, void* D,
                                       int M, int N, int K, void* stream) {
  return dispatchF16Device(A, B, D, M, N, K, stream);
}
TESSERA_DEVICE_GEMM(tessera_nvidia_mma_gemm_tf32_device,
                    &g_ktf32, kSrcTf32, nullptr)
TESSERA_DEVICE_GEMM(tessera_nvidia_mma_gemm_e4m3_device,
                    &g_ke4, kSrcF8, "e4m3")
TESSERA_DEVICE_GEMM(tessera_nvidia_mma_gemm_e5m2_device,
                    &g_ke5, kSrcF8, "e5m2")

#undef TESSERA_DEVICE_GEMM

const char* tessera_nvidia_mma_gemm_f16_aot_status() {
  return aotStateName(g_k16f.aot_state);
}

int tessera_nvidia_mma_gemm_f16_aot_version() {
  return kSm120F16AotVersion;
}

const char* tessera_nvidia_mma_gemm_f16_aot_source_sha256() {
  return kSm120F16AotSourceSha256;
}

const char* tessera_nvidia_mma_gemm_f16_aot_format() {
  return aotFormatName(g_k16f.aot_format);
}

const char* tessera_nvidia_mma_gemm_f16_aot_cache_key() {
  if (ensureCtx()) (void)getF16Kernel();
  static const std::string key =
      std::string("tessera_nvidia_mma_f16_sm120:v") +
      std::to_string(kSm120F16AotVersion) + ":abi" +
      std::to_string(kSm120F16AotAbiVersion) + ":" +
      kSm120F16AotSourceSha256 + ":" + aotFormatName(g_k16f.aot_format);
  return key.c_str();
}

int tessera_nvidia_device_alloc(void** out, size_t bytes) {
  if (out == nullptr || bytes == 0) return 1;
  if (!ensureCtx()) return 2;
  CUdeviceptr ptr = 0;
  if (cuMemAlloc(&ptr, bytes) != CUDA_SUCCESS) return 3;
  *out = reinterpret_cast<void*>(ptr);
  return 0;
}

int tessera_nvidia_device_free(void* ptr) {
  return ptr && cuMemFree(reinterpret_cast<CUdeviceptr>(ptr)) == CUDA_SUCCESS
             ? 0 : 1;
}

int tessera_nvidia_stream_create(void** out) {
  if (out == nullptr) return 1;
  if (!ensureCtx()) return 2;
  CUstream stream = nullptr;
  if (cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return 3;
  *out = reinterpret_cast<void*>(stream);
  return 0;
}

int tessera_nvidia_stream_destroy(void* stream) {
  return stream && cuStreamDestroy(reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
             ? 0 : 1;
}

int tessera_nvidia_stream_synchronize(void* stream) {
  return cuStreamSynchronize(reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
             ? 0 : 3;
}

int tessera_nvidia_device_upload(void* dst, const void* src, size_t bytes,
                                 void* stream) {
  if (!dst || !src || bytes == 0) return 1;
  return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(dst), src, bytes,
                           reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
             ? 0 : 3;
}

int tessera_nvidia_device_download(void* dst, const void* src, size_t bytes,
                                   void* stream) {
  if (!dst || !src || bytes == 0) return 1;
  return cuMemcpyDtoHAsync(dst, reinterpret_cast<CUdeviceptr>(src), bytes,
                           reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
             ? 0 : 3;
}

int tessera_nvidia_event_create(void** out) {
  if (!out) return 1;
  if (!ensureCtx()) return 2;
  CUevent event = nullptr;
  if (cuEventCreate(&event, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return 3;
  *out = reinterpret_cast<void*>(event);
  return 0;
}

int tessera_nvidia_event_destroy(void* event) {
  return event && cuEventDestroy(reinterpret_cast<CUevent>(event)) == CUDA_SUCCESS
             ? 0 : 1;
}

int tessera_nvidia_event_record(void* event, void* stream) {
  return cuEventRecord(reinterpret_cast<CUevent>(event),
                       reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS ? 0 : 3;
}

int tessera_nvidia_event_synchronize(void* event) {
  return cuEventSynchronize(reinterpret_cast<CUevent>(event)) == CUDA_SUCCESS
             ? 0 : 3;
}

int tessera_nvidia_event_elapsed_ms(void* start, void* stop, float* ms) {
  if (!start || !stop || !ms) return 1;
  return cuEventElapsedTime(ms, reinterpret_cast<CUevent>(start),
                            reinterpret_cast<CUevent>(stop)) == CUDA_SUCCESS ? 0 : 3;
}

}  // extern "C"
