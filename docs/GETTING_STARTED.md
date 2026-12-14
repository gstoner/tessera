---
status: Informative
classification: Informative
authority: Entry-point orientation; defers all API and spec claims to docs/CANONICAL_API.md and docs/spec/
last_updated: 2026-09-15
---

# Getting Started with Tessera

Tessera is a pre-alpha, tile-centric programming model and compiler for deep
learning and HPC. This page gets you from zero to a running compiled function
in five minutes.

---

## Prerequisites

- Python 3.10+
- pip

GPU artifact validation is pinned to **CUDA 13.5** (PTX ISA 9.5; the fleet's driver 621.47 JIT-compiles PTX ≤ 9.5, and driver-JIT'd kernels are always stamped for the driver's ISA) for NVIDIA and
**ROCm 10.2 / HIP 7.17** for AMD (measured on the fleet 2026-12-12). Native GPU
execution is hardware-gated by target; all examples here run on CPU so no
accelerator is needed to start.

### Fleet matrix (what actually executes, and where)

| Box | Hardware | OS | Executes | Notes |
|---|---|---|---|---|
| Princess-Luna | Ryzen AI MAX+ 395 (Zen 5, AVX-512) + Radeon 8060S **gfx1151** | Ubuntu 26.04 under WSL2 | ROCm RDNA 3.5, x86 AVX-512 | primary compiler box; `ssh gstoner@192.168.1.157` |
| Tajasarus | RX 9070 XT **gfx1201** (RDNA4) | Ubuntu 26.04 under WSL2 | ROCm RDNA4; **assertions-ON LLVM/MLIR 23.1.1** | `ssh angstorms@192.168.1.166`; set `TESSERA_ROCM_CHIP=gfx1201` |
| The-Super-Bear | Threadripper 3970X (Zen 2, no AVX-512) + RTX 5070 **sm_120** | Ubuntu 26.04 under WSL2 | CUDA 13.5 | `ssh -p 5023 angstorms@192.168.1.39`; source `scripts/_nvidia_env.sh` |
| Mac | M1 Max | macOS 27.0, Xcode 27.0, Metal 4.1 | Apple CPU + GPU | Apple backend only |

Proof never transfers between boxes (gfx1151 and gfx1201 included). The WSL2
boxes expose the GPU as `/dev/dxg`, not `/dev/kfd`; after a Windows reboot WSL
must be launched by hand before any of them accept ssh. `CLAUDE.md` "Local
Toolchain" is the maintained record of these hosts.

---

## Install

```bash
git clone <tessera-repo>
cd tessera
pip install -e ".[dev]"
```

Verify the install:

```python
import tessera
print(tessera.__version__)
```

> Note: `.[dev]` pulls `torch`/`transformers` as *reference* test vocabularies
> (Decision #23 — Tessera imports neither at runtime). For a lean environment,
> install only `numpy scipy ml_dtypes pyyaml click rich tqdm` plus the dev tools
> (`pytest mypy ruff lit`), as the platform setup paths below do.

---

## Developer Environment & Building the Compiler

Tessera builds on **macOS (Apple backend)** and **Ubuntu 26.04 LTS (x86 / ROCm /
CUDA backends)** from one source tree. The Python flow needs only the lean deps above;
the C++ compiler (`tessera-opt` and friends) additionally needs a matched
**LLVM/MLIR 23.1.1** toolchain (exact fleet and CI pin).

### macOS (Homebrew) — Apple backend

LLVM/MLIR 23.1, ninja, cmake, and the Python tooling come from Homebrew (no venv).
Homebrew's **stable** `llvm` formula is 23.1.0, so install it directly — do NOT
use `--HEAD`, which tracks LLVM's development branch and will report a major or
minor that the matched-toolchain check in `CMakeLists.txt` rejects. Verify the
installed major and minor explicitly:

```bash
brew update
brew install ninja cmake lit
brew install llvm                    # stable formula: 23.1.0 (keg-only)
LLVM_PREFIX="$(brew --prefix llvm)"
"$LLVM_PREFIX/bin/llvm-config" --version
"$LLVM_PREFIX/bin/mlir-opt" --version
cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER="$LLVM_PREFIX/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" \
  -DTESSERA_CPU_ONLY=ON -DTESSERA_BUILD_APPLE_BACKEND=ON
ninja -C build tessera-opt
```

### Ubuntu 26.04 LTS — x86 + ROCm 10.2 backend

One script provisions matched LLVM/MLIR 23.1 from apt.llvm.org, the base build
deps, and a project-local `.venv`. It needs `sudo` for the apt steps and is
idempotent:

```bash
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
source scripts/_rocm_env.sh
```

Then configure + build the compiler with the ROCm Target IR backend (ROCm
**10.2** at `/opt/rocm/core`; kernel execution needs the GPU visible in WSL as
`/dev/dxg` — the build itself needs no GPU). Under WSL2, stock ROCm 10.2 builds
but cannot run kernels on the fleet's AMD boxes: run with
`ROCM_PATH` set to the root that `scripts/rocdxg/build_librocdxg_wsl.sh` makes
(see `docs/audit/backend/rocm/ROCM_10_2_WSL2_ROOT_CAUSE.md` §11). `scripts/_rocm_env.sh` must be
sourced before any device pytest: a bare shell has no `ld.lld` for hsaco
serialization and binds `libamdhip64` against the wrong ROCm.

```bash
cmake -S . -B build -G Ninja \
  -DLLVM_DIR=/usr/lib/llvm-23/lib/cmake/llvm \
  -DMLIR_DIR=/usr/lib/llvm-23/lib/cmake/mlir \
  -DTESSERA_ENABLE_HIP=ON \
  -DTESSERA_BUILD_ROCM_BACKEND=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm/core
ninja -C build tessera-opt
```

For a CPU-only Linux build (no ROCm), drop the last three flags and add
`-DTESSERA_CPU_ONLY=ON`.

> The `numpy<2.2` venv cap was lifted 2026-08-28: `pyproject.toml` skips the
> numpy/scipy stubs under mypy (`follow_imports = "skip"` plus
> `follow_imports_for_stubs = true`), so any fleet numpy typechecks identically.

### Ubuntu 26.04 LTS (WSL2) — CUDA sm_120 backend

Same `scripts/setup_ubuntu.sh` provisioning. WSL2 CUDA is toolkit-only (the
driver lives on the Windows side; `/dev/dxg`), so configure with
`-DTESSERA_ENABLE_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda` and **source
`scripts/_nvidia_env.sh` before pytest** — without `/usr/lib/wsl/lib` on the
path a sweep passes with every device lane skipped. The exact-device proof
layers run through `scripts/run_nvidia_release_gate.sh --layer
{cpu,compiler,device,performance}`. WSL timings do not promote performance
rows; bare-metal calibration is owed for those.

---

## Your First Tessera Function

```python
import tessera
import numpy as np

@tessera.jit
def add_one(x: tessera.Tensor["B", "D", "fp32"]):
    return tessera.ops.gelu(x)

# Inspect the emitted Graph IR. Reading it before a call needs a rank and a
# dtype on every tensor parameter; without them, call the function first or
# use add_one.specialize(example_x).
print(add_one.graph_ir.to_mlir())
```

---

## Matrix Multiply with Shape Constraints

```python
import tessera

@tessera.jit
def gemm(A: tessera.Tensor["M", "K"], B: tessera.Tensor["K", "N"]):
    tessera.require(tessera.constraint.Divisible("K", 64))
    return tessera.ops.gemm(A, B)
```

`tessera.require` checks constraints at decoration time — before any data is
passed. A violation raises `TesseraConstraintError` immediately.

---

## Distributed Array

```python
import tessera

D    = tessera.domain.Rect((4, 128, 256))          # logical shape
dist = tessera.dist.Block(mesh_axes=("dp", "tp"))  # placement strategy
X    = tessera.array.from_domain(D, dtype="bf16", distribution=dist)

print(X.shape)                     # (4, 128, 256) — global shape
print(X.shard_spec.mesh_axes)      # ("dp", "tp")
print(X.dtype)                     # "bf16"
```

---

## Region Privileges

Region annotations let the compiler track read/write intent at compile time,
not at runtime.

```python
import tessera

@tessera.jit
def step(W: tessera.Region["read"],
         X: tessera.Region["read"],
         Y: tessera.Region["write"]):
    Y[:] = tessera.ops.gemm(X, W)
```

Valid modes: `"read"`, `"write"`, `"reduce_sum"`, `"reduce_max"`, `"reduce_min"`.

---

## Effect System

Effects are **inferred**, not declared. A function that calls `dropout` is
automatically tagged `random`. Use `@tessera.jit(deterministic=True)` to
forbid random effects:

```python
import tessera

@tessera.jit(deterministic=True, seed=42)
def stable_fwd(x: tessera.Tensor["B", "D"]):
    return tessera.ops.layer_norm(x)   # pure — OK under deterministic
```

---

## GPU Target (Phase 3; sm_90 shown, sm_120 is the live lane)

```python
import tessera
from tessera.compiler.gpu_target import GPUTargetProfile, ISA

@tessera.jit(target=GPUTargetProfile(isa=ISA.SM_90, warps_per_cta=4))
def flash_attn_fwd(Q, K, V):
    tessera.require(tessera.constraint.Divisible("D", 64))
    return tessera.ops.flash_attn(Q, K, V, causal=True)
```

---

## Run the Tests

```bash
# Daily edit-loop sanity check (skips slow benchmark contracts)
pytest tests/unit/ -m "not slow" -q

# Full unit suite, including heavier benchmark contracts
pytest tests/unit/ -q

# Type check
mypy python/tessera/
```

---

## Where to Go Next

| Goal | Document |
|------|----------|
| Current API reference | [`docs/CANONICAL_API.md`](CANONICAL_API.md) |
| Compiler architecture | [`docs/architecture/README.md`](architecture/README.md) |
| All public Python symbols | [`docs/spec/PYTHON_API_SPEC.md`](spec/PYTHON_API_SPEC.md) |
| What is conformant today? | [`docs/spec/CONFORMANCE.md`](spec/CONFORMANCE.md) |
| Profiling and autotuning | [`docs/guides/Tessera_Profiling_And_Autotuning_Guide.md`](guides/Tessera_Profiling_And_Autotuning_Guide.md) |
| Error codes and diagnostics | [`docs/guides/Tessera_Error_Handling_And_Diagnostics_Guide.md`](guides/Tessera_Error_Handling_And_Diagnostics_Guide.md) |
| Memory model and layouts | [`docs/guides/Tessera_Tensor_Layout_And_Data_Movement_Guide.md`](guides/Tessera_Tensor_Layout_And_Data_Movement_Guide.md) |
| Full documentation map | [`docs/README.md`](README.md) |
| Glossary of terms | [`docs/GLOSSARY.md`](GLOSSARY.md) |
