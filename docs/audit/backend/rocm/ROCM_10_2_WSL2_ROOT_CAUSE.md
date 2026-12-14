---
last_updated: 2026-12-13
audit_role: reference
owning_plan_item: ROCM-10.2-WSL-ROCDXG-2026-12-13 / ROCm backend
---
# ROCm 10.1 / 10.2 under WSL2: root cause of the gfx1151 and gfx1201 failures

> **Resolved 2026-12-13 (§11).** Both AMD boxes now run ROCm 10.2 with a
> source-built librocdxg: the 10.2 source plus the upstream fixes this
> document identifies. Full sweeps match the 10.0 baselines. The "keep 10.0"
> recommendation in §1 and §8.1 is superseded. The rest of the document is the
> investigation record.

Investigated 2026-12-13 on Princess-Luna (gfx1151) and Tajasarus (gfx1201).
Every device command ran over ssh on the box that has the device. The Mac
only fetched and read source.

Each claim is tagged **MEASURED** (observed on the device in this session, or
read directly from the shipped source or binary) or **INFERRED** (reasoned from
measured facts and not observed directly).

Upstream source: `github.com/ROCm/rocm-systems`, tags `therock-10.0`,
`therock-10.1`, `therock-10.2` and `origin/develop`. The 10.0 WSL bridge comes
from a different repository, `github.com/ROCm/librocdxg` tag `v1.2.2`.

---

## 1. Executive summary

There are two separate bugs, both in the WSL bridge library `librocdxg`. The
HIP runtime (CLR) and the ROCr runtime (`libhsa-runtime64`) are not the cause
on either box. One fact underlies both: **ROCm 10.0 shipped the standalone
librocdxg 1.2.2** (`ROCm/librocdxg`, which links a closed `libthunk_proxy.a`),
while **10.1 and 10.2 ship a different code base**, the in-tree DXG thunk at
`rocm-systems/projects/rocr-runtime/libhsakmt/src/dxg/`, versioned 1.1.0. This
is MEASURED from DWARF: the compile units differ, and the 10.2 `.so` carries
`debug_info` with `/root/therock-wsl-rocdxg/src/rocm-systems/projects/rocr-runtime/libhsakmt/src/dxg/*`
paths. The drop in version number from 1.2.2 to 1.1.0 is a swap of
implementation, not a downgrade.

**Princess-Luna (gfx1151, Strix Halo APU). 10.2 only. Confidence: high.** The
mechanism was measured, and the fix was proven by a 3-byte patch. In 10.2 the
AQL→PM4 translator switched its monitored fence to count *submissions*
(`CmdbufFrameRing::NextFenceValue`, commit `b0aa8f2a37`, #7016). It also kept
merging several AQL packets into one submission. But the CPU-side completion
wait in `ComputeQueue::Process()` still waits for the fence to reach
`cmdbuf_aql_frame_write_index`, which counts *packets*. That wait runs only on
devices without platform atomics, and the APU is one (`platform_atomic_support_=0`).
The 30 s timeout loop was added by `f36603ec78` (#11344). After the first
merged submission the two counters differ by one, so the wait can never be
satisfied. After 30 s the thunk reports a synthetic
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, HIP turns it into
`hipErrorIllegalAddress` (700), and the HIP context stays poisoned for the rest
of the process. **No real GPU fault occurs.** Measured: `sync_addr=6 expected=7`
while the GPU had finished all 6 submissions. This is TheRock #10097, which AMD
lists with no root cause. The upstream fix is `e24fb12722` (#13593, "wait on
sync_point instead of num of packets"), on `develop` and not in any shipped
release. Patching 3 instruction displacements in the shipped 10.2
`librocdxg.so` to read `sync_point` instead of the packet counter:

- makes the deterministic repro pass, 3 of 3 runs;
- makes `test_autodiff_spectral_target_binding.py` pass, 43 of 43 (stock 10.2
  failed it);
- does **not** make the full Luna unit sweep clean. Two full sweeps each hit one *further*, intermittent 30 s `FaultMonitorThread` stall: one packet outstanding on a drained queue, at a different point each time. That stall poisoned the process (§4.13). So 10.2 on gfx1151/WSL2 has a second, unidentified defect beyond `e24fb12722`. The patch also adds about 50 ms per signalled wait (§4.15).

10.1 is unaffected because its fence and its wait both count packets.

**Tajasarus (gfx1201 dGPU with a gfx1036 iGPU). 10.1 and 10.2. Confidence:
high.** The mechanism was measured by two independent interventions, and the
source path was read. The in-tree thunk enumerates *both* AMD adapters; 1.2.2
filters the Raphael iGPU (device 0x13C0) out with an allow-list. The in-tree
thunk then creates every host-memory allocation on a single
`dxg_runtime->default_node`. That covers allocations whose `PreferredNode` is a
CPU node: signals, kernarg, the loader's blit code, queue resources.
`topology.cpp:857` sets `default_node = numa_node_count_`, which is the *first
enumerated adapter*, and on this box that is the iGPU. Allocations are mapped
into that device's GPU VA only (`GpuMemory::MapGpuVirtualAddress` uses
`device_->PagingQueue()`). `hsaKmtMapMemoryToGPUNodes` ignores `NodeArray` for
existing allocations and returns `AlternateVAGPU = MemoryAddress`. So the
9070 XT receives addresses that are reserved but unmapped in its own VA space.

The first kernel it runs is ROCr's loader blit (`BlitKernel::SubmitLinearCopyCommand`
under `ExecutableImpl::Freeze`). Its PM4 frame ends with `ATOMIC_MEM` packets
on the completion signal (platform atomics are on for the dGPU), and it never
retires (`rptr=3 wptr=4`). 10.1 has no watchdog and hangs forever. 10.2's new
`FaultMonitorThread` turns the hang into a synthetic
`MEMORY_APERTURE_VIOLATION` at exactly 30.2 s.

Decisive results: either hiding the iGPU from the process with a dxcore shim
(16 of 16 runs) or setting `default_node` to the dGPU with both GPUs still
visible (6 of 6) makes 10.1 and 10.2 work on the 9070 XT. The second change
**moves the failure to the iGPU**. The upstream fix is `876999344f` (#13442,
"map DXG system memory across GPUs") plus `a5c2bcbd96` (#14793), on `develop`
and not shipped. A Tessera gfx1201 subset passes 107 of 107 on stock 10.2 with
the iGPU hidden.

**Fleet recommendation (superseded 2026-12-13, see §11): keep both boxes
pinned to ROCm 10.0.** The alternatives were worse:

- 10.1 hangs Tajasarus.
- 10.2 breaks both boxes.
- Neither fix has shipped; both are expected in 10.3.

See §8.

---

## 2. Environment

| | Princess-Luna | Tajasarus |
|---|---|---|
| Device(s) | Radeon 8060S **gfx1151** (APU) | RX 9070 XT **gfx1201** (dGPU, PCI 03:00, DEV_7550) + Raphael iGPU **gfx1036** (PCI 11:00, DEV_13C0) |
| OS | Ubuntu 26.04 WSL2, `/dev/dxg` only | Ubuntu 26.04 WSL2, `/dev/dxg` only |
| Windows driver | 32.0.32029.2010; KMD reports `kmd_version:2620` | dGPU 32.0.32029.2010 (`kmd_version:2620`); iGPU 32.0.21045.29003 (`kmd_version:2510`) |
| Scheduler / submission (10.1+, measured via `HSAKMT_DEBUG_LEVEL=6`) | HWS, AQL→PM4 translation, `platform_atomic_support=0` | dGPU: HWS + PM4, atomics=1; iGPU: SWS (`computeHwsEnabled=0`), atomics=0 |
| Submission under 10.0 / librocdxg 1.2.2 (gdb) | `HwsSubmit` | **`SwsSubmit`** (1.2.2's closed `thunk_proxy` picks SWS for the 9070 XT) |

| ROCm | HIP | libhsa-runtime64 | librocdxg | source |
|---|---|---|---|---|
| 10.0 `/opt/rocm/core-10.0` | 7.15.26333 | 1.21.0 | **1.2.2** (486 KB) | `ROCm/librocdxg` v1.2.2 (`4955d12`) |
| 10.1 `~/rocm-10.1/...` | 7.16.26385 | 1.21.0 | **1.1.0** in-tree | `rocm-systems` `therock-10.1` (`7da4302`) |
| 10.2 `/opt/rocm/core-10.2` | 7.17.26434 | 1.21.0 | **1.1.0** in-tree (5.2 MB, with DWARF) | `rocm-systems` `therock-10.2` (`43fa692`) |

ROCr finds its WSL bridge by path relative to itself. It `dlopen`s
`<dir-of-libhsa>/librocdxg.so[.1]`, so `LD_LIBRARY_PATH` cannot swap the bridge
independently (MEASURED with `LD_DEBUG=libs`). Swap tests in this document use
symlink "farms": a directory of symlinks to one release's `lib/` with the
`librocdxg` entry pointed at another release's file.

---

## 3. Reproduction

Test sources are in `/tmp/r102/rca/` on each box: `probe.hip` on Tajasarus,
`idle.hip` on Princess-Luna. Both are built with 10.0 `hipcc` and have no
RPATH, so the runtime is chosen by `LD_LIBRARY_PATH` alone.

**Princess-Luna**: deterministic in 0.4 s plus the 30 s timeout.
```bash
# idle100 <nlaunch> <idle_s> <spin_ms>: per launch hipMemset(4 B) then a 200 ms spin kernel, sync
R=/opt/rocm/core-10.2; LD_LIBRARY_PATH=$R/lib:$R/lib/llvm/lib ./idle100 3 0 200
# launch 0 OK; then:
# [Process] GPU fence timeout after 30000ms — possible device fault (sync_addr=6 expected=7)
# launch 1 sync=an illegal memory access was encountered
```

**Tajasarus**: hangs on the first kernel.
```bash
R=/opt/rocm/core-10.2; LD_LIBRARY_PATH=$R/lib:$R/lib/llvm/lib ./probe100 1 1 0   # dev1 = gfx1201
# [FaultMonitorThread] GPU stall detected: rptr=3 wptr=4 stalled for 30000ms ...
# HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION   (elapsed 30.21 s, abort)
# Same command with 10.1: no output after "malloc no error"; killed by timeout.
```

---

## 4. Evidence log

### 4.1 The 10.2 "aperture violation" on Tajasarus is a 30 s watchdog, not a fault (MEASURED)
- **Run:** `probe100 1 1 0` on 10.2.
- **Result:** abort at **30.29 s** and again at 30.21 s, from
  `[FaultMonitorThread] GPU stall detected: rptr=3 wptr=4` followed by
  `[HandleError] error 41, sig_val 536870912` (0x20000000).
- **Source** (10.2 `wddm/queue.cpp`, `ComputeQueue::FaultMonitorThread`, added
  by `f36603ec78` #11344): when `rptr` makes no progress for
  `kStallTimeoutMs = 30000`, it calls
  `HandleError(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION)` with the comment
  `// error reason is not set. So setting this error as default`.
- **Rules out:** reading the error text as a real out-of-aperture access. The
  label is a default.
- **Rules in:** "the 10.1 hang and the 10.2 fault are one bug." 10.1 has no
  `FaultMonitorThread`.

### 4.2 What hangs on Tajasarus: the ROCr loader's blit kernel (MEASURED, gdb, 10.2 DWARF)
- **Breakpoint on `ComputeQueue::Submit`:** three 0x24-byte submissions (barrier
  or `WRITE_DATA` only) retire. The fourth, 0x19c bytes, is a kernel dispatch
  that never retires: `wi=4 rptr=3`.
- **Main-thread backtrace at the timeout:**
  `BusyWaitSignal::WaitAcquire ← BlitKernel::SubmitLinearCopyCommand ← RegionMemory::Freeze ← ExecutableImpl::Freeze`.
  Code-object load copies the kernel into device memory with ROCr's blit
  kernel, so this is the first dispatch of *any* program. That explains why
  even a nop kernel "faults".
- **IB dump at `HwsSubmit`:** 10.1/10.2 frames end in `ATOMIC_MEM` (opcode
  0x1E) packets on the completion signal at `0x7fb4001ffc08` and on
  `0x7fb400220080`. The 10.0 frames (`SwsSubmit`) contain only `WRITE_DATA`.

### 4.3 It is librocdxg, not ROCr or HIP (MEASURED, symlink farms)
| HIP + ROCr | librocdxg | gfx1201 result |
|---|---|---|
| 10.0 | 1.2.2 (stock 10.0) | OK, always |
| 10.0 | **10.1 in-tree** | hang on first kernel in 5 of 7 runs. Both GPUs enumerated (`count=2`) |
| 10.1 | 10.1 (stock) | hang in about 15 of 16 runs |
| 10.2 | 10.1 | hang, 2 of 2 |
| 10.2 | 10.2 (stock) | 30 s synthetic fault, every run |
| 10.1 | 10.0 / 10.2 | will not load (`undefined symbol: hsaKmtGetDefaultHostGpu`) |
| 10.2 | 10.0 | will not load (`hsaKmtSetPersistingCacheSize`) |

**Correction to the earlier hypothesis.** A "first launch is runtime, not
compiler" result (10.0-built binary hangs on the 10.1 runtime) is true. But the
runtime component responsible is librocdxg, not `libhsa-runtime64`. The rare
successes are discussed in §6.

### 4.4 Not ASLR, not VA placement (MEASURED)
- `setarch -R` (no ASLR) on 10.1 and 10.2: hang, 6 of 6.
- gdb with randomisation *on*, 16 runs: different heap bases every run
  (`local=0x70..–0x7f..`, `sys=…+0x800000000`), all hang.
- **Rules out:** a GPU-VA-range or aperture-limit explanation.

### 4.5 Atomics are a trigger, not the cause (MEASURED, gdb)
- **Change:** force `ComputeQueue::platform_atomic_support_ = 0` before the
  first kernel frame is built.
- **Result:** the blit dispatches now retire (`wi` advances 4 → 7). The *next*
  HWS context creation for HIP's own 16384-entry queue then fails:
  `[CreateContext] fail c000000d` (STATUS_INVALID_PARAMETER), followed by
  SIGSEGV on a null `sync_addr`. Same result in 3 of 3 runs, on 10.1 and 10.2.
- **Interpretation:** removing the GPU's own atomic access to host memory only
  moves the failure to the next object that also lives in host memory owned by
  the wrong adapter (see 4.7).

### 4.6 The iGPU is the variable (MEASURED, dxcore shim)
`/tmp/r102/rca/dxshim/libdxcore.so` forwards all 107 `D3DKMT*` exports to
`/usr/lib/wsl/lib/libdxcore.so` and filters `D3DKMTEnumAdapters3` by index
(`SHIM_DROP=0` drops the iGPU, LUID `0x00ae22de`). librocdxg finds it because
it does `dlopen("libdxcore.so")` by bare name.

| Runtime | iGPU visible | iGPU hidden (`SHIM_DROP=0`) |
|---|---|---|
| 10.1 | hang | **8 of 8 runs, 3 of 3 launches each** |
| 10.2 | 30 s synthetic fault | **8 of 8 runs, 3 of 3 launches each** |

With the iGPU hidden, Tessera's `test_rocm_gfx1201_scheduled.py` plus
`test_gfx1201_device_fragments.py` pass **107 of 107 in 29.95 s** on stock 10.2.
That compares with 107 of 107 in 30.66 s on 10.0. Library identity was
checked from `/proc/self/maps`.

### 4.7 The mechanism: `default_node` selects the adapter that owns host memory (MEASURED, gdb)
- **Change:** break after `topology.cpp:857` and overwrite
  `dxg_runtime->default_node`, with both GPUs visible.

| default_node | device used | 10.1 | 10.2 |
|---|---|---|---|
| 1 (iGPU, stock) | gfx1201 | 0/3 (stall) | 0/3 (stall) |
| **2 (dGPU)** | **gfx1201** | **3/3** | **3/3** |
| 2 (dGPU) | gfx1036 | 0/3 (`CreateContext fail c000000d`) | 0/3 (same) |

- **Result:** changing that one integer fixes the dGPU and breaks the iGPU.
  Whichever adapter does not own host memory cannot run work.
- **Source path** (identical in 10.1 and 10.2):
  - `memory.cpp`, `hsaKmtAllocMemory` path: `node = (PreferredNode < CpuNodes()) ? dxg_runtime->default_node : PreferredNode; dev = get_wddmdev(node); dev->CreateGpuMemory(...)`.
  - `wddm/gpu_memory.cpp`, `GpuMemory::MapGpuVirtualAddress`: maps through
    `device_->PagingQueue()` only.
  - `openclose.cpp`, `ReserveSvmSpace`: *reserves* the VA on every adapter,
    which is why there is no CPU-side failure.
  - `memory.cpp`, `hsaKmtMapMemoryToGPUNodes`: for an allocation already in the
    map that is not a userptr, returns `*AlternateVAGPU = MemoryAddress` without
    reading `NodeArray`. No peer mapping is ever made.
  - `topology.cpp:857`: `dxg_runtime->default_node = dxg_topology->numa_node_count_;`,
    the first adapter.
- **Upstream confirmation:** `876999344f` (#13442) says it in its own words:
  "Map DXG system memory onto multiple GPUs … Every enumerated GPU is recorded
  in the default node list." `a5c2bcbd96` (#14793) fixes follow-up multi-GPU
  regressions in that change. Both are after `therock-10.2`.

### 4.8 Why `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` did not help (MEASURED, source)
- `ROCR_VISIBLE_DEVICES` hides the agent inside ROCr only. librocdxg still
  opens both adapters.
- librocdxg parses the variable itself in `init_vars_from_env`
  (`openclose.cpp`). The comment says it adds 1, but the code does not.
- The value is then unconditionally overwritten at `topology.cpp:857`. Host
  memory therefore still lands on the iGPU.

### 4.9 The 10.0 vs 10.1 enumeration difference (MEASURED)
- 10.0 / 1.2.2 enumerates only the 9070 XT. `shared/src/platform.cpp`
  `queryLinkedDevicesInLdaChain` rejects any adapter whose device ID is not in
  its gfxip table, and 0x13C0 is not in it. 1.2.2 also submits through SWS on
  this card.
- The in-tree thunk (`WDDMCreateDevices`, `EnumAdapters3` with
  `IncludeComputeOnly`) accepts 0x13C0.

### 4.10 Princess-Luna: mechanism (MEASURED, gdb on 10.2)
Breakpoints on `ComputeQueue::Submit` (`q=…7700`):

```
SUBMIT ib_size=114 frame_wi=5 sync_point=4 wptr=7 ...
SUBMIT ib_size=18c frame_wi=7 sync_point=5 wptr=7 ... atomics=0 hws=1
[Process] GPU fence timeout after 30000ms — possible device fault (sync_addr=6 expected=7)
```

- Packets 6 and 7 (the memset fill-blit and the spin kernel) were merged into
  one submission whose fence ordinal is 6.
- The GPU signalled 6: all of its work was done.
- `Process()` waits `while (*sync_addr < cmdbuf_aql_frame_write_index)`, which
  is 7. That value is never signalled.

### 4.11 Princess-Luna: the wait is unsatisfiable, not slow (MEASURED)
| Setting | Result |
|---|---|
| `ROCR_DISABLE_WAIT_TIMEOUT=1` | Permanent hang (killed at 45 s) instead of the 30 s error |
| `AMD_SERIALIZE_KERNEL=3` alone | Still fails |
| `AMD_SERIALIZE_COPY=3` alone | Fixes this two-packet repro: memset is synced before the kernel, so nothing merges |
| Both (user's earlier suite run) | Fixes the suite at about 26× the wall time, because no two packets are ever pending together |

### 4.12 Princess-Luna: the 3-byte patch is decisive (MEASURED)
- **Patch:** in a copy of the 10.2 `librocdxg.so.1.1.0`, change the `disp32` of
  the three `mov 0xc0(%rbx),…` loads in `ComputeQueue::Process()` at
  0x2b7dd, 0x2b814 and 0x2b862 to `0xb8`. In `ComputeQueue`,
  `cmdbuf_aql_frame_write_index` is at offset `0xc0` and `sync_point` at
  `0xb8`, identified from the disassembly. The result is semantically
  `e24fb12722`. The copy is at
  `~/rca-10.2/patched/librocdxg.so.1.1.0-e24fb127`, served through the farm
  `/tmp/r102/rca/farm102p` and the root `/tmp/r102/rca/root102p`.
- **Results:**
  - repro: 3 of 3 runs pass;
  - `test_autodiff_spectral_target_binding.py`: **43 passed in 20.5 s**.
    Stock 10.2 failed `test_rocm_stft_noncontiguous_runtime_executes_layout_abi`
    in the same session, after 10 passes with `-x`;
  - full unit sweep: §4.13.

### 4.13 Princess-Luna full unit sweep, 10.2 + patched librocdxg (MEASURED)
Command: `tests/unit -m "not slow"`, with `ROCM_PATH` and `LD_LIBRARY_PATH`
pointed at `/tmp/r102/rca/root102p`. Loaded libraries were checked through
`/proc/self/maps`: the patched rocdxg plus the 10.2 hip and hsa.

**Run 1** (`sweep102p.sh`, log `/tmp/r102/rca/luna_sweep102p.log`): **78 failed /
35871 passed / 5547 skipped in 2620 s**. The 10.1 reference sweep was 9 failed /
35952 passed in 24:43, all 9 in `test_runtime_profiler_trace.py`. Attribution of
the 78:

| Group | Count | Cause | Evidence |
|---|---|---|---|
| Isolated-worker tests (`native_isolated_ann`, `isolated_{rocm,cuda}_attention`, `rocm_sparse_runtime`) | about 14 | **Harness artifact, not ROCm.** The wrapper `pyrun.py` called `pytest.main` with no `if __name__ == "__main__"` guard. A `spawn` worker re-imports `__main__`, so each worker re-ran pytest instead of serving and timed out | The same files fail 14–15 on **10.0** through `pyrun.py`. Through a guarded wrapper (`pyrun2.py`) they pass on 10.0 (61 passed) **and** on patched 10.2 |
| `dk1`–`dk4` `*_perf_baseline_is_bounded` | 4 | **Real 10.2 cost:** the 50 ms completion poll (§4.15). Overhead was 352–557 ms against a 20 ms ceiling | They fail on patched 10.2 and pass on 10.0 in the same A/B (`ab_core-10.0.log` 61 passed; `ab_root102p.log` 4 failed / 57 passed) |
| One `FaultMonitorThread` stall, then the HIP context was poisoned for the rest of the process | about 60: `test_scheduled_matmul_consumers` 27, `training_loss_{adamw,sgd}_compiled` 22, `ssm_*` 7, `w4_effects_physical_family` 4 | The first is a 30 s stall (`rptr=21683 wptr=21685`, queue at a Barrier-AND packet with a dependent signal) in `test_gfx1151_scheduled_matmul_executes_the_selected_panel[shape0]`, a synthetic `MEMORY_APERTURE_VIOLATION`. Every later in-process failure is "hipInit failed" or "HIP runtime unavailable" | The failing test passes alone, 2 of 2, and its whole file passes (129 passed). An `idle100` run of 8963 synchronous launches (about 18k AQL packets, 900 s) saw no stall |

The stall in run 1 **cannot be attributed cleanly**. The unguarded wrapper let
worker processes re-run the suite on the GPU at the same time as the parent.
Run 2 repeats the sweep with the guarded wrapper:

**Run 2** (`sweep102p2.sh`, `pyrun2.py`, log
`/tmp/r102/rca/luna_sweep102p2.log`): **1461 failed / 34265 passed / 5770 skipped in
1587 s, rc=1.** Loaded libraries were verified: the patched rocdxg plus the 10.2
hip and hsa.

- There was again exactly one `FaultMonitorThread` stall, this time much earlier:
  - `rptr=4815 wptr=4816` stalled for 30000 ms;
  - it was followed by the synthetic `MEMORY_APERTURE_VIOLATION`;
  - the stall was in a different test, `test_model_attention_package.py`
    (`rocm sparse: hipMalloc failed`).
- The GPU hang analysis printed **"Queue … is idle"**. The hardware queue had
  drained, yet the monitor saw a one-packet `rptr < wptr` gap for 30 s.
- After that point every in-process ROCm test failed with
  `hipInit failed` or `KeyError: 'output'`. That is why the count reached 1461.
- No isolated-worker artifact this time (guarded wrapper).

**Conclusion (MEASURED):** the 3-byte comparand patch removes the
deterministic fence-ordinal failure. It does **not** make 10.2 usable on Luna.

- A second, intermittent stall remains in long-lived processes. Measured
  landings: after about 21.7k packets in run 1 and about 4.8k in run 2, in
  different tests. Neither test fails when run alone.
- The idle queue with a one-packet gap fits a lost completion or a
  read-pointer update race in the no-atomics HWS path. That is INFERRED: the
  mechanism is not identified. This defect may or may not be fixed by further
  `develop` commits. Untested.
- The ROCm 10.1 full sweep on the same box (9 failures, all profiler-trace)
  shows no such stall.


### 4.14 Hypotheses refuted
| Hypothesis | Result |
|---|---|
| `FaultMonitorThread` false-fires after a queue idles more than 30 s | Refuted: `idle100 3 35 500` on patched 10.2 passed 3 of 3 launches across two 35 s idles |
| ASLR or VA range | Refuted (4.4) |
| ROCr 10.1+ is the regression on Tajasarus | Refuted (4.3) |
| Device libraries or `ld.lld` | The user's earlier swap test, together with 4.12 (only librocdxg was changed) |
| Windows TDRs | No `amd*` / Display / dxgkrnl / LiveKernelEvent / WHEA System-log events in 6 h on Tajasarus or 24 h on Princess-Luna (read-only `Get-WinEvent`) |

### 4.15 A secondary 10.2 cost on no-atomics devices (MEASURED)
- 10.2 (and `e24fb12722`) replace the KMD wait `CpuWait` with a
  `sleep_for(50ms)` poll on no-atomics devices.
- **Measured on Luna:**
  - a 200 ms spin takes 0.251 s per launch on patched 10.2, against 0.200 s on
    10.0 and 10.1;
  - a 500 ms spin takes 0.601 s;
  - the spectral file takes 20.5 s, against 8 s on 10.0;
  - `idle100 N 0 0` (memset plus empty spin, synchronised after each launch)
    takes a flat **0.100 s per launch**, which is two 50 ms polls. Over 8963
    launches in 900 s there was no stall;
  - Tessera's four `dk*_perf_baseline_is_bounded` tests fail on patched 10.2
    with 352–557 ms of launch overhead against a 20 ms ceiling. They pass on
    10.0 in the same A/B run.
- So the patched library is a **correctness probe, not a usable runtime**. Any
  10.2-based thunk on a no-atomics device inherits this cost. That includes
  upstream `e24fb12722`, INFERRED from the same `sleep_for` in its source.
- **Expected impact (INFERRED):** latency-bound workloads on the APU will be
  slower under any 10.2+ thunk until this changes.

---

## 5. Root cause per box

### 5.1 Princess-Luna: fence-unit mismatch in the AQL→PM4 translator (high confidence)
1. **`b0aa8f2a37`** (#7016, WSL2 profiling for RDNA3) added
   `CmdbufFrameRing`. `Submit()` now signals `NextFenceValue(sync_point)`, the
   submission ordinal, where it used to signal `cmdbuf_aql_frame_write_index`.
2. **`f36603ec78`** (#11344, gpu error handling in the WSL dxg layer)
   rewrote the no-atomics completion wait as a 30 s loop. The loop still
   compares against `cmdbuf_aql_frame_write_index`.
3. `SwitchAql2PM4()` merges consecutive dispatches that have no completion
   signal while the hardware queue is busy. From then on the ordinal lags the
   packet count, so the next completion-signalled wait never finishes. After
   30 s it returns `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`; CLR reports
   700 and the HIP context is dead for the rest of the process.
4. **Scope.** It affects only queues with `platform_atomic_support_ == 0`.
   - Every Ryzen APU, which matches #10097's list
     gfx1150/1151/1152/1103/1153.
   - Not the 9070 XT. Its KMD reports atomics, so its frames use `ATOMIC_MEM`
     and never enter this branch.
   - Why the failures were "intermittent": merging depends on timing. A tiny
     fill-blit followed by a kernel on a busy queue is the common trigger,
     which matches `__amd_rocclr_fillBufferUnAligned` being the first victim.
5. **Fix:** `e24fb12722` (#13593, JIRA ROCM-33035), on develop since
   2026-10-16 and not in `therock-10.2`. TheRock #10097 carries no root cause
   or fix link; this is both.

### 5.2 Tajasarus: host memory is mapped only on the first enumerated adapter (high confidence)
1. The 10.1+ in-tree thunk enumerates the gfx1036 iGPU (10.0's 1.2.2 filtered
   it out) and makes it `wdevices_[0]`.
2. `default_node = numa_node_count_` (`topology.cpp:857`), so the iGPU owns
   every host-memory allocation: signals, kernarg, the loader blit code object,
   queue-adjacent buffers.
3. Each allocation is mapped only into the owning adapter's GPU VA. Peer
   mapping is a no-op (`hsaKmtMapMemoryToGPUNodes`).
4. **On the dGPU.** The first dispatch is the loader blit. It touches the
   completion signal with `ATOMIC_MEM`, and in 4.5 the HIP queue's context
   creation was also rejected. Those accesses hit VAs reserved but unmapped on
   the dGPU's adapter. The queue stops (`rptr` frozen), and WSL gets no fault
   event: `RegisterEvent` is a no-op on Linux in 10.2, per the "No KMD events on
   Linux" comment.
5. **Symptoms by version.** 10.1 waits forever. 10.2's `FaultMonitorThread`
   labels the stall an aperture violation after 30 s.
6. **INFERRED:** that the exact faulting access is the signal `ATOMIC_MEM`.
   The GPU stops in that frame, but no GPU fault address was readable (no KFD
   under WSL, no event-log entry).
7. **MEASURED:** the dependency on which adapter owns host memory (4.6, 4.7).
8. **Fix:** `876999344f` (#13442) plus `a5c2bcbd96` (#14793), on develop since
   November 2026. Workaround: make the dGPU the only, or the first, adapter
   the thunk sees (§7).
9. Any multi-AMD-GPU WSL host is affected, not just iGPU+dGPU (INFERRED from
   the code path). The secondary symptom in 4.5 (`CreateContext` →
   `STATUS_INVALID_PARAMETER` on the non-owning adapter) is consistent with
   the same cause but was not isolated further.

---

## 6. What is and is not ruled out

**Ruled out (MEASURED):**
- CLR and HIP as the cause on either box.
- ROCr (`libhsa-runtime64`) as the cause on Tajasarus.
- Device libraries and the compiler.
- ASLR and VA placement.
- iGPU *compute* interference. The iGPU runs fine; the problem is memory
  *ownership*.
- The idle-stall false positive.
- Every environment knob in the prompt's no-effect list, now explained:
  - none of them changes `default_node`;
  - none of them changes the fence comparand;
  - `ROCR_VISIBLE_DEVICES` is overwritten (4.8);
  - `HSA_USE_SVM` is forced false in 10.2 (`&& false` in `init_vars_from_env`).

**Not ruled out or unexplained:**
- **Luna, second defect.** With the comparand fix applied, an intermittent 30 s
  stall remains:
  - one packet outstanding on a queue the hang analysis reports as idle;
  - it struck after about 21.7k and about 4.8k packets in two full sweeps, in
    two different tests;
  - it never reproduced in isolation, including 8963 synchronous launches
    (§4.13).

  The mechanism is not identified. Candidates (INFERRED): a lost completion or
  read-pointer update race in the no-atomics HWS path, or contention between
  `FaultMonitorThread` and the 50 ms poll. Whether `develop` or a 10.3 nightly
  fixes it was not tested.
- Tajasarus occasionally succeeded with the iGPU visible: about 3 of 30
  unattached runs (one 10.1 run; two consecutive 10.0-ROCr + 10.1-rocdxg runs).
  Zero of 22 succeeded under gdb. The cause is not identified. Plausible
  candidates (INFERRED, untested): a stale GPU TLB or page-table entry left in
  the dGPU's VA by an earlier process, or KMD residency timing.
- The exact faulting address on the dGPU. No fault reporting is available
  under WSL.
- Whether disabling the iGPU in Windows Device Manager or the BIOS fixes
  Tajasarus. INFERRED yes, since the shim is equivalent at the enumeration
  layer; untested because it needs the owner.
- Whether a 10.3 nightly contains both fixes. Not downloaded or tested.

---

## 7. Workarounds

| Workaround | Box | Works? | Cost |
|---|---|---|---|
| **Stay on ROCm 10.0** | both | Yes. Fleet baseline; measured again this session | None now; misses 10.1+ features |
| ROCm 10.1 | Luna | Yes (full sweep, no GPU faults) | Tajasarus hangs; mixed-version fleet |
| ROCm 10.1 | Tajasarus | **No** (hangs) | |
| 10.2 + `AMD_SERIALIZE_KERNEL=3 AMD_SERIALIZE_COPY=3` | Luna | Yes; prevents all merging | About 26× slower (209 s vs 8 s) |
| 10.2 + `AMD_SERIALIZE_COPY=3` alone | Luna | Partial: fixes memset→kernel only, not the suite | |
| 10.2 + `ROCR_DISABLE_WAIT_TIMEOUT=1` | Luna | **No**: turns the error into a permanent hang | |
| 10.2 + patched librocdxg (3 bytes, `e24fb127` semantics) | Luna | Correctness yes (repro, spectral file); see 4.13 for the sweep | Unsupported binary patch; **+50 ms per signalled wait, 100 ms per synchronous launch** (4.15), so it fails Tessera's launch-overhead ceilings; must be re-derived per build. Diagnostic only |
| 10.1/10.2 + dxcore shim hiding the iGPU (`SHIM_DROP=0`, `LD_LIBRARY_PATH=/tmp/r102/rca/dxshim:…`) | Tajasarus | Yes (16 of 16 runs; 107 of 107 tests on 10.2) | Interposes a WSL system library; fragile against `libdxcore` updates; experimental only |
| Disable the gfx1036 iGPU in Windows or BIOS | Tajasarus | INFERRED yes | Owner action; loses the iGPU for display |
| `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` | Tajasarus | **No** (4.8) | |
| SDMA, kernarg, interrupt, XNACK, MWAITX, CU-mask, SVM, ZFB, fragment-allocator knobs | both | **No** | |
| Tessera without any shim on 10.1+ | Tajasarus | Also wrong device: `_rocm_live_arch()` reads device 0 = gfx1036 | Would need `HIP_VISIBLE_DEVICES=1`, and that still hangs |

---

## 8. Recommendation for the Tessera fleet pin

> **Superseded 2026-12-13.** Item 1 is replaced by §11: run 10.2 through the
> patched-librocdxg root. Items 2–4 still hold. Item 2's gates are now the
> criteria for returning to a stock install (§11.5).

1. **Keep `ROCM_PATH` pinned to `/opt/rocm/core-10.0` on both AMD boxes.** Do
   not move the pin to 10.1 or 10.2. Do not let `/opt/rocm/core` (alternatives
   → 10.2) leak into any lane. Tessera code that resolves `/opt/rocm/core` or
   `/opt/rocm/lib` instead of `ROCM_PATH` will silently pick up 10.2.
2. **Re-evaluate on the first release that contains both `e24fb12722` and
   `876999344f` + `a5c2bcbd96`.** Expected: 10.3. Acceptance gates:
   - Luna `idle100 3 0 200` and the spectral file pass with no serialization
     env;
   - Tajasarus `probe100 1 3 0` passes with the iGPU visible;
   - both full sweeps are clean. On Luna that includes **no** `FaultMonitorThread`
     stall, because the residual intermittent stall in §4.13 is not covered by
     any known upstream commit;
   - Tessera's `dk*` launch-overhead ceilings pass, since the 50 ms poll cost is
     in §4.15;
   - Luna dispatch latency is measured against 10.0 (§4.15).
3. **Record evidence per device.** A 10.x result on gfx1151 says nothing about
   gfx1201, and the reverse also holds. The two bugs have disjoint triggers:
   no platform atomics versus more than one AMD adapter.
4. **Tessera-side note, independent of ROCm.** On Tajasarus under any 10.1+
   runtime, HIP device 0 is the iGPU. Anything that infers the live arch from
   device 0 must pin the device explicitly once the pin moves.

---

## 9. Upstream bug report drafts (NOT filed)

### 9.1 TheRock #10097 root cause (comment draft for the existing issue)

**Title:** Root cause for #10097: no-atomics completion wait compares fence
ordinal against packet count (fixed on develop by rocm-systems #13593; not in
10.2.0)

**Environment:**
- Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151);
- Windows driver 32.0.32029.2010 (KMD 2620);
- WSL2 Ubuntu 26.04;
- ROCm 10.2.0 (HIP 7.17.26434, librocdxg 1.1.0 from `therock-10.2`);
- HWS + AQL→PM4 path, `platform_atomic_support=0`.

**Repro:** on one stream, `hipMemset(d,0,4)` then a kernel lasting at least
100 ms, then `hipDeviceSynchronize()`. Repeat twice.

**Expected:** completes in about 0.2 s per iteration.

**Actual:**
```
[Process] GPU fence timeout after 30000ms — possible device fault (sync_addr=6 expected=7)
[HandleError] error 41, sig_val 536870912
hipDeviceSynchronize: an illegal memory access was encountered
```
- With `ROCR_DISABLE_WAIT_TIMEOUT=1`: hangs forever.
- With `AMD_SERIALIZE_COPY=3`: passes.

**Analysis:**
- `b0aa8f2a37` (#7016) made the monitored fence count submissions
  (`CmdbufFrameRing::NextFenceValue`).
- `ComputeQueue::Process()` (no-atomics branch, `f36603ec78` #11344) waits for
  `*sync_addr >= cmdbuf_aql_frame_write_index`, which counts packets.
- After `SwitchAql2PM4()` merges two packets into one submission, the wait
  cannot finish.
- gdb: `frame_wi=7 sync_point=5` at submit, then `sync_addr=6` final.

**Fix:** `e24fb12722` (#13593). Patching only that comparison into the shipped
10.2 binary fixes the repro and the affected test suite. Please backport to a
10.2.x patch release. Note also that the replacement 50 ms `sleep_for` poll
adds up to 50 ms latency per signalled packet compared with 10.1's KMD wait.

### 9.2 New issue: multi-AMD-adapter WSL hosts cannot run kernels on any GPU but the first

**Title:** [WSL2] 10.1/10.2: kernels hang on the dGPU when an AMD iGPU is also
present (host allocations mapped only on first adapter; fixed on develop by
#13442/#14793)

**Environment:**
- Ryzen 7 9800X3D (Raphael iGPU gfx1036, DEV_13C0, driver 32.0.21045.29003)
  plus RX 9070 XT (gfx1201, DEV_7550, driver 32.0.32029.2010);
- WSL2 Ubuntu 26.04;
- ROCm 10.1.0 and 10.2.0;
- ROCm 10.0.0 (librocdxg 1.2.2) works.

**Repro:** any HIP program on the 9070 XT, for example `hipSetDevice(1)` plus
one kernel launch.

**Expected:** runs, as on 10.0.

**Actual:**
- 10.1: hang in `ExecutableImpl::Freeze → BlitKernel::SubmitLinearCopyCommand`
  (first dispatch never retires).
- 10.2: after exactly 30 s,
  `[FaultMonitorThread] GPU stall detected: rptr=3 wptr=4 …`, then
  `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, then abort.
- `ROCR_VISIBLE_DEVICES=1` and `HIP_VISIBLE_DEVICES=1` have no effect.

**Analysis:**
- Host-node allocations are created on `dxg_runtime->default_node`, which
  `topology.cpp:857` sets to the first enumerated adapter (the iGPU).
- They are mapped only in that adapter's GPU VA (`GpuMemory::MapGpuVirtualAddress`).
- `hsaKmtMapMemoryToGPUNodes` ignores `NodeArray` for existing allocations.
- Hiding the iGPU from `D3DKMTEnumAdapters3` makes 16 of 16 runs pass.
- Setting `default_node` to the dGPU in gdb makes the dGPU pass (6 of 6) and
  the iGPU fail (`CreateContext` → `c000000d`).
- 1.2.2 avoided this only by filtering DEV_13C0 out.

**Fix:** develop `876999344f` (#13442) plus `a5c2bcbd96` (#14793). Please ship
them in a 10.2.x patch release, or document "one AMD adapter only" for WSL in
10.1 and 10.2.

**Secondary issues found while debugging:**
- the `ROCR_VISIBLE_DEVICES` parsing in `init_vars_from_env` is dead code
  (overwritten later) and does not do the `+1` its comment describes;
- the default `MEMORY_APERTURE_VIOLATION` label in `FaultMonitorThread`
  misdiagnoses plain stalls; develop `f7e9a6d365` and `c1372bdff4` address the
  stall detector.

---

## 10. Artifacts

| Box | Path |
|---|---|
| Note | Tajasarus `/tmp` was wiped by a WSL restart on 2026-12-13, so its `/tmp/r102/rca/` entries below no longer exist. The §11 build and logs are under `~/rocdxg-up/` on both boxes |
| Tajasarus | `/tmp/r102/rca/` (`probe.hip`, `run3.sh`, gdb scripts `g1`–`g12.gdb`, `dxshim/`, farms `farm1xx*`); gdb 17.1 unpacked rootless at `~/rca-10.2/gdb/root` |
| Princess-Luna | `/tmp/r102/rca/` (`idle.hip`, `farm102p`, `root102p`, `pyrun.py`, `luna_sweep102p.log`); `~/rca-10.2/patched/librocdxg.so.1.1.0-e24fb127` |
| Mac | Source diffs under `/private/tmp/claude-501/s/873159634807/scratchpad/src/` (`dxg_101_102.diff`, `t101/`, `t102/`, `lrd/`) |

---

## 11. Resolution 2026-12-13: ROCm 10.2 with a source-built librocdxg

**This section supersedes the §1 fleet recommendation and §8.1.** Both AMD
boxes now run ROCm 10.2. The 10.2 runtime is unchanged. Only `librocdxg` is
replaced, with a build of the 10.2 source plus the upstream fixes from §5.

### 11.1 What is built

`scripts/rocdxg/build_librocdxg_wsl.sh` builds it without root. It starts from
`rocm-systems` tag `therock-10.2` (commit `43fa692e56`) and applies
`scripts/rocdxg/patches/`:

| Patch | Source | Fixes |
|---|---|---|
| 0001 | cherry-pick of `e24fb12722` (#13593) | Luna fence-ordinal wait (§5.1) |
| 0002 | cherry-pick of `876999344f` (#13442); the `openclose.cpp` conflict is resolved as upstream did, by deleting the `ROCR_VISIBLE_DEVICES` `default_node` block | Tajasarus host memory mapped on one adapter only (§5.2) |
| 0003 | cherry-pick of `a5c2bcbd96` (#14793) | regressions from 0002 |
| 0004 | local port of develop `f7e9a6d365` and `c1372bdff4` | see below |

Patch 0004 makes two changes in `wddm/queue.cpp`:

- **Completion wait.** `ComputeQueue::Process` waits on the KMD fence with
  `CpuWait` again, in place of the 10.2 50 ms `sleep_for` poll. That poll was
  the §4.15 cost: it failed the four `dk*_perf_baseline_is_bounded` tests at
  352–557 ms.
- **Stall monitor.** `FaultMonitorThread` counts progress of either `rptr` or
  the fence. On a stall it re-arms the 30 s window, up to 10 windows. It
  reports `GPU hang timeout` (`HSA_STATUS_ERROR_EXCEPTION`) only after all 10
  pass with no progress.

Stock 10.2 prints `GPU stall detected … possible device memory fault`. That
message in a log means the stock library was loaded.

develop's own librocdxg was **not** used. `HsaNodeProperties` grew 12 trailing
bytes on develop (`NativeSDMASupported`, `NativeSDMAEpilogueBytes`,
`MaxPhysCUperEngine`), so it would overrun the 10.2 runtime's buffer on every
`hsaKmtGetNodeProperties` call. The script also checks that the built
library's exported symbols match the stock one's.

Other inputs:

- the Windows SDK `Include/10.0.28000.0/shared` headers (`d3dkmthk.h`);
- `libwkmi.a`, which is DVC-tracked. It is fetched by md5
  (`53126f6263d5ca1381b84e8a637e6a1e` at the 10.2 tag) from AMD's public
  `therock-dvc` bucket.

The root `~/rocdxg-up/root102fix` symlinks the stock install, with two real
files:

- `lib/librocdxg.so.1.1.0`: ROCr dlopens `librocdxg.so` from the directory of
  `libhsa-runtime64`.
- `bin/rocprofv3`: see §11.4.

The validated library has md5 `48f26594967a6c9e47251ff753acce37`, and the same
file is on both boxes. A rebuild with the script is not byte-identical: its
build ID and embedded source path differ. A script rebuild on Luna produced the
same disassembly and the same `.text`, `.rodata` and `.data` sizes, then loaded
and initialized HIP.

### 11.2 Validation (MEASURED)

| Check | Princess-Luna (gfx1151) | Tajasarus (gfx1201) |
|---|---|---|
| Deterministic repro | `idle100 4 2 500`: 4 of 4 clean; stock fails launch 1 | `devprobe 1`: 20 of 20 clean, with the iGPU visible; the iGPU also runs |
| `dk*_perf_baseline_is_bounded` | 4 passed | — |
| Full `tests/unit -m "not slow"` sweep at main `6b487c95b` | **35,981 passed / 5,515 skipped / 0 failed** in 25:07; the 10.0 baseline was 35,981 / 5,515 / 0 | **36,923 passed / 4,567 skipped / 4 failed** in 23:48; the 10.0 baseline was 36,927 / 0 failed |
| Stall messages in the sweep log | 0 | 0 |

All 4 Tajasarus failures were environment settings, not the runtime:

- 3 in `test_rocm_mlir_to_hsaco.py`. `scripts/_rocm_env.sh` puts
  `$ROCM_PATH/lib/llvm/bin` first on `PATH`, and under 10.2 that `mlir-opt` is
  AMD LLVM 24.0.0git, which cannot parse Tessera's 23.1.1 output.
- 1 in `test_rocm_wmma_execute_compare.py`. hipcc auto-detects the first GPU,
  the gfx1036 iGPU.

With `TESSERA_MLIR_OPT` set to the pinned `mlir-opt` and
`HCC_AMDGPU_TARGET=gfx1201`, all 4 pass.

The §4.13 intermittent stall did not recur in either full sweep. Patch 0004
explains a stall that still makes progress. It does not explain a lost
completion, so the §4.13 mechanism stays **unidentified**. A real hang would
now report after 300 s instead of 30 s.

**Scope of the evidence.** The sweeps ran on build trees configured and
compiled with ROCm 10.0 (HIP 7.15), against the 10.2 runtime and the new
librocdxg. A tree configured against 10.2's own hipcc and AMD clang was not
swept.

### 11.3 Per-box environment (`~/.config/tessera/env.sh`)

Both boxes:

- `ROCM_PATH=$HOME/rocdxg-up/root102fix`;
- `TESSERA_MLIR_OPT` set to the pinned LLVM 23.1 `mlir-opt`.

Tajasarus also sets:

- `HIP_VISIBLE_DEVICES=1`: under 10.2 the iGPU is HIP device 0;
- `HCC_AMDGPU_TARGET=gfx1201`.

The previous 10.0 env is kept as `env-rocm100-20261213.sh` on each box. An
unset `ROCM_PATH` makes `_rocm_env.sh` select `/opt/rocm/core`, which is the
stock, broken 10.2.

### 11.4 Profiling under WSL2 (MEASURED)

`rocprofv3` 1.4.2 with `HSA_ENABLE_DXG_DETECTION=1` works on both chips once
it loads the same librocdxg:

- `--kernel-trace` gives device timestamps;
- `--pmc` counters (`SQ_WAVES`, `SQ_INSTS_VALU`, `SQ_BUSY_CYCLES`, `GL2C_HIT`,
  `FETCH_SIZE`, `TCP_REQ`, `GRBM_GUI_ACTIVE`, `SQC_ICACHE_HITS`) read correct
  values. For example, `FETCH_SIZE` reads 12,290 KB against 12,288 KB for
  3 × 4 MB;
- `--att` decodes per-instruction latency and stall.

Two Luna oddities:

- `SQ_WAVES` counted 2 of 3 dispatches;
- `TCP_REQ` reads 0 on Luna.

This replaces the "profiler attribution blocked on WSL2" statement for these
two boxes.

**Trap.** `librocprofiler-sdk.so` dlopens librocdxg itself, from the directory
the `rocprofv3` script resolves from its own real path. A symlinked script
therefore makes the profiled process load the **stock** librocdxg, silently:

- every SQ, GL2C and TCP counter then reads 0;
- on gfx1201 the kernel faults.

The root carries a real copy of the script. Check with `LD_DEBUG=libs`.

On Tajasarus, profile with both GPUs visible (unset `HIP_VISIBLE_DEVICES`) and
target device 1. With only the dGPU visible, rocprofv3 aborts with
`Could not set agent to be profiled`.

### 11.5 When to drop this

Return to a stock install on the first ROCm release that ships patches
0001–0003. Rerun the §8.2 gates on both boxes, and check the §4.15 wait cost
in that release's source. The per-device rule (§8.3) still holds.
