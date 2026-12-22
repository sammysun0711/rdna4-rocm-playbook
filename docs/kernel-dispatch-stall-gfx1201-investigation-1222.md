# Kernel Post-Dispatch Idle Stall (≥ 1.05 ms) Investigation on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4)

**Date:** 2026-12-22

**Target GPU:** AMD Radeon RX 9070 XT (`gfx1201` / RDNA4, 64 CUs / 128 SIMD32, 317 W TBP)

**Environment:** ROCm 10.2.0 (`rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`), PyTorch `2.14.0+rocm10.2.0`, `flydsl 0.5.5`

**Related Report:** [`fp8-gemm-gfx1201-investigation-1216.md`](./fp8-gemm-gfx1201-investigation-1216.md)

**Reproducer Suite:** [`scripts/dispatch-stall/README.md`](../scripts/dispatch-stall/README.md)

**Interactive Perfetto Trace:** [`stall_repro_results_gfx1201.pftrace`](../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace) ([Open in Perfetto UI](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace))

**Upstream Issue Tracking:** [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775) · [`ROCm/amdgpu#248`](https://github.com/ROCm/amdgpu/issues/248)

**Host Kernel Patch:** [`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch)

### Contents
- [1. Executive Summary](#1-executive-summary)
- [2. RDNA4 (`gfx1201`) WMMA Utilization Metric](#2-rdna4-gfx1201-wmma-utilization-metric)
- [3. Controlled Experiments: FlyDSL vs. Original HIP](#3-controlled-experiments-flydsl-vs-original-hip-cold80-2-rotating-slots)
- [4. Direct Hardware-Timestamp Proof (`rocprofv3 --kernel-trace`)](#4-direct-hardware-timestamp-proof-rocprofv3---kernel-trace)
- [5. Layer-by-Layer Isolation Experiments (HIP → Raw HSA AQL → Hardware Queues)](#5-layer-by-layer-isolation-experiments-hip--raw-hsa-aql--hardware-queues)
- [6. `amdgpu` Kernel Driver Source Audit & Proposed Kernel Fix](#6-amdgpu-kernel-driver-source-audit--proposed-kernel-fix)
- [7. Immediate Userspace Mitigations (Verified Live)](#7-immediate-userspace-mitigation-sub-1-ms-chunking-verified-live)
- [8. Upstream ROCm Tracking & Practical Guidelines](#8-upstream-rocm-tracking--practical-guidelines)
- [9. Upstream Fix Summary, Verification Reproducer & Temporary Userspace Workarounds](#9-upstream-fix-summary-verification-reproducer--temporary-userspace-workarounds)

---

## 1. Executive Summary

When benchmarking identical FP8 GEMM kernels (`flydsl_fp8_gemm_gfx1201.py` and `fp8_gemm_gfx1201.hip`) on the RX 9070 XT (`gfx1201`), we observed a **2.4%–7.2% throughput drop (+295 to +465 µs per launch)** between short `iters=200` runs (269–276 TFLOPS) and long `iters=1000` back-to-back runs (254–261 TFLOPS).

Controlled experiments isolating **iteration count (200 vs. 1000)**, **timing loop (`per-iter-sync` vs. `back-to-back`)**, **live `amd-smi` telemetry**, **`WMMA_Util`**, and **`rocprofv3 --kernel-trace` hardware timestamps** separate two distinct effects:

1. **Primary Cause (-2.4% to -7.2%, +295 to +465 µs/launch): `gfx1201` ≥ 1.05 ms Post-Dispatch Stall ([`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775))**
   - On `gfx1201`, any kernel dispatch running **≥ 1.05 ms** is followed by a **~260–465 µs GPU-side idle window** before the next queued dispatch completes — even when the next kernel is already enqueued on the same stream (zero CPU launch wait).
   - **`per-iter-sync`** (`record(s); kernel(); record(e); sync()`) excludes this inter-dispatch window (it occurs while the host syncs outside `[s, e]`), measuring **true single-kernel `WMMA_Util = 90.2–91.6%`**.
   - **`back-to-back`** (`record(s); for N: kernel(); record(e); sync()`) bills N − 1 inter-dispatch stalls inside `[s, e]`, pulling apparent `WMMA_Util` down to **84.2–89.1%** at the exact same live SCLK (2306 vs. 2311 MHz; 2233 vs. 2239 MHz).
   - Both **FlyDSL** (+295–465 µs) and the **original HIP kernel** ([`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip), +293–442 µs, running as pure C++ HIP with **no `rocprofv3`** and **no `[queue-intercept]`**) exhibit the exact same penalty.

2. **Secondary Cause (-0.4% to -1.3%): Thermal Steady-State Leakage (`iters=200 → 1000`)**
   - Holding timing mode constant (`per-iter-sync`), extending `iters=200 → 1000` warms Hotspot (57–71 °C → 63–77 °C) and Mem (51–61 °C → 53–66 °C), raising static transistor leakage `P_static(T)` under the 316.5 W TBP cap and trimming `V_gfx` by 2–4 mV / SCLK by ~3–10 MHz.
   - True **`WMMA_Util` remains constant (91.6% → 91.4%)**, proving zero kernel-side stall degradation over long runs.

3. **Direct Cross-Arch & Bare-Metal Proof (§8):**
   - The exact same [`stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) binary hits **265.6 µs (Docker)** and **265.6 µs (bare metal)** on RX 9070 XT (`gfx1201`) vs. **0.0 µs on AMD Instinct MI308X (`gfx942`)** — ruling out containerization and consistent with the stall being specific to MES-scheduled queues rather than CDNA3 legacy HWS runlists.

4. **Leading Driver Hypothesis & Proactive `gfx1250` Driver Audit (§5–§6):**
   - **Per-queue, per-dispatch ~1 ms threshold (leading hypothesis: MES gang quantum):** Isolated as **100% per-queue** (`S1 gap_max = 2.4 µs`), **per-dispatch** (600 + 600 µs = 0/31 stalls), and exposed by `fence = AGENT/SYSTEM` (HIP/CLR default, even under `AMD_OPT_FLUSH=1`) or `completion_signal != 0` (`rocprofv3`, which shifts the stall from P+2 → P+1). The leading driver hypothesis (pending host-patched confirmation in §6.2) is the hardcoded `KFD_MES_GANG_QUANTUM = 10000` (1.0 ms) in `ROCm/amdgpu@f818e1c3fa05` (`kfd_device_queue_manager.c:add_queue_mes()`).
   - **CDNA5 (`gfx1250`) shares the same driver path in code:** `gfx1250` (`mes_v12_1`) is the first data-center CDNA GPU to enable MES and calls the same `add_queue_mes()` path in `ROCm/amdgpu` (silicon behavior on `gfx1250` itself is unmeasured here), making host-side verification relevant beyond RDNA4.

5. **Practical Decision Rule — Today vs. Upstream Fix (§7, §9):**
   - **Single-kernel `WMMA_Util` benchmarking:** use `per-iter-sync` (90–93% true util; `iters=200 → 1000` thermal soak is only -0.4% to -1.3%).
   - **Production HIP pipelines:** keep launches < 1.0 ms (8× 1024×8192²: 0.557 ms/chunk amortized, 4.459 ms total — -515 µs faster than 4× 2048×8192² at 1.244 ms/chunk amortized) or overlap 2 independent non-blocking streams (4.262 vs. 4.457 ms, **63–72%** recovered, 54.4 µs fork/join hidden).
   - **Low-level queued benchmarks:** raw HSA AQL `fence=NONE, sig=0` (4.143 ms / 265.38 TFLOPS, +0.8% vs. `per-iter-sync`) or `bar=0` + in-kernel atomic ordering (264.4 → 3.3–3.8 µs, **-99%**).
   - **Permanent upstream fix:** MES firmware skip-yield when uncontended (ideal root fix if MES quantum expiry is confirmed) + candidate `amdgpu.mes_gang_quantum_us` patch ([`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch)) for host verification / headless & `gfx1250` + `ROCm/rocm-systems` (`CLR` `fence=NONE` / `ROCR` quantum hint / `rocprofv3` signal handling).

![RX 9070 XT gfx1201 Post-Dispatch Idle Stall Summary](../logs/9070xt-1222-dispatch-stall/gfx1201-dispatch-stall-summary.svg)

---

## 2. RDNA4 (`gfx1201`) WMMA Utilization Metric

Adapting the `ROCm/FlyDSL` MFMA utilization metric (`指令数 × 指令时延 / 总时延`) to **RX 9070 XT (`gfx1201`, 64 CUs = 128 SIMD32 units)**:

- One `v_wmma_f32_16x16x16_fp8_fp8` (wave32) executes 2 × 16 × 16 × 16 = 8,192 FLOPs on **1 SIMD32** with an issue/throughput latency of **8 cycles/SIMD32** (`1,024 FLOPs/cycle/SIMD32`, `2,048 FLOPs/cycle/CU`).
- For a GEMM of shape (M, N, K):

```math
N_{\text{wmma,total}} = \frac{M}{16} \cdot \frac{N}{16} \cdot \frac{K}{16}, \qquad N_{\text{wmma,per-SIMD}} = \frac{N_{\text{wmma,total}}}{128}
```

```math
\text{WMMA Util} = \frac{N_{\text{wmma,per-SIMD}} \times 8\text{ cycles}}{T_{\text{kernel}} \times \text{SCLK}_{\text{Hz}}} = \frac{\text{Measured TFLOPS}}{131.072 \times \text{SCLK}_{\text{GHz}}}
```

This metric cleanly decouples **SMU clock droop** (where `WMMA_Util` stays flat while SCLK and TFLOPS move together) from **dispatch/execution stalls** (where `WMMA_Util` drops at constant SCLK).

---

## 3. Controlled Experiments: FlyDSL vs. Original HIP (`cold=80`, 2 Rotating Slots)

Both kernels use the exact same `128×256×128_2x4_gn8` Hybrid B-Preshuffle algorithm and uniform random FP8 inputs (`--rotating 512`, `cold=80`).

### 3.1 FlyDSL ([`flydsl_fp8_gemm_gfx1201.py`](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/8))

| Shape | Timing Mode | `cold / iters` | Mean Latency | TFLOPS | Live SCLK | Power / `V_gfx` | Hotspot / Mem | **`WMMA_Util`** |
|---|---|---|---:|---:|---:|---|---|---:|
| 8192 × 8192 × 8192 | `per-iter-sync` | 80 / 200 | 3.987 ms | 275.79 | *(ramp)* | 255 W | 57 / 51 °C | — |
| 8192 × 8192 × 8192 | `per-iter-sync` | 80 / 1000 | **4.027 ms** | **273.03** | 2311 MHz | 316.2 W / 813 mV | 63 / 53 °C | **90.2%** |
| 8192 × 8192 × 8192 | `back-to-back` | 80 / 1000 | 4.322 ms *(**+295 µs**)* | 254.40 | 2306 MHz | 316.7 W / 811 mV | 67 / 57 °C | 84.2% |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 200 | 16.334 ms | 269.26 | 2242 MHz | 316.6 W / 790 mV | 71 / 61 °C | **91.6%** |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 1000 | **16.406 ms** | **268.08** | 2239 MHz | 316.5 W / 788 mV | 77 / 66 °C | **91.4%** |
| 16384 × 16384 × 8192 | `back-to-back` | 80 / 1000 | 16.871 ms *(**+465 µs**)* | 260.68 | 2233 MHz | 316.4 W / 786 mV | 81 / 72 °C | 89.1% |

### 3.2 Original HIP ([`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)) — Pure HIP (No `rocprofv3`, No `[queue-intercept]`)

| Shape | Timing Mode | `cold / iters` | Mean Latency | TFLOPS | Live SCLK | Power / `V_gfx` | Hotspot / Mem | **`WMMA_Util`** |
|---|---|---|---:|---:|---:|---|---|---:|
| 8192 × 8192 × 8192 | `per-iter-sync` | 80 / 200 | 4.128 ms | 266.34 | 2308 MHz | 319.5 W / 825 mV | 56 / 50 °C | **88.0%** |
| 8192 × 8192 × 8192 | `per-iter-sync` | 80 / 1000 | **4.126 ms** | **266.49** | 2293 MHz | 316.4 W / 817 mV | 63 / 53 °C | **88.7%** |
| 8192 × 8192 × 8192 | `back-to-back` | 80 / 1000 | 4.419 ms *(**+293 µs**)* | 248.82 | 2289 MHz | 316.2 W / 814 mV | 68 / 57 °C | 82.9% |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 200 | 16.760 ms | 262.42 | 2214 MHz | 316.4 W / 791 mV | 71 / 61 °C | **90.4%** |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 1000 | **16.846 ms** | **261.07** | 2210 MHz | 316.4 W / 789 mV | 77 / 67 °C | **90.1%** |
| 16384 × 16384 × 8192 | `back-to-back` | 80 / 1000 | 17.288 ms *(**+442 µs**)* | 254.40 | 2200 MHz | 316.4 W / 786 mV | 81 / 72 °C | 88.2% |

*(Full raw output including kernel version `7.0.0-44-generic`, ROCm/HSA env vars (`ROCPROFILER_QUEUE_INTERPOSITION=0`), and GPU firmware IDs is archived in [`logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log`](../logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log).)*

---

## 4. Direct Hardware-Timestamp Proof (`rocprofv3 --kernel-trace`)

To verify that the gap is kernel-agnostic and triggered sharply at ~1.05 ms, we traced back-to-back PyTorch `x.mul_(1.0001)` launches (zero host sync between launches) across 128M BF16 elements (~0.88 ms) and 192M BF16 elements (~1.32 ms):

| Kernel (`x.mul_`) | Measured Kernel Duration | Hardware `gap_to_next` (`Start[i+1] − End[i]`) |
|---|---:|---:|
| 128M BF16 (< 1.0 ms, steady-state launches 4–8) | 878.0 – 881.4 µs | **12.9 – 13.8 µs** |
| 192M BF16 (> 1.05 ms, steady-state launches 11–18) | 1,319.2 – 1,322.8 µs | **277.2 – 313.6 µs** |

### Minimal Reproducer
```bash
HIP_VISIBLE_DEVICES=0 rocprofv3 --kernel-trace -d /tmp/rp_gap -o t --output-format csv -- python3 - <<'PY'
import torch
for n in (2**27, 3 * 2**26):  # ~0.88 ms vs ~1.32 ms
    x = torch.ones(n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        x.mul_(1.0001)
    torch.cuda.synchronize()
    for _ in range(6):
        x.mul_(1.0001)
    torch.cuda.synchronize()
PY
```

---

## 5. Layer-by-Layer Isolation Experiments (HIP → Raw HSA AQL → Hardware Queues)

To narrow the stall down from PyTorch/HIP all the way to the `amdgpu` driver / MES / CP firmware layer, we ran a systematic isolation matrix on this RX 9070 XT (raw logs: [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log) · [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log) · [`4_hsa_aql_bar0_atomic.log`](../logs/9070xt-1222-dispatch-stall/4_hsa_aql_bar0_atomic.log) · [`5_gemm_8192_aql_fence_matrix.log`](../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log) · [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)).

### 5.1 Multi-Stream & Runtime Isolation

*(Notation: **LPPP** = 1 **L**ong spin kernel L followed by 3 tiny timestamp **P**robe kernels P+1, P+2, P+3 queued back-to-back on the same stream; unprofiled `sig=0` exposes the ~265 µs stall before P+2 once per L — P+3 returns to ~3 µs — while `rocprofv3`/`sig=1` shifts it before P+1. For **LLLL** — consecutive L ≥ 1.05 ms kernels back-to-back — real HIP/PyTorch workloads such as 8192³ GEMM and `x.mul_` 192M pay the full **+232–314 µs stall on every L → L transition** because HIP/CLR emits `fence = AGENT/SYSTEM` and `rocprofv3` adds `sig = 1`; only raw HSA `fence=NONE, sig=0` or zero-memory `spin1` LLLL overlaps the window, see §5.3.)*

| Experiment | Result | What It Rules Out / Proves |
|---|---|---|
| **Two independent non-blocking streams** ([`gap_diag.hip`](../scripts/dispatch-stall/gap_diag.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): S0 2000 µs × 10, S1 500 µs × 30, 16 blocks each) | S1 `gap_p50 = 2.2 µs`, **`gap_max = 2.4 µs`** across all 30 launches | **Rules out GPU-wide stalls** (SMU, RLC, GFXOFF, global preemption). The stall is **100% per-queue / per-HQD**. |
| **HIP Eager vs. HIP Graph vs. High-Priority Stream** ([`gap_raw_aql.hip`](../scripts/dispatch-stall/gap_raw_aql.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): 1 block LPPP, L=1500 µs) | P+2 gap = **268.4 µs** (Eager) / **264.8 µs** (Graph) / **266.3 µs** (High-Prio) | **Rules out** host launch latency, stream priority, and eager vs. graph dispatch. |
| **HSA Queue Priority** ([`test_hsa_prio.cpp`](../scripts/dispatch-stall/test_hsa_prio.cpp), [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log): LOW / NORMAL / HIGH on raw AQL, L=1500 µs) | P+2 gap = **263.8 µs** (LOW) / **266.2 µs** (NORMAL) / **268.4 µs** (HIGH) | **Rules out** queue priority as a bypass for the ~1 ms stall threshold. |
| **Env knobs** (`HIP_FORCE_DEV_KERNARG=0`, `AMD_DIRECT_DISPATCH=0`, `HSA_ENABLE_SDMA=0`, `GPU_MAX_HW_QUEUES=1`) | P+2 gap remains **262.0 – 270.9 µs** in all cases | **Rules out** CLR kernarg/direct-dispatch/SDMA/queue-count settings. |
| **Cumulative vs. Per-Dispatch** ([`gap_cumulative.hip`](../scripts/dispatch-stall/gap_cumulative.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): 600 µs + 600 µs + P1 + P2, cumulative 1.2 ms) | `gaps = [3.9, 11.8, 11.8, 4.0 µs]` (**0/31** stalls > 100 µs) | Proves the ~1.05 ms timer is **per-dispatch** (resets between dispatches < 1.0 ms). |
| **Stall window absorption** ([`gap_cumulative.hip`](../scripts/dispatch-stall/gap_cumulative.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): 1500 µs + 500 µs + P1 + P2) | `gaps = [3.7, 17.0, 3.1, 3.8 µs]` (**no 265 µs gap**) | Confirms `ROCm/rocm-systems#13775`: unprofiled, a ≥ 300 µs kernel at +1 overlaps the ~265 µs window when `sig=0`. |

### 5.2 Raw HSA AQL Direct Ring Packets (Zero HIP, Zero CLR, Single Doorbell)

Writing 48 `hsa_kernel_dispatch_packet_t` (LPPP × 12) directly into an HSA AQL ring buffer and ringing `q->doorbell_signal` **once** ([`gap_hsa_direct.cpp`](../scripts/dispatch-stall/gap_hsa_direct.cpp) + [`raw_kernels.hip`](../scripts/dispatch-stall/raw_kernels.hip), [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log), no HIP/CLR/profiler):

| Raw HSA AQL Mode | L `dur_p50` | P+1 `gap_before` | P+2 `gap_before` | P+3 `gap_before` | Interpretation |
|---|---:|---:|---:|---:|---|
| L = 900 µs, `bar=1`, `fence=SYS`, `sig=0` | 900.1 µs | 12.6 µs | **4.4 µs** | 4.4 µs | Below 1.05 ms cutoff → no stall |
| L = 1500 µs, `bar=1`, `fence=SYS`, `sig=0` | 1500.1 µs | 17.4 µs | **264.4 µs** | 4.2 µs | **Reproduces exact stall below HIP/CLR** |
| L = 1500 µs, `bar=1`, `fence=NONE`, `sig=0` | 1500.1 µs | 15.9 µs | **266.4 µs** | 2.7 µs | **Not a cache flush / fence** (`fence=NONE` identical) |
| L = 1500 µs, `bar=0`, `fence=NONE`, `sig=0` | 1500.1 µs | -1498.7 µs *(overlap)* | **1.4 µs** | 1.4 µs | Concurrent wave launch (no barrier boundary) |
| L = 1500 µs, `bar=1`, `fence=SYS`, **`sig=1`** | 1500.1 µs | **281.7 µs** | 5.7 µs | 5.7 µs | **Explains `rocprofv3` shift:** attaching `completion_signal` moves the stall from P+2 to P+1 |

### 5.3 8192³ FP8 GEMM: `kernel_dur` vs. `gap_to_next` & AQL Fence/Signal Matrix

Measuring [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) (8192³, 40 iters, archived in [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)) both unprofiled and under `rocprofv3 --kernel-trace`:
- **Unprofiled:** `per-iter-sync` = 4.130 ms, `back-to-back` = 4.387 ms (+257 µs), `b2b+per-ev` = 4.419 ms (+290 µs), 2-stream ping-pong = 4.385 ms (+255 µs).
- **`rocprofv3` hardware timestamps:** `kernel_dur` is **4,087.5 – 4,153.4 µs** across all modes, and `gap_to_next` is **281.7 – 310.3 µs** — proving the kernel itself never slows down; 100% of the +257–291 µs loss is inter-dispatch idle time.

#### Breakthrough: Raw HSA AQL Fence Scope & Signal Matrix on 8192³ FP8 GEMM (200 iters, 2 rotating slots)
Dispatching the exact unmodified `fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>` ELF directly via HSA AQL ring packets ([`gemm_aql_bar0.hip`](../scripts/dispatch-stall/gemm_aql_bar0.hip), archived in [`5_gemm_8192_aql_fence_matrix.log`](../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log)):

| Dispatch Mode (8192 × 8192 × 8192, 200 iters) | Mean Latency | Throughput | Delta vs. `per-iter-sync` |
|---|---:|---:|---:|
| **1. HIP `per-iter-sync`** *(reference)* | **4.109 ms** | **267.61 TFLOPS** | 0 µs |
| **2. HIP `back-to-back`** *(default CLR)* | 4.355 ms | 252.49 TFLOPS | **+246 µs (stalled)** |
| **3. Raw HSA AQL `b2b` `bar=1, fence=NONE, sig=0`** | **4.143 ms** | **265.38 TFLOPS** | **+34 µs (+0.8% — ZERO stall!)** |
| **4a. Raw HSA AQL `b2b` `bar=1, fence=AGENT, sig=0`** | 4.395 ms | 250.16 TFLOPS | **+286 µs (stalled)** |
| **4b. Raw HSA AQL `b2b` `bar=1, fence=SYSTEM, sig=0`** | 4.392 ms | 250.34 TFLOPS | **+283 µs (stalled)** |
| **5. Raw HSA AQL `b2b` `bar=0, fence=NONE, sig=0`** *(8 C slots)* | **4.186 ms** | **262.64 TFLOPS** | **+77 µs (+1.9% — no stall)** |
| **6. Raw HSA AQL `b2b` `bar=1, fence=SYSTEM, sig=1`** | 4.422 ms | 248.64 TFLOPS | **+313 µs (stalled)** |
| **7. Raw HSA AQL `b2b` `bar=1, fence=NONE, sig=1`** | 4.440 ms | 247.63 TFLOPS | **+331 µs (stalled)** |

- **Key mechanism:** Both **`fence != NONE`** (`AGENT` or `SYSTEM`, which HIP/CLR emits on every launch — even with `AMD_OPT_FLUSH=1`, which only lowers `SYSTEM → AGENT`) and **`completion_signal != 0`** (which `rocprofv3` attaches) expose the full +246–331 µs stall between back-to-back > 1 ms GEMMs.
- **With `fence=NONE, sig=0` (`bar=1`), back-to-back 8192³ runs at 4.143 ms (265.38 TFLOPS, within 0.8% of `per-iter-sync` and 212 µs faster than HIP `back-to-back`) on unpatched `amdgpu`!**
- Likewise, on strictly sequential L = 1500 µs → P+1 → P+2 → P+3, replacing `AQL bar=1` with **`bar=0` + in-kernel atomic flag ordering** ([`test_bar_and.cpp`](../scripts/dispatch-stall/test_bar_and.cpp) + [`raw_bar_kernels.hip`](../scripts/dispatch-stall/raw_bar_kernels.hip), [`4_hsa_aql_bar0_atomic.log`](../logs/9070xt-1222-dispatch-stall/4_hsa_aql_bar0_atomic.log)) eliminates 99% of the stall (P+1: 3.8 µs, P+2: 3.5 µs, P+3: 3.3 µs vs. 264.4 µs).

---

## 6. `amdgpu` Kernel Driver Source Audit & Proposed Kernel Fix

### 6.1 Leading Driver Hypothesis in `ROCm/amdgpu` (MES 1 ms Gang Quantum — `gfx1201` & `gfx1250` Source of Truth)

Auditing `drivers/gpu/drm/amd/` in **`ROCm/amdgpu`** at commit [`f818e1c3fa05`](https://github.com/ROCm/amdgpu/commit/f818e1c3fa05eb652ece8680f63a5eae22daadba) (`f818e1c3fa05eb652ece8680f63a5eae22daadba`) points to the leading driver-level hypothesis (pending patched-host confirmation in §6.2) for why this ~1.05 ms threshold appears on **`gfx1201` (RDNA4)** — and shows that **`gfx1250` (CDNA5 / MI450)** shares the same `add_queue_mes()` driver code path (unmeasured on `gfx1250` silicon here) — whereas **`gfx942` (MI300X) / `gfx950` (MI355X)** do not:

- `cp_hqd_quantum` in `kfd_mqd_manager_v12.c:164-166` is identical across all AMD generations (`vi`, `v9`, `v10`, `v11`, `v12`, `v12_1`).
- **What is unique to MES-scheduled GPUs (`gfx11` / `gfx12` — `gfx1201` & `gfx1250`)** is `add_queue_mes()` in `kfd_device_queue_manager.c`, which **hardcodes a 1 ms MES gang quantum** with no module parameter to tune it (CDNA3/CDNA4 `gfx942`/`gfx950` use legacy HWS runlists and never call `add_queue_mes()`).

| Source of Truth (`ROCm/amdgpu@f818e1c3fa05`) | `gfx1201` (`IP_VERSION(12, 0, 1)`) | `gfx1250` (`IP_VERSION(12, 1, 0)`) |
|---|---|---|
| **KFD Target Mapping** (`kfd_device.c`) | [`L470-L473`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L470-L473): `gfx_target_version = 120001`, `&gfx_v12_kfd2kgd` | [`L474-L477`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L474-L477): `gfx_target_version = 120500`, `&gfx_v12_1_kfd2kgd` |
| **GFX IP Block** (`amdgpu_discovery.c`) | [`L3098-L3100`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3098-L3100): `&gfx_v12_0_ip_block` | [`L3101-L3103`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3101-L3103): `&gfx_v12_1_ip_block` |
| **MES Enabled** (`amdgpu_discovery.c`) | [`L3323-L3329`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3323-L3329): `&mes_v12_0_ip_block`, `enable_mes = true`, `enable_mes_kiq = true`, `enable_uni_mes = true` | [`L3330-L3335`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3330-L3335): `&mes_v12_1_ip_block`, `enable_mes = true`, `enable_mes_kiq = true`, `enable_uni_mes = true` |
| **MES Quantum Check** (`mes_v12_*.c`) | [`mes_v12_0.c#L1088`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/mes_v12_0.c#L1088): `enable_level_process_quantum_check = 1` | [`mes_v12_1.c#L728`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/mes_v12_1.c#L728): `enable_level_process_quantum_check = 1` |
| **Hardcoded 1 ms Gang Quantum** *(shared)* | [`kfd_device_queue_manager.h#L37-L38`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.h#L37-L38) & [`kfd_device_queue_manager.c#L252-L256`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c#L252-L256) | **Same shared `add_queue_mes()` path** (`KFD_MES_GANG_QUANTUM = 10000` = 1 ms, `KFD_MES_PROCESS_QUANTUM = 100000` = 10 ms) |

```c
/* kfd_device_queue_manager.h#L37-L38 (ROCm/amdgpu@f818e1c3fa05) */
#define KFD_MES_PROCESS_QUANTUM     100000  /* 10 ms (MES unit = 100 ns) */
#define KFD_MES_GANG_QUANTUM        10000   /*  1 ms (MES unit = 100 ns) */

/* kfd_device_queue_manager.c#L252-L256 (add_queue_mes) */
queue_input.process_quantum = KFD_MES_PROCESS_QUANTUM;  /* Equivalent to 10ms. */
queue_input.gang_quantum    = KFD_MES_GANG_QUANTUM;     /* Equivalent to 1ms */
```

(`drivers/gpu/drm/amd/amdgpu/mes_userqueue.c` sets the same hardcoded `process_quantum = 100000; gang_quantum = 10000;` for DRM userqueues.)

**Leading hypothesis (pending §6.2 host-patched verification):** When a single compute dispatch runs ≥ 1.0 ms, the queue's **1 ms `gang_quantum`** may expire before the dispatch finishes, causing MES to perform a ~260–285 µs HQD yield / reschedule cycle at the next AQL barrier / fence / completion-signal boundary even when no other process is contending for the GPU. (An alternative possibility — a hardcoded 1 ms timer inside `CP_MEC1` / MES firmware — is explicitly tested by the falsification check in §6.2.) On **`gfx1250`**, because it calls the same `add_queue_mes()` driver path, it would inherit this behavior unless `mes_v12_1` firmware skips uncontended yields (silicon behavior on `gfx1250` has not been measured here).

### 6.2 Proposed `amdgpu` Kernel Driver Patch (Host Kernel)

Applying this patch requires rebuilding and reloading `amdgpu.ko` on the host OS (the stall itself reproduces identically on bare metal and inside Docker containers). A standalone patch is saved at [`scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch) exposing `amdgpu.mes_gang_quantum_us` and `amdgpu.mes_process_quantum_us` so compute nodes can raise the gang quantum (e.g. 10000 = 10 ms or 100000 = 100 ms, matching legacy HWS):

```diff
--- a/drivers/gpu/drm/amd/amdgpu/amdgpu.h
+++ b/drivers/gpu/drm/amd/amdgpu/amdgpu.h
@@ -222,6 +222,8 @@
 extern int amdgpu_mes_dbgext_buffer_size;
 extern int amdgpu_mes_dbgext_options;
 extern int amdgpu_uni_mes;
+extern uint amdgpu_mes_gang_quantum_us;
+extern uint amdgpu_mes_process_quantum_us;
 extern int amdgpu_noretry;
 extern int amdgpu_force_asic_type;
 extern int amdgpu_smartshift_bias;
--- a/drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c
+++ b/drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c
@@ -743,6 +743,16 @@
 	"Enable Unified Micro Engine Scheduler (0 = disabled, 1 = enabled(default)");
 module_param_named(uni_mes, amdgpu_uni_mes, int, 0444);
 
+uint amdgpu_mes_gang_quantum_us = 1000;
+MODULE_PARM_DESC(mes_gang_quantum_us,
+		 "MES gang quantum in microseconds (default 1000 = 1ms; raise e.g. 100000 for compute)");
+module_param_named(mes_gang_quantum_us, amdgpu_mes_gang_quantum_us, uint, 0444);
+
+uint amdgpu_mes_process_quantum_us = 10000;
+MODULE_PARM_DESC(mes_process_quantum_us,
+		 "MES process quantum in microseconds (default 10000 = 10ms)");
+module_param_named(mes_process_quantum_us, amdgpu_mes_process_quantum_us, uint, 0444);
+
 /**
  * DOC: noretry (int)
  * Disable XNACK retry in the SQ by default on GFXv9 hardware. On ASICs that
--- a/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c
+++ b/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c
@@ -250,10 +250,11 @@
 	queue_input.process_va_start = 0;
 	queue_input.process_va_end = adev->vm_manager.max_pfn - 1;
 	/* MES unit for quantum is 100ns */
-	queue_input.process_quantum = KFD_MES_PROCESS_QUANTUM;  /* Equivalent to 10ms. */
+	queue_input.process_quantum = (uint64_t)max(amdgpu_mes_process_quantum_us,
+						    amdgpu_mes_gang_quantum_us) * 10;
 	queue_input.process_context_addr = pdd->proc_ctx_gpu_addr;
 	queue_input.process_context_array_index = pdd->proc_ctx_array_index;
-	queue_input.gang_quantum = KFD_MES_GANG_QUANTUM; /* Equivalent to 1ms */
+	queue_input.gang_quantum = (uint64_t)amdgpu_mes_gang_quantum_us * 10;
 	queue_input.gang_context_addr = q->gang_ctx_gpu_addr;
 	queue_input.gang_context_array_index = q->gang_ctx_array_index;
 	queue_input.inprocess_gang_priority = q->properties.priority;
```

#### Host Verification Protocol
1. Build/install patched `amdgpu.ko` on host and boot with **`amdgpu.mes_gang_quantum_us=10000 amdgpu.mes_process_quantum_us=100000`**.
2. Re-run `gap_hsa_direct` and [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) (which compares `per-iter-sync` vs. `back-to-back` in one binary):
   - **Expected confirmation:** The stall threshold shifts from **1.05 ms → 10.05 ms**, eliminating the ~265–295 µs gap on all 1–10 ms GEMM/MoE dispatches (8192³ back-to-back recovers from 4.39 ms → ~4.13 ms).
3. **Falsification / firmware check:** If the cliff remains at 1.05 ms even with `mes_gang_quantum_us=10000`, test (a) `amdgpu.cwsr_enable=0` and (b) `mes_set_hw_res_pkt.enable_level_process_quantum_check = 0` in `mes_v12_0.c#L1088` to distinguish an `amdgpu` driver parameter from a hardcoded 1 ms timer inside `CP_MEC1` (3490) / MES firmware.

---

## 7. Immediate Userspace Mitigation: Sub-1 ms Chunking (Verified Live)

Until the `amdgpu` kernel patch / [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775) is resolved on the host, **keeping each individual kernel launch under 1.0 ms** completely avoids the stall on unpatched `amdgpu`.

Live verification on 8192 × 8192 × 8192 FP8 GEMM ([`gemm_sub1ms_mitigation.hip`](../scripts/dispatch-stall/gemm_sub1ms_mitigation.hip), 100 back-to-back iters, 2 rotating slots; archived in [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)):

| 8192 × 8192 × 8192 Launch Strategy | Amortized Time / Chunk (incl. gaps) | Total Mean Latency | Effective TFLOPS | Observed Impact |
|---|---:|---:|---:|---|
| 1× 8192×8192×8192 (`per-iter-sync`, ref) | 4.149 ms | 4.149 ms | 265.01 TFLOPS | Inter-dispatch gap excluded from `[s, e]` |
| 1× 8192×8192×8192 (`back-to-back`) | 4.438 ms | 4.438 ms | 247.76 TFLOPS | **+289 µs/iter vs. `per-iter-sync`** |
| 4× 2048×8192×8192 (`back-to-back`) | 1.244 ms *(> 1.05 ms)* | 4.974 ms | 221.04 TFLOPS | **+825 µs vs. ref (+536 µs vs. 1× b2b)** — chunks exceed the ~1.05 ms threshold |
| **8× 1024×8192×8192 (`back-to-back`)** | **0.557 ms** *(< 1.00 ms)* | **4.459 ms** | **246.60 TFLOPS** | **-515 µs faster than 4× (near parity with 1× b2b)** — chunks stay below 1.0 ms |
| **1× 8192³ on 2 independent streams** ([`fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip)) | 4.262 ms | **4.262 ms** | **257.97 TFLOPS** | **Recovers 72% (-195 µs vs. 4.457 ms 1-stream b2b)** — Stream 1 keeps CUs busy while Stream 0's HQD yields |

---

## 8. Upstream ROCm Tracking & Practical Guidelines

- **[`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775)** *(Open)* — `gfx1201: ~260 µs idle after dispatches ≥ 1 ms` (confirmed on R9700 / ROCm 7.2.4 and our RX 9070 XT / ROCm 10.2.0).
- **[`ROCm/amdgpu#248`](https://github.com/ROCm/amdgpu/issues/248)** *(Open)* — periodic GPU-side stalls on `gfx1201` inside queued `hipGraphLaunch`.
- **Platform Scope (`gfx942` / `gfx950`):** No matching ≥ 1 ms dispatch-stall issues exist across `ROCm/*`, `ROCm/FlyDSL`, `ROCm/aiter`, `vllm-project/vllm`, or `sgl-project/sglang` — and running the exact same [`stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) binary on **AMD Instinct MI308X (`gfx942`)** confirms **zero stall (0.0 µs)** at L = 1500 µs, consistent with the stall being specific to MES-scheduled queues (leading hypothesis: `KFD_MES_GANG_QUANTUM = 1 ms`, pending host-patched confirmation) rather than legacy HWS runlists (sanitized log: [`1_stall_repro_gfx1201_vs_gfx942.log`](../logs/9070xt-1222-dispatch-stall/1_stall_repro_gfx1201_vs_gfx942.log)):

| GPU (Arch · Scheduler) | L = 900 µs (P+1 / P+2 gap) | L = 1500 µs (P+1 / P+2 gap) | Verdict |
|---|---:|---:|---|
| **RX 9070 XT (`gfx1201` · MES 1 ms gang quantum, Docker)** | 11.4 µs / 3.8 µs | 16.2 µs / **265.6 µs** | **STALL_PRESENT** |
| **RX 9070 XT (`gfx1201` · MES 1 ms gang quantum, Bare Metal)** | 11.4 µs / 3.9 µs | 16.2 µs / **265.6 µs** | **STALL_PRESENT** |
| **MI308X (`gfx942` · legacy HWS runlist, no MES)** *(2 runs)* | 0.0 µs / 0.0 µs | 0.0 µs / **0.0 µs** | **OK (Zero stall)** |

### Benchmarking & Pipeline Guidelines for `gfx1201`
1. **Single-kernel compute efficiency analysis:** Use **`per-iter-sync`** (as measured in [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) and PR #8's [`flydsl_fp8_gemm_gfx1201.py`](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/8)) with live `amd-smi` SCLK to compute true **`WMMA_Util`**.
2. **End-to-end queued throughput:** Measure **`back-to-back`** separately (via [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) or [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)) to observe real queued performance including the ≥ 1.05 ms MES stall.
3. **Production workaround on unpatched `amdgpu`:** Split long (> 1 ms) GEMM / MoE / prefill launches into < 1.0 ms chunks (or apply the `mes_gang_quantum_us` patch on the host kernel).

---

## 9. Upstream Fix Summary, Verification Reproducer & Temporary Userspace Workarounds

### 9.1 Required Upstream Fixes Across Components

| Component / Repo | Exact Location | Proper Upstream Fix | Side-Effect Guard |
|---|---|---|---|
| **MES Firmware** (`mes_v12_0` / `mes_v12_1`) | `gfx1201` & `gfx1250` MES scheduler FW | **Ideal root fix:** When `gang_quantum` expires, skip the HQD yield/reschedule cycle if **no other gang or graphics queue is runnable** on the pipe. | Preserves 1 ms responsiveness whenever a desktop compositor or second tenant contends, with zero stall for single-tenant compute. |
| **Linux Kernel `amdgpu`** ([`ROCm/amdgpu`](https://github.com/ROCm/amdgpu)) | `amdgpu_drv.c`, `kfd_device_queue_manager.c:add_queue_mes()` (see [`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch)) | Expose `amdgpu.mes_gang_quantum_us` and `amdgpu.mes_process_quantum_us` (enforcing `process_quantum >= gang_quantum`), and/or auto-select a compute quantum (10–100 ms) when the GPU is **headless** (no active CRTC / graphics queues) or `IP_VERSION >= (12, 1, 0)` (`gfx1250`). | Default stays 1 ms / 10 ms on display-attached desktop `gfx1201` GPUs → zero UI stutter; do **not** disable `enable_level_process_quantum_check` in production. |
| **`ROCm/rocm-systems`** (`CLR / HIP` & `ROCR-Runtime`) | `rocclr/device/rocm/rocvirtual.cpp`, `projects/rocr-runtime` | (1) Allow independent `hipGraph` / opt-in launches to emit `HSA_FENCE_SCOPE_NONE` and omit intermediate `completion_signal`s (today `AMD_OPT_FLUSH=1` only lowers `SYSTEM → AGENT`, which still stalls +233 µs). (2) Expose a per-queue compute quantum hint via `AMDKFD_IOC_CREATE_QUEUE` / `MESAPI__CHANGE_GANG_PRIORITY_LEVEL`. | Only applied to independent or explicitly opted-in compute queues; preserves default coherence for general HIP code. |
| **`ROCm/rocm-systems`** (`rocprofiler-sdk` / `rocprofv3`) | `projects/rocprofiler-sdk` | Avoid injecting per-packet `completion_signal` on `gfx1201` when hardware timestamping suffices (or warn users when ≥ 1 ms dispatches are traced), since per-packet signals convert the ~265 µs window into a hard pre-dispatch gap before +1. | Eliminates profiler-induced ~280 µs trace distortion (`ROCm/rocm-systems#13775`). |

---

### 9.2 Minimal Standalone Reproducer & Fix Confirmation Criteria

Standalone source is saved at [`scripts/dispatch-stall/stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) (see [`scripts/dispatch-stall/README.md`](../scripts/dispatch-stall/README.md) for all 12 reproducers and Perfetto tracing):

```bash
# RX 9070 XT / R9700 (gfx1201)
hipcc -O3 --offload-arch=gfx1201 scripts/dispatch-stall/stall_repro.hip -o /tmp/stall_repro
HIP_VISIBLE_DEVICES=0 /tmp/stall_repro

# MI300X / MI308X control (gfx942)
hipcc -O3 --offload-arch=gfx942 scripts/dispatch-stall/stall_repro.hip -o /tmp/stall_repro
HIP_VISIBLE_DEVICES=0 /tmp/stall_repro
```

#### Confirmation Checklist (Before vs. After Fix)
| Check | Unpatched `amdgpu` (Current) | Fixed `amdgpu` / MES (PASS Criteria) |
|---|---|---|
| `stall_repro` (L = 900 µs control) | P+2 gap ≈ 3.0 µs (OK) | P+2 gap < 15 µs (OK) |
| `stall_repro` (L = 1500 µs target) | **P+2 gap ≈ 265 µs (STALL_PRESENT)** | **P+2 gap < 20 µs (OK)** |
| [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) 8192³ (`back-to-back` vs. `per-iter-sync`) | 4.39 ms vs. 4.13 ms (**+257 µs / -5.9%**) | **Within ≤ 1.0%** (~4.13 ms on both, `WMMA_Util ≈ 89–92%`) |

---

### 9.3 Temporary Userspace Workarounds (Unpatched `amdgpu`)

When the upstream `amdgpu` / MES fix is not yet available on the host, choose the workaround that matches your use case:

| Use Case | Userspace Workaround | Verified RX 9070 XT Result (8192³ / L=1500 µs) | Trade-Off |
|---|---|---|---|
| **Single-kernel benchmarking & `WMMA_Util`** | Use **`per-iter-sync`** timing (as in [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) and PR #8's [`flydsl_fp8_gemm_gfx1201.py`](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/8)). | 4.060 ms (270.8 T, 91.7% util) FlyDSL; 4.126 ms (266.5 T, 88.7% util) HIP | Excludes inter-dispatch stall; does not remove it from real queued pipelines. |
| **Production HIP / PyTorch / vLLM kernels** | **Sub-1 ms launch chunking** (split M/N/K or column groups so each kernel runs < 1.0 ms). | 8× 1024×8192×8192 (0.557 ms/chunk amortized): **4.459 ms (246.6 T, -515 µs faster than 4×)** vs. 4.974 ms (4× at 1.244 ms/chunk amortized) | Slightly more launch/tail overhead; avoids multi-stall collapse on > 1 ms chunks. |
| **Independent batches / multi-request serving** | **2 independent non-blocking streams** (no cross-stream `hipStreamWaitEvent` between them). | 4.262 ms (258.0 T), recovering **72% (-195 µs)** of the 1-stream stall | Requires independent buffers; mild L2/L3 sharing on stream tails. |
| **Custom HSA / low-level queued benchmarks** | **Raw HSA AQL with `fence=NONE, sig=0`** (independent rotating slots) or **`bar=0` + in-kernel atomic flag** (dependent kernels). | 8192³ b2b: **4.143 ms (265.4 T, +0.8% vs. `per-iter-sync`)**; L=1500 µs sequential: **264.4 → 3.3–3.8 µs (-99%)** | Bypasses HIP/CLR; requires explicit coherence management. |

#### 2-Stream Fork/Join Overhead Validation (8192 × 8192 × 8192, 100 launches, 2 rotating slots)
To verify whether `hipStream` fork/join (`hipEventRecord` + `hipStreamWaitEvent` on `main → s0/s1 → main`) erodes the 2-stream gain, we measured both standalone empty fork/join and three fork/join granularities on 8192³ FP8 GEMM ([`fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip), archived in [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)):

- **Standalone empty `fork + 2× nop_k + join` (200 iters):** 54.40 µs per cycle (54–93 µs across cold/warm runs).

| Mode (8192 × 8192 × 8192, 100 launches) | Mean / GEMM | Throughput | Delta vs. 1-stream `b2b` |
|---|---:|---:|---:|
| **A. 1-stream `per-iter-sync`** *(reference)* | 4.186 ms | 262.69 TFLOPS | -271 µs |
| **B. 1-stream `back-to-back`** | 4.457 ms | 246.71 TFLOPS | 0 µs |
| **C. 2-stream `fork+join` ONCE / 100 GEMMs** (50 each) | **4.287 ms** | **256.49 TFLOPS** | **-170 µs (63% recovered)** |
| **D. 2-stream `fork+join` EVERY 10 GEMMs** (5 each, 10 cycles) | **4.270 ms** | **257.49 TFLOPS** | **-187 µs (69% recovered)** |
| **E. 2-stream `fork+join` EVERY 2 GEMMs** (1 each, 50 cycles) | **4.262 ms** | **257.97 TFLOPS** | **-195 µs (72% recovered)** |

Even forking and joining **every pair of independent 8192³ GEMMs** (Mode E: 4.262 ms) matches forking once per 100 GEMMs (Mode C: 4.287 ms), recovering **63–72%** of the 1-stream stall because event signaling overlaps with the ~8.5 ms concurrent pair execution (unlike 1-by-1 serialized ping-pong in §5.3 at 4.385 ms, where no overlap occurs).
