# Post-Dispatch Stall Investigation on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4)

**Date:** 2026-12-23

**Target GPU:** AMD Radeon RX 9070 XT (`gfx1201` / RDNA4, 64 CUs / 128 SIMD32, 317 W TBP)

**Environment:** ROCm 10.2.0 (`rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`), PyTorch `2.14.0+rocm10.2.0`, `flydsl 0.5.5`

**Related Report:** [`fp8-gemm-gfx1201-investigation-1216.md`](./fp8-gemm-gfx1201-investigation-1216.md)

**Reproducer Suite:** [`scripts/dispatch-stall/README.md`](../scripts/dispatch-stall/README.md)

**Interactive Perfetto Traces:** [`stall_repro_results_gfx1201.pftrace`](../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace) ([Open](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace) `gfx1201` [in Perfetto UI](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace)) · [`stall_repro_results_gfx942.pftrace`](../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx942.pftrace) ([Open](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx942.pftrace) `gfx942` [MI308X in Perfetto UI](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx942.pftrace))

**Architecture & Interactive Animations:** [`gfx1201-mes-mec-aql-cp-architecture.svg`](../logs/9070xt-1222-dispatch-stall/gfx1201-mes-mec-aql-cp-architecture.svg) · [`gfx1201-mec-aql-animations.html`](../logs/9070xt-1222-dispatch-stall/gfx1201-mec-aql-animations.html) · [`anim1-aql-mec-fastpath.svg`](../logs/9070xt-1222-dispatch-stall/anim1-aql-mec-fastpath.svg) · [`anim2-barrier-and-pingpong.svg`](../logs/9070xt-1222-dispatch-stall/anim2-barrier-and-pingpong.svg) · [`anim3-pr10-single-queue-stall.svg`](../logs/9070xt-1222-dispatch-stall/anim3-pr10-single-queue-stall.svg)

**Upstream Issue Tracking:** [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775) · [`ROCm/amdgpu#248`](https://github.com/ROCm/amdgpu/issues/248) · *(Related distinct MEC bug:* [`ROCm/TheRock#9228`](https://github.com/ROCm/TheRock/issues/9228) */* [`#9297`](https://github.com/ROCm/TheRock/issues/9297)*)*

**Host Kernel Patch:** [`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch)

### Contents

- [1. Executive Summary](#1-executive-summary)
- [2. RDNA4 (](#2-rdna4-gfx1201-wmma-utilization-metric)`gfx1201`[) WMMA Utilization Metric](#2-rdna4-gfx1201-wmma-utilization-metric)
- [3. Controlled Experiments: FlyDSL vs. Original HIP](#3-controlled-experiments-flydsl-vs-original-hip-cold80-2-rotating-slots)
- [4. Direct Hardware-Timestamp Proof (](#4-direct-hardware-timestamp-proof-rocprofv3---kernel-trace)`rocprofv3 --kernel-trace`[)](#4-direct-hardware-timestamp-proof-rocprofv3---kernel-trace)
- [5. Layer-by-Layer Isolation Experiments (HIP → Raw HSA AQL → Hardware Queues)](#5-layer-by-layer-isolation-experiments-hip--raw-hsa-aql--hardware-queues)
- [6.](#6-amdgpu-kernel-driver-source-audit--proposed-kernel-fix) `amdgpu` [Kernel Driver Source Audit & Proposed Kernel Fix](#6-amdgpu-kernel-driver-source-audit--proposed-kernel-fix)
- [7. Narrow Userspace Mitigations (Verified Live)](#7-narrow-userspace-mitigations-verified-live)
- [8. Upstream ROCm Tracking & Practical Guidelines](#8-upstream-rocm-tracking--practical-guidelines)
- [9. Upstream Fix Summary, Verification Reproducer & Temporary Userspace Workarounds](#9-upstream-fix-summary-verification-reproducer--temporary-userspace-workarounds)

---

## 1. Executive Summary

When benchmarking identical FP8 GEMM kernels (`flydsl_fp8_gemm_gfx1201.py` and `fp8_gemm_gfx1201.hip`) on the RX 9070 XT (`gfx1201`), we observed a **2.4%–7.2% throughput drop (+295 to +465 µs per launch)** between short `iters=200` runs (269–276 TFLOPS) and long `iters=1000` back-to-back runs (254–261 TFLOPS).

Controlled experiments isolating **iteration count (200 vs. 1000)**, **timing loop (**`per-iter-sync` **vs.** `back-to-back`**)**, **live** `amd-smi` **telemetry**, `WMMA_Util`, and `rocprofv3 --kernel-trace` **hardware timestamps** separate two distinct effects:

1. **Primary Effect (~230–290 µs/launch): `gfx1201` ~1 ms (`~1.014–1.020 ms` 1-block cliff) Post-Dispatch Stall ([`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775))**
   - On an idle `gfx1201` GPU, any kernel dispatch exceeding **~1 ms** (`1014–1020 µs` on 1-block spins; see [`7_keepalive_and_threshold_sweep.log`](../logs/9070xt-1222-dispatch-stall/7_keepalive_and_threshold_sweep.log)) incurs a **~230–290 µs GPU-side delay** before the next queued dispatch completes — even when the next kernel is already enqueued on the same stream (zero CPU launch wait).
   - **Event time vs. host wall time vs. profiling:** `per-iter-sync` (`record(s); kernel(); record(e); sync()`) excludes the post-dispatch penalty from the `[s, e]` event interval (without recovering host wall-clock time for the application — e.g. `4.088 ms` event vs. `4.371 ms` host wall time in `gemm_gap_check`), whereas `back-to-back` bills it inside `[s, e]` (`4.353 ms` event / `4.360 ms` host). Under `rocprofv3` (`sig=1`), the ~260–280 µs delay shifts *before* the next kernel launch (as an inter-kernel gap), whereas unprofiled (`sig=0`) device-timestamp instrumentation shows it can appear *inside* the next GEMM after the first wave/blocks start (mirroring the P+2 vs. P+1 shift in `LPPP`).
   - Both **FlyDSL** and the **original HIP kernel** ([`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip), running as pure C++ HIP with **no** `rocprofv3` and **no** `[queue-intercept]`) exhibit the same event-time penalty on 8192³ (+293–295 µs). *(Note: on the larger 16384² × 8192 shape in §3, the observed +442–465 µs delta in fixed-order `n=1` runs exceeds a single ~265 µs stall and includes thermal/SCLK drift from `back-to-back` running last and hottest.)*
2. **Thermal Clock Drift (`iters=200 → 1000`, fixed-order `n=1` runs):**
   - Holding timing mode constant (`per-iter-sync`), extending `iters=200 → 1000` warms Hotspot (57–71 °C → 63–77 °C) and Mem (51–61 °C → 53–66 °C) under the 316.5 W TBP cap, trimming `V_gfx` by 2–4 mV and SCLK by ~3–10 MHz while estimated `WMMA_Util` stays flat (91.6% → 91.4%). Interleaved, multi-repeat, matched-clock runs are required before attributing small 0.4–1.3% deltas to a specific thermal mechanism.
3. **Cross-Arch, Bare-Metal & Keep-Alive Idle-GPU Controls (§5.1, §8):**
   - [`stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) hits **266.2 µs (Docker, actual `L = 1500.0 µs`, `P+1 dur = 0.0 µs`, `grp = 1789.6 µs`)** and **265.6 µs (bare metal)** on an idle RX 9070 XT (`gfx1201`), whereas **AMD Instinct MI308X (`gfx942`)** running the same checked source reports **`P+1 = 1.0 µs, P+2 = 1.8 µs` (`actual L = 1500.0 µs, grp = 1506.6 µs, OK`)** and no `~280 µs` gap under `rocprofv3` in [`stall_repro_results_gfx942.pftrace`](../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx942.pftrace).
   - **Keep-alive period sweep ([`keepalive_sweep.hip`](../scripts/dispatch-stall/keepalive_sweep.hip), [`7_keepalive_and_threshold_sweep.log`](../logs/9070xt-1222-dispatch-stall/7_keepalive_and_threshold_sweep.log)):** Submitting short helper spins of period `T = 250–1000 µs` on an independent stream `S1` suppresses S0's stall completely (**`0/30` stalls**), whereas `T = 1100 µs` restores `12/30` stalls, `T = 2000 µs` restores `20/30`, and a continuous **`140 ms` kernel on `S1`** still leaves **`30/30` stalls** on `S0`. Any fix verification (§6.2, §9.2) **must run on an idle GPU** (`amd-smi process`).
4. **Candidate Mechanisms & Proactive `gfx1250` Driver Audit (§5–§6):**
   - **AQL scope behavior (`LLLL` GEMM vs. `LPPP` counterexample):** On back-to-back `8192³` FP8 GEMMs (`LLLL`, constant inputs, [`5_gemm_8192_aql_fence_matrix.log`](../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log)), `bar=1, acq=NONE, rel=NONE/AGENT/SYSTEM, sig=0` runs without the stall (`4.119–4.143 ms`), whereas `acq=AGENT/SYSTEM` (`4.374–4.392 ms`) or `sig=1` (`4.369–4.371 ms`) adds `+250–273 µs`. On `LPPP` with `0.0 µs` probes ([`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log)), `bar=1, fence=NONE, sig=0` **still** exposes `265.4 µs` at `P+2` — indicating `acq=NONE, sig=0` lets a long follow-up kernel (`8192³` GEMM) overlap/absorb the window rather than eliminating the window itself.
   - **Two candidate mechanisms (pending patched-host verification in §6.2):** (a) a **CP/MEC pipe-level ~1 ms dispatch-inactivity / power-gating timer** (consistent with all three observations: per-dispatch cutoff, keep-alive suppression breaking right at `T > 1 ms`, and acquire/signal dependence), or (b) the hardcoded `KFD_MES_GANG_QUANTUM = 10000` (1.0 ms) in `ROCm/amdgpu@f818e1c3fa05` (`kfd_device_queue_manager.c:add_queue_mes()`, shared in code by `gfx1201` and `gfx1250`, unmeasured on `gfx1250` silicon — though §6.1 details three observations that argue against a pure time-slice quantum).
5. **Practical Decision Rule — Today vs. Upstream Fix (§7, §9):**
   - **General single-stream dependent LLM workloads (> ~1 ms):** **There is no general production userspace workaround on unpatched `amdgpu`** — an upstream `amdgpu` / MES / MEC firmware fix is required. *(Both the 1-block `bar=0` + atomic test and raw-HSA `acq=NONE` on constant-input GEMMs are isolation diagnostics, not validated workarounds for dependent LLM chains.)*
   - **Benchmarking:** Report HIP event time (`per-iter-sync` vs. `back-to-back`), host wall-clock time, and `rocprofv3` gaps separately on an idle GPU (`amd-smi process`).
   - **Narrow scenario-specific mitigations today:** For **independent batches / multi-request serving**, overlap 2 independent non-blocking streams (`4.221 ms` vs. `4.388 ms` 1-stream b2b, **55–62%** recovered, 53.1 µs fork/join hidden). Avoid splitting into `1–2 ms` chunks (`4×`: `4.911 ms`); if considering `< 1 ms` chunking (`8×`: `4.286 ms`), benchmark against the unsplit `1×` kernel (`4.350 ms`).
   - **Upstream verification:** Run the controlled idle-GPU host sweep in §6.2 with [`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch) (`./build/stall_repro 900 1000 1050 1500 4000 6000 11000`) to confirm or rule out whether MES gang quantum or a CP/MEC firmware inactivity timer drives the `~1 ms` cliff.

![RX 9070 XT gfx1201 Post-Dispatch Idle Stall Summary](../logs/9070xt-1222-dispatch-stall/gfx1201-dispatch-stall-summary.svg)

### Distinguishing Two Distinct `gfx1201` MEC / MES Dispatch Issues

On RDNA4 (`gfx1201`), real AI workloads (PyTorch / vLLM / HIP) use **both** the **Control Path** (`KFD → MES`, e.g., `3` `AMDKFD_IOC_CREATE_QUEUE` ioctls at PyTorch init configuring pipe placement and `1 ms` gang quantum) and the **Fast Dispatch Path** (`AQL → PCIe MMIO Doorbell → CP_MEC1 → 64 CUs`, verified live on this RX 9070 XT with `0` ****`/dev/kfd` **ioctls across** `1,000` **PyTorch GPU launches**). Because two separate `gfx1201` dispatch issues exist on this same `MES (fw 0x97) ↔ CP_MEC1 (RS64 fw 3490, 2 pipes × 2 user HQDs)` stack, reviewers should distinguish them clearly:

| Related Issue                       | [`ROCm/TheRock#9228`](https://github.com/ROCm/TheRock/issues/9228) / [`#9297`](https://github.com/ROCm/TheRock/issues/9297) (`BARRIER_AND` Ping-Pong)         | **This Investigation (**[`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775)**, Single-Queue > ~1 ms)**                                                        |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Real AI Workloads Affected**      | **LLM Decode** (small batch, 20–400 µs kernels < 1 ms), e.g. vLLM GLM 4.7 Flash TP4 drops ~2× (31–35 vs. 17.6 ms TPOT) when MoE aux stream collides on Pipe 0 | **LLM Prefill, Training & Diffusion** (1.2–16+ ms kernels > ~1 ms), e.g. 2048×8192² FP8 GEMM (-15–20%), 8192³ FP8 GEMM (-5.7%), PyTorch 192M BF16 op (-22%)                              |
| **Primary Symptom**                 | **+7–47 µs on every small kernel** (3–15× slowdown; bimodal fast/slow per spawn)                                                                              | **+230–290 µs after any kernel > ~1 ms** (~1.01–1.05 ms cutoff; deterministic on idle GPU)                                                                                               |
| **Control + Fast Path Role**        | **Control (MES):** maps 2 streams onto Pipe 0 · **Fast (**`CP_MEC1`**):** ping-pongs `bar=1` ↔ `BARRIER_AND`                                                  | **Control (**`KFD → MES`**):** configures 1 ms quantum · **Fast (**`AQL → CP_MEC1`**):** stalls on `acq != NONE` or `sig != 0`                                                           |
| **Where the Block Is**              | **2nd queue on the same MEC pipe** blocked on `BARRIER_AND` (`hipStreamWaitEvent`)                                                                            | **Single queue** — still reproduces with `GPU_MAX_HW_QUEUES=1` on an idle GPU                                                                                                            |
| **Effect of** `GPU_MAX_HW_QUEUES=2` | **Workaround fixes/hides it** (separates busy & waiter onto Pipe 0 vs. Pipe 1)                                                                                | **No effect** (stall persists on a single queue)                                                                                                                                         |
| **AQL Packet Trigger**              | Busy queue `bar=1` + Waiting queue `BARRIER_AND` (`barrier_retry=1`, `QUE_SLEEP=0x40`)                                                                        | `acq_fence_scope = AGENT/SYSTEM` or `completion_signal != 0` (`rel` alone does **not** stall)                                                                                            |
| **Fastest Reproducer** | Upstream `ROCm/TheRock#9228` / `#9297` multi-stream reproducers *(external cross-reference)* | [`stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) (idle GPU) + [`keepalive_sweep.hip`](../scripts/dispatch-stall/keepalive_sweep.hip) + [`gemm_aql_bar0.hip`](../scripts/dispatch-stall/gemm_aql_bar0.hip) + `HIP_VISIBLE_DEVICES=-1` |
| **Permanent Fix Layer**             | `CP_MEC1` RS64 FW: port `IqTimerRetryOffload` + bounded skip/backoff                                                                                          | Host sweep §6.2 (`amdgpu.mes_gang_quantum_us`) to separate MES driver vs. MEC/MES FW timer                                                                                               |

- **Architecture Diagram (2 Pipes × 4 HQDs, MES ↔** `CP_MEC1` **loop & Real AI Workload Mapping):** [`gfx1201-mes-mec-aql-cp-architecture.svg`](../logs/9070xt-1222-dispatch-stall/gfx1201-mes-mec-aql-cp-architecture.svg)
- **Interactive Explainer & Animated SVGs:** [`gfx1201-mec-aql-animations.html`](../logs/9070xt-1222-dispatch-stall/gfx1201-mec-aql-animations.html) (4-tab walkthrough) · [`anim1-aql-mec-fastpath.svg`](../logs/9070xt-1222-dispatch-stall/anim1-aql-mec-fastpath.svg) (Control + Fast Path) · [`anim2-barrier-and-pingpong.svg`](../logs/9070xt-1222-dispatch-stall/anim2-barrier-and-pingpong.svg) (`#9228` `BARRIER_AND` ping-pong) · [`anim3-pr10-single-queue-stall.svg`](../logs/9070xt-1222-dispatch-stall/anim3-pr10-single-queue-stall.svg) (PR #10 single-queue > ~1 ms stall)

![AMD RDNA4 gfx1201 AQL KFD MES CP_MEC1 Architecture](../logs/9070xt-1222-dispatch-stall/gfx1201-mes-mec-aql-cp-architecture.svg)

---

## 2. RDNA4 (`gfx1201`) WMMA Utilization Metric

Adapting the `ROCm/FlyDSL` MFMA utilization metric (`instruction_count × instruction_latency / total_latency`) to **RX 9070 XT (**`gfx1201`**, 64 CUs = 128 SIMD32 units)**:

- One `v_wmma_f32_16x16x16_fp8_fp8` (wave32) executes 2 × 16 × 16 × 16 = 8,192 FLOPs on **1 SIMD32** with an issue/throughput latency of **8 cycles/SIMD32** (`1,024 FLOPs/cycle/SIMD32`, `2,048 FLOPs/cycle/CU`).
- For a GEMM of shape (M, N, K):

```math
N_{\text{wmma,total}} = \frac{M}{16} \cdot \frac{N}{16} \cdot \frac{K}{16}, \qquad N_{\text{wmma,per-SIMD}} = \frac{N_{\text{wmma,total}}}{128}
```

```math
\text{WMMA Util} = \frac{N_{\text{wmma,per-SIMD}} \times 8\text{ cycles}}{T_{\text{kernel}} \times \text{SCLK}_{\text{Hz}}} = \frac{\text{Measured TFLOPS}}{131.072 \times \text{SCLK}_{\text{GHz}}}
```

This **sampled-clock estimate** helps separate **SMU clock droop** (where estimated `WMMA_Util` stays flat while SCLK and TFLOPS move together) from **dispatch/execution stalls** (where estimated `WMMA_Util` drops at constant SCLK). *(Note: because* `amd-smi` *polls SCLK asynchronously at coarse intervals, short runs during clock ramp can produce transient* `>100%` *artifacts — e.g. Log 0 line 21 — so* `WMMA_Util` *is only meaningful on steady-state runs.)*

---

## 3. Controlled Experiments: FlyDSL vs. Original HIP (`cold=80`, 2 Rotating Slots)

Both kernels use the exact same `128×256×128_2x4_gn8` Hybrid B-Preshuffle algorithm and uniform random FP8 inputs (`--rotating 512`, `cold=80`).

### 3.1 FlyDSL ([`flydsl_fp8_gemm_gfx1201.py`](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/8))

| Shape                | Timing Mode     | `cold / iters` | Mean Latency              | TFLOPS     | Live SCLK | Power / `V_gfx`  | Hotspot / Mem | `WMMA_Util` |
| -------------------- | --------------- | -------------- | ------------------------: | ---------: | --------: | ---------------- | ------------- | ----------: |
| 8192 × 8192 × 8192   | `per-iter-sync` | 80 / 200       | 3.987 ms                  | 275.79     | *(ramp)*  | 255 W            | 57 / 51 °C    | —           |
| 8192 × 8192 × 8192   | `per-iter-sync` | 80 / 1000      | **4.027 ms**              | **273.03** | 2311 MHz  | 316.2 W / 813 mV | 63 / 53 °C    | **90.2%**   |
| 8192 × 8192 × 8192   | `back-to-back`  | 80 / 1000      | 4.322 ms *(**+295 µs**)*  | 254.40     | 2306 MHz  | 316.7 W / 811 mV | 67 / 57 °C    | 84.2%       |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 200       | 16.334 ms                 | 269.26     | 2242 MHz  | 316.6 W / 790 mV | 71 / 61 °C    | **91.6%**   |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 1000      | **16.406 ms**             | **268.08** | 2239 MHz  | 316.5 W / 788 mV | 77 / 66 °C    | **91.4%**   |
| 16384 × 16384 × 8192 | `back-to-back`  | 80 / 1000      | 16.871 ms *(**+465 µs**)* | 260.68     | 2233 MHz  | 316.4 W / 786 mV | 81 / 72 °C    | 89.1%       |

### 3.2 Original HIP ([`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)) — Pure HIP (No `rocprofv3`, No `[queue-intercept]`)

*(Note:* `fp8_gemm_gfx1201.hip` *itself uses queued launches; the* `per-iter-sync` *rows below were measured using the same kernel with the per-iteration* `hipEventSynchronize` *loop shown in* [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip)*.)*

| Shape                | Timing Mode     | `cold / iters` | Mean Latency              | TFLOPS     | Live SCLK | Power / `V_gfx`  | Hotspot / Mem | `WMMA_Util` |
| -------------------- | --------------- | -------------- | ------------------------: | ---------: | --------: | ---------------- | ------------- | ----------: |
| 8192 × 8192 × 8192   | `per-iter-sync` | 80 / 200       | 4.128 ms                  | 266.34     | 2308 MHz  | 319.5 W / 825 mV | 56 / 50 °C    | **88.0%**   |
| 8192 × 8192 × 8192   | `per-iter-sync` | 80 / 1000      | **4.126 ms**              | **266.49** | 2293 MHz  | 316.4 W / 817 mV | 63 / 53 °C    | **88.7%**   |
| 8192 × 8192 × 8192   | `back-to-back`  | 80 / 1000      | 4.419 ms *(**+293 µs**)*  | 248.82     | 2289 MHz  | 316.2 W / 814 mV | 68 / 57 °C    | 82.9%       |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 200       | 16.760 ms                 | 262.42     | 2214 MHz  | 316.4 W / 791 mV | 71 / 61 °C    | **90.4%**   |
| 16384 × 16384 × 8192 | `per-iter-sync` | 80 / 1000      | **16.846 ms**             | **261.07** | 2210 MHz  | 316.4 W / 789 mV | 77 / 67 °C    | **90.1%**   |
| 16384 × 16384 × 8192 | `back-to-back`  | 80 / 1000      | 17.288 ms *(**+442 µs**)* | 254.40     | 2200 MHz  | 316.4 W / 786 mV | 81 / 72 °C    | 88.2%       |

*(Full raw output including kernel version* `7.0.0-44-generic`*, ROCm/HSA env vars (*`ROCPROFILER_QUEUE_INTERPOSITION=0`*), and GPU firmware IDs is archived in* [`logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log`](../logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log)*.)*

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

To narrow the stall down from PyTorch/HIP all the way to the `amdgpu` driver / MES / CP firmware layer, we ran a systematic isolation matrix on this RX 9070 XT (HIP reports `32 CUs` in WGP mode, corresponding to `64` RDNA4 CUs / `128` SIMD32; raw logs: [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log) · [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log) · [`4_hsa_aql_bar0_atomic.log`](../logs/9070xt-1222-dispatch-stall/4_hsa_aql_bar0_atomic.log) · [`5_gemm_8192_aql_fence_matrix.log`](../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log) · [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log) · [`7_keepalive_and_threshold_sweep.log`](../logs/9070xt-1222-dispatch-stall/7_keepalive_and_threshold_sweep.log)).

*(Credit & scope: [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775) originally established the ~1 ms cutoff, window absorption by a ≥ 300 µs follow-up kernel, profiler shift, and invariance to `GPU_MAX_HW_QUEUES` — note that on older `CP_MEC1` `fw 3290` / ROCm 7.2.4, the unprofiled window appeared inside `P+1`'s own duration, whereas on our `fw 3490` / ROCm 10.2.0 it appears as a gap before `P+2`; `stall_repro.hip` prints both `P+1 dur` and `P+2 gap` to catch either firmware behavior. New contributions here are the raw-HSA reproduction below CLR, the split acquire/release AQL matrix on unmodified 8192³ FP8 GEMMs, the keep-alive period sweep, and mitigation benchmarks.)*

### 5.1 Multi-Stream, Keep-Alive & Runtime Isolation

*(Notation: **LPPP** = 1 **L**ong spin kernel L followed by 3 tiny timestamp **P**robe kernels P+1, P+2, P+3 queued back-to-back on the same stream; unprofiled `sig=0` exposes the ~265 µs stall before P+2 once per L — P+3 returns to ~3 µs — while `rocprofv3`/`sig=1` shifts it before P+1. For **LLLL** — consecutive `L > ~1 ms` kernels back-to-back — real HIP/PyTorch workloads such as 8192³ GEMM and `x.mul_` 192M pay the full **+229–314 µs stall on every L → L transition** because HIP/CLR emits `acq = AGENT/SYSTEM` and `rocprofv3` adds `sig = 1`; raw HSA `acq=NONE, rel=AGENT/SYSTEM, sig=0` or zero-memory `spin1` LLLL overlaps the window, see §5.3.)*

| Experiment | Result | Interpretation |
|---|---|---|
| **Keep-alive period sweep** ([`keepalive_sweep.hip`](../scripts/dispatch-stall/keepalive_sweep.hip), [`7_keepalive_and_threshold_sweep.log`](../logs/9070xt-1222-dispatch-stall/7_keepalive_and_threshold_sweep.log): `S0` `LPPP L=1500 µs` vs. `S1` period `T = 0..140 ms`) | `T = 0 / 140 ms`: **`30/30` stalls** (`265.7 / 264.7 µs`) · `T = 250–1000 µs`: **`0/30`** (`2.5–3.3 µs`) · `T = 1100 µs`: `12/30` · `T = 2000 µs`: `20/30` | Suppression breaks right above `T = 1 ms` and a continuous `140 ms` kernel on `S1` does **not** suppress `S0` — favors a pipe-level ~1 ms dispatch-inactivity timer over a pure MES time slice, and makes an **idle-GPU check mandatory**. |
| **Two independent non-blocking streams** ([`gap_diag.hip`](../scripts/dispatch-stall/gap_diag.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): S0 2000 µs × 10, S1 500 µs × 30, 16 blocks each) | `S0 dur_p50 = 2000.6 µs`, `S1 gap_p50 = 2.2 µs`, `gap_max = 16.4 µs` | Short `< 1 ms` launches on `S1` are unaffected by `S0` (and simultaneously suppress `S0`'s stall as shown in `keepalive_sweep.hip`). |
| **HIP Eager vs. HIP Graph vs. High-Priority Stream** ([`gap_raw_aql.hip`](../scripts/dispatch-stall/gap_raw_aql.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): 1 block LPPP, L=1500 µs) | P+2 gap = **266.2 µs** (Eager) / **264.6 µs** (Graph) / **265.0 µs** (High-Prio) | Rules out host launch latency, stream priority, and eager vs. graph dispatch. |
| **HSA Queue Priority** ([`test_hsa_prio.cpp`](../scripts/dispatch-stall/test_hsa_prio.cpp), [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log): `ROCR_VISIBLE_DEVICES=0`, LOW / NORMAL / HIGH, L=1500 µs) | P+2 gap = **266.3 µs** (LOW) / **265.1 µs** (NORMAL) / **265.1 µs** (HIGH) | Rules out queue priority as a bypass for the ~1 ms stall threshold. |
| **Env knobs** (`HIP_FORCE_DEV_KERNARG=0`, `AMD_DIRECT_DISPATCH=0`, `HSA_ENABLE_SDMA=0`, `GPU_MAX_HW_QUEUES=1`) | P+2 gap remains **262.0 – 270.9 µs** in all cases | Rules out CLR kernarg/direct-dispatch/SDMA/queue-count settings. |
| **Cumulative vs. Per-Dispatch** ([`gap_cumulative.hip`](../scripts/dispatch-stall/gap_cumulative.hip), [`2_hip_multistream_and_cumulative.log`](../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log): Test B 32× 600 µs; Test C `(600 + 600 µs + P1 + P2) × 8`) | Test B: **0/31** stalls (`max 11.6 µs`); Test C: **0/7** probe stalls across groups 1..7 (`10.6–10.7 µs`) | Two consecutive 600 µs kernels (1.2 ms total) do not trigger the stall; the ~1 ms cutoff (`1014–1020 µs` on 1-block spins) applies per dispatch. |
| **Stall window absorption** ([`gap_cumulative.hip`](../scripts/dispatch-stall/gap_cumulative.hip), Test D: `(1500 + 500 µs + P1 + P2) × 8`) | **0/7** probe stalls across groups 1..7 (`P1 = 1.9–2.0 µs, P2 = 2.5–5.6 µs`) | Reproduces `ROCm/rocm-systems#13775`: unprofiled, a ≥ 300 µs kernel at +1 overlaps the ~265 µs window when `sig=0`. |

### 5.2 Raw HSA AQL Direct Ring Packets (Zero HIP, Zero CLR, Single Doorbell)

Writing 48 `hsa_kernel_dispatch_packet_t` (LPPP × 12) directly into an HSA AQL ring buffer and ringing `q->doorbell_signal` **once** ([`gap_hsa_direct.cpp`](../scripts/dispatch-stall/gap_hsa_direct.cpp) + [`raw_kernels.hip`](../scripts/dispatch-stall/raw_kernels.hip), `ROCR_VISIBLE_DEVICES=0`, [`3_hsa_aql_direct_and_priority.log`](../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log), no HIP/CLR/profiler):

| Raw HSA AQL Mode | L `dur_p50` | P+1 `gap_before` | P+2 `gap_before` | P+3 `gap_before` | Interpretation |
|---|---:|---:|---:|---:|---|
| L = 900 µs, `bar=1`, `fence=SYS`, `sig=0` | 900.0 µs | 13.8 µs | **5.5 µs** | 5.4 µs | Below ~1 ms cutoff → no stall |
| L = 1500 µs, `bar=1`, `fence=SYS`, `sig=0` | 1500.0 µs | 18.3 µs | **264.8 µs** | 4.8 µs | Reproduces stall below HIP/CLR |
| L = 1500 µs, `bar=1`, `fence=NONE`, `sig=0` | 1500.0 µs | 17.0 µs | **265.4 µs** | 3.3 µs | **LPPP counterexample:** `0.0 µs` P+1 cannot absorb the window, so P+2 still stalls even with `fence=NONE, sig=0` |
| L = 1500 µs, `bar=0`, `fence=NONE`, `sig=0` | 1500.0 µs | -1498.6 µs *(overlap)* | **1.4 µs** | 1.4 µs | Concurrent wave launch (no barrier boundary) |
| L = 1500 µs, `bar=1`, `fence=SYS`, `sig=1` | 1500.0 µs | **283.1 µs** | 7.6 µs | 7.2 µs | Attaching `completion_signal` moves the stall from P+2 to P+1 (`rocprofv3` shift) |

### 5.3 8192³ FP8 GEMM: Event Time, Host Wall Time, `rocprofv3` & Split Acquire/Release AQL Matrix

Measuring [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) (8192³, 40 iters, archived in [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)) unprofiled and under `rocprofv3 --kernel-trace`:

- **Unprofiled HIP event vs. host wall time:** `per-iter-sync` = `4.088 ms` event (`4.371 ms` host wall time), `back-to-back` = `4.353 ms` event (`+265 µs`; `4.360 ms` host wall time), `b2b+per-ev` = `4.355 ms` (`+268 µs`), 2-stream ping-pong = `4.333 ms` (`+245 µs`). Synchronizing per iteration excludes the penalty from `[s, e]` without recovering host wall-clock time.
- `rocprofv3` **vs. unprofiled location:** Under `rocprofv3 --kernel-trace`, `kernel_dur` is `4,087.5 – 4,153.4 µs` and `gap_to_next` is `281.7 – 310.3 µs`. Because `rocprofv3` injects `sig=1`, it shifts *where* the ~260 µs pause occurs: in unprofiled device-timestamp instrumentation (`sig=0`), the inter-kernel gap is only ~16 µs and the ~260 µs pause appears *inside* the next GEMM after the first wave/blocks start (paralleling `P+2` vs. `P+1` in `LPPP`).

#### Split `acquire` vs. `release` Fence Scope & Signal Matrix on 8192³ FP8 GEMM (200 iters, constant inputs)

Dispatching the unmodified `fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>` ELF directly via HSA AQL ring packets ([`gemm_aql_bar0.hip`](../scripts/dispatch-stall/gemm_aql_bar0.hip), archived in [`5_gemm_8192_aql_fence_matrix.log`](../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log)). All raw HSA rows use the **same host timer and 8 output buffers** (pre-filled with `0xAA` and compared `8/8` byte-for-byte against HIP after the terminal `SYSTEM`-scope barrier); deltas are compared within the raw HSA matrix against `3a` (`acq=NONE, rel=NONE, s=0`):

| Dispatch Mode (8192 × 8192 × 8192, 200 iters) | Mean Latency | Throughput | Delta (within timing method) |
|---|---:|---:|---:|
| **1. HIP** `per-iter-sync` *(HIP event ref)* | **4.105 ms** | 267.85 TFLOPS | 0 µs *(HIP event)* |
| **2. HIP** `back-to-back` *(default CLR, HIP event)* | 4.345 ms | 253.03 TFLOPS | **+240 µs (stalled)** |
| **3a. Raw HSA** `bar=1, acq=NONE, rel=NONE, sig=0` *(HSA ref)* | **4.119 ms** | **266.94 TFLOPS** | 0 µs *(host, 8/8 C ok)* |
| **3b. Raw HSA** `bar=1, acq=NONE, rel=AGENT, sig=0` | **4.126 ms** | **266.46 TFLOPS** | **+7 µs (no stall · 8/8 C ok)** |
| **3c. Raw HSA** `bar=1, acq=NONE, rel=SYSTEM, sig=0` | **4.143 ms** | **265.37 TFLOPS** | **+24 µs (no stall · 8/8 C ok)** |
| **4a. Raw HSA** `bar=1, acq=AGENT, rel=NONE, sig=0` | 4.374 ms | 251.39 TFLOPS | **+255 µs (stalled · 8/8 C ok)** |
| **4b. Raw HSA** `bar=1, acq=SYSTEM, rel=NONE, sig=0` | 4.380 ms | 251.00 TFLOPS | **+261 µs (stalled · 8/8 C ok)** |
| **4c. Raw HSA** `bar=1, acq=SYSTEM, rel=SYSTEM, sig=0` | 4.392 ms | 250.34 TFLOPS | **+273 µs (stalled · 8/8 C ok)** |
| **5. Raw HSA** `bar=0` **(8-slot batched,** `acq=NONE, rel=NONE`**)** | **4.182 ms** | **262.88 TFLOPS** | **+63 µs (no stall · 8/8 C ok)** |
| **6. Raw HSA** `bar=1, acq=SYSTEM, rel=SYSTEM, sig=1` | 4.369 ms | 251.68 TFLOPS | **+250 µs (stalled · 8/8 C ok)** |
| **7. Raw HSA** `bar=1, acq=NONE, rel=NONE, sig=1` | 4.371 ms | 251.56 TFLOPS | **+252 µs (stalled · 8/8 C ok)** |

- **Scope & coherence caveat (`LLLL` vs. `LPPP`):** On back-to-back `8192³` GEMMs (`LLLL`), the `+250–273 µs` penalty follows **`acquire` fence scope (`AGENT`/`SYSTEM`)** and **`completion_signal != 0`** (`rocprofv3`), while `rel=AGENT/SYSTEM` alone with `acq=NONE` does not stall (`4.126–4.143 ms`). However, (1) on `LPPP` (§5.2) `fence=NONE, sig=0` still exposes `265.4 µs` at `P+2` (showing a long follow-up kernel absorbs the window when `acq=NONE, sig=0`), and (2) `gemm_aql_bar0.hip` reads constant `dA`/`dB` inputs — `acq=NONE` is only safe when *this* dispatch's required input visibility is already established, and downstream consumers may still need their own `acquire` after a producer's `release`. It is therefore an isolation result, not a validated mitigation for dependent LLM chains.
- As a **1-block co-resident diagnostic** on `L = 1500 µs → P+1 → P+2 → P+3`, replacing `AQL bar=1` with `bar=0` + in-kernel atomic flag ordering ([`test_bar_and.cpp`](../scripts/dispatch-stall/test_bar_and.cpp) + [`raw_bar_kernels.hip`](../scripts/dispatch-stall/raw_bar_kernels.hip), [`4_hsa_aql_bar0_atomic.log`](../logs/9070xt-1222-dispatch-stall/4_hsa_aql_bar0_atomic.log)) reduces the inter-probe gap to `3.3–4.2 µs` vs. `264.8 µs` *(diagnostic only; `t0` starts after the flag spin and relies on 1-block co-residency, so it is unsafe for multi-block grids)*.

---

## 6. `amdgpu` Kernel Driver Source Audit & Host Verification Patch

### 6.1 Candidate Mechanisms: CP/MEC Dispatch-Inactivity Timer vs. `ROCm/amdgpu` MES 1 ms Gang Quantum

Auditing `drivers/gpu/drm/amd/` in `ROCm/amdgpu` at commit [`f818e1c3fa05`](https://github.com/ROCm/amdgpu/commit/f818e1c3fa05eb652ece8680f63a5eae22daadba) (running host module: `amdgpu 7.2.3.31700100` on Linux `7.0.0-44-generic`) highlights `add_queue_mes()` hardcoding `KFD_MES_GANG_QUANTUM = 10000` (1 ms) on MES-scheduled GPUs (`gfx11` / `gfx12` — `gfx1201` and shared in code by `gfx1250`, unmeasured on `gfx1250` silicon), whereas legacy HWS GPUs (`gfx942`) never call `add_queue_mes()`.

**However, three of our own measurements argue *against* a pure per-queue MES gang-quantum time slice and favor a CP/MEC pipe-level ~1 ms dispatch-inactivity / power-gating timer:**
1. **Per-dispatch cutoff, not cumulative:** `gap_cumulative` runs 19 ms of 600 µs kernels (`0/31` stalls) and `600 + 600 µs` (`0/7` probe stalls), whereas a cumulative 1 ms time slice would expire inside those windows.
2. **Second-stream contention *suppresses* the stall:** In `keepalive_sweep.hip` ([`7_keepalive_and_threshold_sweep.log`](../logs/9070xt-1222-dispatch-stall/7_keepalive_and_threshold_sweep.log)), short `T = 250–1000 µs` spins on `S1` drop S0's stalls from `30/30` to `0/30`, breaking right above `T = 1 ms` (`12/30` at `1100 µs`, `30/30` at `140 ms`). Under a scheduler quantum, a second runnable queue should increase — not eliminate — yielding.
3. **AQL `acquire` / `completion_signal` dependence:** On `8192³` GEMMs (§5.3), only `acq != NONE` or `sig != 0` exposes the pause — pointing to CP/MEC packet-memory handling rather than a pure scheduler time slice.

The table below documents the shared `ROCm/amdgpu@f818e1c3fa05` MES path so the §6.2 host sweep can cleanly confirm or rule out the driver-quantum hypothesis:

| Source of Truth (`ROCm/amdgpu@f818e1c3fa05`) | `gfx1201` (`IP_VERSION(12, 0, 1)`)                                                                                                                                                                                                                                                                                                                                          | `gfx1250` (`IP_VERSION(12, 1, 0)`)                                                                                                                                                                                                                    |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **KFD Target Mapping** (`kfd_device.c`)      | [`L470-L473`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L470-L473): `gfx_target_version = 120001`, `&gfx_v12_kfd2kgd`                                                                                                                                                                            | [`L474-L477`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L474-L477): `gfx_target_version = 120500`, `&gfx_v12_1_kfd2kgd`                                                    |
| **GFX IP Block** (`amdgpu_discovery.c`)      | [`L3098-L3100`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3098-L3100): `&gfx_v12_0_ip_block`                                                                                                                                                                                              | [`L3101-L3103`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3101-L3103): `&gfx_v12_1_ip_block`                                                                        |
| **MES Enabled** (`amdgpu_discovery.c`)       | [`L3323-L3329`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3323-L3329): `&mes_v12_0_ip_block`, `enable_mes = true`, `enable_mes_kiq = true`, `enable_uni_mes = true`                                                                                                                       | [`L3330-L3335`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3330-L3335): `&mes_v12_1_ip_block`, `enable_mes = true`, `enable_mes_kiq = true`, `enable_uni_mes = true` |
| **MES Quantum Check** (`mes_v12_*.c`)        | [`mes_v12_0.c#L1088`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/mes_v12_0.c#L1088): `enable_level_process_quantum_check = 1`                                                                                                                                                                                  | [`mes_v12_1.c#L728`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdgpu/mes_v12_1.c#L728): `enable_level_process_quantum_check = 1`                                                              |
| **Hardcoded 1 ms Gang Quantum** *(shared)*   | [`kfd_device_queue_manager.h#L37-L38`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.h#L37-L38) & [`kfd_device_queue_manager.c#L252-L256`](https://github.com/ROCm/amdgpu/blob/f818e1c3fa05eb652ece8680f63a5eae22daadba/drivers/gpu/drm/amd/amdkfd/kfd_device_queue_manager.c#L252-L256) | **Same shared** `add_queue_mes()` **path** (`KFD_MES_GANG_QUANTUM = 10000` = 1 ms, `KFD_MES_PROCESS_QUANTUM = 100000` = 10 ms)                                                                                                                        |

```c
/* kfd_device_queue_manager.h#L37-L38 (ROCm/amdgpu@f818e1c3fa05) */
#define KFD_MES_PROCESS_QUANTUM     100000  /* 10 ms (MES unit = 100 ns) */
#define KFD_MES_GANG_QUANTUM        10000   /*  1 ms (MES unit = 100 ns) */

/* kfd_device_queue_manager.c#L252-L256 (add_queue_mes) */
queue_input.process_quantum = KFD_MES_PROCESS_QUANTUM;  /* Equivalent to 10ms. */
queue_input.gang_quantum    = KFD_MES_GANG_QUANTUM;     /* Equivalent to 1ms */
```

(`drivers/gpu/drm/amd/amdgpu/mes_userqueue.c` sets the same hardcoded `process_quantum = 100000; gang_quantum = 10000;` for DRM userqueues.)

**MES gang-quantum candidate (pending §6.2 host-patched test):** If a single compute dispatch running ≥ 1.0 ms expires the queue's **1 ms** `gang_quantum`, MES could perform a ~260–285 µs HQD yield / reschedule cycle at the next AQL boundary even when no other process contends for the GPU. (Given the three counter-observations above, an internal ~1 ms timer inside `CP_MEC1` / MES firmware is explicitly tested by the rule-out check in §6.2.) On `gfx1250`, because it calls the same `add_queue_mes()` driver path, it would inherit any driver-quantum behavior unless `mes_v12_1` firmware skips uncontended yields (silicon behavior on `gfx1250` has not been measured here).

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
+						    max(amdgpu_mes_gang_quantum_us, 100U)) * 10;
 	queue_input.process_context_addr = pdd->proc_ctx_gpu_addr;
 	queue_input.process_context_array_index = pdd->proc_ctx_array_index;
-	queue_input.gang_quantum = KFD_MES_GANG_QUANTUM; /* Equivalent to 1ms */
+	queue_input.gang_quantum = (uint64_t)max(amdgpu_mes_gang_quantum_us, 100U) * 10;
 	queue_input.gang_context_addr = q->gang_ctx_gpu_addr;
 	queue_input.gang_context_array_index = q->gang_ctx_array_index;
 	queue_input.inprocess_gang_priority = q->properties.priority;
```

*(Patch status: verified cleanly with `git apply --check` against `ROCm/amdgpu@f818e1c3fa05`; not yet compiled or loaded on a host kernel.)*

#### Host Verification Protocol (Confirm-or-Rule-Out Sweep, Idle-GPU Required)

1. **Confirm an idle GPU:** Verify no other GPU clients are running (`amd-smi process`), because short `< 1 ms` dispatches from another process can suppress the stall and cause a false PASS on an unpatched host.
2. **Hold** `mes_process_quantum_us` **fixed and sweep** `mes_gang_quantum_us` **independently:** Build/install patched `amdgpu.ko` on host; verify loaded values in `/sys/module/amdgpu/parameters/mes_gang_quantum_us` and `mes_process_quantum_us`. Keep `mes_process_quantum_us=100000` fixed while testing `mes_gang_quantum_us=1000` (baseline), `5000` (5 ms), and `10000` (10 ms), then return to defaults (`1000` / `10000`) and verify the cliff returns to `~1 ms`.
3. **Sweep actual durations across both the old and proposed thresholds:** Run the configurable LPPP sweep directly via `HIP_VISIBLE_DEVICES=0 ./build/stall_repro 900 1000 1050 1500 4000 6000 11000` (which prints `actual L`, `P+1 dur/gap`, `P+2 gap`, and `grp` period) alongside [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) (~4.1 ms):
   - **Confirmation criteria:** The transition shifts linearly with `mes_gang_quantum_us` (`~1 ms → ~5 ms → ~10 ms`, returning to `~1 ms` at default), eliminating the ~265 µs penalty on 4.1 ms GEMMs once `mes_gang_quantum_us >= 5000`.
4. **Rule-out / firmware check:** If the cliff stays at `~1.014–1.020 ms` even when `/sys/module/amdgpu/parameters/mes_gang_quantum_us` is `10000`, test (a) `amdgpu.cwsr_enable=0` and (b) `mes_set_hw_res_pkt.enable_level_process_quantum_check = 0` in `mes_v12_0.c#L1088` to distinguish an `amdgpu` driver parameter from an internal `~1 ms` dispatch-inactivity timer inside `CP_MEC1` (3490) / MES firmware.

---

## 7. Narrow Userspace Mitigations (Verified Live)

> **Scope note:** For **general single-stream dependent LLM workloads (> ~1 ms)** (e.g., sequential prefill/training layers on one stream), **there is no general production userspace workaround on unpatched** `amdgpu` — an upstream `amdgpu` / MES / MEC firmware fix is required.

For narrower workloads on unpatched `amdgpu`, two HIP-level strategies help: (1) **overlapping independent batches across 2 non-blocking streams** (consistently faster than 1-stream `back-to-back`, strictly for independent work without cross-stream dependencies), and (2) **avoiding** `1–2 ms` **launch chunks** (keeping chunks `< 1.0 ms` avoids multi-stall collapse, though `< 1 ms` chunking should always be benchmarked against the unsplit `1×` kernel before adopting).

Live verification on 8192 × 8192 × 8192 FP8 GEMM ([`gemm_sub1ms_mitigation.hip`](../scripts/dispatch-stall/gemm_sub1ms_mitigation.hip) & [`fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip), 100 back-to-back iters, 2 rotating slots):

| 8192 × 8192 × 8192 Launch Strategy                                                                             | Amortized Time / Chunk (incl. gaps) | Total Mean Latency | Effective TFLOPS  | Observed Impact                                                                                     |
| -------------------------------------------------------------------------------------------------------------- | ----------------------------------: | -----------------: | ----------------: | --------------------------------------------------------------------------------------------------- |
| 1× 8192×8192×8192 (`per-iter-sync`, event ref)                                                                 | 4.092 ms                            | 4.092 ms           | 268.71 TFLOPS     | Post-dispatch penalty excluded from `[s, e]`                                                        |
| 1× 8192×8192×8192 (`back-to-back`)                                                                             | 4.350 ms                            | 4.350 ms           | 252.75 TFLOPS     | **+258 µs/iter vs.** `per-iter-sync`                                                                |
| 4× 2048×8192×8192 (`back-to-back`)                                                                             | 1.228 ms *(> ~1 ms)*                | 4.911 ms           | 223.89 TFLOPS     | **+819 µs vs. ref (+561 µs vs. 1× b2b)** — chunks exceed the ~1 ms cutoff                           |
| **8× 1024×8192×8192 (**`back-to-back`**)**                                                                     | **0.536 ms** *(< 1.00 ms)*          | **4.286 ms**       | **256.55 TFLOPS** | **-625 µs faster than 4×** (near/slightly ahead of 1× b2b; benchmark vs. unsplit `1×` per workload) |
| **1× 8192³ on 2 independent streams** ([`fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip)) | 4.221 ms                            | **4.221 ms**       | **260.48 TFLOPS** | **Recovers 62% (-167 µs vs. 4.388 ms 1-stream b2b)** — consistently beats 1-stream b2b              |

---

## 8. Upstream ROCm Tracking & Practical Guidelines

- [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775) *(Open)* — `gfx1201: ~260 µs idle after dispatches ≥ 1 ms` (confirmed on R9700 / ROCm 7.2.4 and our RX 9070 XT / ROCm 10.2.0; the single-queue stall investigated here).
- [`ROCm/amdgpu#248`](https://github.com/ROCm/amdgpu/issues/248) *(Open)* — periodic GPU-side stalls on `gfx1201` inside queued `hipGraphLaunch`.
- [`ROCm/TheRock#9228`](https://github.com/ROCm/TheRock/issues/9228) / [`#9297`](https://github.com/ROCm/TheRock/issues/9297) *(Open — distinct MEC bug)* — `+7–47 µs` per small kernel (`< 1 ms`, e.g., LLM decode) when a busy stream and a `BARRIER_AND`-blocked stream collide on the same `CP_MEC1` pipe (`GPU_MAX_HW_QUEUES=2` hides `#9228`, but has no effect on `#13775`; see §1 Reviewer Overview).
- **Platform Scope (`gfx942`):** No matching `~1 ms` dispatch-stall issues exist across `ROCm/*`, `ROCm/FlyDSL`, `ROCm/aiter`, `vllm-project/vllm`, or `sgl-project/sglang` — and running the checked [`stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) source on **AMD Instinct MI308X (`gfx942`)** confirms **no stall (`P+1 = 1.0 µs, P+2 = 1.8 µs` at `actual L = 1500.0 µs, grp = 1506.6 µs`)**, alongside [`stall_repro_results_gfx942.pftrace`](../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx942.pftrace) showing no `~280 µs` gap under `rocprofv3`, consistent with the stall being specific to MES/RS64-MEC queues rather than legacy HWS runlists (sanitized log: [`1_stall_repro_gfx1201_vs_gfx942.log`](../logs/9070xt-1222-dispatch-stall/1_stall_repro_gfx1201_vs_gfx942.log)):

| GPU (Arch · Scheduler) | L = 900 µs (P+1 / P+2 gap) | L = 1500 µs (P+1 / P+2 gap) | Verdict |
|---|---:|---:|---|
| **RX 9070 XT (`gfx1201` · MES, Docker, idle GPU)** | 11.4 µs / 3.8 µs *(actual 900.1 µs)* | 16.2 µs / **266.2 µs** *(actual 1500.0 µs)* | **STALL_PRESENT** |
| **RX 9070 XT (`gfx1201` · MES, Bare Metal, idle GPU)** | 11.4 µs / 3.9 µs | 16.2 µs / **265.6 µs** | **STALL_PRESENT** |
| **MI308X (`gfx942` · legacy HWS runlist, no MES)** | 1.0 µs / 1.9 µs *(actual 900.0 µs)* | 1.0 µs / **1.8 µs** *(actual 1500.0 µs, + `.pftrace`)* | **OK (No stall)** |

### Benchmarking & Pipeline Guidelines for `gfx1201`

1. **Single-kernel compute efficiency analysis:** Report HIP event time (`per-iter-sync` vs. `back-to-back`), host wall-clock time, and `rocprofv3` gaps separately on an idle GPU (as in [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip)), using steady-state `amd-smi` SCLK for estimated `WMMA_Util`.
2. **End-to-end queued throughput:** Measure `back-to-back` separately (via [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) or [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)) to observe real queued performance including the `~1 ms` post-dispatch stall.
3. **Production guidance on unpatched `amdgpu`:** For **general single-stream dependent LLM workloads (> ~1 ms)**, there is **no general production userspace workaround** — an upstream `amdgpu` / MES / MEC firmware fix is required (testable via the §6.2 host sweep). For narrower cases, overlap independent batches across 2 non-blocking streams, avoid `1–2 ms` chunk sizes (benchmark `< 1 ms` chunking against unsplit `1×`), or use `GPU_MAX_HW_QUEUES=2` if hitting the distinct `TheRock#9228` small-kernel pipe collision.

---

## 9. Upstream Fix Summary, Verification Reproducer & Temporary Userspace Workarounds

### 9.1 Conditional Upstream Fix Directions (Pending §6.2 Root-Cause Confirmation)

| Component / Repo | Exact Location | Conditional Upstream Question / Fix Direction | Side-Effect Guard |
|---|---|---|---|
| **MES / `CP_MEC1` Firmware** (`mes_v12_0` / `CP_MEC1`) | `gfx1201` (& `gfx1250` if applicable) | **If §6.2 confirms MES quantum expiry:** skip HQD yield when no other gang or graphics queue is runnable. **If §6.2 rules it out:** investigate whether a `~1 ms` pipe-level dispatch-inactivity / power-gating timer in `CP_MEC1` / MES FW delays the next acquire/signal op. | Preserves desktop responsiveness under contention while removing uncontended compute stalls. |
| **Linux Kernel** `amdgpu` ([`ROCm/amdgpu`](https://github.com/ROCm/amdgpu)) | `amdgpu_drv.c`, `kfd_device_queue_manager.c:add_queue_mes()` ([`amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch)) | **If §6.2 confirms quantum sensitivity:** expose `amdgpu.mes_gang_quantum_us` (clamped ≥ 100 µs) and `amdgpu.mes_process_quantum_us` (≥ gang quantum) for headless compute nodes and `gfx1250`. | Default stays 1 ms / 10 ms on display-attached desktop GPUs; do **not** disable `enable_level_process_quantum_check` in production. |
| `ROCm/rocm-systems` (`rocprofiler-sdk` / `rocprofv3`) | `projects/rocprofiler-sdk` | Avoid injecting per-packet `completion_signal` on `gfx1201` when hardware timestamping suffices (or warn users when > ~1 ms dispatches are traced), since per-packet signals shift the ~265 µs window into a pre-dispatch gap before +1. | Eliminates profiler-induced ~280 µs trace distortion (`ROCm/rocm-systems#13775`). |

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

#### Confirmation Checklist (Before vs. After Fix — Must Run on an Idle GPU)

| Check *(idle GPU, no other clients)* | Unpatched `amdgpu` (Current) | Fixed `amdgpu` / MES (PASS Criteria) |
|---|---|---|
| `stall_repro` (L = 900 µs control) | Actual ~900 µs; P+1/P+2 < 15 µs (OK) | Actual ~900 µs; P+1/P+2 < 15 µs (OK) |
| `stall_repro` (L = 1500 µs target) | **Actual ~1500 µs; P+2 ≈ 265 µs (STALL_PRESENT)** | **Actual ~1500 µs; both P+1 & P+2 < 20 µs (OK)** |
| [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) 8192³ (`back-to-back` vs. `per-iter-sync`) | Event `4.353 vs. 4.088 ms` (**+265 µs**); host `4.360 vs. 4.371 ms` | **Event delta ≤ 1.0%** (~4.09 ms on both) **and** host `b2b` drops by ~250 µs |

---

### 9.3 Temporary Userspace Workarounds (Unpatched `amdgpu` — Narrow Scope Only)

**For general single-stream dependent LLM workloads (> ~1 ms), there is no general production userspace workaround on unpatched** `amdgpu` **— an upstream** `amdgpu` **/ MES / MEC firmware fix is required.** *(Note: the 1-block* `bar=0` *+ atomic test in §5.3 is an isolation diagnostic only, not a recommended workaround due to forward-progress/deadlock risk on multi-block grids.)*

For narrower scenarios on unpatched `amdgpu`, the following mitigations apply:

| Use Case                                        | Userspace Mitigation                                                                                                                                                        | Verified RX 9070 XT Result (8192³)                                                                                                                 | Trade-Off                                                                                                                 |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Single-kernel benchmarking &** `WMMA_Util`    | Report HIP event (`per-iter-sync` vs. `b2b`), host wall time, and `rocprofv3` gaps separately (as in [`gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip)). | `4.088 ms` event / `4.371 ms` host (`sync`) vs. `4.353 ms` event / `4.360 ms` host (`b2b`)                                                         | Excludes penalty from `[s, e]`; does not recover host wall-clock time for real pipelines.                                 |
| **Chunked HIP / PyTorch / vLLM kernels**        | **Avoid** `1–2 ms` **chunks**; benchmark `< 1.0 ms` chunking against unsplit `1×` before adopting.                                                                          | 8× 1024×8192×8192 (0.536 ms/chunk amortized): **4.286 ms (256.6 T, -625 µs vs. 4×)** vs. 4.911 ms (4× at 1.228 ms/chunk); unsplit 1× b2b: 4.350 ms | Extra launch/tail overhead can offset gains vs. unsplit `1×`; consistently beats `1–2 ms` chunks.                         |
| **Independent batches / multi-request serving** | **2 independent non-blocking streams** (strictly independent work — no cross-stream `hipStreamWaitEvent` between them).                                                     | 4.221 ms (260.5 T), recovering **62% (-167 µs)** of the 1-stream stall                                                                             | Only applies to independent batches, not single-stream dependent LLM layers; mild L2/L3 sharing on stream tails.          |
| **Custom raw-HSA runtimes *(diagnostic only)*** | **Raw HSA AQL with** `bar=1, acq=NONE, rel=AGENT/SYSTEM, sig=0` *(untested on dependent producer→consumer chains)*. | 8192³ b2b (constant inputs): **4.126–4.143 ms (265.4–266.5 T, 8/8 C ok)** vs. 4.374–4.392 ms (`acq=AGT/SYS`) | Bypasses HIP/CLR; `acq=NONE` is only safe when *this* dispatch's required input visibility is already established, and downstream consumers may still need their own `acquire` after the producer's `release`. |

#### 2-Stream Fork/Join Overhead Validation (8192 × 8192 × 8192, 100 launches, 2 rotating slots)

To verify whether `hipStream` fork/join (`hipEventRecord` + `hipStreamWaitEvent` on `main → s0/s1 → main`) erodes the 2-stream gain, we measured both standalone empty fork/join and three fork/join granularities on 8192³ FP8 GEMM ([`fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip), archived in [`6_gemm_8192_mitigations_and_trace.log`](../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log)):

- **Standalone empty** `fork + 2× nop_k + join` **(200 iters):** 53.06 µs per cycle (51–93 µs across cold/warm runs).

| Mode (8192 × 8192 × 8192, 100 launches)                            | Mean / GEMM  | Throughput        | Delta vs. 1-stream `b2b`    |
| ------------------------------------------------------------------ | -----------: | ----------------: | --------------------------: |
| **A. 1-stream** `per-iter-sync` *(reference)*                      | 4.117 ms     | 267.08 TFLOPS     | -271 µs                     |
| **B. 1-stream** `back-to-back`                                     | 4.388 ms     | 250.58 TFLOPS     | 0 µs                        |
| **C. 2-stream** `fork+join` **ONCE / 100 GEMMs** (50 each)         | **4.238 ms** | **259.41 TFLOPS** | **-150 µs (55% recovered)** |
| **D. 2-stream** `fork+join` **EVERY 10 GEMMs** (5 each, 10 cycles) | **4.226 ms** | **260.17 TFLOPS** | **-162 µs (60% recovered)** |
| **E. 2-stream** `fork+join` **EVERY 2 GEMMs** (1 each, 50 cycles)  | **4.221 ms** | **260.48 TFLOPS** | **-167 µs (62% recovered)** |

Even forking and joining **every pair of independent 8192³ GEMMs** (Mode E: 4.221 ms) matches forking once per 100 GEMMs (Mode C: 4.238 ms), recovering **55–62%** of the 1-stream stall because event signaling overlaps with the ~8.4 ms concurrent pair execution (unlike 1-by-1 serialized ping-pong in §5.3 at 4.333 ms, where no overlap occurs).

---

### 9.4 Standalone Reproducers & Patch (`scripts/dispatch-stall/`)

| File | Description |
|---|---|
| [`scripts/dispatch-stall/README.md`](../scripts/dispatch-stall/README.md) | Quick-start build & run guide (sections 1–6, including #1b Perfetto capture) and 1-to-1 log/visual mapping. |
| [`scripts/dispatch-stall/stall_repro.hip`](../scripts/dispatch-stall/stall_repro.hip) | Minimal pure-HIP `wall_clock64()` LPPP reproducer (default 900 vs. 1500 µs or custom CLI sweep; prints `actual L`, `P+1 dur/gap`, `P+2 gap`, `grp`) for `gfx1201` and `gfx942`. |
| [`scripts/dispatch-stall/keepalive_sweep.hip`](../scripts/dispatch-stall/keepalive_sweep.hip) | Two-stream keep-alive period sweep (`S0` LPPP `L=1500 µs` vs. `S1` period `T = 0..140 ms`) distinguishing dispatch-inactivity timer vs. MES time slice. |
| [`scripts/dispatch-stall/gap_diag.hip`](../scripts/dispatch-stall/gap_diag.hip) | LLLL duration sweep (`500..4000 µs`) + LPPP + 2 independent non-blocking streams (`S0` vs. `S1`). |
| [`scripts/dispatch-stall/gap_raw_aql.hip`](../scripts/dispatch-stall/gap_raw_aql.hip) | 1-block HIP Eager vs. HIP Graph vs. High-Priority Stream + env-knob isolation. |
| [`scripts/dispatch-stall/gap_cumulative.hip`](../scripts/dispatch-stall/gap_cumulative.hip) | Back-to-back spin sweep + `(600+600 µs + P1 + P2) × 8` + `(1500+500 µs + P1 + P2) × 8` counting all 7 probe groups. |
| [`scripts/dispatch-stall/raw_kernels.hip`](../scripts/dispatch-stall/raw_kernels.hip) & [`gap_hsa_direct.cpp`](../scripts/dispatch-stall/gap_hsa_direct.cpp) | Raw HSA AQL direct ring-packet isolation (`ROCR_VISIBLE_DEVICES`, zero HIP/CLR, single doorbell, bounded signal wait). |
| [`scripts/dispatch-stall/test_hsa_prio.cpp`](../scripts/dispatch-stall/test_hsa_prio.cpp) | Raw HSA AQL queue priority sweep (`ROCR_VISIBLE_DEVICES`, LOW / NORMAL / HIGH) with terminal `SYSTEM`-scope barrier. |
| [`scripts/dispatch-stall/raw_bar_kernels.hip`](../scripts/dispatch-stall/raw_bar_kernels.hip) & [`test_bar_and.cpp`](../scripts/dispatch-stall/test_bar_and.cpp) | 1-block co-resident `bar=0` + in-kernel atomic flag diagnostic with terminal `SYSTEM`-scope barrier *(diagnostic only)*. |
| [`scripts/dispatch-stall/gemm_gap_check.hip`](../scripts/dispatch-stall/gemm_gap_check.hip) | 8192³ FP8 GEMM (`per-iter-sync` / `b2b` / `b2b+per-ev` / `2-stream-pp`), reporting both HIP event and host wall time. |
| [`scripts/dispatch-stall/gemm_aql_bar0.hip`](../scripts/dispatch-stall/gemm_aql_bar0.hip) | 8192³ FP8 GEMM raw HSA AQL split `acquire`/`release` matrix, 8-slot batched `bar=0`, PCI domain/BDF matching, and `8/8` output check (constant inputs). |
| [`scripts/dispatch-stall/gemm_sub1ms_mitigation.hip`](../scripts/dispatch-stall/gemm_sub1ms_mitigation.hip) | Sub-1 ms M-chunking comparison (1× vs. 4× vs. 8×, amortized time/chunk) on 8192³ FP8 GEMM. |
| [`scripts/dispatch-stall/fork_join_bench.hip`](../scripts/dispatch-stall/fork_join_bench.hip) | Standalone `fork+join` microbenchmark + 2-stream 8192³ GEMM fork/join granularity (100 / 10 / 2 GEMMs). |
| [`scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch`](../scripts/dispatch-stall/amdgpu-mes-gang-quantum.patch) | Host `amdgpu` kernel patch exposing `amdgpu.mes_gang_quantum_us` (clamped ≥ 100 µs) and `amdgpu.mes_process_quantum_us`. |
