# Inter-Connectivity, Memory Bandwidth & GPU-Initiated Transfer Analysis on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4)

**Date:** 2026-12-17
**Target GPU:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, 64 CUs, 16 GiB Hynix GDDR6 256-bit @ 1258 MHz / 20 Gbps, 64 MB Infinity Cache L3, PCIe Gen 5 x16 with 16 GiB Resizable BAR)  
**Environment:** ROCm 10.2.0 (`rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`)  
**Playbook Reference:** [`amd-radeon-9070xt-rocm-setup-validation-1215.md`](amd-radeon-9070xt-rocm-setup-validation-1215.md)

### Contents
- **[1. Executive Summary](#1-executive-summary):** Measured vs. theoretical PCIe Gen 5 x16, Infinity Cache L3, and GDDR6 bandwidths.
- **[2. Hardware Topology & Link Verification](#2-hardware-topology--link-verification):** PCIe Gen 5 x16 (`32 GT/s × 16`), 16 GiB Resizable BAR, and 640 GB/s GDDR6 specs.
- **[3. Methodology: `rocm_bandwidth_test plugin --run tb p2p` vs. `TransferBench` & HIP](#3-methodology-rocm_bandwidth_test-plugin---run-tb-p2p-vs-transferbench--hip):** How to reproduce `tb p2p` cleanly inside ROCm 10.2 containers.
- **[4. Live Results: PCIe H2D / D2H & Bidirectional Bandwidth](#4-live-results-pcie-h2d--d2h--bidirectional-bandwidth):** Pinned vs. pageable size sweep (`1–1024 MiB`), `TransferBench p2p` (`GFX`, `DMA`, `Remote-Read`, `BiDir`), and UVA pinned-host `embed-host` row-gather (`16.8–25.4 µs` decode, `48.1 GB/s` prefill).
- **[5. Live Results: GPU Internal D2D Bandwidth (Infinity Cache L3 vs. GDDR6)](#5-live-results-gpu-internal-d2d-bandwidth-infinity-cache-l3-vs-gddr6):** Clear 64 MB L3 cliff (`1,584.3 GB/s` → `580–599 GB/s`).
- **[6. SDMA P2P, GPU-Initiated SDMA (`RCCL`/`rocSHMEM`) & `ROCm/mori` Compatibility](#6-sdma-p2p-gpu-initiated-sdma-rcclrocshmem--rocmmori-compatibility):** Hardware SDMA (`2` PCIe engines), live `dGPU↔iGPU` P2P (`52.5 GB/s`), `MORI`/`RCCL`/`rocSHMEM` limits, HyLink/PCCL lessons, live **GPU-Initiated SDMA v7** proof-of-concept (`57.6 GB/s` BiDir + `4 KiB–16 MiB` coherent D2H latency sweep), Host vs. GPU-Initiated decision matrix, and live **`AMDResearch/kiwi`** (`1.04 µs` p50 RTT).
- **[7. Multi-RDNA4 Connectivity Exploration Roadmap](#7-multi-rdna4-connectivity-exploration-roadmap):** 7 engineering directions (`hip-pccl`, fused FP8 GEMM+P2P epilogue, FP8-quantized AllReduce, `gfx12` SDMA v7 [Done §6.5], power/clock co-scheduling, PCIe Gen5 switch + RoCE PD, and `ROCm/mori#935` KIWI EP tracking).
- **[8. Standalone Scripts & Collected Logs](#8-standalone-scripts--collected-logs):** Links to `scripts/inter-connectivity/` and `logs/9070xt-1217-inter-connectivity/`.

---

## 1. Executive Summary

| Transfer Path | Theoretical Peak | Measured Peak (RX 9070 XT) | % of Spec | Key Finding |
|---|---:|---:|---:|---|
| **H2D Pinned (`hipMemcpyAsync` / `GFX Remote-Read`)** | `63.02 GB/s` *(PCIe Gen5 x16)* | **`51.80 GB/s`** (`51.62 GB/s` TB GFX) | **82.2%** | Healthy PCIe Gen 5 x16 DMA efficiency (typical real-world TLP ceiling ~82–85%). |
| **D2H Pinned (`hipMemcpyAsync` / `TB DMA` / `TB GFX`)** | `63.02 GB/s` *(PCIe Gen5 x16)* | **`52.65 GB/s`** (`52.51 GB/s` TB DMA) | **83.5%** | Slightly faster than H2D (posted PCIe writes vs. non-posted reads). |
| **H2D / D2H Pageable (`malloc`)** | `63.02 GB/s` | `38.07 / 38.72 GB/s` (`1024 MiB`) | 60–61% | Drops **26%** vs. pinned at 1 GiB (and **~8.5× slower** at 1 MiB: `3.7 GB/s`) due to CPU staging copies. |
| **Bidirectional H2D + D2H (`CPU↔GPU`)** | `126.0 GB/s` *(Gen5 full-duplex)* | **`57.92 GB/s`** *(Host dual-stream SDMA)* / **`57.47 GB/s`** *(GPU dual-eng SDMA)* | **46.0% / 45.6%** | Wall-clock completed throughput (`2 × Size / T_both`); both saturate the ~57–58 GB/s internal host-interface fabric. *(Note: TransferBench `p2p` reports `72.53 GB/s` as a sum of asymmetric directional peaks `21.89 + 50.64`, not wall-clock completed throughput.)* |
| **GPU Internal D2D — 64 MB Infinity Cache (L3)** | `~2,458 GB/s` *(est. @ 2.4 GHz)* | **`1,584.3 GB/s`** (`hipMemcpyDtoD`) / **`1,322.1 GB/s`** (shader) | ~64% | Peaks at `32 MiB` copy (`64 MiB` total Read+Write working set fitting inside 64 MB L3). |
| **GPU Internal D2D — GDDR6 DRAM (`64–1024 MiB`)** | `640.0 GB/s` *(256-bit @ 20 Gbps)* | **`599.4 GB/s`** (`hipMemcpyDtoD`) / **`585.6 GB/s`** (shader) | **93.7%** | Sustained `580–599 GB/s` effective Read+Write (`2 × Size / Time`), matching TransferBench `GPU→GPU` (`290.8 GB/s` payload × 2 = `581.6 GB/s`). |
| **GPU-Initiated SDMA v7 (`1 CU / 1 wave32`, §6.5)** | `63.02 GB/s` *(PCIe Gen5 x16)* | **`52.48 GB/s`** UniDir / **`57.47 GB/s`** Dual-Eng BiDir | **83.3%** | Unlocked via ROCm 10.2 `HSA_AMD_QUEUE_ENGINE_SDMA`; matches host `hipMemcpy` at `16 MiB` (`51.37 GB/s`) and beats coherent GFX UVA (`326.6` vs. `337.1 µs`) with 63 CUs free. |
| **`AMDResearch/kiwi` GPU→CPU→GPU (`wave32`, §6.7)** | `~1.0 µs` *(raw PCIe Round-Trip Time, RTT)* | **`1.04 µs` p50 RTT** *(est. ~0.52 µs one-way)*; **`1.43 µs`** invoke avg (`698k ops/s`) | — | Native `gfx1201` queue p50 RTT is **1.85× faster** than MI300X (`1.92 µs` p50); full host callback invoke averages `1.43 µs` RTT. |

> **Executive Takeaway:**
> - **Hardware links are healthy and near spec:** RX 9070 XT (`gfx1201`) reaches **93.7%** of GDDR6 spec (`599.4 GB/s`), **1,584.3 GB/s** inside the 64 MB L3 Infinity Cache, and **82–84%** of PCIe Gen 5 x16 (`51.8–52.7 GB/s` pinned H2D/D2H, `52.5 GB/s` SDMA P2P).
> - **Match the transfer engine to workload needs:** In our matched persistent-kernel host-UVA D2H sweep (§6.5), **Coherent GFX UVA** (`6.9–20.8 µs`, 16 CUs) edges out synchronous in-kernel GPU SDMA (`8.9–27.5 µs`, 1 CU) for small messages (`≤ 1 MiB`), while **SDMA / GPU-Initiated SDMA v7** (`51.0–52.7 GB/s`, `0–1 CU`) wins at `≥ 4–16 MiB` (`326.6` vs. `337.1 µs` at `16 MiB`) while keeping 63–64 CUs free. Use **Direct GFX P2P** (`__HIP_MEMORY_SCOPE_SYSTEM` barriers) when fused in-flight `+` reduction (TP `AllReduce`) or UVA `embed-host` row-gather (`16.8–25.4 µs`) is needed, and **`AMDResearch/kiwi`** (`1.04 µs` queue p50 RTT / `1.43 µs` invoke avg RTT) to trigger cross-node RoCE RDMA, HyLink/PCCL scheduling, or KV-cache prefetch mid-kernel.
> - **No hardware blocker for GPU-initiated SDMA on RDNA4:** Although `RCCL GIN-SDMA`, `rocSHMEM`, and `ROCm/mori` currently gate to CDNA (`gfx942`/`gfx950`), ROCm 10.2's `HSA_AMD_QUEUE_ENGINE_SDMA` works live on `gfx1201` across both SDMA engines (`57.47 GB/s` Dual-Eng BiDir from 1 CU / 1 wave32).
> - **Single-card full-duplex PCIe ceiling:** Concurrent H2D+D2H caps at **~57–58 GB/s** (host dual-stream `57.92 GB/s`, GPU-initiated dual-engine `57.58 GB/s`), and pageable host memory loses **26–88%** vs. pinned — always allocate pinned host buffers (`hipHostMalloc` / 2 MB hugepages) and avoid CPU remote MMIO reads (`0.18 GB/s`).

![RX 9070 XT Inter-Connectivity Benchmark Results & Engine Selection Summary](../logs/9070xt-1217-inter-connectivity/inter-connectivity-gfx1201-benchmark-summary.svg)

---

## 2. Hardware Topology & Link Verification

Verified via `amd-smi static -g 0 -b -v -a` and `/sys/bus/pci/devices/0000:03:00.0/`:

- **GPU PCIe BDF:** `0000:03:00.0` (AMD Radeon RX 9070 XT, `gfx1201`)
- **Active PCIe Link:** **`32.0 GT/s × 16` (PCIe Gen 5 x16)** — `max_link_speed = current_link_speed = 32.0 GT/s`, `max_link_width = current_link_width = 16`.
  - Theoretical unidirectional payload peak (128b/130b): `32 × 16 × (128/130) / 8 = 63.02 GB/s`.
- **Resizable BAR (BAR0):** `0x000000f800000000 – 0x000000fbffffffff` = **16 GiB full VRAM aperture** (Resizable BAR confirmed active).
- **VRAM:** `16,304 MB` Hynix GDDR6, **256-bit** bus, `MCLK = 1258 MHz` (`20 Gbps` effective → `640.0 GB/s` theoretical DRAM peak).
- **On-Die Cache Hierarchy (from `/sys/class/kfd/kfd/topology/nodes/1/caches/` & `amd-smi`):**
  - **L0/L1:** `32 KB × 64` vector L0 (`2 MB`), `16 KB × 32` scalar, `32 KB × 32` inst, `256 KB × 8` shader-array L1 (`2 MB`).
  - **L2:** **`8 MB`** (`8,192 KB`) unified across all 64 CUs.
  - **L3 (3rd-Gen Infinity Cache / MALL):** **`64 MB`** (`65,536 KB`) clocked by **`FCLK_0 = 2400 MHz`** (`amd-smi` `MAX_CLK`). AMD does not publish an official raw GB/s spec for L3; architecture-derived peak for 16 MALL channels (`64 B/cycle` each = `1,024 B/cycle`) at `2.40 GHz` is **`16 × 64 × 2.40e9 = ~2,458 GB/s (~2.46 TB/s)`** (practical read-only ceiling `~2.0–2.3 TB/s`).

![RX 9070 XT Hardware Interconnect & Memory Topology](../logs/9070xt-1217-inter-connectivity/inter-connectivity-gfx1201-hardware-topology.svg)

---

## 3. Methodology: `rocm_bandwidth_test plugin --run tb p2p` vs. `TransferBench` & HIP

In desktop/server ROCm installations, the [AMD Radeon AI PRO ROCm & PyTorch Guide](https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-ai-pro-rocm-pytorch-guide.pdf) runs:
```bash
sudo /opt/rocm/bin/rocm_bandwidth_test plugin --run tb p2p
```
Inside ROCm 10.2 Python-packaged vLLM containers (`_rocm_sdk_devel`), `rocm_bandwidth_test` is not preinstalled (and building the full `ROCm/rocm_bandwidth_test` plugin wrapper requires `libcurl`). However, its **`tb p2p` plugin is literally `ROCm/TransferBench`'s `p2p` preset**, which compiles directly with `hipcc` and `-lnuma` in ~60 seconds.

To get complete coverage of **both** TransferBench's `p2p` diagnostics and fine-grained size sweeps (pinned vs. pageable, L3 vs. GDDR6), we run two complementary benchmarks via [`scripts/inter-connectivity/run_inter_connectivity_suite.sh`](../scripts/inter-connectivity/run_inter_connectivity_suite.sh):
1. **[`hip_mem_bandwidth_bench.hip`](../scripts/inter-connectivity/hip_mem_bandwidth_bench.hip):** Sweeps `1 → 1024 MiB` across Pinned/Pageable H2D & D2H, dual-stream bidirectional PCIe, `hipMemcpyDtoDAsync`, and a vectorized `uint4` shader copy kernel.
2. **`ROCm/TransferBench p2p` (`tb p2p`):** Runs the exact `p2p` preset (256 MiB/direction) under `GFX` executor (default), `USE_GPU_DMA=1` (SDMA), `USE_REMOTE_READ=1` (GPU pulling Host memory), and a custom 2-transfer GPU-driven full-duplex PCIe config ([`tb_bidir_pcie.cfg`](../scripts/inter-connectivity/tb_bidir_pcie.cfg)).

---

## 4. Live Results: PCIe H2D / D2H & Bidirectional Bandwidth

### 4.1 HIP Size Sweep (`1 MiB → 1024 MiB`, Median of 15–30 Iters)
Raw log: [`hip_mem_bandwidth_bench.log`](../logs/9070xt-1217-inter-connectivity/hip_mem_bandwidth_bench.log)

| Size | H2D Pinned | D2H Pinned | H2D Pageable | D2H Pageable | BiDir H2D+D2H (Dual-Stream) |
|---:|---:|---:|---:|---:|---:|
| `1 MiB` | `31.81 GB/s` | `31.93 GB/s` | `3.71 GB/s` | `3.63 GB/s` | `47.57 GB/s` |
| `4 MiB` | `42.31 GB/s` | `42.64 GB/s` | `7.05 GB/s` | `7.04 GB/s` | `54.83 GB/s` |
| `16 MiB` | `48.45 GB/s` | `50.01 GB/s` | `12.93 GB/s` | `12.89 GB/s` | `57.47 GB/s` |
| `32 MiB` | `50.93 GB/s` | `51.79 GB/s` | `18.12 GB/s` | `18.04 GB/s` | `57.76 GB/s` |
| `64 MiB` | `51.36 GB/s` | `52.38 GB/s` | `25.54 GB/s` | `25.87 GB/s` | `57.82 GB/s` |
| `128 MiB` | `51.59 GB/s` | `52.53 GB/s` | `30.46 GB/s` | `30.71 GB/s` | `57.59 GB/s` |
| `256 MiB` | `51.69 GB/s` | `52.60 GB/s` | `33.53 GB/s` | `34.31 GB/s` | `57.72 GB/s` |
| `512 MiB` | `51.76 GB/s` | `52.63 GB/s` | `35.48 GB/s` | `37.59 GB/s` | `57.89 GB/s` |
| `1024 MiB` | **`51.80 GB/s`** | **`52.65 GB/s`** | `38.07 GB/s` | `38.72 GB/s` | **`57.92 GB/s`** |

### 4.2 `TransferBench p2p` (`tb p2p`, 256 MiB/direction)
Raw logs: [`transferbench_p2p.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p.log) · [`transferbench_p2p_dma.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_dma.log) · [`transferbench_p2p_remote_read.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_remote_read.log) · [`transferbench_bidir_pcie.log`](../logs/9070xt-1217-inter-connectivity/transferbench_bidir_pcie.log)

| `TransferBench` Mode | `CPU → GPU` (H2D) | `GPU → CPU` (D2H) | BiDir (`CPU↔GPU`) | `GPU → GPU` (Payload) |
|---|---:|---:|---:|---:|
| **`p2p` Default (GFX, Local-Read)** | `23.92 GB/s` *(4 CPU threads)* | **`51.81 GB/s`** | `65.76 – 66.14 GB/s` *(sum of dir. peaks)* | **`290.78 GB/s`** *(581.6 GB/s R+W)* |
| **`p2p` `USE_GPU_DMA=1` (SDMA)** | `23.97 GB/s` *(4 CPU threads)* | **`52.51 GB/s`** | **`71.34 – 72.53 GB/s`** *(sum of dir. peaks)* | `90.81 GB/s` *(181.6 GB/s R+W)* |
| **`p2p` `USE_REMOTE_READ=1` (GFX pull)** | **`51.62 GB/s`** *(GPU pulling)* | `0.18 GB/s` *(CPU MMIO read)* | `41.31 – 42.21 GB/s` *(sum of dir. peaks)* | `289.49 GB/s` *(579.0 GB/s R+W)* |
| **Custom BiDir (`DMA H2D` + `GFX D2H`)** | `28.72 GB/s` | `31.58 GB/s` | `57.01 GB/s` *(wall-clock completed)* | — |
| **Custom BiDir (`GFX H2D` + `DMA D2H`)** | `28.38 GB/s` | `26.83 GB/s` | `53.37 GB/s` *(wall-clock completed)* | — |
| **Custom BiDir (`GFX H2D` + `GFX D2H`)** | `27.16 GB/s` | `32.52 GB/s` | `53.80 GB/s` *(wall-clock completed)* | — |

**Key PCIe Takeaways:**
1. **Always use pinned host memory (`hipHostMalloc` / `pin_memory=True`) for H2D/D2H:** Pinned transfers saturate PCIe Gen 5 x16 at **`51.8–52.7 GB/s`**, whereas pageable memory loses **26%** at 1 GiB and **>85%** on small 1–4 MiB transfers.
2. **Never let the CPU do remote reads (`USE_REMOTE_READ=1` D2H = `0.18 GB/s`):** Uncached PCIe BAR0 MMIO reads by CPU cores are ~290× slower than GPU-pushed D2H (`52.5 GB/s`).
3. **Why default `tb p2p` shows `23.9 GB/s` for `CPU → GPU`:** TransferBench's default `p2p` uses only 4 CPU threads pushing over BAR0 (`NUM_CPU_SE=4`). When the GPU pulls from pinned host memory (`USE_REMOTE_READ=1` or `hipMemcpyAsync` SDMA), H2D hits the full **`51.6–51.8 GB/s`** PCIe Gen 5 x16 rate.

> **Why Bidirectional Wall-Clock `H2D + D2H` Caps at ~57–58 GB/s Instead of ~100+ GB/s:**
> Although PCIe Gen 5 x16 is full-duplex (`63.02 GB/s` TX + `63.02 GB/s` RX = `126.04 GB/s` theoretical), three hardware ceilings bound full-duplex completed throughput on a desktop RX 9070 XT host:
> 1. **Shared GPU Bus Interface (BIF) Master Port & Read-Credit Contention:** Every balanced GPU-initiated bidirectional combination hits the exact same `~57–58 GB/s` wall-clock completed ceiling (`hipMemcpyAsync` dual-stream: `57.92 GB/s`; dual-engine GPU-initiated SDMA: `57.47 GB/s`; TransferBench `DMA H2D + GFX D2H`: `57.01 GB/s`). *(Note: TransferBench `p2p` reports `72.53 GB/s` for `CPU-push + GPU-DMA`, but that metric sums asymmetric directional peak rates `21.89 + 50.64 GB/s` where the faster direction finishes early, rather than wall-clock throughput until both copies complete.)*
> 2. **Host Dual-Channel DDR5 & CPU I/O Die Ceiling (`~65–85 GB/s`):** Sustaining `100 GB/s` full-duplex `H2D + D2H` requires `50 GB/s` host RAM read + `50 GB/s` host RAM write (`100 GB/s` total DDR5 + CPU fabric bandwidth), which exceeds a consumer dual-channel DDR5 Ryzen platform (8–12 channel EPYC / Threadripper PRO hosts or direct GPU↔GPU P2P inside a PCIe Gen 5 switch remove this host-DRAM bottleneck).
> 3. **PCIe Posted vs. Non-Posted TLP Overhead:** GPU-initiated H2D sends non-posted Memory Read (`MRd`) headers on TX and waits for Completion (`CplD`) packets on RX, contending with D2H posted Memory Writes (`MWr`) and flow-control DLLPs inside the root complex.

### 4.3 UVA (Unified Virtual Addressing) Pinned-Host Row-Gather (`embed-host`) & Multi-GPU P2P Readiness

> **What is UVA?** *Unified Virtual Addressing* maps pinned host DDR5 RAM (`hipHostMallocMapped` + `hipHostGetDevicePointer`) into the GPU's 64-bit virtual address space so a GPU kernel can directly dereference host RAM pointers via normal load/store instructions over PCIe — without calling `hipMemcpy` and without automatic page migration (data stays physically in host RAM).

Using [`scripts/inter-connectivity/hip_p2p_comm_bench.hip`](../scripts/inter-connectivity/hip_p2p_comm_bench.hip) (log: [`hip_p2p_comm_bench.log`](../logs/9070xt-1217-inter-connectivity/hip_p2p_comm_bench.log)), we tested direct GPU UVA row-gathers from a **640 MiB** pinned host embedding table (`65,536 × 5,120 BF16`, reproducing Radiance PR `#56`):

| Tokens / Step | Payload | Median Latency | Effective PCIe BW |
|---:|---:|---:|---:|
| `1 – 8` (decode) | `10 – 80 KiB` | **`25.1 – 25.4 µs`** | `0.4 – 3.2 GB/s` |
| `16` (batched decode) | `160 KiB` | **`16.8 µs`** | `9.75 GB/s` |
| `64` | `640 KiB` | `40.6 µs` | `16.14 GB/s` |
| `512` (prefill) | `5 MiB` | `131.9 µs` | `39.77 GB/s` |
| `2048` (prefill) | `20 MiB` | `436.1 µs` | **`48.09 GB/s`** |

- At decode (`1–16` tokens), direct UVA reads from pinned host RAM add only **`17–25 µs` (~0.1% of a 15–22 ms decode step)**; at `2048`-token prefill they reach **`48.1 GB/s`** (93% of PCIe Gen5 x16 peak).
- On **2/4/8-GPU RDNA4 hosts**, the same binary automatically enables Sections 3 & 4: `hipMemcpyPeerAsync` (UniDir & BiDir), **Shader Peer-Write vs. Peer-Read** (catches broken PLX/ACS switch peer reads), and **System-Scope (`__HIP_MEMORY_SCOPE_SYSTEM`) P2P One-Shot All-Reduce** (`16 KiB–1 MiB`, vLLM `#61848` pattern with correctness verification).

---

## 5. Live Results: GPU Internal D2D Bandwidth (Infinity Cache L3 vs. GDDR6)

Effective bandwidth = `2 × Size / Time` (counting both Read + Write, matching STREAM Copy). Raw log: [`hip_mem_bandwidth_bench.log`](../logs/9070xt-1217-inter-connectivity/hip_mem_bandwidth_bench.log).

| Copy Size | Working Set (R+W) | Cache Tier | `hipMemcpyDtoDAsync` | Shader `uint4` Copy | Shader p10–p90 (ms) |
|---:|---:|---|---:|---:|---:|
| `1 MiB` | `2 MiB` | L2 / L3 | `246.14 GB/s` | `237.23 GB/s` | `0.009 – 0.009 ms` |
| `4 MiB` | `8 MiB` | **64 MB L3** | `718.20 GB/s` | `768.19 GB/s` | `0.011 – 0.011 ms` |
| `16 MiB` | `32 MiB` | **64 MB L3** | `1,482.02 GB/s` | `1,088.02 GB/s` | `0.030 – 0.033 ms` |
| `32 MiB` | `64 MiB` | **64 MB L3** | **`1,584.25 GB/s`** | **`1,322.06 GB/s`** | `0.049 – 0.053 ms` |
| `64 MiB` | `128 MiB` | **GDDR6 DRAM** | `593.46 GB/s` | `577.82 GB/s` | `0.232 – 0.234 ms` |
| `128 MiB` | `256 MiB` | **GDDR6 DRAM** | **`599.39 GB/s`** | `585.23 GB/s` | `0.456 – 0.461 ms` |
| `256 MiB` | `512 MiB` | **GDDR6 DRAM** | `591.68 GB/s` | **`585.63 GB/s`** | `0.913 – 0.921 ms` |
| `512 MiB` | `1,024 MiB` | **GDDR6 DRAM** | `513.50 GB/s` | `582.56 GB/s` | `1.841 – 1.855 ms` |
| `1024 MiB` | `2,048 MiB` | **GDDR6 DRAM** | `542.02 GB/s` | `579.55 GB/s` | `3.697 – 3.714 ms` |

- **Exact 64 MB Infinity Cache Cliff (Why `4–32 MiB` Exceeds the `640 GB/s` GDDR6 Spec):** `640 GB/s` is strictly the **off-chip GDDR6** ceiling. For copy sizes `≤ 32 MiB` (`≤ 64 MiB` total Read + Write working set), data fits completely inside the **on-die 64 MB L3 SRAM** (estimated `~2.46 TB/s` ceiling at `FCLK_0 = 2.40 GHz`), reaching **`1,584.3 GB/s`** (`hipMemcpyDtoD`, ~64% of estimated L3 peak) and **`1,322.1 GB/s`** (shader) without touching off-chip GDDR6. Crossing to `64 MiB` (`128 MiB` R+W > 64 MB L3) spills to off-chip GDDR6 and drops cleanly onto the **`580–599 GB/s` DRAM plateau (`91–94%` of `640 GB/s` spec)**.
- **Large-buffer stability:** For `512–1024 MiB` copies, the vectorized `uint4` shader kernel sustains **`580–583 GB/s`** (consistently outperforming `hipMemcpyDtoDAsync` at `512–542 GB/s`).

---

## 6. SDMA P2P, GPU-Initiated SDMA (`RCCL`/`rocSHMEM`) & `ROCm/mori` Compatibility

### 6.1 Hardware SDMA Capabilities on RX 9070 XT (`gfx1201`)
From [`logs/9070xt-1215/kfd-topology-property-9070.log`](../logs/9070xt-1215/kfd-topology-property-9070.log) (`/sys/class/kfd/kfd/topology/nodes/1/properties`):
- **`num_sdma_engines: 2`** (2 hardware PCIe/general SDMA engines)
- **`num_sdma_xgmi_engines: 0`** (no XGMI bridge — PCIe only)
- **`num_sdma_queues_per_engine: 6`** (12 hardware SDMA queues total)
- **`p2p_links_count: 1`** (PCIe P2P exposed via KFD)

### 6.2 Live SDMA & Shader P2P Verification (`dGPU gfx1201 ↔ iGPU gfx1036`)
Tested live with `HIP_VISIBLE_DEVICES` unset between `GPU 0` (RX 9070 XT, `gfx1201`) and `GPU 1` (Ryzen iGPU, `gfx1036`, DDR5-backed VRAM; logs: [`hip_p2p_comm_bench_dgpu_igpu.log`](../logs/9070xt-1217-inter-connectivity/hip_p2p_comm_bench_dgpu_igpu.log) · [`transferbench_p2p_dgpu_igpu_hsa_dma.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_dgpu_igpu_hsa_dma.log)):

| Method (256 MiB) | `GPU 0 → GPU 1` (UniDir) | `GPU 0 ↔ GPU 1` (BiDir) | Notes |
|---|---:|---:|---|
| **`TransferBench` HSA SDMA (`USE_GPU_DMA=1 USE_HSA_DMA=1`)** | **`52.51 GB/s`** | **`65.29 – 65.34 GB/s`** *(49.7 + 15.6)* | Saturates PCIe Gen 5 x16 (**83.3%**) with **0% CU usage** (`transferbench_p2p_dgpu_igpu_hsa_dma.log`). |
| **`hipMemcpyPeerAsync` (HIP SDMA)** | **`48.52 GB/s`** | `31.22 GB/s` | Standard HIP P2P copy path. |
| **Direct Shader Peer-Write / Peer-Read (`hip_p2p_comm_bench`)** | **`52.18 GB/s`** (Wr) / **`51.54 GB/s`** (Rd) | — | Confirms clean PCIe peer access (no PLX/ACS peer-read collapse). |

> **Terminology Note (`GPU_DMA` vs. `SDMA` in TransferBench):** There is **no hardware difference** — **SDMA (System DMA)** is AMD's name for the GPU's dedicated hardware DMA copy engines (`num_sdma_engines = 2` on RX 9070 XT), which TransferBench labels `GPU-Executor: DMA`. The TransferBench flags only choose the software submission path:
>
> | TransferBench Flags | Executor Label | Hardware Used | Software Submission Path |
> |---|---|---|---|
> | `USE_GPU_DMA=0` *(default)* | `GPU-Executor: GFX` | 64 CUs (compute shaders) | HIP load/store copy kernel (not SDMA) |
> | `USE_GPU_DMA=1` (`USE_HSA_DMA=0`) | `GPU-Executor: DMA` | Hardware SDMA engines | HIP `hipMemcpyAsync` |
> | `USE_GPU_DMA=1 USE_HSA_DMA=1` | `GPU-Executor: DMA` | Hardware SDMA engines | Direct HSA `hsa_amd_memory_async_copy_on_engine` (bypasses HIP wrapper, targets specific SDMA engines) |

### 6.3 What Works vs. Current Limitations on RDNA4 (`gfx1201`)

| Feature / Project | Supported on `gfx1201`? | Status, Limitations & Recommended Path |
|---|---|---|
| **Host-Initiated SDMA (`hipMemcpyAsync`, `hipMemcpyPeerAsync`, `hsa_amd_memory_async_copy_on_engine`)** | **Yes** | **Works at full PCIe Gen 5 x16 (`51.8–52.7 GB/s`) with 0% CU usage.** Best for large bulk P2P transfers (`≥ 1 MiB`: `AllGather`, KV migration, PP activations) overlapped with compute on separate HIP streams. |
| **GPU-Initiated GFX Load/Store P2P** ([`hip_p2p_comm_bench.hip`](../scripts/inter-connectivity/hip_p2p_comm_bench.hip), [vLLM `#61848`](https://github.com/vllm-project/vllm/pull/61848)) | **Yes** | **Works (`51.5–52.2 GB/s` Peer-Read/Write).** Best for small-message TP `AllReduce` (`16 KiB–256 KiB`, `~13–32 µs` in [vLLM `#61848`](https://github.com/vllm-project/vllm/pull/61848)). **Limitation:** RDNA4 PCIe is non-cache-coherent (`NC`), so device-side synchronization **must** use system-scope `release/acquire` atomics (`__HIP_MEMORY_SCOPE_SYSTEM`) rather than relaxed barriers. |
| **GPU-Initiated SDMA (`RCCL GIN-SDMA` & `rocSHMEM -DUSE_SDMA=ON`)** ([AMD Blog](https://rocm.blogs.amd.com/software-tools-optimization/gpu-initiated-sdma/README.html)) | **No** *(CDNA3/4 only)* | **Not supported on `gfx1201`.** Device-side SDMA ring-buffer builders (`shader_sdma` / `anvil_device.hpp`) hardcode `gfx9` SDMA packet structs and `s_waitcnt` encodings, and both `RCCL --rocshmem-gin` and `rocSHMEM v3.8` target `gfx942`/`gfx950` (`wave64`, XGMI symmetric memory). |
| **`ROCm/mori` (`MORI-SHMEM` / `MORI-CCO` P2P)** ([`ROCm/mori`](https://github.com/ROCm/mori)) | **No** *(CDNA / MI450 only)* | **Not supported on `gfx1201`.** `setup.py` restricts `_supported_arch_list` to `["gfx942", "gfx950", "gfx1250", "gfx1250-strict"]` (`gfx1250` = MI450, not RDNA4). Only PCI class `0x0300` topology discovery recognizes RDNA4 (`pci.cpp`); `ccoSdma` and dispatch/combine kernels target CDNA/XGMI. |

### 6.4 PCIe-Switch & NUMA-Aware P2P Lessons from HyLink / PCCL

[HyLink](https://github.com/Networked-System-and-Security-Group/HyLink) (*ACM ATC 2026*, *"Towards High-Throughput Collective Communication via Harnessing PCIe and Dedicated Interconnects"*) introduces **PCCL (`pcie-ccl`)**, a PCIe-native collective runtime whose techniques map directly onto PCIe-only multi-GPU RDNA4 (`gfx1201`) servers (e.g., 4×/8× R9700 with PCIe switches / dual-socket EPYC):

1. **Hybrid Intra-Switch P2P (`D2D`) + Cross-NUMA Dual-Placement (`D2H` / `H2D`):**
   - For multi-NUMA / PCIe-switch hosts (`allgather_0011_direct.xml`), GPUs sharing a PCIe switch exchange directly via **`D2D` P2P** (avoiding root-complex and host DRAM), while cross-NUMA transfers perform **1× remote `D2H`** directly into the destination NUMA node's pinned host buffer so all destination GPUs read via **NUMA-local `H2D`** — eliminating repeated cross-socket reads and CPU `H2H` bridge copies.
2. **2 MB Hugepage Pinned Shared Host Buffers (`MFD_HUGETLB` + `hipHostRegister`):**
   - Reduces IOMMU/TLB miss overhead on multi-process DMA transfers (important alongside `iommu=pt` on EPYC/Threadripper hosts).
3. **Zero-CU DMA Lanes + Stream Memory Wait Ops:**
   - Drives asynchronous `D2H`, `H2D`, and `D2D` SDMA lanes with subchunk pipelining and stream wait/write ops (`hipStreamWaitValue32`), keeping 100% of CUs free for FP8 GEMM compute.
4. **RDNA4 Scope & Caveats:**
   - **Best fit:** Large bulk PCIe collectives (`≥ 1 MiB`: `AllGather`, `ReduceScatter`, `AllToAll`, prefill), where `gfx1201` SDMA saturates PCIe Gen 5 x16 (`51.8–52.7 GB/s`). Note that single-card GPU-initiated concurrent `H2D + D2H` caps around **`57–58 GB/s`** on RX 9070 XT (§4.1–4.2), bounding single-card full-duplex gain.
   - **Not for tiny decode AllReduce (`16–256 KiB`):** Keep single-WG GFX P2P with `__HIP_MEMORY_SCOPE_SYSTEM` `release/acquire` barriers (vLLM `#61848` / [`hip_p2p_comm_bench.hip`](../scripts/inter-connectivity/hip_p2p_comm_bench.hip)) for low-latency LLM decode.

### 6.5 Live Proof-of-Concept: Host-Initiated vs. GPU-Initiated SDMA v7 on `gfx1201` (Large & Small Messages)

#### Host-Initiated vs. GPU-Initiated Engine & CU Usage
ROCm (`ROCr` / `libhsa-runtime64`) dispatches host-initiated `hipMemcpyAsync` calls differently by direction:
- **Host-Initiated H2D / D2H Pinned & P2P (`hipMemcpyPeerAsync`):** Uses hardware **SDMA engines (`0 CUs`)**, reaching `51.8–52.7 GB/s`. *(Pageable H2D/D2H also uses `0 CUs` but burns CPU `memcpy` staging time.)*
- **Host-Initiated GPU Internal D2D (`hipMemcpyDtoDAsync`):** Uses a **compute blit kernel (`uses CUs`)** by default, which is why it reaches `1,584 GB/s` (L3) and `599 GB/s` (GDDR6) vs. pure SDMA D2D at `~168–182 GB/s` R+W.
- **Why GPU-Initiated SDMA Still Matters:** Host-initiated SDMA on *independent HIP streams* can overlap compute (and pre-enqueued stream waits/copies do not require returning control to the CPU on every op). However, host-initiated transfers still require static pre-scheduling from the host or splitting a kernel at same-stream boundaries. **GPU-initiated SDMA** uniquely enables a running kernel to **dynamically select and submit** tile/expert-level SDMA transfers mid-kernel (1 CU / 1 wave32 rings the doorbell while the other 63 CUs keep executing FP8 WMMA).

#### Large-Message Throughput (`16 – 256 MiB`, 1 CU / 1 Wave32)
Using ROCm 10.2's **`hsa_amd_queue_create(HSA_AMD_QUEUE_ENGINE_SDMA)`** API, [`hip_gpu_initiated_sdma_gfx1201.hip`](../scripts/inter-connectivity/hip_gpu_initiated_sdma_gfx1201.hip) drives both Engine 0 and Engine 1 directly from device code (`SDMA_OP_COPY` + `SDMA_OP_FENCE` + `s_wait_storecnt 0x0`, log: [`gpu_initiated_sdma_gfx1201.log`](../logs/9070xt-1217-inter-connectivity/gpu_initiated_sdma_gfx1201.log)):

| Copy Size | Host `hipMemcpy` H2D / D2H / BiDir | GPU-Initiated SDMA H2D (Eng 0) | GPU-Initiated SDMA D2H (Eng 1) | GPU-Initiated Dual-Eng BiDir (1 CU) | Verify |
|---:|---|---:|---:|---:|---|
| `16 MiB` | `48.5 / 50.0 / 57.5 GB/s` | `46.40 GB/s` | `46.86 GB/s` | `55.71 GB/s` | **PASS** |
| `64 MiB` | `51.4 / 52.4 / 57.8 GB/s` | `50.85 GB/s` | `51.61 GB/s` | `57.09 GB/s` | **PASS** |
| `256 MiB` | `51.7 / 52.6 / 57.7 GB/s` | **`51.00 GB/s`** | **`52.48 GB/s`** *(99.8% of host)* | **`57.47 GB/s`** *(99.6% of host)* | **PASS** |

#### Small-Message Host-Visible D2H Latency Sweep (`4 KiB → 16 MiB`)
Comparing pipelined **Host `hipMemcpyAsync`** vs. **In-Kernel GPU-Initiated SDMA v7** (persistent loop inside 1 CU) vs. **Persistent Coherent GFX UVA Store** (16 CUs, persistent loop with `hipHostMallocCoherent` + `__threadfence_system()` per iteration — identical launch amortization and host-visible PCIe completion):

| Message Size | Host `hipMemcpyAsync` | In-Kernel GPU SDMA (1 CU) | Persistent Coherent GFX UVA (16 CUs) | GPU SDMA Eff. BW |
|---:|---:|---:|---:|---:|
| `4 KiB` | `2.95 µs` | `8.94 µs` | **`6.87 µs`** | `0.46 GB/s` |
| `16 KiB` | `2.83 µs` | `8.79 µs` | **`7.14 µs`** | `1.86 GB/s` |
| `64 KiB` | `6.18 µs` | `9.90 µs` | **`8.58 µs`** | `6.62 GB/s` |
| `128 KiB` | `7.10 µs` | `10.99 µs` | **`9.65 µs`** | `11.92 GB/s` |
| `256 KiB` | `9.61 µs` | `13.55 µs` | **`11.40 µs`** | `19.34 GB/s` |
| `512 KiB` | `14.30 µs` | `18.19 µs` | **`14.30 µs`** | `28.82 GB/s` |
| `1 MiB` | `23.54 µs` | `27.46 µs` | **`20.81 µs`** *(50.4 GB/s)* | `38.19 GB/s` |
| `4 MiB` | `83.62 µs` | `87.39 µs` | `82.98 µs` | `48.00 GB/s` |
| `16 MiB` | `322.66 µs` | **`326.61 µs`** *(1 CU)* | `337.05 µs` *(16 CUs)* | **`51.37 GB/s`** |

- **Key Finding (Matched Persistent-Kernel Host-Visible D2H):** With identical launch amortization and host-visible PCIe completion (`__threadfence_system()`), **Persistent Coherent GFX UVA (`6.87–20.81 µs`, 16 CUs)** is ~1.5–6.6 µs faster than synchronous **In-Kernel GPU SDMA (`8.94–27.46 µs`, 1 CU)** for `4 KiB–1 MiB`, reaches parity at `4 MiB` (`83.0` vs. `87.4 µs`), and **In-Kernel GPU SDMA wins at `16 MiB` (`326.6` vs. `337.1 µs`, `51.37 GB/s`) while freeing 63 of 64 CUs** for compute. *(For multi-GPU collectives like TP `AllReduce`, the exact GFX-vs-SDMA crossover depends on topology and GPU count and should be measured directly on the target multi-GPU host.)*

### 6.6 Decision Matrix: Host-Initiated vs. GPU-Initiated Transfers & Use Cases on `gfx1201`

| Dimension | Host-Initiated SDMA (`hipMemcpyAsync` / `hipMemcpyPeerAsync`) | GPU-Initiated SDMA v7 (`HSA_AMD_QUEUE_ENGINE_SDMA`, 1 CU) | GPU-Initiated GFX Load/Store (`UVA` / Peer-Read & Write) |
|---|---|---|---|
| **Who Triggers Copy** | CPU / Host stream scheduler | GPU kernel (1 CU / 1 wave32 rings doorbell) | GPU kernel (compute shaders) |
| **CU Occupancy** | **0 CUs** *(H2D / D2H / P2P)* | **1 CU** (63 / 64 CUs free for compute) | **1–32 CUs** (competes with compute) |
| **CPU Involvement** | Pre-enqueued on host stream (static schedule; independent streams can overlap compute) | **Zero** (dynamic mid-kernel selection & doorbell ring) | **Zero** (inline load/store) |
| **Host-Visible D2H Latency (`4–256 KiB`)** | **`2.8 – 9.6 µs`** *(pipelined stream)* | `8.8 – 13.6 µs` *(sync doorbell + fence)* | **`6.9 – 11.4 µs`** *(persistent coherent + `__threadfence_system`)* |
| **Large-Msg PCIe BW (`16–256 MiB`)** | **`48.5 – 52.6 GB/s`** (`57.9` BiDir) | **`46.4 – 52.5 GB/s`** (`57.5` BiDir) | **`49.8 – 52.2 GB/s`** (`53.4–59.7` BiDir) |
| **In-Flight Reduction (`+`)** | No | No *(copy + atomic signal only)* | **Yes** *(fused reduction + copy)* |
| **Overlap Granularity** | Stream-level (independent streams overlap compute; same-stream ops wait at kernel boundaries) | **Dynamic mid-kernel** (data-dependent tile/expert submission inside a running kernel) | **Dynamic mid-kernel** (fused epilogue / row-gather / reduction) |
| **Recommended RDNA4 Use Cases** | • Model weight / LoRA / checkpoint loading<br>• KV-cache offload to host RAM / disk (`KVCACHE=ram`)<br>• Coarse Pipeline Parallelism (PP) stage handoff<br>• HyLink/PCCL-style bulk `AllGather` (`≥ 1 MiB`) | • Fused compute+comm kernels with large payloads (`≥ 1–4 MiB`): tile-pipelined GEMM epilogue, MoE bulk `AllToAll`, persistent `AllGather`<br>• Eliminating CPU launch stalls while keeping 63 CUs on FP8 WMMA | • Small-message TP `AllReduce` during LLM decode (`16–256 KiB`, vLLM `#61848` w/ `__HIP_MEMORY_SCOPE_SYSTEM` barriers)<br>• Pinned-host UVA `embed-host` row-gather (`16–25 µs` for 1–16 tokens)<br>• GPU internal GDDR6 D2D (`580–586 GB/s`) |

### 6.7 Live `AMDResearch/kiwi` Sub-Microsecond GPU→CPU→GPU Benchmark (`gfx1201`, PCIe Gen 5 x16)

> **What is RTT?** *Round-Trip Time* — the full `GPU → CPU → GPU` ping-pong latency over PCIe (GPU writes a request across PCIe → spinning CPU thread reads it and writes an ack → GPU observes the ack).

Built [`AMDResearch/kiwi`](https://github.com/AMDResearch/kiwi) (`-DHIP_ARCHITECTURES=gfx1201`, native `wave32` C++ core) and measured live GPU→CPU→GPU round-trip latency over PCIe Gen 5 x16 (log: [`kiwi_queue_baselines.log`](../logs/9070xt-1217-inter-connectivity/kiwi_queue_baselines.log)):

| Benchmark | Iterations | Round-Trip Latency | Throughput / Notes |
|---|---:|---:|---|
| **`harness_queue_baselines_cpp` (`kiwi-spsc-cpp`, `ack_mem=device`)** | `100,000` | **`1.04 µs` p50 RTT** (`0.96 µs` min / `1.24 µs` p99 / `1.07 µs` avg) | Est. `~0.52 µs` one-way (`RTT/2`, assuming symmetric path); **1.85× faster** than MI300X's `1.92 µs` p50 RTT. |
| **`bench_pcie_latency` (raw PCIe ping-pong)** | `100,000` | **`1.30 µs` avg RTT** | Raw unqueued PCIe store-and-poll baseline (`130.3 ms` total). |
| **`bench_queue_latency` (SPSC 56B collective push)** | `1,000,000` | **`1.46 µs` avg RTT** | **`686,034 ops/sec`** sustained. |
| **`bench_invoke_latency` (full host callback invocation, host-coherent ack)** | `1,000,000` | **`1.43 µs` avg RTT** | **`697,578 ops/sec`** sustained (est. `< 0.72 µs` one-way via `RTT/2`). |

- **Why This Matters (KIWI's Value Proposition vs. SDMA / GFX P2P):**
  - Direct GFX P2P and GPU-initiated SDMA only move memory **within the same box** — a GPU kernel cannot directly call OS/CPU APIs to drive standard **cross-node RDMA NICs (`libibverbs` / RoCE)**, **NVMe storage**, or **CPU-side multi-NUMA schedulers (HyLink/PCCL)**.
  - Without KIWI, invoking CPU work requires ending the GPU kernel, synchronizing to the host, running CPU code, and relaunching a new kernel (`~15–25 µs` overhead + breaks HIP Graph capture + stalls all 64 CUs).
  - With **KIWI**, a persistent `gfx1201` kernel keeps computing on 63 CUs while 1 wave32 pushes a 64-byte request to a spinning CPU proxy (`1.04 µs` queue p50 RTT / `1.43 µs` full callback invoke avg RTT at `698k ops/s`), unlocking in-kernel cross-node MoE EP, dynamic KV-cache prefetch, and host-orchestrated PCIe routing.
- **Upstream Tracking — [`ROCm/mori#935`](https://github.com/ROCm/mori/issues/935) (*Plan for integrating KIWI EP into MoRI*):** MoRI has already landed KIWI as an optional op (`#860`) and moved KIWI's host-device queues into `cco` (Steps 1–2 complete; Step 3 integrates KIWI into `EPv2`). Notably, `#935` flags `wave32` chunk-format support as an open follow-up in MoRI — whereas upstream `AMDResearch/kiwi`'s C++ core already runs native `wave32` cleanly on RX 9070 XT (`gfx1201`), making `#935` a key upstream issue to track for RDNA4 MoE EP enablement.

#### Simple Rule of Thumb: When to Use Which on RDNA4 (`gfx1201`)

| What You Need | Use This | Why |
|---|---|---|
| Fused in-flight reduction (`+`) or UVA row-gather **in the same box** (e.g., decode TP `AllReduce`, `embed-host`) | **Direct GFX P2P / UVA** (`__HIP_MEMORY_SCOPE_SYSTEM`) | Supports fused `+` reduction and direct row-gather (`16.8–25.4 µs` `embed-host`); exact collective crossover depends on topology & GPU count. |
| Pure bulk memory copies **in the same box** (`≥ 4–16 MiB` H2D/D2H/P2P) | **Host SDMA / GPU-Initiated SDMA v7** (`51–52.7 GB/s`, `0–1 CU`) | Beats coherent GFX UVA at `16 MiB` (`326.6` vs. `337.1 µs`) while keeping 63–64 CUs free. |
| Trigger **cross-node RDMA (MoE EP)**, **NVMe/RAM KV-cache fetch**, or **CPU-side HyLink/PCCL orchestration** from inside a running GPU kernel | **KIWI** (`1.04 µs` queue p50 RTT · `1.43 µs` invoke avg RTT) | Gives a running `gfx1201` kernel ~1 µs RTT access to any CPU/NIC/storage API without stopping the kernel or breaking HIP Graphs. |

---

## 7. Multi-RDNA4 Connectivity Exploration Roadmap

Grounded in the hardware limits measured above (`52.5 GB/s` PCIe Gen 5 x16, `2` PCIe SDMA engines, non-coherent `NC` PCIe, `64 MB` L3, `0` XGMI), seven high-leverage directions can push multi-RDNA4 (`gfx1201`) connectivity beyond stock ROCm/RCCL:

| # | Exploration Candidate | Target Host | Expected Impact |
|---:|---|---|---|
| 1 | **Port HyLink `PCCL` HAL to HIP (`hip-pccl`)** | 4×/8× `gfx1201` (PCIe switch / dual-NUMA) | Hybrid intra-switch `D2D` + cross-NUMA dual-placement (`D2H` → local `H2D`) with 2 MB hugepages and `hipStreamWaitValue32`; **0% CU overhead** on bulk `AllGather`/`AllToAll`. |
| 2 | **Fused FP8 GEMM Epilogue + System-Scope P2P Tile Staging** | 1× (UVA/iGPU prototype) → 2×/4×/8× `gfx1201` | Peer-write finished `128×256` output tiles directly from [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip) + `__HIP_MEMORY_SCOPE_SYSTEM` per-tile release flags, hiding PCIe transfer latency behind GEMM tail compute. |
| 3 | **FP8-Quantized AllReduce / Residual Stream Over PCIe** | 1× (prototype) → 2×/4×/8× `gfx1201` | Quantize activations to OCP `e4m3fn` + per-token FP32 scale before crossing PCIe → **2× effective PCIe bandwidth** (`~105 GB/s` BF16-equivalent on Gen 5 x16). |
| 4 | **GPU-Initiated SDMA v7 Prototype on `gfx1201`** | **Done (§6.5, verified on 1× RX 9070 XT)** | Verified `HSA_AMD_QUEUE_ENGINE_SDMA` + `SDMA_OP_COPY` / `SDMA_OP_FENCE` + `s_wait_storecnt 0x0` from 1 CU / 1 wave32 (`50.0–52.5 GB/s` UniDir, `57.27 GB/s` Dual-Eng BiDir, `PASS`). |
| 5 | **Multi-Card Power/Clock Co-Scheduling (`200–317 W` sweep)** | 1× → 4×/8× `gfx1201` | Find the optimal `TFLOPS/W` & `tok/s/W` knee under PCIe-bound TP/EP so passive/blower multi-GPU rigs run 15 °C cooler without starving communication. |
| 6 | **PCIe Gen 5 Switch (`PEX89000`) + 100G–400G RoCE PD Disaggregation** | Multi-GPU / Multi-node | Benchmark Gen 5 switch (ACS off vs. on, x16 vs. x8/x8 bifurcation) and RoCE NICs sharing a Gen 5 switch for `40–50 GB/s` cross-node Pipeline Parallelism / Prefill-Decode disaggregation. |
| 7 | **Track KIWI Integration into MoRI ([`ROCm/mori#935`](https://github.com/ROCm/mori/issues/935))** | Upstream / Multi-node `gfx1201` | Monitor Step 3 (`EPv2` kernel family) and `wave32` chunk-format enablement in MoRI to bring KIWI's `0.52 µs` GPU→CPU proxy onto RDNA4 MoE Expert Parallelism. |

---

## 8. Standalone Scripts & Collected Logs

| Item | Path |
|---|---|
| **Quick-Start Guide** | [`scripts/inter-connectivity/README.md`](../scripts/inter-connectivity/README.md) |
| **One-Command Suite Runner** | [`scripts/inter-connectivity/run_inter_connectivity_suite.sh`](../scripts/inter-connectivity/run_inter_connectivity_suite.sh) |
| **HIP Bandwidth Benchmark** | [`scripts/inter-connectivity/hip_mem_bandwidth_bench.hip`](../scripts/inter-connectivity/hip_mem_bandwidth_bench.hip) |
| **TransferBench BiDir PCIe Config** | [`scripts/inter-connectivity/tb_bidir_pcie.cfg`](../scripts/inter-connectivity/tb_bidir_pcie.cfg) |
| **HIP Size Sweep Log** | [`logs/9070xt-1217-inter-connectivity/hip_mem_bandwidth_bench.log`](../logs/9070xt-1217-inter-connectivity/hip_mem_bandwidth_bench.log) |
| **P2P & UVA Communication Microbenchmark** | [`scripts/inter-connectivity/hip_p2p_comm_bench.hip`](../scripts/inter-connectivity/hip_p2p_comm_bench.hip) · [`hip_p2p_comm_bench.log`](../logs/9070xt-1217-inter-connectivity/hip_p2p_comm_bench.log) · [`hip_p2p_comm_bench_dgpu_igpu.log`](../logs/9070xt-1217-inter-connectivity/hip_p2p_comm_bench_dgpu_igpu.log) |
| **GPU-Initiated SDMA v7 Prototype** | [`scripts/inter-connectivity/hip_gpu_initiated_sdma_gfx1201.hip`](../scripts/inter-connectivity/hip_gpu_initiated_sdma_gfx1201.hip) · [`gpu_initiated_sdma_gfx1201.log`](../logs/9070xt-1217-inter-connectivity/gpu_initiated_sdma_gfx1201.log) |
| **`AMDResearch/kiwi` GPU→CPU Latency Log** | [`logs/9070xt-1217-inter-connectivity/kiwi_queue_baselines.log`](../logs/9070xt-1217-inter-connectivity/kiwi_queue_baselines.log) |
| **TransferBench `p2p` Logs (`GFX` / `DMA` / `Remote-Read` / `BiDir` / `dGPU↔iGPU HSA-DMA`)** | [`transferbench_p2p.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p.log) · [`transferbench_p2p_dma.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_dma.log) · [`transferbench_p2p_remote_read.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_remote_read.log) · [`transferbench_bidir_pcie.log`](../logs/9070xt-1217-inter-connectivity/transferbench_bidir_pcie.log) · [`transferbench_p2p_dgpu_igpu_hsa_dma.log`](../logs/9070xt-1217-inter-connectivity/transferbench_p2p_dgpu_igpu_hsa_dma.log) |
