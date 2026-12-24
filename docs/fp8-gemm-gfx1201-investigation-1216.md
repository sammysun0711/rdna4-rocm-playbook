# FP8 GEMM Performance Investigation on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4)

**Date:** 2026-12-16  
**Target GPU:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, 64 CUs / 32 WGPs, 128 SIMD32, 64 KB LDS/CU, 16 GB GDDR6)  
**Environment:** ROCm 10.2.0 (`rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`), `hipBLASLt 100500` (`git 8faffed0f`), `flydsl 0.3.4.1`, `triton 3.8.0`, local `aiter` at `v0.1.24.post2` (`aedd90a58`)  
**Playbook Reference:** [`amd-radeon-9070xt-rocm-setup-validation-1215.md`](amd-radeon-9070xt-rocm-setup-validation-1215.md)

> **Live GPU Validation Update (2026-12-16 / 2026-12-24):** All benchmarks, pure-WMMA hardware ceiling tests, clock/power telemetry (`amd-smi`), `ROCm/FlyDSL`, `ROCm/aiter` Triton sweeps, custom `gfx1201` HIP WMMA kernels, and a direct **FlyDSL (`0.5.5`) port** have been **executed live on the AMD Radeon RX 9070 XT (`gfx1201`, 317 W TBP)**. See Section 7 for the complete live findings: under thermally matched `per-iter-sync` (`iters=1000`, `cold=80`, rotating 512 MiB, 5-minute cooldown between runs), [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip) sustains **240.4–261.2 TFLOPS** on `8192³`–`16384²×32768`, and its FlyDSL port [`flydsl_fp8_gemm_gfx1201.py`](../scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py) (`128x256x128_2x4_gn8_p2`) sustains **263.9–273.5 TFLOPS** (**347.5 TFLOPS** const `1.0`), beating matched `BK=128` HIP by **`+4.7%` to `+9.8%`** across all 6 shapes.

### Contents
- **[1. Executive Summary](#1-executive-summary):** Side-by-side comparison of all 8 FP8 GEMM backends/variants tested on `gfx1201`.
- **[2. Hardware Roofline vs. Observed hipBLASLt Performance](#2-hardware-roofline-vs-observed-hipblaslt-performance):** 389.3 TFLOPS spec vs. 2.46 GHz clock roofline and baseline `hipblaslt-bench` numbers.
- **[3. GitHub Issues Analysis](#3-github-issues-analysis):** Upstream `ROCm/rocm-libraries#10861` and `ROCm/TheRock#9175` confirmation.
- **[4. Root-Cause Analysis: Why hipBLASLt Stops at ~205 TFLOPS](#4-root-cause-analysis-why-hipblaslt-gfx1201-fp8-gemm-stops-at-205-tflops):** `MT128x128x64` ceiling, 256-VGPR wall, and `T,N` sub-dword load overhead.
- **[5. Alternative FP8 GEMM Kernels: `ROCm/FlyDSL` & `ROCm/aiter`](#5-alternative-fp8-gemm-kernels-on-gfx1201-rocmflydsl--rocmaiter):** Architecture, Triton configs, and CK/ASM/FlyDSL `gfx1201` vs. `gfx1250` coverage.
- **[6. Standalone Reproduction Scripts & Collected Logs](#6-standalone-reproduction-scripts--collected-logs-scriptsfp8-gemm-logs9070xt-1216-fp8-gemm):** Consolidated HIP/Python/bash benchmarks, telemetry tools, and raw logs.
- **[7. Live RX 9070 XT Measurements, True Hardware Ceiling & Max-TFLOPS Kernel](#7-live-rx-9070-xt-measurements-true-hardware-ceiling--max-tflops-kernel):** Pure WMMA ceiling, head-to-head rotating-buffer results, `B-Preshuffle` kernel design, 95.1s power/clock/thermal analysis, and ROCm blog comparison.
- **[8. Local FlyDSL FP8 GEMM on gfx1201](#8-local-flydsl-fp8-gemm-on-gfx1201)** — Tuned performance by shape, WMMA instructions per tile, and benchmark commands.

---

## 1. Executive Summary

| Backend / Repo | Branch / Version | `gfx1201` FP8 GEMM Available? | Section | Live RX 9070 XT Results & Key Findings |
|---|---|---|---|---|
| **hipBLASLt** | ROCm 10.2.0 (`100500`) | **Yes** (Tensile `F8F8_*`) | [§2](#2-hardware-roofline-vs-observed-hipblaslt-performance) · [§4](#4-root-cause-analysis-why-hipblaslt-gfx1201-fp8-gemm-stops-at-205-tflops) | Under `--rotating 512 --cold_iters 80`, peaks at **205.3 TFLOPS** (`f32_r` `T,N`) / **202.4–208.7 TFLOPS** (`bf16_r` `N,N`) on `16384²×8192` (`2.33 GHz @ 316 W`, **67–68% WMMA eff.**), and **185.7–188.2 TFLOPS** on `8192³`. Non-rotating `f32_r` `T,N` burst reaches **210.9–233.1 TFLOPS** (`F8F8_SF8`), whereas `bf16_r` `T,N` (`F8F8_BF8`) drops to **137.5–146.9 TFLOPS** (`K=8192`) and **67.7 TFLOPS** (`K=32768`) due to `MT128x128x64` 256-VGPR wall and 192 sub-dword loads. |
| **ROCm/FlyDSL** | `main` (`78734a8`) | **Yes** (`rdna_fp8_preshuffle_gemm.py`) | [§5.1](#51-rocmflydsl-main--78734a8) · [§7.2](#72-head-to-head-live-benchmark-comparison-random-fp8--bf16-fp32-accum) | Native RDNA4 (`gfx120x`) wave32 WMMA with **B preshuffle and zero LDS** (direct GMEM → VGPR → WMMA). Tuned for memory-bound decode (**40.1 TFLOPS / 0.080 ms** at `32×8192×6144`), but drops to **12.3–45.8 TFLOPS** on large-M (`4096³`–`16384²×8192`) due to lack of LDS sharing. |
| **ROCm/aiter (Triton)** | `main` (`89db5a6`) / `v0.1.24.post2` | **Yes** (`gemm_a8w8*`) | [§5.2](#52-rocmaiter-main--89db5a6-vs-installed-v0124post2--aedd90a58) · [§7.2](#72-head-to-head-live-benchmark-comparison-random-fp8--bf16-fp32-accum) | **Best ready-to-use `aiter` / Python FP8 GEMM for `gfx1201`:** **207.3 / 218.2 / 226.0 TFLOPS** rotating (`4096³` / `8192³` / `16384²×8192`, `2.26–2.43 GHz @ 294–319 W`, **~72–74% WMMA eff.**) and up to **240.2 TFLOPS** non-rotating (`128×128×128`, `num_warps=8`). Uses `buffer_load_b128` + `ds_load_2addr`, but hits 256 VGPRs with 12 spills and dual-LDS staging. |
| **ROCm/aiter (CK / ASM)** | `main` (`89db5a6`) | **No** | [§5.2](#52-rocmaiter-main--89db5a6-vs-installed-v0124post2--aedd90a58) | Prebuilt CK/ASM `a8w8` modules only ship for `gfx94x`/`gfx950`/`gfx1250`; `gemm_op_a8w8.py` explicitly gates `gfx1201` to avoid uncatchable launch SIGSEGV and falls back to Triton. |
| **ROCm/aiter (FlyDSL)** | `main` (`89db5a6`) | **No** (Attention/Quant only) | [§5.2](#52-rocmaiter-main--89db5a6-vs-installed-v0124post2--aedd90a58) | `aiter/ops/flydsl/` uses FlyDSL on `gfx1201` for FP8 Flash Attention (`fmha_gfx1201`) and FP8 quant (`fp8_quant_gfx1201`). All FlyDSL GEMMs in `aiter` (`bpreshuffle_gemm_gfx1250.py`, etc.) target **`gfx1250` (CDNA5 / MI450)**, not `gfx1201`. |
| **PyTorch `torch._scaled_mm`** | PyTorch 2.14 / ROCm 10.2 | **Yes** (`hipBLASLt` backend) | [§7.2](#72-head-to-head-live-benchmark-comparison-random-fp8--bf16-fp32-accum) | Live random FP8 (`T,N`, `bf16_r` out): **131.1 TFLOPS** (`4096³`), **193.1 TFLOPS** (`8192³`), **218.9 TFLOPS** (`16384²×8192`). |
| **Custom HIP Hybrid `B-Preshuffle`** ([`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)) | Local (`gfx1201` WMMA) | **Yes** (HIP ref, `bf16_r` + scales) | [§7.3](#73-winning-kernel-design-fp8_gemm_gfx1201hip) · [§7.4](#74-synchronized-power-frequency--thermal-telemetry-analysis-951s-rotating-buffer-run) | **240.4–261.2 TFLOPS** (`per-iter-sync`, `iters=1000`, `8192³`–`16384²×32768`; `249.0–258.5 TFLOPS` back-to-back in §7.4 @ `2218–2300 MHz / 316–324 W`, **82.6–88.9% WMMA eff.**) and **315.4–322.8 TFLOPS** on `const 1.0`. Double-buffered LDS for `A` (`PAD=2`, 0 bank conflicts) + direct 2 KB `global_load_b128` streaming for preshuffled `B` (0 LDS for `B`, 0 VGPR spills). |
| **Custom FlyDSL Hybrid `B-Preshuffle`** ([`flydsl_fp8_gemm_gfx1201.py`](../scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py)) | Local (`flydsl 0.5.5`, `gfx1201`) | **Yes** (Winner, `bf16_r` + scales) | [§7.2](#72-head-to-head-live-benchmark-comparison-random-fp8--bf16-fp32-accum) · [§7.3.1](#731-flydsl-port-flydsl_fp8_gemm_gfx1201py-matched-per-iter-sync-iters1000) | **Highest sustained rotating-buffer throughput (`per-iter-sync`, `iters=1000`, 5-min cooldown):** **263.9–273.5 TFLOPS** on `8192³`–`16384²×32768` (**91.0–94.3% WMMA eff.** at `2134–2294 MHz @ 315–317 W`), **265.3 TFLOPS** (`4096³`), **237.2 TFLOPS** (`8192×1024×2048`), and **347.5 TFLOPS** (`const 1.0`). Beats matched `BK=128` HIP by **`+4.7%` to `+9.8%`** across all 6 shapes via scalar-`soffset` `buffer_load_b128` (0 VALU address ops vs. 10 `v_add` in HIP) and `ahead=2` B prefetch. |
| **AMD ROCm Blog `rdna-fp8-gemm`** ([`ROCm/rocm-blogs`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/software-tools-optimization/rdna-fp8-gemm/src)) | `release` (`kernel.hip`) | **Yes** (`f32_r` out, no preshuf) | [§7.5](#75-reference-comparison-amd-rocm-blog-rdna4-fp8-gemm-rocm-blogs) | **Best non-preshuffled `T,N` kernel:** **259.4–260.7 TFLOPS** (`8192³`, `8192×10240×8192`, `8192×28672×8192`, `192×192 k128 2×4`) and **244.7 TFLOPS** (`3072×4096×8192`, `256×160 k128 4×2`) in 10-warmup / 30-iter non-rotating burst (`2.54–2.73 GHz`). Matches blog's published 258–261 TFLOPS within <1%. |

> **Critical Architecture Distinction:** Across both `ROCm/FlyDSL` and `ROCm/aiter`, branches/files named `gfx1250`, `jli/gfx12-kernels`, or `v0.1_gfx12_moe` primarily target **`gfx1250` (CDNA5 / MI450)** — which has 16×16×64/128 WMMA, TDM, and cluster launch. **`gfx1201` (RDNA4 / RX 9070 XT)** uses the `gfx120x` wave32 `16×16×16` WMMA v8 operand ABI (`rocdl.wmma_f32_16x16x16_fp8_fp8`).

![RX 9070 XT FP8 GEMM Performance, Power & Frequency Impact](../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-impact.svg)

> **Power Equation & Notation (Panel 3 of diagram above):**
> `P_total = P_static(Temp) + P_mem(GDDR6 + L3 + LDS) + C_eff(WMMA_util) · V² · f ≤ TBP (317 W)`
> where:
> - **`TBP` (Total Board Power):** Total power budget of the entire graphics card (GPU die + GDDR6 memory + VRMs + cooling/board components; see [Graphics Cards Power: TDP, TGP, TBP](https://www.geeks3d.com/20190613/graphics-cards-power-tdp-tgp/)). On this RX 9070 XT, socket power is capped at **~317 W**.
> - **`P_static(Temp)`:** Temperature-dependent static transistor leakage power (W).
> - **`P_mem(GDDR6 + L3 + LDS)`:** Power consumed by GDDR6 PHYs/controllers, 64 MB Infinity Cache (L3), L2/L1 caches, and LDS banks (W).
> - **`C_eff(WMMA_util) = α · C` (*effective switched capacitance*, in Farads):** Product of switching activity / toggle rate (`α`, `0 ≤ α ≤ 1`, fraction of CMOS logic nodes flipping per cycle) and total load capacitance (`C`, gate + interconnect capacitance of the active compute logic). Higher WMMA utilization and random FP8 data both raise `C_eff`.
> - **`V` (`V_gfx`):** Core supply voltage (V).
> - **`f` (`SCLK`):** Shader core clock frequency (Hz).

---

## 2. Hardware Roofline vs. Observed hipBLASLt Performance

From [`kfd-topology-property-9070.log`](../logs/9070xt-1215/kfd-topology-property-9070.log) and [`hipblaslt-fp8-gemm-bench-9070.log`](../logs/9070xt-1215/hipblaslt-fp8-gemm-bench-9070.log):

- **Compute Units:** `array_count = 8`, `cu_per_simd_array = 8` → **64 CUs** (`simd_count = 128`, `simd_per_cu = 2`, `wave_front_size = 32`, `lds_size_in_kb = 64`).
- **FP8 WMMA Throughput (Dense):** `2048 FLOPs/cycle/CU` (2× dense FP16/BF16 = `1024 FLOPs/cycle/CU`).
- **Peak Theoretical Dense FP8 TFLOPS:**
  - At **2.97 GHz** (RX 9070 XT spec boost clock): `64 × 2048 × 2.97e9 = 389.28 TFLOPS` (778.5 TFLOPS with 2:4 sparsity).
  - At **2.46 GHz** (KFD `max_engine_clk_fcompute = 2460 MHz` / `hipblaslt-bench` reported `max. SCLK 2460 MHz`): `64 × 2048 × 2.46e9 = 322.44 TFLOPS`.

### Observed hipBLASLt FP8 GEMM (`f8_r × f8_r → bf16_r`, `compute=f32_r`)

| Shape (`M × N × K`) | Layout (`transA, transB`) | Throughput (TFLOPS) | % of 389.3T Spec | % of 322.4T @2.46GHz | Latency (us) |
|---|---|---:|---:|---:|---:|
| `8129 × 8192 × 8192` | `T, N` | 134.8 | 34.6% | 41.8% | 8,095 |
| `16384 × 16384 × 8192` | `T, N` | 146.3 – 146.9 | 37.7% | 45.6% | 29,932 – 30,054 |
| `16384 × 16384 × 8192` | `N, N` | **202.9 – 205.1** | **52.7%** | **63.6%** | 21,441 – 21,675 |
| `16384 × 16384 × 8192` | `N, T` | 199.2 | 51.2% | 61.8% | 22,075 |
| `16384 × 16384 × 16384` | `N, N` | 149.5 | 38.4% | 46.4% | 58,839 |
| `16384 × 16384 × 32768` | `N, N` | 140.6 | 36.1% | 43.6% | 125,165 |
| `16384 × 16384 × 32768` | `T, N` | 67.7 | 17.4% | 21.0% | 259,734 |

---

## 3. GitHub Issues Analysis

### 3.1 `ROCm/rocm-libraries#10861` — *gfx1201 / RX 9070 XT float32 performance issue* (OPEN)
- **Link:** https://github.com/ROCm/rocm-libraries/issues/10861
- **Summary:** On RX 9070 XT (`gfx1201`), PyTorch `torch.mm` via hipBLASLt gets only **1.25 TFLOPS** in FP32 (`8192×8192`) vs **113.5–115.7 TFLOPS** in FP16/BF16. Kernel traces show hipBLASLt falling back to tiny `MT8x8x16` (`WG8_8_1`) for `N > 4096` and `MT32x64x16` (~10 TFLOPS) for `N <= 4096`, while FP16/BF16 selects `MT128x128x32` WMMA (`MI16x16x1`, `MIWT4_4`, `WG32_4_1`).
- **Workaround noted by community:** Enabling `PYTORCH_TUNABLEOP_ENABLED=1` closes much of the PyTorch GEMM tuning gap after a slow first tuning pass.

### 3.2 `ROCm/TheRock#9175` — *Low blas performance of 9070xt on linux with ROCM 7.1.1* (OPEN)
- **Link:** https://github.com/ROCm/TheRock/issues/9175
- **Summary:** `mblas-bench` (`4096×4096×4096`, `N,T`) with hipBLASLt achieves only **11.76 TFLOPS** FP32 (vs 48.7 spec) and **71.13 TFLOPS** FP16 (vs 194.6 dense / 389 sparse spec).
- **Official AMD Confirmation (`@tcgu-amd`, 2026-01-21):**
  > *"Yes I think you are describing a known issue where hipblaslt kernels are not optimized on gfx12. We are currently tuning them and the updated configurations will be rolled out in future ROCm releases."*

---

## 4. Root-Cause Analysis: Why hipBLASLt `gfx1201` FP8 GEMM Stops at ~205 TFLOPS

Inspecting the shipped ROCm 10.2.0 Tensile libraries under `/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib/hipblaslt/library/gfx1201/` (`TensileLibrary_F8F8_BF8_*_gfx1201.dat.zlib` and `.co` CCOB bundles) reveals four concrete bottlenecks:

1. **Macro-tile ceiling at `MT128x128x64`:**
   - Across all 4 layouts (`Ailk_Bljk` NN: 1,005 kernels; `Alik_Bljk` TN: 1,546 kernels; `Ailk_Bjlk` NT: 998 kernels; `Alik_Bjlk` TT: 448 kernels), the largest available FP8 macro-tile is **`MT128x128x64`** (`WG32_4_1` = 4 waves / 128 threads, `MIWT4_4`). No `256×128` or `128×256` tiles exist.
2. **256-VGPR register wall → 1 WG/CU occupancy limit:**
   - Unbundling `TensileLibrary_F8F8_BF8_*_gfx1201.co` via `clang-offload-bundler` and inspecting ELF metadata with `llvm-readelf --notes` shows:
     - `.vgpr_count: 256` (maximum VGPR allocation on RDNA4)
     - `.sgpr_count: 74`
     - `.max_flat_workgroup_size: 128` (4 waves/WG = 2 waves/SIMD on a 2-SIMD CU)
   - With 256 VGPRs/wave, only **1 workgroup per CU** can reside simultaneously, leaving minimal wave-level latency hiding for global memory and LDS stalls.
3. **Severe wait-state and sub-dword load overhead in `T,N` (`Alik_Bljk`):**
   - Disassembling the `MT128x128x64` `TN` kernel (`llvm-objdump -d`) shows:
     - `v_wmma_f32_16x16x16_fp8_fp8`: **576**
     - `s_wait_alu`: **688**
     - `s_wait_loadcnt`: **220**
     - `s_wait_dscnt`: **98**
     - `s_barrier_signal` / `s_barrier_wait`: **24** pairs
     - Narrow sub-dword loads: `buffer_load_d16_u8` (**96**) + `buffer_load_d16_hi_u8` (**96**) = **192**
   - This directly explains why `T,N` achieves only **146.9 TFLOPS** (vs **205.1 TFLOPS** for `N,N`) at `K=8192` and degrades further to **67.7 TFLOPS** at `K=32768`.
4. **Power / sustained clock headroom + `K`-scaling degradation:**
   - At 304–317 W TBP, sustained dense FP8 WMMA clocks typically sit below the 2.97 GHz peak boost (closer to 2.4–2.7 GHz, i.e., 315–354 TFLOPS). The sharp drop from **205 TFLOPS** (`K=8192`) to **149.5 TFLOPS** (`K=16384`) and **140.6 TFLOPS** (`K=32768`) on `N,N` also points to suboptimal split-K / L2 cache thrashing / heuristic solution selection in the untuned `gfx1201` Tensile library.

---

## 5. Alternative FP8 GEMM Kernels on `gfx1201`: `ROCm/FlyDSL` & `ROCm/aiter`

### 5.1 `ROCm/FlyDSL` (`main` @ `78734a8`)

**Available `gfx1201` FP8 GEMM:** **YES** — `kernels/gemm/rdna_fp8_preshuffle_gemm.py` (with unit/correctness tests in `tests/kernels/test_rdna_gemm.py`).

- **Compiler & Dialect Support:**
  - `lib/Dialect/FlyROCDL/GFX120X/MmaAtom.cpp` implements `MmaOpGFX120X_WMMAType` for `gfx1200`/`gfx1201` wave32 WMMA (v8 operand ABI), supporting `16×16×16` `fp8×fp8`, `fp8×bf8`, `bf8×fp8`, and `bf8×bf8` → `f32` (`rocdl.wmma_f32_16x16x16_fp8_fp8`, etc.).
  - `python/flydsl/expr/rocdl/rdna4.py` and `universal.py` wire `fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32)` and RDNA4 `s_waitcnt`.
  - The container's preinstalled **`flydsl 0.3.4.1`** already includes `flydsl.expr.rocdl.rdna4` and **compiled `compile_fp8_gemm(...)` cleanly offline** with `FLYDSL_GPU_ARCH=gfx1201` across both decode (`32×8192×6144`, `tile=32×128×32`) and large-M (`8192×8192×8192`, `16384×16384×8192`, `tile=128×128×64`).
- **Kernel Design (`rdna_fp8_preshuffle_gemm.py`):**
  - Computes `C[M, N] = (A_fp8 * scale_a[:, None]) @ (B_fp8 * scale_b[None, :])` → `bf16`, accumulated in `f32`.
  - `A[M, K]` is loaded directly from raw row-major FP8 (no preshuffle).
  - `B[K, N]` is host-preshuffled via `preshuffle_b_fp8(B)` to `[N0, K0, KLane=2, NLane=16, KPack=8]` bytes (`N0 = N//16`, `K0 = K//16`).
  - **Zero LDS:** Direct `buffer_load` (`v2i32`, 8 FP8 bytes/lane) → VGPR → `wmma_f32_16x16x16_fp8_fp8`, with software-pipelined K-loop (`k_unroll`) and `group_m=8` L2 swizzle.
- **Caveats & Tuning Opportunities for Large-M:**
  - Defaults are tuned for decode (`M=32, N=8192, K=6144`: `tile_m=32, tile_n=128/256, tile_k=32`, 2–4 waves).
  - Because it uses **no LDS**, each wave re-reads A/B from L1/L2 rather than sharing A/B across waves in LDS. For compute-bound large-M GEMM (`16384×16384×8192`), sweeping larger tiles (`tile_m=128, tile_n=128, tile_k=64, k_unroll=2`) is immediately testable, and adding an LDS-staged double-buffered variant (similar to `kernels/gemm/rdna_f16_gemm.py`) is the natural next step if L1/L2 bandwidth limits the direct-to-register pipeline.
- **Feature Branches Checked:**
  - `jli/gfx12-kernels` (`2abb13a`) → MI450 (`gfx1250`) MLA/kernels, not `gfx1201`.
  - `v0.1_gfx12_moe` / `pr/v0.1_gfx12_moe` → `gfx1250` MoE.
  - `rdna3-gemm-compiled-handle` → `gfx11` (RDNA3) F16 GEMM.
  - **Conclusion:** Use `ROCm/FlyDSL` **`main`** directly.

### 5.2 `ROCm/aiter` (`main` @ `89db5a6` vs. installed `v0.1.24.post2` @ `aedd90a58`)

1. **Triton FP8 GEMM (`aiter/ops/triton/gemm/basic/`) — AVAILABLE & ACTIVELY TUNED FOR `gfx1201`:**
   - Supported kernels: `gemm_a8w8.py` (per-tensor / per-token-per-channel), `gemm_a8w8_blockscale.py` (1×128 / 128×128), `gemm_a8w8_per_token_scale.py`, `gemm_afp8wfp8.py`, `batched_gemm_a8w8_*`.
   - **Major upgrade on `main` vs `v0.1.24.post2`:**
     - `aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8/` on `main` adds **15+ new `gfx1201` shape-tuned JSON configs** (covering `N` up to `30720` and `K` up to `15360`), using `BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=4, num_warps=8, num_stages=2, matrix_instr_nonkdim=16` for large `M`.
     - `gemm_a8w8_blockscale/` has extensive `gfx1201` configs including `N=8192-K=8192`, `N=32768-K=8192`, `N=8192-K=32768`.
     - `gemm_a8w8_blockscale_preshuffled/` has `DEFAULT.json` + 4 tuned shape configs (`N=4096..24576, K=4096..12288`).
   - **Important Wrapper Pitfall (`aiter/ops/gemm_op_a8w8.py:2378`):**
     - Calling the top-level `gemm_a8w8_blockscale_bpreshuffle()` wrapper on `gfx1201` falls back to Triton with a hardcoded small-M `_fallback_cfg` (`BLOCK_SIZE_M=32, BLOCK_SIZE_N=16`). For large-M benchmarking, call `aiter.ops.triton.gemm.basic.gemm_a8w8` or `gemm_a8w8_blockscale` directly so it loads the tuned `128×128×128` / `128×64×128` `gfx1201` JSON configs.
2. **CK & ASM FP8 GEMM (`gemm_a8w8_ck`, `hsa/`) — NOT AVAILABLE ON `gfx1201`:**
   - `aiter/ops/gemm_op_a8w8.py:50` sets `_BLOCKSCALE_HIP_PREBUILT_ARCHES = {"gfx940", "gfx941", "gfx942", "gfx950", "gfx1250"}` and notes `gfx1201` SIGSEGVs on launch without matching code objects; `_ck_a8w8_supported()` restricts CK/ASM INT8/FP8 to `gfx9*`.
   - `hsa/` ASM directories exist only for `gfx942`, `gfx950`, and `gfx1250`.
3. **FlyDSL inside `aiter` (`aiter/ops/flydsl/`) — ATTENTION/QUANT ONLY ON `gfx1201`:**
   - `gfx1201` has FlyDSL FP8 Flash Attention (`fmha_gfx1201/flash_attn_func_fp8.py`) and FP8 Quant (`fp8_quant_gfx1201.py`), but **no `gfx1201` FlyDSL GEMM yet** (all FlyDSL GEMMs in `aiter` target `gfx1250`).
4. **OPUS (`op_tests/opus/device/test_wmma_gfx1201*.cu`):**
   - Early `gfx1201` `16×16×16` wave32 WMMA device tests exist (`fp16`/`bf16`), not yet an FP8 GEMM library.
5. **Dev Branches Checked:**
   - `amd/dev/klin/triton-gfx1201-*` branches cover `gemm-a16w16`, `gemm-a16w4`, `gemm-afp4wfp4-sw-fp4`, attention, and RMSNorm; the `gfx1201` FP8 `gemm_a8w8` Triton configs are already merged into `main`.

---

## 6. Standalone Reproduction Scripts & Collected Logs (`scripts/fp8-gemm/`, `logs/9070xt-1216-fp8-gemm/`)

All benchmark, microbenchmark, and `amd-smi` telemetry scripts are consolidated under [`scripts/fp8-gemm/`](../scripts/fp8-gemm/README.md) (inside the ROCm 10.2 container launched with `-v /sys:/sys`, `HIP_VISIBLE_DEVICES=0 CU_NUM=32`), with raw logs archived under [`logs/9070xt-1216-fp8-gemm/`](../logs/9070xt-1216-fp8-gemm/):

| Benchmark | Script | Collected Log (`logs/9070xt-1216-fp8-gemm/`) | Guide |
|---|---|---|---|
| **Pure FP8 WMMA Silicon Ceiling** (`const 1.0` & `random FP8`, VGPR-only) | [`wmma_fp8_peak_bench.hip`](../scripts/fp8-gemm/wmma_fp8_peak_bench.hip) | [`pure_fp8_wmma_silicon_celing_const_no_memory_ops_register_init.log`](../logs/9070xt-1216-fp8-gemm/pure_fp8_wmma_silicon_celing_const_no_memory_ops_register_init.log) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **Custom Hybrid `B-Preshuffle` FP8 → BF16 GEMM (`--const_data`)** | [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip) | [`custom_hybrid_bpreshuffle_fp8_gemm.log`](../logs/9070xt-1216-fp8-gemm/custom_hybrid_bpreshuffle_fp8_gemm.log) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **Custom HIP Hybrid `B-Preshuffle` (Random FP8 + `amd-smi` Power/Clock)** | [`run_fp8_gemm_power_clock_analysis.sh`](../scripts/fp8-gemm/run_fp8_gemm_power_clock_analysis.sh) | [`custom_hybrid_bpreshuffle_fp8_gemm_power_clock_analysis.log`](../logs/9070xt-1216-fp8-gemm/custom_hybrid_bpreshuffle_fp8_gemm_power_clock_analysis.log) · [`fp8-gemm-power-clock-analysis.md`](../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **Custom FlyDSL Hybrid `B-Preshuffle` FP8 → BF16 GEMM** (Random FP8 & `--const_data`, rotating ≥512 MiB) | [`flydsl_fp8_gemm_gfx1201.py`](../scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py) | [`flydsl_hybrid_bpreshuffle_fp8_gemm.log`](../logs/9070xt-1216-fp8-gemm/flydsl_hybrid_bpreshuffle_fp8_gemm.log) · [`flydsl_fp8_gemm_cold80_iters1000.log`](../logs/9070xt-1216-fp8-gemm/flydsl_fp8_gemm_cold80_iters1000.log) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **Long-Run `per-iter-sync` (`cold=80, iters=1000`) & `gfx1201` Stall RCA** | [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip) · [`flydsl_fp8_gemm_gfx1201.py`](../scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py) | [`hip_fp8_gemm_cold80_iters1000.log`](../logs/9070xt-1216-fp8-gemm/hip_fp8_gemm_cold80_iters1000.log) · [`0_fp8_gemm_and_rocprofv3_rca.log`](../logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log) | [`kernel-dispatch-stall-gfx1201-investigation-1222.md`](./kernel-dispatch-stall-gfx1201-investigation-1222.md) |
| **`hipBLASLt` C++ API Rotating-Buffer Reference** (`f32_r` `T,N` & `bf16_r` `N,N`) | [`hipblaslt_bench_rotate_buffer.hip`](../scripts/fp8-gemm/hipblaslt_bench_rotate_buffer.hip) | [`hipblaslt_bench_rotate_buffer.log`](../logs/9070xt-1216-fp8-gemm/hipblaslt_bench_rotate_buffer.log) *(baseline: [`9070xt-1215/hipblaslt-fp8-gemm-bench-9070.log`](../logs/9070xt-1215/hipblaslt-fp8-gemm-bench-9070.log))* | [`README.md`](../scripts/fp8-gemm/README.md) |
| **`ROCm/aiter` Triton `gemm_a8w8`** (rotating ≥512 MiB + `amd-smi`) | [`bench_triton_a8w8.py`](../scripts/fp8-gemm/bench_triton_a8w8.py) | [`triton_a8w8_gemm.log`](../logs/9070xt-1216-fp8-gemm/triton_a8w8_gemm.log) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **`ROCm/FlyDSL` `rdna_fp8_preshuffle_gemm.py`** (decode vs. large-M) | [`bench_flydsl_fp8.py`](../scripts/fp8-gemm/bench_flydsl_fp8.py) | [`flydsl-fp8-gemm-small-m.log`](../logs/9070xt-1216-fp8-gemm/flydsl-fp8-gemm-small-m.log) | [`README.md`](../scripts/fp8-gemm/README.md) |
| **AMD ROCm Blog `rdna-fp8-gemm`** (`gemm_fp8`, non-preshuffled `f32_r`) | [`ROCm/rocm-blogs`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/software-tools-optimization/rdna-fp8-gemm/src) | [`rocm_blog_rdna_fp8_gemm.log`](../logs/9070xt-1216-fp8-gemm/rocm_blog_rdna_fp8_gemm.log) | [`README.md`](../scripts/fp8-gemm/README.md) |

See [`scripts/fp8-gemm/README.md`](../scripts/fp8-gemm/README.md) for full build and run commands.

---

## 7. Live RX 9070 XT Measurements, True Hardware Ceiling & Max-TFLOPS Kernel

### 7.1 True Hardware Ceiling & The 317 W Power Wall (Why 389.3 TFLOPS Spec Is Unreachable on Real Random FP8 GEMM)

Using live `amd-smi metric -g 0 -c -p` telemetry alongside custom register-resident `v_wmma_f32_16x16x16_fp8_fp8` microbenchmarks on the RX 9070 XT (`gfx1201`), we separated **silicon WMMA throughput**, **data switching power**, and **memory/LDS power**:

| Workload *(all GEMMs: rotating ≥512 MiB, cold=80)* | Sustained SCLK | Socket Power | Measured TFLOPS | Theoretical Roof @ SCLK | % of Spec (389.3T) |
|---|---:|---:|---:|---:|---:|
| **Pure FP8 WMMA (constant `1.0`, zero memory ops, operands stay strictly inside on-chip VGPR registers)** | **3015–3046 MHz** | 316–317 W | **391.2 TFLOPS** | 395.2–399.2 TFLOPS | **100.5%** *(98.0% of 399.2T @ 3.05 GHz; SMU boosts +76 MHz above 2.97 GHz ref. spec)* |
| **Pure FP8 WMMA (random FP8, zero memory ops, operands stay strictly inside on-chip VGPR registers)** | **2609–2625 MHz** | 316–317 W | **323.7–328.8 TFLOPS** | 342.0–344.1 TFLOPS | **84.5%** |
| **Custom FlyDSL Hybrid B-Preshuffle GEMM (constant `1.0`, rotating, `per-iter-sync`)** | **2751–2790 MHz** | 302–316 W | **320.6–347.5 TFLOPS** | 360.6–365.7 TFLOPS | **82.4–89.3%** |
| **Custom HIP Hybrid B-Preshuffle GEMM (constant `1.0`, rotating, `back-to-back`)** | **2792–2811 MHz** | 316–317 W | **315.4–322.8 TFLOPS** | 366.0–368.4 TFLOPS | **81.0–82.9%** |
| **Custom FlyDSL Hybrid B-Preshuffle GEMM (random FP8, rotating, `iters=1000`, `per-iter-sync`)** | **2134–2294 MHz** | 315–317 W | **263.9–273.5 TFLOPS** | 279.7–300.7 TFLOPS | **67.8–70.2%** |
| **Custom HIP Hybrid B-Preshuffle GEMM (random FP8, rotating, `back-to-back` §7.4)** | **2218–2300 MHz** | 316–324 W | **249.0–258.5 TFLOPS** | 290.7–301.5 TFLOPS | **64.0–66.4%** |
| `aiter` Triton `gemm_a8w8` (`128×128×128`, random FP8, rotating) | 2260–2430 MHz | 294–319 W | 207.3–226.0 TFLOPS | 296.2–318.5 TFLOPS | 53.2–58.1% |
| `hipBLASLt` (`f32_r` `T,N` / `bf16_r` `N,N`, rotating) | 2319–2330 MHz | 316–317 W | 185.7–205.3 TFLOPS | 304.0–305.4 TFLOPS | 47.7–52.7% |

**Key Physics Finding:**
1. The silicon genuinely achieves **391.2 TFLOPS** (`98.0%` of the `399.2 TFLOPS` ceiling at `3.046 GHz`) when operands have low bit-toggling power and zero memory traffic, because the SMU boosts `+76 MHz` above AMD's `2.97 GHz` (`389.3 TFLOPS`) reference boost clock within 317 W.
2. With **realistic random FP8 data**, dynamic bit-toggling inside the 128 SIMD32 matrix units alone caps sustained SCLK at **~2.62 GHz (328.8 TFLOPS max)** under the 317 W TBP limit.
3. Adding GDDR6 + 64 MB Infinity Cache + LDS traffic during a real rotating-buffer GEMM draws an additional ~25–35 W, capping sustained SCLK at **2.17–2.37 GHz (~284–311 TFLOPS realistic ceiling)**.
4. Because our custom Hybrid B-Preshuffle kernels achieve **82.6–88.9% (HIP)** and **92.6–94.0% (FlyDSL)** WMMA utilization (vs. 67–68% for `hipBLASLt` and 72–74% for Triton), they drive higher power per clock cycle and saturate the 317 W board power cap at 2.17–2.22 GHz — reaching **~93–94% of the physically achievable FLOPS** at stock power limit.

> **Why Constant `1.0` vs. Random FP8 Causes a ~400 MHz SCLK Drop (CMOS Switching Activity & 317 W TBP):**
> Both pure-WMMA benchmarks execute the **exact same instruction stream and IPC** (operands stay strictly inside on-chip VGPR registers, zero memory ops). Total board power obeys:
> `P_total = P_static(Temp) + P_mem(GDDR6 + L3 + LDS) + α · C · V² · f ≤ 317 W`
> where:
> - `P_static(Temp)`: temperature-dependent static transistor leakage power (W)
> - `P_mem(GDDR6 + L3 + LDS)`: power consumed by GDDR6 PHYs/controllers, 64 MB Infinity Cache (L3), L2/L1 caches, and LDS banks (W)
> - `α` (*switching activity / toggle rate*, `0 ≤ α ≤ 1`): average fraction of CMOS logic nodes flipping state (`0 → 1` or `1 → 0`) per clock cycle
> - `C` (*load capacitance*, in Farads): total gate and interconnect wire capacitance of the active compute logic (`α · C` is often written as effective switched capacitance `C_eff`)
> - `V` (`V_gfx`): core supply voltage (V)
> - `f` (`SCLK`): shader core clock frequency (Hz)
>
> Under this power equation:
> - **Constant `1.0` (`0x38 = 0b00111000`):** Input bits to the FP8 multipliers never change between cycles (`α` is tiny), consuming very few Watts per MHz so the SMU boosts SCLK to **~3.02–3.05 GHz** (`391.2 TFLOPS`).
> - **Random FP8 (realistic ML data):** Varying signs, exponents, and mantissas flip **~50% of bits (`α ≈ 0.5`)** every cycle across all 128 SIMD32 multipliers and FP32 accumulators, drawing far more Watts per MHz. Under the hard **317 W TBP cap**, the SMU's closed-loop DVFS controller must lower `V_gfx` and SCLK to **~2.61–2.69 GHz** (`~324–335 TFLOPS`).
> - **Real FP8 GEMM:** Adds ~25–35 W of `P_mem` (GDDR6 @ `1258 MHz`, 64 MB Infinity Cache, and LDS banks) out of the same 317 W budget, pulling sustained SCLK down further to **~2.19–2.39 GHz** (`~287–313 TFLOPS` roof).

### 7.2 Head-to-Head Live Benchmark Comparison (Random FP8 → BF16, FP32 Accum)

All numbers below were measured live on the RX 9070 XT (`gfx1201`) with realistic random FP8 inputs (`e4m3fn` → `bf16`):

| Kernel / Backend | Layout | `4096×4096×4096` | `8192×8192×8192` | `16384×16384×8192` | `16384×16384×16384` | `16384×16384×32768` |
|---|---|---:|---:|---:|---:|---:|
| **`flydsl_fp8_gemm_gfx1201.py` (FlyDSL `128x256x128_2x4_gn8_p2`, rotating ≥512 MiB, `iters=1000`, `per-iter-sync`)** | `A` row-maj, `B` preshuf | **265.34 TFLOPS** *(8 slots)* | **273.46 TFLOPS** *(2 slots)* | **270.01 TFLOPS** *(2 slots / 1.5 GiB)* | **271.03 TFLOPS** *(2 slots / 2 GiB)* | **263.86 TFLOPS** *(2 slots / 3 GiB)* |
| **`fp8_gemm_gfx1201.hip` (HIP `128x256x128_2x4_gn8`, rotating ≥512 MiB, `iters=1000`, `per-iter-sync`)** | `A` row-maj, `B` preshuf | 249.46 TFLOPS *(255.00 b2b)* | 261.18 TFLOPS *(249.02 b2b)* | 255.15 TFLOPS *(258.46 b2b)* | 256.31 TFLOPS *(254.37 b2b)* | 240.41 TFLOPS *(236.78 b2b)* |
| **Custom HIP Standard TN (v4 `SB 128×256×64`)** | `T,N` (no preshuf) | 238.96 TFLOPS | 210.99 TFLOPS | 226.62 TFLOPS | — | — |
| **`aiter` Triton `gemm_a8w8` (`128×128×128`, rotating ≥512 MiB, cold=80)** | `T,N` (no preshuf) | 207.28 TFLOPS *(240.2 non-rot)* | 218.19 TFLOPS *(229.5 non-rot)* | 226.01 TFLOPS | — | — |
| **`torch._scaled_mm`** (PyTorch / hipBLASLt) | `T,N` | 131.07 TFLOPS | 193.06 TFLOPS | 218.94 TFLOPS | — | — |
| **`hipBLASLt` (`hipblaslt-bench`)** | `N,N` / `T,N` | — | 134.8 (`T,N`) | 208.7 (`N,N`) / 146.9 (`T,N`) | 149.5 (`N,N`) | 140.6 (`N,N`) / 67.7 (`T,N`) |
| **`ROCm/FlyDSL` (`rdna_fp8_preshuffle_gemm.py`)** | `B` preshuf (0 LDS) | 45.82 TFLOPS | 36.02 TFLOPS | 12.28 TFLOPS | — | — |

*(Note: `ROCm/FlyDSL`'s `rdna_fp8_preshuffle_gemm.py` is designed for memory-bound decode and achieves **40.09 TFLOPS / 0.080 ms** at `32×8192×6144`, but lacks LDS staging for large-M.)*

> **Why `aiter` Triton `gemm_a8w8` (`216–226 TFLOPS` rotating) outperforms `hipBLASLt` yet trails `B-Preshuffle` (`255–259 TFLOPS`):**
> - **Why Triton beats `hipBLASLt`:** Disassembly of `_gemm_a8w8_kernel.amdgcn` shows five advantages over `hipBLASLt`: (1) deeper `128×128×128` K-tile halving `s_barrier` overhead vs. `MT128x128x64`; (2) vectorized 128-bit `buffer_load_b128` with SGPR descriptors (avoiding `hipBLASLt` `T,N`'s 192 sub-dword `buffer_load_d16_u8` loads); (3) fused `ds_load_2addr_stride64_b64` / `ds_store_2addr_stride64_b64`; (4) software-pipelined partial waits (`s_wait_dscnt 0xc / 0x2 / 0x1`) interleaved with `v_wmma`; and (5) `GROUP_SIZE_M=4` Infinity Cache tile swizzling (**~72–74% WMMA efficiency** at `2.30–2.37 GHz / 317 W`).
> - **Why Triton still trails `fp8_gemm_gfx1201.hip` by ~32 TFLOPS:** Triton hits `.vgpr_count: 256` with **12 VGPR spills** (`scratch_load_b32` inside the K-loop) and stages both `A` and `B` through LDS, whereas `B-Preshuffle` has zero spills and streams `B` directly via contiguous 2 KB `global_load_b128` with zero LDS for `B` (**~89–90% WMMA efficiency**).

### 7.3 Winning Kernel Design: [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip)

Verified numerically against FP32 reference (`512×512×512`, random FP8 + random per-token `scale_a[M]` and per-channel `scale_b[N]`): `max_abs_err = 0.1237`, `max_rel_err = 0.00378` (**PASS**, within BF16 precision).

1. **Hybrid B-Preshuffle Architecture (`128×256×128`, `2×4` waves = 256 threads):**
   - **`A[M, K]` (standard row-major FP8, zero preshuffle):** Double-buffered in LDS (`[2][BK/8][BM + 2]` of `uint2`), eliminating LDS bank conflicts on both loads and stores while keeping constant `+16` offsets so LLVM fuses `ds_load_2addr_b64` and `ds_store_2addr_b64`.
   - **`B_shuf[N/64, K/32, 4, 32, 16B]` (offline weight preshuffle):** Loaded **directly from GMEM/L2/L1 → VGPR** via 100% coalesced `global_load_b128` (**zero LDS, zero `ds_store`, zero `ds_load` for B**). Packing `TN=4` adjacent `16`-col tiles × `k=32` into contiguous **2 KB blocks** with sequential `+2 KB` K-stride gives ~100% DRAM row-buffer & L2 prefetch hits from a single base pointer.
   - Each `global_load_b128` feeds **two consecutive `k=16` WMMA steps** (`32` back-to-back `v_wmma_f32_16x16x16_fp8_fp8` instructions per load batch).
2. **Branchless 2-stage peeled K-loop + N-major L2 swizzle (`GROUP_N = 8`):** Sustains **260+ TFLOPS** even at `K=16384` and **244.6 TFLOPS** at `K=32768` (**3.61× faster** than hipBLASLt `T,N`'s 67.7 TFLOPS).
3. **Fused per-token & per-channel scaling epilogue:** Zero overhead inside the K-loop, 100% coalesced BF16 stores directly from WMMA accumulators.

**Build & Run (from `rdna4-rocm-playbook` repo root; see [`scripts/fp8-gemm/README.md`](../scripts/fp8-gemm/README.md) for all standalone benchmarks and [`logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md`](../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md) for the generated telemetry report):**
```bash
mkdir -p scripts/fp8-gemm/build
hipcc -O3 --offload-arch=gfx1201 scripts/fp8-gemm/fp8_gemm_gfx1201.hip -o scripts/fp8-gemm/build/fp8_gemm_gfx1201
./scripts/fp8-gemm/build/fp8_gemm_gfx1201 --rotating 512 --cold_iters 80 --min_slots 2

# Or run the automated benchmark + amd-smi power/clock/thermal report generator:
./scripts/fp8-gemm/run_fp8_gemm_power_clock_analysis.sh
```

#### 7.3.1 FlyDSL Port ([`flydsl_fp8_gemm_gfx1201.py`](../scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py)): Matched `per-iter-sync`, `iters=1000`

To compare FlyDSL (`>= 0.5.5`) against hand-written HIP on `gfx1201` under identical long-run conditions, we ported the Hybrid `B-Preshuffle` algorithm (`128×256×128_2x4_gn8`) from [`fp8_gemm_gfx1201.hip`](../scripts/fp8-gemm/fp8_gemm_gfx1201.hip) with **`per-iter-sync` timing by default** (isolating single-kernel efficiency from the `gfx1201` `~1 ms` post-dispatch stall tracked in [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775); see PR #10's [`kernel-dispatch-stall-gfx1201-investigation-1222.md`](./kernel-dispatch-stall-gfx1201-investigation-1222.md)) and added scalar-`soffset` `raw_ptr_buffer_load`, `ahead=2` B register prefetch, and compile-time `(M, N, K)` specialization while keeping `100%` HIP-compatible B preshuffle layout.

**Matched `iters=1000` `per-iter-sync` results** (`--rotating 512 --cold_iters 80 --iters 1000 --min_slots 2`, `BK=128` vs. `BK=128`, 5-minute thermal cooldown between HIP (`36 °C` start) and FlyDSL (`40 °C` start), uniform random FP8; raw logs: [`flydsl_fp8_gemm_cold80_iters1000.log`](../logs/9070xt-1216-fp8-gemm/flydsl_fp8_gemm_cold80_iters1000.log), [`hip_fp8_gemm_cold80_iters1000.log`](../logs/9070xt-1216-fp8-gemm/hip_fp8_gemm_cold80_iters1000.log); default-iter & `--const_data` runs in [`flydsl_hybrid_bpreshuffle_fp8_gemm.log`](../logs/9070xt-1216-fp8-gemm/flydsl_hybrid_bpreshuffle_fp8_gemm.log)):

| Shape (`M × N × K`) | HIP `128x256x128_2x4_gn8` (`iters=1000`, `per-iter-sync`) | FlyDSL `128x256x128_2x4_gn8_p2` (`iters=1000`, `per-iter-sync`) | FlyDSL vs. HIP (Matched `BK=128`) | FlyDSL Live SCLK / Power / `WMMA_Util` | FlyDSL `--const_data` (`1.0`, def. iters) |
|---|---:|---:|---:|---|---:|
| `4096 × 4096 × 4096` | `249.46 TFLOPS` (`0.551 ms`) | **265.34 TFLOPS** (`0.518 ms`) | **`+6.4%`** | `1578 MHz · 196 W · util=N/A` *(0.5s window)* | **334.66 TFLOPS** |
| `8192 × 1024 × 2048` | `226.25 TFLOPS` (`0.152 ms`) | **237.16 TFLOPS** (`0.145 ms`) | **`+4.8%`** | `2476 MHz · 306 W · util=N/A` *(0.15s window)* | **294.30 TFLOPS** |
| `8192 × 8192 × 8192` | `261.18 TFLOPS` (`4.210 ms`) | **273.46 TFLOPS** (`4.021 ms`) | **`+4.7%`** | `2294 MHz · 315 W · 91.0%` (`n=16`) | **347.52 TFLOPS** |
| `16384 × 16384 × 8192` | `255.15 TFLOPS` (`17.237 ms`) | **270.01 TFLOPS** (`16.289 ms`) | **`+5.8%`** | `2219 MHz · 316 W · 92.8%` (`n=62`) | **342.44 TFLOPS** |
| `16384 × 16384 × 16384` | `256.31 TFLOPS` (`34.318 ms`) | **271.03 TFLOPS** (`32.455 ms`) | **`+5.7%`** | `2201 MHz · 317 W · 93.9%` (`n=122`) | **337.34 TFLOPS** *(BK=64: **341.40**)* |
| `16384 × 16384 × 32768` | `240.41 TFLOPS` (`73.176 ms`) | **263.86 TFLOPS** (`66.671 ms`) | **`+9.8%`** | `2134 MHz · 316 W · 94.3%` (`n=248`) | **320.61 TFLOPS** *(BK=64: **330.49**)* |

- **Accuracy:** Bit-exact against `ref.to(torch.bfloat16)` across 5 shapes including `GROUP=8` (`2048×2048×512`), `8192×1024×2048`, and partial-last-group `128×2304×256` (`0` BF16 mismatches across all outputs, `max_rel = 0.003891`, `non_finite = 0`), with byte-identical HIP B-preshuffle layout.
- **Why FlyDSL `128x256x128_2x4_gn8_p2` beats matched HIP by `+4.7%` to `+9.8%` across all 6 shapes:**
  1. **Scalar-`soffset` `raw_ptr_buffer_load` + compile-time `(M, N, K)` specialization:** Both HIP and FlyDSL emit `256 v_wmma`, `32 ds_load_2addr_b64`, and `8 ds_store` per `2×BK` loop iteration, but FlyDSL uses `buffer_load_b128 ... soffset` (**0 VALU address ops** in the hot loop vs. **10 `v_add`** for HIP's 64-bit `global_load_b128`).
  2. **2-stage B register prefetch (`ahead=2`, peeled final 2 K-tiles):** Hides global B latency across two K32 WMMA groups with zero bounds checks in the inner loop (note: `BK=128` uses 255 VGPRs with 0 spills).
  3. **Explicit `s_wait_dscnt(0)` / `s_barrier()` + `sched_barrier(0)`:** Orders LDS without stalling in-flight global prefetches and keeps each K32 pair's 32 WMMAs tightly packed.
- **Note on `8192 × 1024 × 2048` (`226.1–239.4 TFLOPS`):** With `K = 2048` (only `16` K-tiles) and `256` CTAs (`4`/CU), exposed epilogue scalar BF16 stores and prologue/tail overhead represent a larger share of the `144–152 µs` runtime than at `K >= 8192`.
- **Inspiration from [PR #9](https://github.com/sammysun0711/rdna4-rocm-playbook/pull/9) (what we adopted vs. dropped):**
  - **Adopted:** Scalar-`soffset` `rocdl.raw_ptr_buffer_load` + compile-time `(M, N, K)` specialization, 2-stage B register prefetch (`ahead=2`) with peeled final 2 K-tiles, and `s_wait_dscnt(0)` / `s_barrier()` LDS handoff + `sched_barrier(0)`.
  - **Dropped (`BN=512`, `ping_pong`, `pad=7`, `_v4`):** Under apples-to-apples `per-iter-sync` alternating tests across all 6 shapes (`4096³` through `16384² × 32768`), `128×256×128_2x4_gn8_p2` outperformed `128×512×128` on every shape, sustaining `91.0%–94.3%` `WMMA_Util` at thermal steady state (`iters=1000`) while keeping a `100%` byte-identical HIP B-preshuffle layout (no `_v4` layout changes).

```bash
# Requires flydsl >= 0.5.5 (pip install flydsl==0.5.5)
HIP_VISIBLE_DEVICES=0 python3 scripts/fp8-gemm/flydsl_fp8_gemm_gfx1201.py --rotating 512 --cold_iters 80 --iters 1000 --min_slots 2 --smi
```

### 7.4 Synchronized Power, Frequency & Thermal Telemetry Analysis (95.1s Rotating-Buffer Run)

To verify measurement stability and understand the exact interaction between kernel efficiency, temperature, voltage, clock frequency, and the 317 W TBP power cap, we logged `amd-smi metric -g 0 -c -p -t` at 1-second intervals across a full 94-second rotating-buffer run (`--rotating 512 --cold_iters 80 --min_slots 2`, `p10–p90` jitter < 0.6–2.0%):

#### Rotating vs. Non-Rotating Buffer Validation (`B-Preshuffle 128x256x128_2x4_gn8`)

*(Rotating columns below come directly from the archived 95.1s run in [`logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md`](../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md), with per-kernel SCLK matched strictly to each winning config's timed window.)*

| Shape | Rotating Pool | Non-Rotating | Rotating Mean | Rotating Median | p10 – p90 Latency | Matched SCLK / WMMA Eff. |
|---|---|---:|---:|---:|---:|---:|
| `4096×4096×4096` | 8 slots (512 MiB) | 271.90 TFLOPS *(warm 64 MB L3)* | **255.00 TFLOPS** | **253.34 TFLOPS** | `0.541 – 0.545 ms` | `2285 MHz` (**85.1%**) |
| `8192×8192×8192` | 2 slots (512 MiB) | 248.28 TFLOPS | **249.02 TFLOPS** | **249.45 TFLOPS** | `4.377 – 4.447 ms` | `2300 MHz` (**82.6%**) |
| `16384×16384×8192` | 2 slots (1536 MiB) | 261.05 TFLOPS | **258.46 TFLOPS** | **258.73 TFLOPS** | `16.951 – 17.059 ms` | `2219 MHz` (**88.9%**) |
| `16384×16384×16384` | 2 slots (2048 MiB) | 260.12 TFLOPS | **254.37 TFLOPS** | **253.86 TFLOPS** | `34.514 – 34.760 ms` | `2235 MHz` (**86.8%**) |
| `16384×16384×32768` | 2 slots (3072 MiB) | 244.56 TFLOPS | **236.78 TFLOPS** | **235.77 TFLOPS** | `74.367 – 74.891 ms` | `2218 MHz` (**81.4%**) |

#### Synchronized Power / Clock / Thermal Timeline

![RX 9070 XT 95.1s FP8 GEMM Power, Clock & Thermal Time Series](../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.svg)

| Time | Shape / Kernel Phase | SCLK | MCLK | Socket Power | `V_gfx` | Edge | Hotspot | Mem Temp | Throttle |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0.0s` | `IDLE (pre)` | `1280 MHz` | `772 MHz` | `40 W` | `675 mV` | `41 °C` | `42 °C` | `62 °C` | `THROTTLED` |
| `2.6s` | `4096×4096×4096` (cold start) | `2269 MHz` | `1258 MHz` | **`316 W`** | `802 mV` | `46 °C` | `74 °C` | `66 °C` | `THROTTLED` |
| `3.7s` | `4096×4096×4096` | **`2317 MHz`** | `1258 MHz` | **`316 W`** | `815 mV` | `46 °C` | `75 °C` | `66 °C` | `THROTTLED` |
| `6.9s` | `8192×8192×8192` | `2255 MHz` | `1258 MHz` | **`316 W`** | `799 mV` | `48 °C` | `77 °C` | `67 °C` | `THROTTLED` |
| `13.4s` | `8192×8192×8192` | `2246 MHz` | `1258 MHz` | **`316 W`** | `792 mV` | `51 °C` | `81 °C` | `74 °C` | `THROTTLED` |
| `19.8s` | `16384×16384×8192` (`BK=128 gn8`, 254.8T) | **`2198 MHz`** | `1258 MHz` | **`316 W`** | `780 mV` | `52 °C` | `82 °C` | `74 °C` | `THROTTLED` |
| `23.0s` | `16384×16384×8192` (`BK=128 gn8`, 254.8T) | **`2189 MHz`** | `1258 MHz` | **`316 W`** | `779 mV` | `52 °C` | `82 °C` | `74 °C` | `THROTTLED` |
| `29.4s` | `16384×16384×8192` (`BK=64 gn8`, 245.7T) | `2390 MHz` | `1258 MHz` | **`317 W`** | `832 mV` | `52 °C` | `83 °C` | `78 °C` | `THROTTLED` |
| `42.3s` | `16384×16384×16384` (`BK=128 gn8`, 252.5T) | **`2205 MHz`** | `1258 MHz` | **`316 W`** | `781 mV` | `52 °C` | `83 °C` | `76 °C` | `THROTTLED` |
| `55.1s` | `16384×16384×16384` (`BK=64 gn8`, 243.3T) | `2372 MHz` | `1258 MHz` | **`316 W`** | `827 mV` | `53 °C` | `84 °C` | `78 °C` | `THROTTLED` |
| `84.0s` | `16384×16384×32768` (`BK=128 gn8`, 234.7T) | **`2201 MHz`** | `1258 MHz` | **`316 W`** | `782 mV` | `53 °C` | `82 °C` | `82 °C` | `THROTTLED` |
| `94.7s` | `IDLE (post)` | `13 MHz` | `96 MHz` | `18 W` | `115 mV` | `51 °C` | `56 °C` | `79 °C` | `UNTHROTTLED` |

#### Key Power-Performance Conclusions

1. **100% Power-Capped, Not Thermally Throttled:** Active socket power sits at a median of **`316 W`** across all shapes and kernels (peak `324 W`), while `Edge` (`35–55 °C`), `Hotspot` (`61–84 °C`), and `Mem` (`56–82 °C`) remain well below thermal limits, and `MCLK` stays locked at `1258 MHz`.
2. **Cold-Start vs. Thermal Steady-State Leakage (~1–2.5% Back-to-Back Shift):** On a cold die (`Hotspot 74 °C`, `Mem 66 °C`), lower static leakage lets the SMU hold **`2269–2317 MHz` (`802–815 mV`)** within 316 W. Once warmed to steady state (`Hotspot 82–84 °C`, `Mem 78–82 °C`), higher leakage trims `V_gfx` to **`779–788 mV`** and SCLK to **`2189–2229 MHz`** (~3% lower clock), explaining the ~1–2.5% delta between cold and back-to-back runs.
3. **WMMA Utilization Density vs. Clock Tradeoff Under Fixed TBP:**
   - `B-Preshuffle 128x256x128_2x4_gn8` (`BK=128`): **`2189–2198 MHz`** (`779 mV`, 316 W) → **`254.8 TFLOPS`** (**88.8%** of the 287.0 TFLOPS roof @ 2.19 GHz).
   - `B-Preshuffle 128x256x64_2x4_gn8` (`BK=64`): **`2390 MHz`** (`832 mV`, 317 W) → **`245.7 TFLOPS`** (**78.4%** of the 313.3 TFLOPS roof @ 2.39 GHz).
   - Higher WMMA occupancy per clock cycle draws more dynamic power per MHz, causing the SMU to settle at a lower SCLK under the 316 W cap while still delivering **higher net TFLOPS and higher FLOPS/Watt** (**0.81–0.82 TFLOPS/W** vs **0.66 TFLOPS/W** for `hipBLASLt`).

#### Performance, Power & Frequency Impact Diagrams

```mermaid
flowchart TD
    A["RX 9070 XT Spec: 389.3 TFLOPS @ 2.97 GHz<br/>(64 CUs × 2048 FLOPs/cycle/CU, 317 W TBP)"]
    B["Pure WMMA (const 1.0, 0 mem)<br/>3.05 GHz @ 317 W → 391.2 TFLOPS"]
    C["Pure WMMA (random FP8, 0 mem)<br/>Bit-toggling power caps SCLK to 2.62 GHz<br/>→ 328.8 TFLOPS (Silicon Ceiling)"]
    D["Real FP8 GEMM (+GDDR6 / L3 / LDS ~30 W)<br/>Sustained SCLK drops to 2.19–2.39 GHz @ 316 W<br/>→ 287–313 TFLOPS Realistic Roof"]
    E["hipBLASLt (bf16/f32, rotating)<br/>2.33 GHz @ 316 W | 68% WMMA Eff.<br/>→ 188–208.7 TFLOPS (0.66 TFLOPS/W)"]
    F["aiter Triton gemm_a8w8<br/>2.37 GHz @ 316 W | 72% WMMA Eff.<br/>→ 218.5–240.2 TFLOPS (0.72 TFLOPS/W)"]
    G["Custom WMMA (HIP / FlyDSL B-Preshuffle Sustained)<br/>2.13–2.25 GHz @ 315–317 W | 89–94% WMMA Eff.<br/>→ 258.1 (HIP) / 262.8–269.9 TFLOPS (FlyDSL, 0.85 TFLOPS/W)"]

    A --> B
    B -->|"Add random FP8<br/>switching power"| C
    C -->|"Add GDDR6 + 64 MB L3<br/>+ LDS memory power"| D
    D --> E
    D --> F
    D --> G
```

```mermaid
xychart-beta
    title "RX 9070 XT (317 W TBP): TFLOPS vs Sustained SCLK Across Workloads"
    x-axis ["hipBLASLt", "Triton", "HIP k64", "Blog Burst", "HIP k128", "FlyDSL k128", "Rand WMMA", "Const WMMA"]
    y-axis "Throughput (TFLOPS)" 0 --> 400
    bar [205.3, 229.5, 245.7, 260.7, 256.3, 271.0, 328.8, 391.2]
    line [305.4, 311.2, 313.3, 340.8, 289.7, 288.5, 344.1, 399.2]
```

### 7.5 Reference Comparison: AMD ROCm Blog RDNA4 FP8 GEMM (`rocm-blogs`)

- **Blog Post:** [FP8 GEMM on RDNA4 (`gfx1201`)](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp8-gemm/README.html)
- **Source Code:** [`ROCm/rocm-blogs/.../rdna-fp8-gemm/src`](https://github.com/ROCm/rocm-blogs/tree/release/blogs/software-tools-optimization/rdna-fp8-gemm/src)

This upstream AMD reference implements **non-preshuffled `T, N` FP8 → FP32** WMMA kernels (`128×96 k64`, `256×256 k64`, `256×160 k128`, `192×192 k128`) alongside a `hipBLASLt` (`f32_r` output) baseline (10 warmup / 30 timed iterations, non-rotating).

#### Build & Run
```bash
git clone --depth=1 --filter=blob:none --sparse -b release https://github.com/ROCm/rocm-blogs.git
git -C rocm-blogs sparse-checkout set blogs/software-tools-optimization/rdna-fp8-gemm/src
cd rocm-blogs/blogs/software-tools-optimization/rdna-fp8-gemm/src

export ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
bash build.sh gfx1201
HIP_VISIBLE_DEVICES=0 \
HIPBLASLT_TENSILE_LIBPATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib/hipblaslt/library/gfx1201 \
  ./gemm_fp8
```

#### Verified RX 9070 XT (`gfx1201`) Results vs. `fp8_gemm_gfx1201.hip`

| Shape (`M × N × K`) | Blog `hipBLASLt` (`f32_r`, `T,N`) | Blog Best Custom WMMA (`f32_r`, no preshuf, burst) | `fp8_gemm_gfx1201.hip` (`bf16_r` + scales, `B-Preshuffle`, rotating ≥512 MiB) |
|---|---:|---:|---:|
| `8192 × 8192 × 8192` | `210.9 – 212.2 TFLOPS` | **260.7 TFLOPS** (`192×192 k128 2×4`, `4.22 ms`) | **248.8 – 250.4 TFLOPS** (`4.42 ms`, 2 slots) |
| `8192 × 28672 × 8192` | `229.6 – 230.3 TFLOPS` | **260.3 TFLOPS** (`192×192 k128 2×4`, `14.78 ms`) | — |
| `8192 × 10240 × 8192` | `231.9 – 233.1 TFLOPS` | **259.4 TFLOPS** (`192×192 k128 2×4`, `5.30 ms`) | — |
| `3072 × 4096 × 8192` | `172.0 – 173.4 TFLOPS` | **244.7 TFLOPS** (`256×160 k128 4×2`, `0.84 ms`) | — |
| `16384 × 16384 × 8192` | — | — | **255.2 – 259.0 TFLOPS** (`17.00 ms`, 2 slots / 1.5 GiB) |

- Use the **ROCm blog `kernel.hip`** as a reference when you need **standard `T, N` layout with zero weight preshuffling** (`f32_r` output).
- Use **`fp8_gemm_gfx1201.hip`** when you want **offline `B-Preshuffle` + fused per-token/per-channel scaling → `bf16_r`** (LLM inference / vLLM pattern) validated under sustained rotating-buffer load.

---

## 8. Local FlyDSL FP8 GEMM on gfx1201

### 8.1 Tuned performance by shape

Both kernels compute scaled FP8 GEMM with FP32 accumulation and BF16 output on the RX 9070 XT. The HIP column uses the original December 16 rotating-buffer means for the 128 × 256 × 128 GN8 kernel. The FlyDSL column uses the December 21 run of the benchmark below. [FlyDSL kernel](../scripts/fp8-gemm/fp8_gemm_gfx1201.py) · [Original HIP measurements](../logs/9070xt-1216-fp8-gemm/custom_hybrid_bpreshuffle_fp8_gemm_power_clock_analysis.log) · [FlyDSL and same-run HIP timings](../logs/9070xt-flydsl-fp8/tuned.csv)

| M × N × K | FlyDSL BM × BN × BK | Original HIP (TFLOPS) | Tuned FlyDSL (TFLOPS) | Change vs original HIP |
|---|---|---:|---:|---:|
| 4096 × 4096 × 4096 | 128 × 512 × 128 | 255.00 | 270.71 | +6.16% |
| 8192 × 8192 × 8192 | 128 × 512 × 128 | 249.02 | 261.76 | +5.12% |
| 16384 × 16384 × 8192 | 128 × 512 × 128 | 258.46 | 272.37 | +5.38% |
| 16384 × 16384 × 16384 | 128 × 512 × 128 | 254.37 | 266.96 | +4.95% |
| 16384 × 16384 × 32768 | 128 × 512 × 128 | 236.78 | 263.55 | +11.31% |

All five shapes share A tiles across waves through two LDS buffers and prefetch preshuffled B directly into registers two K32 blocks ahead. LDS rows have 16 bytes of padding at 4096³ and 8192³ and 56 bytes at M = N = 16384. Ping-pong staging writes the next A tile halfway through the current tile on four shapes. At 16384³ the write happens at tile end. Vector stores write four adjacent BF16 outputs per lane in one 64-bit instruction on all shapes except K = 32768, which uses scalar stores.

### 8.2 WMMA instructions per tile

Counts are per wave and per K128 tile, averaged over the two tiles in the compiled inner loop. The denominator includes loads, stores, waits, barriers and loop control. [BN 256 and BN 512 instruction counts](../logs/9070xt-flydsl-fp8/pipeline/isa.csv) · [Selected configurations' instruction counts](../logs/9070xt-flydsl-fp8/lds-padding/isa.csv)

| FlyDSL tile BM × BN × BK | FP8 WMMA / total instructions | WMMA ratio | Selected shapes |
|---|---:|---:|---|
| 128 × 256 × 128 | 128 / 213 | 60.09% | Tuning candidate only |
| 128 × 512 × 128 | 128 / 208 | 61.54% | All five above |

### 8.3 Run the benchmark

From the repository root, use ROCm PyTorch, FlyDSL 0.3.4.1 and `hipcc`. The benchmark looks up the tuned tile, schedule and B packing for the specified M, N and K. Omit `--mnk` to run all five shapes.

```bash
cd scripts/fp8-gemm
export HIP_VISIBLE_DEVICES=0 FLYDSL_GPU_ARCH=gfx1201
mkdir -p build
hipcc -O3 --offload-arch=gfx1201 -shared -fPIC flydsl_bench_reference.hip -o build/libfp8_ref.so
python bench_flydsl_gfx1201.py --mnk 16384 16384 8192
python bench_flydsl_gfx1201.py
```

The benchmark checks every rotating output buffer bit-for-bit against HIP before timing. By default it times both kernels in two rounds and reverses their order in the second round. Each block uses 80 warmups and 1000, 200, 150, 60 or 60 timed launches in table order, rotating at least 512 MiB. Throughput is `2 × M × N × K / (mean_ms × 10⁹)` from GPU events, excluding packing, compilation and validation. [Benchmark script](../scripts/fp8-gemm/bench_flydsl_gfx1201.py)
