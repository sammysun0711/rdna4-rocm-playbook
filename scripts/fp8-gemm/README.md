# FP8 GEMM Benchmarks & Power/Clock Analysis (`gfx1201` / RX 9070 XT)

Standalone HIP/Triton benchmarks and telemetry scripts for characterizing FP8 (`e4m3fn`) WMMA throughput, sustained SCLK, and 317 W TBP power-cap behavior on AMD Radeon RX 9070 XT (`gfx1201`, RDNA4).

## Files

| File | Purpose | Typical RX 9070 XT Result |
|---|---|---|
| `wmma_fp8_peak_bench.hip` | Pure register-resident `v_wmma_f32_16x16x16_fp8_fp8` hardware ceiling (`--mode const\|rand\|both`) | **391.2 TFLOPS** (const `1.0` @ 3.05 GHz) / **323.7–328.8 TFLOPS** (random FP8 @ 2.62 GHz) |
| `fp8_gemm_gfx1201.hip` | Custom Hybrid B-Preshuffle FP8 → BF16 GEMM with fused per-token/per-channel scales, rotating buffers (`--rotating 512 --cold_iters 80 --min_slots 2`), `per-iter-sync` default (`--back_to_back` for queued aggregate timing), and `--const_data` option | **240.4–261.2 TFLOPS** (`per-iter-sync`, `iters=1000`; `249.0–258.5 T` `back-to-back`) / **315.4–322.8 TFLOPS** (const `1.0`) |
| `flydsl_fp8_gemm_gfx1201.py` | Direct FlyDSL (`>= 0.5.5`) port of `fp8_gemm_gfx1201.hip` (`128x256x128_2x4_gn8_p2`) using scalar-`soffset` `raw_ptr_buffer_load`, `ahead=2` B prefetch, `per-iter-sync` default (`--back_to_back` optional), and `sched_barrier(0)` | **263.9–273.5 TFLOPS** (`8192³`–`16384²×32768`, `iters=1000`, `per-iter-sync`, `+4.7–9.8%` vs. matched HIP) / **320.6–347.5 TFLOPS** (const `1.0`) |
| `hipblaslt_bench_rotate_buffer.hip` | Direct `hipBLASLt` C++ API rotating-buffer (`--rotating 512 --cold_iters 80`) FP8 GEMM benchmark (`f32_r` `T,N` and `bf16_r` `N,N`) avoiding `hipblaslt-bench` multi-slot `_int_malloc` crashes | **188.2–205.3 TFLOPS** (`f32_r`, `T,N`) / **185.7–202.4 TFLOPS** (`bf16_r`, `N,N`) |
| `bench_triton_a8w8.py` | `aiter` Triton `gemm_a8w8` (`128×128×128`) rotating-buffer benchmark with live `amd-smi` SCLK/power sampling | **207.3–226.0 TFLOPS** (rotating @ 2.26–2.43 GHz) |
| `bench_flydsl_fp8.py` | `ROCm/FlyDSL` `rdna_fp8_preshuffle_gemm.py` (zero-LDS decode vs. large-M sweep) | **40.1 TFLOPS** (decode `32×8192×6144`) / **12.3–45.8 TFLOPS** (large-M) |
| `run_fp8_gemm_power_clock_analysis.sh` | Automated build + rotating-buffer benchmark + `0.5s` `amd-smi` telemetry recorder that generates `fp8-gemm-power-clock-analysis.md` | Generates full Markdown power/clock/thermal report |

## Quick Start

```bash
cd scripts/fp8-gemm
mkdir -p build

# 1. Pure FP8 WMMA silicon ceiling (const 1.0 vs random FP8)
hipcc -O3 --offload-arch=gfx1201 wmma_fp8_peak_bench.hip -o build/wmma_fp8_peak_bench
./build/wmma_fp8_peak_bench

# 2. Custom Hybrid B-Preshuffle FP8 GEMM (per-iter-sync default; pass --back_to_back for queued timing)
hipcc -O3 --offload-arch=gfx1201 fp8_gemm_gfx1201.hip -o build/fp8_gemm_gfx1201
./build/fp8_gemm_gfx1201 --rotating 512 --cold_iters 80 --min_slots 2
./build/fp8_gemm_gfx1201 --rotating 512 --cold_iters 80 --min_slots 2 --back_to_back
./build/fp8_gemm_gfx1201 --const_data --rotating 512 --cold_iters 80

# 2b. Custom FlyDSL Hybrid B-Preshuffle FP8 GEMM (requires flydsl >= 0.5.5; --back_to_back optional)
HIP_VISIBLE_DEVICES=0 python3 flydsl_fp8_gemm_gfx1201.py --rotating 512 --cold_iters 80 --min_slots 2 --smi
HIP_VISIBLE_DEVICES=0 python3 flydsl_fp8_gemm_gfx1201.py --const_data --rotating 512 --cold_iters 80 --min_slots 2 --smi

# 3. Automated benchmark + amd-smi power/clock/thermal report for Custom Hybrid B-Preshuffle FP8 GEMM
./run_fp8_gemm_power_clock_analysis.sh

# 4. hipBLASLt C++ API rotating-buffer reference
hipcc -O3 --offload-arch=gfx1201 hipblaslt_bench_rotate_buffer.hip -lhipblaslt -o build/hipblaslt_bench_rotate_buffer
HIP_VISIBLE_DEVICES=0 \
HIPBLASLT_TENSILE_LIBPATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib/hipblaslt/library/gfx1201 \
  ./build/hipblaslt_bench_rotate_buffer

# 5. aiter Triton gemm_a8w8
HIP_VISIBLE_DEVICES=0 CU_NUM=32 python3 bench_triton_a8w8.py

# 6. AMD ROCm RDNA4 FP8 GEMM blog (non-preshuffled T,N FP8 -> FP32 + hipBLASLt ref)
git clone --depth=1 --filter=blob:none --sparse -b release https://github.com/ROCm/rocm-blogs.git build/rocm-blogs
git -C build/rocm-blogs sparse-checkout set blogs/software-tools-optimization/rdna-fp8-gemm/src
(
  cd build/rocm-blogs/blogs/software-tools-optimization/rdna-fp8-gemm/src
  export ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
  bash build.sh gfx1201
  HIP_VISIBLE_DEVICES=0 \
  HIPBLASLT_TENSILE_LIBPATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib/hipblaslt/library/gfx1201 \
    ./gemm_fp8
)

# 7. ROCm/FlyDSL rdna_fp8_preshuffle_gemm (decode vs large-M)
git clone --depth 1 https://github.com/ROCm/FlyDSL.git build/FlyDSL
HIP_VISIBLE_DEVICES=0 PYTHONPATH=build/FlyDSL python3 bench_flydsl_fp8.py
```

For full benchmark analysis, power/clock telemetry, and ROCm blog comparison tables, see [`docs/fp8-gemm-gfx1201-investigation-1216.md`](../../docs/fp8-gemm-gfx1201-investigation-1216.md).
