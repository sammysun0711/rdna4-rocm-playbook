# PCIe H2D/D2H, GPU Internal D2D, P2P, SDMA v7 & KIWI Inter-Connectivity Suite (`gfx1201` / RX 9070 XT)

Standalone benchmarks to measure **Host-to-Device (H2D)**, **Device-to-Host (D2H)**, **Bidirectional PCIe**, **GPU Internal D2D** (64 MB Infinity Cache L3 vs. 256-bit GDDR6 DRAM), **P2P & UVA `embed-host`**, **GPU-Initiated SDMA v7**, and **KIWI sub-microsecond GPU→CPU invocation** on AMD Radeon RX 9070 XT (`gfx1201`).

> **Why `ROCm/TransferBench` (`p2p`) instead of `/opt/rocm/bin/rocm_bandwidth_test plugin --run tb p2p`?**
> In ROCm 10.2 Python-packaged vLLM containers, `rocm_bandwidth_test` is not preinstalled. Its `tb p2p` plugin is literally `ROCm/TransferBench`'s `p2p` preset. Building `TransferBench` directly with `hipcc` reproduces the exact `tb p2p` diagnostics without requiring `libcurl` or the full plugin wrapper.

## Files

| File | Purpose | Typical RX 9070 XT (`gfx1201`, PCIe Gen5 x16) |
|---|---|---|
| `hip_mem_bandwidth_bench.hip` | Size sweep (`1 → 1024 MiB`): Pinned & Pageable H2D/D2H, dual-stream BiDir, SDMA `hipMemcpyDtoD`, and vectorized `uint4` shader copy | **51.8 / 52.7 GB/s** H2D/D2H pinned · **1,584.3 GB/s** L3 D2D (`32 MiB`) · **580–599 GB/s** GDDR6 D2D (`64–1024 MiB`) |
| `tb_bidir_pcie.cfg` | Custom TransferBench config testing concurrent GPU-driven H2D + D2H (`GFX+DMA`, `DMA+GFX`, `GFX+GFX`) | **53.4–57.0 GB/s** wall-clock completed BiDir (`TransferBench p2p` sum of dir. peaks: `72.5 GB/s`) |
| `hip_p2p_comm_bench.hip` | P2P topology matrix, UVA pinned-host `embed-host` row-gather (`1–2048` tokens), and multi-GPU P2P copy / Peer-Read vs. Peer-Write / System-Scope All-Reduce (`16 KiB–1 MiB`, vLLM `#61848` pattern) | **`16.8–25.4 µs`** decode (`1–16` tok), **`48.1 GB/s`** prefill (`2048` tok) on 1 GPU; auto-enables P2P & AR on ≥2 GPUs |
| `hip_gpu_initiated_sdma_gfx1201.hip` | **GPU-initiated SDMA v7 prototype** using ROCm 10.2 `HSA_AMD_QUEUE_ENGINE_SDMA` (1 CU / 1 wave32 writes `SDMA_OP_COPY` + `SDMA_OP_FENCE` & rings both hardware doorbells) | **`48.2 / 48.5 GB/s`** H2D/D2H (`51.1 GB/s` in-kernel) · **`57.6 GB/s`** Dual-Engine BiDir using **1 CU** (`PASS`) |
| `run_inter_connectivity_suite.sh` | One-command runner building & executing `hip_mem_bandwidth_bench` + `TransferBench p2p` (`GFX`, `DMA`, `Remote-Read`, `BiDir`) | Writes logs to `build/logs/` by default (override with `LOG_DIR=...`) |

## Quick Start

```bash
cd scripts/inter-connectivity
mkdir -p build

# 1. Full suite (HIP H2D/D2H/D2D bandwidth benchmark + ROCm/TransferBench p2p)
./run_inter_connectivity_suite.sh

# 1b. Optional dGPU <-> iGPU HSA-SDMA P2P test (reproduces transferbench_p2p_dgpu_igpu_hsa_dma.log)
(unset HIP_VISIBLE_DEVICES; USE_GPU_DMA=1 USE_HSA_DMA=1 HIDE_ENV=1 ./build/TransferBench/TransferBench p2p)

# 1c. Optional Multi-dGPU (2x/4x/8x gfx1201) full N x N P2P matrix (set HIP_VISIBLE_DEVICES to exclude iGPU)
HIP_VISIBLE_DEVICES=0,1 USE_GPU_DMA=1 USE_HSA_DMA=1 HIDE_ENV=1 ./build/TransferBench/TransferBench p2p
HIP_VISIBLE_DEVICES=0,1 HIDE_ENV=1 ./build/TransferBench/TransferBench p2p

# 2. Standalone HIP H2D/D2H/BiDir & GPU internal L3/GDDR6 D2D benchmark (~10s)
hipcc -O3 --offload-arch=gfx1201 hip_mem_bandwidth_bench.hip -o build/hip_mem_bandwidth_bench
HIP_VISIBLE_DEVICES=0 ./build/hip_mem_bandwidth_bench

# 3. P2P & UVA pinned-host communication microbenchmark (1-GPU UVA; pairwise 2-GPU P2P + All-Reduce on multi-GPU hosts)
hipcc -O3 --offload-arch=gfx1201 hip_p2p_comm_bench.hip -o build/hip_p2p_comm_bench
HIP_VISIBLE_DEVICES=0 ./build/hip_p2p_comm_bench        # 1-GPU UVA embed-host
HIP_VISIBLE_DEVICES=0,1 ./build/hip_p2p_comm_bench      # Pairwise 2-GPU P2P copy & system-scope All-Reduce (on >=2 GPUs)

# 4. GPU-initiated SDMA v7 prototype (1 CU / 1 wave32 driving Engine 0 & Engine 1 + 4 KiB-16 MiB latency sweep)
ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
hipcc -O3 --offload-arch=gfx1201 -I$ROCM_PATH/include \
  hip_gpu_initiated_sdma_gfx1201.hip -L$ROCM_PATH/lib -lhsa-runtime64 \
  -o build/hip_gpu_initiated_sdma_gfx1201
HIP_VISIBLE_DEVICES=0 ./build/hip_gpu_initiated_sdma_gfx1201

# 5. AMDResearch/kiwi GPU->CPU->GPU latency benchmarks (native wave32 gfx1201)
[ -d build/kiwi ] || git clone --depth 1 https://github.com/AMDResearch/kiwi.git build/kiwi
(
  cd build/kiwi
  export ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
  export CMAKE_PREFIX_PATH="$ROCM_PATH:/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/hipcc \
    -DHIP_ARCHITECTURES=gfx1201 -DKIWI_BUILD_BENCHMARKS=ON -DKIWI_BUILD_TESTS=ON
  cmake --build build -j$(nproc)
  HIP_VISIBLE_DEVICES=0 ./build/benchmarks/hardware/bench_pcie_latency
  HIP_VISIBLE_DEVICES=0 ./build/benchmarks/queue_baselines/frontends/cpp/harness_queue_baselines_cpp
  HIP_VISIBLE_DEVICES=0 ./build/benchmarks/queue/bench_queue_latency
  HIP_VISIBLE_DEVICES=0 ./build/benchmarks/invoke/bench_invoke_latency
)
```

For full analysis, PCIe Gen5 x16 & Resizable BAR verification, and Infinity Cache vs. GDDR6 roofline breakdown, see [`docs/inter-connectivity-gfx1201-investigation-1217.md`](../../docs/inter-connectivity-gfx1201-investigation-1217.md).
