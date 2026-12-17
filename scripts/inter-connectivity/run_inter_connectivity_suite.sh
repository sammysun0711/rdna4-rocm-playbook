#!/usr/bin/env bash
set -euo pipefail

# Standalone H2D / D2H / Bidirectional PCIe & GPU Internal D2D Bandwidth Suite for gfx1201 (RX 9070 XT)
# Runs:
#   1. Custom HIP bandwidth benchmark (Pinned/Pageable H2D/D2H, BiDir, SDMA D2D, Shader uint4 D2D)
#   2. ROCm TransferBench `p2p` preset (same `tb p2p` engine behind `rocm_bandwidth_test plugin --run tb p2p`)
#      across GFX, DMA, Remote-Read, and GPU-driven full-duplex bidirectional configs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/../../logs/9070xt-1217-inter-connectivity}"
ROCM_PATH="${ROCM_PATH:-/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel}"
GPU_ID="${GPU_ID:-0}"

mkdir -p "${BUILD_DIR}" "${LOG_DIR}"

echo "[1/4] Building & running hip_mem_bandwidth_bench (1 MiB -> 1024 MiB)..."
hipcc -O3 --offload-arch=gfx1201 "${SCRIPT_DIR}/hip_mem_bandwidth_bench.hip" -o "${BUILD_DIR}/hip_mem_bandwidth_bench"
HIP_VISIBLE_DEVICES="${GPU_ID}" "${BUILD_DIR}/hip_mem_bandwidth_bench" \
  2>&1 | tee "${LOG_DIR}/hip_mem_bandwidth_bench.log"

TB_DIR="${BUILD_DIR}/TransferBench"
if [[ ! -x "${TB_DIR}/TransferBench" ]]; then
  echo "[2/4] Cloning & building ROCm/TransferBench (tb p2p engine) for gfx1201..."
  rm -rf "${TB_DIR}"
  git clone --depth 1 https://github.com/ROCm/TransferBench.git "${TB_DIR}"
  make -C "${TB_DIR}" -j"$(nproc)" CXX="${ROCM_PATH}/bin/hipcc" ROCM_PATH="${ROCM_PATH}" GPU_TARGETS=gfx1201
fi

echo "[3/4] Running TransferBench p2p presets (GFX, DMA, Remote-Read)..."
HIP_VISIBLE_DEVICES="${GPU_ID}" "${TB_DIR}/TransferBench" p2p \
  2>&1 | tee "${LOG_DIR}/transferbench_p2p.log"

HIP_VISIBLE_DEVICES="${GPU_ID}" USE_GPU_DMA=1 HIDE_ENV=1 "${TB_DIR}/TransferBench" p2p \
  2>&1 | tee "${LOG_DIR}/transferbench_p2p_dma.log"

HIP_VISIBLE_DEVICES="${GPU_ID}" USE_REMOTE_READ=1 HIDE_ENV=1 "${TB_DIR}/TransferBench" p2p \
  2>&1 | tee "${LOG_DIR}/transferbench_p2p_remote_read.log"

echo "[4/4] Running TransferBench GPU-driven full-duplex PCIe bidirectional config..."
HIP_VISIBLE_DEVICES="${GPU_ID}" HIDE_ENV=1 "${TB_DIR}/TransferBench" "${SCRIPT_DIR}/tb_bidir_pcie.cfg" 256M \
  2>&1 | tee "${LOG_DIR}/transferbench_bidir_pcie.log"

echo "[*] Done. Logs saved in: ${LOG_DIR}"
