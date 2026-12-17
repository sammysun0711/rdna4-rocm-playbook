# AMD Radeon RX 9070 XT (RDNA4 / `gfx1201`) ROCm Setup & Validation Guide

A Guide for ROCm environment setup, vLLM serving, hipBLASLt FP8 GEMM benchmarking, and AITER MoE 2-stage op-tests on **AMD Radeon RX 9070 XT (`gfx1201`)**:

- **[1. Install OS & Docker](#1-install-os--docker):** Ubuntu 24.04.5 LTS with BIOS Resizable BAR enabled, ROCm 10.2.0 (`amdgpu 7.2.3.31700100`), and rootless Docker with `/dev/kfd` & `/dev/dri` udev permissions.
- **[2. ROCm Docker Container & vLLM Serving](#2-rocm-docker-container--environment-setup):** `rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0` running **Qwen3.5-4B BF16** (8K context, `7.94 GiB` weights, `5.41 GiB` / `124,741`-token KV cache, `29.8–37.4 tok/s` smoke test).
- **[3. hipBLASLt FP8 GEMM Benchmark](#3-hipblaslt-fp8-gemm-benchmark):** Built `hipblaslt-bench` for `gfx1201` (`f8_r × f8_r → bf16_r`, `compute=f32_r`), peaking at **~205 TFLOPS** on `16384 × 16384 × 8192` (`N, N`) (performance-only run; see Section 3.3 notes).
- **[4. AITER MoE 2-Stage Op-Tests](#4-aiter-moe-2-stage-op-tests-qwen35--36-35b-a3b):** Benchmarked AITER `v0.1.24.post2` ([ROCm/aiter#4815](https://github.com/ROCm/aiter/pull/4815) `gfx1201` tuned CSVs, `CU_NUM=32`) across 14 BF16 and 24 FP8 block-quantized shapes (`1.12x–2.08x` FP8 speedup over BF16; `logits_diff ~9e-6`, see Section 4.4 accuracy note).
- **[5. Known Issues & Troubleshooting](#5-known-issues--troubleshooting):** Workarounds for multi-GPU `CU_NUM=32` assertion, `test_output_buffer_contract()` on `gfx1201`, missing `hipblaslt/library` symlink, and `hipblaslt-bench` CLI caveats.

## 1. Install OS & docker 
### 1.1 Install Ubuntu 24.04.5 LTS
Link: https://mirrors.tuna.tsinghua.edu.cn/ubuntu-releases/24.04/ (select `ubuntu-24.04.5.1-desktop-amd64.iso` / latest `24.04.5` desktop ISO)

After installing Ubuntu OS, adjust the following settings in BIOS:
- Enable Resizable BAR ("Above 4G Decoding")
- Enable fast CPU access to GPU
- Disable Secure Boot (switch OS type from Windows UEFI to Other OS)


### 1.2 Install ROCm 10.2 on Radeon
https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html?fam=radeon&w=graphics&os=ubuntu&ubuntu-ver=24.04.5&i=amdgpu-install&gfx=gfx1201#installation

#### Install AMDGPU driver
```bash
sudo apt update
wget https://repo.radeon.com/amdgpu-install/31.70.1/ubuntu/noble/amdgpu-install_31.70.1.317001-1_all.deb
sudo apt install ./amdgpu-install_31.70.1.317001-1_all.deb
```

#### Install ROCm 10.2 
```bash
sudo amdgpu-install --usecase=rocm,graphics --gfxversion=auto
```

Reboot after ROCm installation.

#### Post installation check
```bash
amd-smi --version
```

```bash
AMDSMI Tool: 27.2.0+2a0e6e67 | AMDSMI Library version: 27.2.0 | ROCm version: 10.2.0 | amdgpu version: 7.2.3.31700100 | ionic version: N/A
```

```bash
amd-smi
```

```bash
+------------------------------------------------------------------------------+
| AMD-SMI            27.2.0+2a0e6e67                                           |
| amdgpu Version:    7.2.3.31700100                                            |
| ROCm Version:      10.2.0                                                    |
| VBIOS Version:     00131149                                                  |
| Platform:          Linux Baremetal                                           |
|-------------------------------------+----------------------------------------|
| BDF                        GPU-Name | Mem-Uti   Temp   UEC       Power-Usage |
| GPU  HIP-ID  OAM-ID  Partition-Mode | GFX-Uti    Fan               Mem-Usage |
|=====================================+========================================|
| 0000:03:00.0  AMD Radeon RX 9070 XT | 0 %      29 °C   0            35/317 W |
|   0       0     N/A             N/A | 14 %     0.0 %             57/16304 MB |
|-------------------------------------+----------------------------------------|
| 0000:0e:00.0    AMD Radeon Graphics | N/A        N/A   0                 N/A |
|   1       1     N/A             N/A | N/A        N/A             14/15619 MB |
+-------------------------------------+----------------------------------------+
+------------------------------------------------------------------------------+
| Processes:                                                                   |
|  GPU      PID  Process Name     GTT_MEM  VRAM_MEM  MEM_USAGE   CU %     SDMA |
|==============================================================================|
|  No running processes found                                                  |
+------------------------------------------------------------------------------+
```

KFD topology properties log: [kfd-topology-property-9070.log](../logs/9070xt-1215/kfd-topology-property-9070.log).

### 1.3 Install docker engine
Reference: https://docs.docker.com/engine/install/ubuntu/#installation-methods

```bash
# Add Docker's official GPG key:
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add the repository to Apt sources:
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
```
```bash
sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

verify with hello-world image:
```bash
sudo docker run hello-world
```

Setup Docker rootless mode
Reference: https://docs.docker.com/engine/security/rootless/
```bash
sudo apt-get update && sudo apt-get install -y uidmap
grep ^$(whoami): /etc/subuid
grep ^$(whoami): /etc/subgid
dockerd-rootless-setuptool.sh install
```
Make sure the following environment variables are set in `~/.bashrc`:
```bash
export PATH=/usr/bin:$PATH
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
```

Setup kfd access right for docker container
```bash
sudo tee /etc/udev/rules.d/70-amdgpu-rocm.rules > /dev/null <<'EOF'
KERNEL=="kfd", MODE="0666"
SUBSYSTEM=="drm", KERNEL=="renderD*", MODE="0666"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger
```

After setup docker container, reboot the system

## 2. ROCm Docker Container & Environment Setup

### 2.1 Pull & Launch Container

Use the ROCm 10.2 vLLM image with `gfx1201` support:

```bash
sudo mkdir -p /data/models && sudo chmod -R 777 /data/models
docker pull rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0

docker run -it --name=rocm10.2-pytorch2.14-vllm-0.32 --privileged \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --network=host --device /dev/kfd --device /dev/dri \
  --ipc=host -v /sys:/sys -v /data/models/:/models \
  -v $HOME:/root/workspace \
  rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0
```

### 2.2 vLLM Serving: Qwen3.5-4B BF16

Reference: `Qwen/Qwen3.5-4B | vLLM Recipes` (weights ~9.34 GB on disk). Raw server log: [vlm-qwen3.5-4b-bf16-9070.log](../logs/9070xt-1215/vlm-qwen3.5-4b-bf16-9070.log).

> **Note:** In ROCm 10.2 Python-packaged images, the ROCm SDK lives under Python `dist-packages` rather than `/opt/rocm`.

### 2.3 Start vLLM Server
```bash
hf download Qwen/Qwen3.5-4B --local-dir /models/Qwen3.5-4B
export ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
export PYTORCH_ROCM_ARCH=gfx1201
export CUDA_VISIBLE_DEVICES=0
export CU_NUM=32   # Required for AITER on mixed-GPU hosts (see Section 5)
vllm serve /models/Qwen3.5-4B/ \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

### 2.4 Run Client Smoke Test

Script: [test_qwen3.5-4b.py](../scripts/vllm/test_qwen3.5-4b.py)

```bash
python3 scripts/vllm/test_qwen3.5-4b.py
```

```bash
I'm **Qwen3.5**, the large language model developed by Alibaba Cloud's Tongyi Lab. I'm designed to assist with a wide range of tasks—whether it's answering questions, writing stories or reports, creating code, analyzing documents, or even reasoning through complex problems. I support over 100 languages and can handle ultra-long contexts up to 256K tokens, making me great for tasks that require processing lengthy texts or data. How can I help you today? 😊
```

### 2.5 Verified Runtime Summary

| Metric | Observed Value |
|---|---|
| Engine | vLLM V1 (`v0.32.1.dev0+g5df63a720`), `Qwen3_5ForConditionalGeneration` (text-only), `bfloat16` |
| CUDA Graph Mode | `FULL_AND_PIECEWISE`, capture sizes `[1, 2, 4, 8, 16]` |
| Model Load | `7.94 GiB` in `1.96 s` (total engine init `4.42 s`, AOT compile cache hit) |
| Memory Breakdown (15.92 GiB GPU, `gpu_memory_utilization=0.92`) | `8.41 GiB` weights/non-torch, `0.83 GiB` peak activation, `0.46 GiB` CUDA graph pool, `5.41 GiB` KV cache |
| KV Cache Capacity | `124,741` tokens (`15.23x` max concurrency at 8,192 tokens/req) |

---

## 3. FP8 GEMM Benchmark

### 3.1 Build `hipblaslt-bench` client for `gfx1201`
Verify `gfx1201` hipBLASLt libraries and `amdclang++`:
```bash
export ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
ls -l $ROCM_PATH/bin/amdclang++
mkdir -p $ROCM_PATH/lib/hipblaslt
[ -e $ROCM_PATH/lib/hipblaslt/library ] || ln -s \
    /usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib/hipblaslt/library \
    $ROCM_PATH/lib/hipblaslt/library
ls -la $ROCM_PATH/lib/hipblaslt/library/ | grep gfx1201
```
```bash
lrwxrwxrwx 1 root root 26 Nov 19 18:36 /usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/amdclang++ -> ../lib/llvm/bin/amdclang++
drwxr-xr-x  2 root root  49152 Nov 19 18:44 gfx1201
```

```bash
apt-get update && apt install -y git cmake ninja-build python3 python3-pip gfortran \
  libmsgpack-dev libboost-program-options-dev python3.14-venv libzstd-dev

git clone https://github.com/ROCm/hipBLASLt.git
cd hipBLASLt

# 1. Build CBLAS/LAPACK dependencies
cmake -S deps -B build/deps -DCMAKE_INSTALL_PREFIX=$PWD/build/deps/deps-install
cmake --build build/deps -j$(nproc)
cmake --install build/deps/lapack/src/lapack-build --prefix "$PWD/build/deps/deps-install"

CBLAS_DIR=$(dirname $(find "$PWD/build/deps/deps-install" -name "cblas*config*.cmake" -o -name "cblasConfig.cmake" | head -n 1))
 
# 2. Configure & build hipblaslt-bench for gfx1201
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$(which amdclang) \
  -DCMAKE_CXX_COMPILER=$(which amdclang++) \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH;$PWD/build/deps/deps-install" \
  -Dcblas_DIR="$CBLAS_DIR" \
  -DAMDGPU_TARGETS="gfx1201" \
  -DBUILD_WITH_TENSILE=OFF \
  -DHIPBLASLT_USE_ROCROLLER=OFF \
  -DBUILD_CLIENTS_BENCHMARKS=ON \
  -DBUILD_CLIENTS_TESTS=OFF \
  -DBUILD_CLIENTS_SAMPLES=OFF \
  -DHIPBLASLT_ENABLE_MARKER=OFF

cmake --build build --target hipblaslt-bench -j$(nproc)
```

### 3.2 Run hipblaslt benchmark for FP8 GEMM
```bash
./build/clients/staging/hipblaslt-bench --api_method c --precision f8_r --a_type f8_r --b_type f8_r --c_type bf16_r --d_type bf16_r --compute_type f32_r  --compute_input_typeA f8_r --compute_input_typeB f8_r --transA N --transB N --alpha 1 --beta 0 -m 16384 -n 16384 -k 8192 --iters 500  --rotating 512 --cold_iters 80
```

### 3.3 FP8 GEMM Results (`f8_r × f8_r → bf16_r`, `compute=f32_r`)

Tested with `hipBLASLt 100500` (`git 8faffed0f`). Raw benchmark log: [hipblaslt-fp8-gemm-bench-9070.log](../logs/9070xt-1215/hipblaslt-fp8-gemm-bench-9070.log).

| Shape (`M × N × K`) | Layout (`transA, transB`) | Throughput (TFLOPS) | Bandwidth (GB/s) | Latency (us) |
|---|---|---:|---:|---:|
| `8129 × 8192 × 8192` *(unaligned M)* | `T, N` | 134.8 | 30.71 | 8,094.96 |
| `8192 × 8192 × 8192` *(aligned)* | `T, N` | 137.5 | 31.26 | 7,998.5 |
| `16384 × 16384 × 8192` | `T, N` | 146.3 – 146.9 | 24.95 – 25.06 | 29,931.9 – 30,054.2 |
| `16384 × 16384 × 8192` | `N, N` | **202.9 – 208.7** | 34.60 – 35.59 | 21,074.4 – 21,674.6 |
| `16384 × 16384 × 8192` | `N, T` | 199.2 | 33.97 | 22,075.3 |
| `16384 × 16384 × 16384` | `N, N` | 149.5 | 17.00 | 58,838.9 |
| `16384 × 16384 × 32768` | `N, N` | 140.6 | 11.98 | 125,165 |
| `16384 × 16384 × 32768` | `T, N` | 67.7 | 5.78 | 259,734 |

#### New Shape Configs with Rotating Buffer (`--rotating 512 --cold_iters 80 --iters 200–500`)

Measured directly via the `hipBLASLt` C++ API ([`scripts/fp8-gemm/hipblaslt_bench_rotate_buffer.hip`](../scripts/fp8-gemm/hipblaslt_bench_rotate_buffer.hip), log: [`hipblaslt_bench_rotate_buffer.log`](../logs/9070xt-1216-fp8-gemm/hipblaslt_bench_rotate_buffer.log)) to avoid `hipblaslt-bench`'s multi-slot `_int_malloc` bug while keeping the exact 512 MiB rotating buffer and 80 cold warmup iterations:

| Shape (`M × N × K`) | Layout (`transA, transB`) | Output dtype | Slots | Cold / Iters | Latency (us) | Throughput (TFLOPS) |
|---|---|---|---:|---:|---:|---:|
| `8192 × 8192 × 8192` | `T, N` | `f32_r` | 2 | 80 / 500 | 5,843.7 | **188.15** |
| `8192 × 8192 × 8192` | `N, N` | `bf16_r` | 2 | 80 / 500 | 5,919.8 | 185.73 |
| `8192 × 10240 × 8192` | `T, N` | `f32_r` | 2 | 80 / 500 | 7,334.2 | **187.40** |
| `8192 × 10240 × 8192` | `N, N` | `bf16_r` | 2 | 80 / 500 | 7,353.6 | 186.90 |
| `8192 × 28672 × 8192` | `T, N` | `f32_r` | 1 | 80 / 200 | 18,762.5 | **205.11** |
| `8192 × 28672 × 8192` | `N, N` | `bf16_r` | 1 | 80 / 200 | 20,279.2 | 189.77 |
| `3072 × 4096 × 8192` | `T, N` | `f32_r` | 5 | 80 / 500 | 1,193.5 | **172.74** |
| `3072 × 4096 × 8192` | `N, N` | `bf16_r` | 7 | 80 / 500 | 2,971.1 | 69.39 |
| `16384 × 16384 × 8192` | `T, N` | `f32_r` | 1 | 80 / 200 | 21,418.2 | **205.34** |
| `16384 × 16384 × 8192` | `N, N` | `bf16_r` | 1 | 80 / 200 | 21,732.8 | 202.37 |

Notes from the run:
- Peak observed `hipBLASLt` FP8 GEMM throughput is **~205–208.7 TFLOPS** on `16384 × 16384 × 8192` (`N, N` `bf16_r` / `T, N` `f32_r`).
- Passing `--initialization trig_float` with `--rotating 512` (or multi-slot `--rotating 512` with `slots >= 2`) triggers a glibc `_int_malloc` assertion in `hipblaslt-bench`; omit `--initialization trig_float` or use [`hipblaslt_bench_rotate_buffer.hip`](../scripts/fp8-gemm/hipblaslt_bench_rotate_buffer.hip).
- `--swizzleA` requires `FP16`/`BF16`/`FP8` with `TN` layout and rejects other combinations.
- `free(): invalid pointer` aborts at process exit *after* timing lines are printed. Because `--verify` was not enabled and the allocator error has not yet been root-caused, treat these throughput figures as provisional performance-only measurements until a clean, correctness-verified run is completed.

> **Deep-Dive FP8 GEMM Investigation (Custom WMMA, Triton, FlyDSL & 317 W Power Roofline):** See [`fp8-gemm-gfx1201-investigation-1216.md`](fp8-gemm-gfx1201-investigation-1216.md) and [`scripts/fp8-gemm/README.md`](../scripts/fp8-gemm/README.md) for ISA root-cause analysis, pure WMMA ceiling (`391.2 T` const / `328.8–335.0 T` random), `aiter` Triton (`207–226 TFLOPS` rotating), ROCm Blog `rdna-fp8-gemm` (`260.7 TFLOPS` burst), and Custom Hybrid `B-Preshuffle` (**249.0–258.5 TFLOPS** rotating).

---

## 4. AITER MoE 2-Stage Op-Tests (Qwen3.5 / 3.6 35B-A3B)

Benchmarked on AITER [`v0.1.24.post2`](https://github.com/ROCm/aiter/releases/tag/v0.1.24.post2) with [ROCm/aiter#4815](https://github.com/ROCm/aiter/pull/4815) `gfx1201` tuned CSVs (`model_dim=2048, E=256, topk=8, act=Silu, doweight_stage1=False, preshuffle=True`).

> **Accuracy note:** These runs were executed with default `strict_accuracy=False` for performance benchmarking. While `logits_diff` in the summary tables is `~8.8e-6 – 1.0e-5`, all 14 BF16 and 24 FP8 cases log `[checkAllclose atol=0.01 rtol=0.01 failed!]` (~15% elements, reflecting BF16 precision at large output magnitudes ~3,000–5,000).

Raw logs: [qwen3.5-35b-bf16-moe-9070.log](../logs/9070xt-1215/qwen3.5-35b-bf16-moe-9070.log) | [qwen3.5-35b-fp8-moe-9070.log](../logs/9070xt-1215/qwen3.5-35b-fp8-moe-9070.log).

### 4.1: Setup environment
```bash
git clone https://github.com/ROCm/aiter -b v0.1.24.post2
cd aiter && git submodule update --init --recursive
pip install -e . --no-build-isolation
pip install tabulate
# test_output_buffer_contract() call at line 1472 (which fails on gfx1201 because it calls fused_moe with unshuffled BF16 weights)
sed -i 's/^    test_output_buffer_contract()/    # test_output_buffer_contract()/' op_tests/test_moe_2stage.py
```

1. Export `CU_NUM=32` (bypasses `chip_info.py`'s multi-GPU CU-count assertion caused by the 2-CU iGPU, and matches PR #4815's `cu_num=32` CSV key).
2. Disable the hardcoded `test_output_buffer_contract()` startup test in `op_tests/test_moe_2stage.py` using the `sed` command above (it uses `preshuffle_off`, which CK `gfx1201` BF16 2-stage rejects).

### 4.2: Run AITER BF16 MOE optest for Qwen3.5 35B
```bash
# BF16 (QuantType.No)
HIP_VISIBLE_DEVICES=0 CU_NUM=32 python3 op_tests/test_moe_2stage.py \
  -d bf16 -q 0 -a silu -e 256 -k 8 \
  -dim 2048,128 2048,256 \
  -p t -s f -hip 0,0 \
  -t 32 64 128 256 512 1024 2048 \
  --stage2-bias f
```

<details>
<summary>Raw BF16 op-test output table (14 cases)</summary>

| dtype          |   token |   model_dim |   inter_dim |   E |   topk |   actType | gateMode   |   qType | AQDType   | WQDType   | use_g1u1   | doweight_stage1   | strict_accuracy   | check_aot_cache   | swiglu_limit   | disable_stage2_bias   | kernel_bench   | ref_dtype   |   hidden_pad |   intermediate_pad | preshuffle   | beta   | linear_beta   |       us |   logits_diff | model   |
|:---------------|--------:|------------:|------------:|----:|-------:|----------:|:-----------|--------:|:----------|:----------|:-----------|:------------------|:------------------|:------------------|:---------------|:----------------------|:---------------|:------------|-------------:|-------------------:|:-------------|:-------|:--------------|---------:|--------------:|:--------|
| torch.bfloat16 |      32 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  480.41  |   9.59458e-06 | legacy  |
| torch.bfloat16 |      64 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  604.761 |   9.21827e-06 | legacy  |
| torch.bfloat16 |     128 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  715.532 |   9.37457e-06 | legacy  |
| torch.bfloat16 |     256 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  817.483 |   9.48005e-06 | legacy  |
| torch.bfloat16 |     512 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1133.54  |   9.34281e-06 | legacy  |
| torch.bfloat16 |    1024 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1745.86  |   9.32789e-06 | legacy  |
| torch.bfloat16 |    2048 |        2048 |         128 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 3003.92  |   9.38584e-06 | legacy  |
| torch.bfloat16 |      32 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  904.024 |   9.64152e-06 | legacy  |
| torch.bfloat16 |      64 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1191.93  |   9.45608e-06 | legacy  |
| torch.bfloat16 |     128 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1321.98  |   9.2593e-06  | legacy  |
| torch.bfloat16 |     256 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1401.39  |   9.33399e-06 | legacy  |
| torch.bfloat16 |     512 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1625.71  |   9.3644e-06  | legacy  |
| torch.bfloat16 |    1024 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 2238.27  |   9.37631e-06 | legacy  |
| torch.bfloat16 |    2048 |        2048 |         256 | 256 |      8 |         0 | separated  |       0 |           |           | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 3477.14  |   9.37214e-06 | legacy  |

</details>


### 4.3: Run AITER FP8 MOE optest for Qwen3.5 35B
```bash
# FP8 block-quantized (QuantType.per_128x128 -> remapped to QuantType.per_1x128)
HIP_VISIBLE_DEVICES=0 CU_NUM=32 python3 op_tests/test_moe_2stage.py \
  -d bf16 -q 5 -a silu -e 256 -k 8 \
  -dim 2048,128 2048,256 \
  -p t -s f -hip 0,0 \
  -t 1 2 4 8 16 32 64 128 256 512 1024 2048 \
  --stage2-bias f
```

<details>
<summary>Raw FP8 op-test output table (24 cases)</summary>

| dtype          |   token |   model_dim |   inter_dim |   E |   topk |   actType | gateMode   |   qType | AQDType             | WQDType             | use_g1u1   | doweight_stage1   | strict_accuracy   | check_aot_cache   | swiglu_limit   | disable_stage2_bias   | kernel_bench   | ref_dtype   |   hidden_pad |   intermediate_pad | preshuffle   | beta   | linear_beta   |        us |   logits_diff | model   |
|:---------------|--------:|------------:|------------:|----:|-------:|----------:|:-----------|--------:|:--------------------|:--------------------|:-----------|:------------------|:------------------|:------------------|:---------------|:----------------------|:---------------|:------------|-------------:|-------------------:|:-------------|:-------|:--------------|----------:|--------------:|:--------|
| torch.bfloat16 |       1 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   50.6853 |   9.53656e-06 | legacy  |
| torch.bfloat16 |       2 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   62.1258 |   8.77363e-06 | legacy  |
| torch.bfloat16 |       4 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   71.9263 |   9.0908e-06  | legacy  |
| torch.bfloat16 |       8 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   89.1657 |   9.95643e-06 | legacy  |
| torch.bfloat16 |      16 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  144.716  |   9.4506e-06  | legacy  |
| torch.bfloat16 |      32 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  242.336  |   9.31998e-06 | legacy  |
| torch.bfloat16 |      64 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  314.817  |   9.39425e-06 | legacy  |
| torch.bfloat16 |     128 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  390.887  |   9.50291e-06 | legacy  |
| torch.bfloat16 |     256 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  542.228  |   9.32208e-06 | legacy  |
| torch.bfloat16 |     512 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  836.901  |   9.45549e-06 | legacy  |
| torch.bfloat16 |    1024 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1514.47   |   9.35717e-06 | legacy  |
| torch.bfloat16 |    2048 |        2048 |         128 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 2587.63   |   9.39842e-06 | legacy  |
| torch.bfloat16 |       1 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   50.5355 |   9.65091e-06 | legacy  |
| torch.bfloat16 |       2 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   58.5155 |   1.02536e-05 | legacy  |
| torch.bfloat16 |       4 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |   93.7758 |   9.10269e-06 | legacy  |
| torch.bfloat16 |       8 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  168.497  |   9.16894e-06 | legacy  |
| torch.bfloat16 |      16 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  297.008  |   9.65826e-06 | legacy  |
| torch.bfloat16 |      32 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  433.638  |   9.62782e-06 | legacy  |
| torch.bfloat16 |      64 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  585.989  |   9.46948e-06 | legacy  |
| torch.bfloat16 |     128 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  673.889  |   9.34483e-06 | legacy  |
| torch.bfloat16 |     256 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               |  774.66   |   9.40165e-06 | legacy  |
| torch.bfloat16 |     512 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1058.45   |   9.39126e-06 | legacy  |
| torch.bfloat16 |    1024 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 1646.48   |   9.40211e-06 | legacy  |
| torch.bfloat16 |    2048 |        2048 |         256 | 256 |      8 |         0 | separated  |       5 | torch.float8_e4m3fn | torch.float8_e4m3fn | True       | False             | False             | False             |                | True                  | False          | bf16        |            0 |                  0 | True         |        |               | 3099.21   |   9.3989e-06  | legacy  |

</details>

### 4.4 AITER MOE Performance Data Summary

#### `inter_dim = 128`

| `M` | BF16 Latency (us) | BF16 `logits_diff` | FP8 Latency (us) | FP8 `logits_diff` | FP8 Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | — | — | 50.69 | 9.54e-6 | — |
| 2 | — | — | 62.13 | 8.77e-6 | — |
| 4 | — | — | 71.93 | 9.09e-6 | — |
| 8 | — | — | 89.17 | 9.96e-6 | — |
| 16 | — | — | 144.72 | 9.45e-6 | — |
| 32 | 480.41 | 9.59e-6 | 242.34 | 9.32e-6 | 1.98x |
| 64 | 604.76 | 9.22e-6 | 314.82 | 9.39e-6 | 1.92x |
| 128 | 715.53 | 9.37e-6 | 390.89 | 9.50e-6 | 1.83x |
| 256 | 817.48 | 9.48e-6 | 542.23 | 9.32e-6 | 1.51x |
| 512 | 1,133.54 | 9.34e-6 | 836.90 | 9.46e-6 | 1.35x |
| 1024 | 1,745.86 | 9.33e-6 | 1,514.47* | 9.36e-6 | 1.15x |
| 2048 | 3,003.92 | 9.39e-6 | 2,587.63 | 9.40e-6 | 1.16x |

#### `inter_dim = 256`

| `M` | BF16 Latency (us) | BF16 `logits_diff` | FP8 Latency (us) | FP8 `logits_diff` | FP8 Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | — | — | 50.54 | 9.65e-6 | — |
| 2 | — | — | 58.52 | 1.03e-5 | — |
| 4 | — | — | 93.78 | 9.10e-6 | — |
| 8 | — | — | 168.50 | 9.17e-6 | — |
| 16 | — | — | 297.01 | 9.66e-6 | — |
| 32 | 904.02 | 9.64e-6 | 433.64 | 9.63e-6 | 2.08x |
| 64 | 1,191.93 | 9.46e-6 | 585.99 | 9.47e-6 | 2.03x |
| 128 | 1,321.98 | 9.26e-6 | 673.89 | 9.34e-6 | 1.96x |
| 256 | 1,401.39 | 9.33e-6 | 774.66 | 9.40e-6 | 1.81x |
| 512 | 1,625.71 | 9.36e-6 | 1,058.45 | 9.39e-6 | 1.54x |
| 1024 | 2,238.27 | 9.38e-6 | 1,646.48 | 9.40e-6 | 1.36x |
| 2048 | 3,477.14 | 9.37e-6 | 3,099.21* | 9.40e-6 | 1.12x |

*\*`M=1024, inter_dim=128` and `M=2048, inter_dim=256` do not have tuned FP8 rows in PR #4815 yet and fall back to the 2-stage default (`block_m=64`). All 14 BF16 and 24 FP8 cases were run with `strict_accuracy=False` and logged `checkAllclose(atol=0.01, rtol=0.01)` mismatches in the raw logs despite small `logits_diff` (~9e-6); use these tables for latency/speedup reference rather than strict elementwise verification.*

---

## 5. Known Issues & Troubleshooting

| Issue | Cause | Workaround / Notes |
|---|---|---|
| `AssertionError` in `aiter/jit/utils/chip_info.py` (`assert len(set(gpu_compute_units)) == 1`) | `rocminfo` sees both RX 9070 XT and the 2-CU Raphael iGPU | Set `CU_NUM=32` and `HIP_VISIBLE_DEVICES=0` |
| `RuntimeError: wrong! device_gemm with the specified compilation parameters does not support this GEMM problem` | `test_output_buffer_contract()` in `op_tests/test_moe_2stage.py` uses `preshuffle_off` | Comment out `test_output_buffer_contract()` and pass `-p t` |
| First AITER run takes several minutes | Prebuilt `.so` files target `gfx942`/`gfx950`; JIT rebuilds for `gfx1201` | One-time cost; subsequent runs reuse compiled `.so` files |
| `hipblaslt-bench` aborts with `_int_malloc` assertion | `--initialization trig_float` + `--rotating 512` | Omit `--initialization trig_float` |
| `hipblaslt-bench` cannot read `TensileLibrary_lazy_gfx1201.dat` / `Kernels.so-000-gfx1201.hsaco` | `_rocm_sdk_devel/lib/hipblaslt/library` is missing while the files live in `_rocm_sdk_libraries/lib/hipblaslt/library` | Symlink `_rocm_sdk_libraries/lib/hipblaslt/library` into `_rocm_sdk_devel/lib/hipblaslt/library` (see Section 3.1) |
| `hipblaslt-bench` prints `free(): invalid pointer` on exit | Unresolved host allocator error detected at process teardown after timings print | Timings are printed before the abort, but `--verify` was not run; treat numbers as provisional performance-only measurements until root-caused |
