# `gfx1201` Post-Dispatch Stall (`≥ 1.05 ms`) Reproducers & `amdgpu` Patch

Standalone HIP and raw-HSA AQL reproducers for diagnosing and mitigating the `~260–285 µs` per-queue post-dispatch idle stall after kernels `≥ 1.05 ms` on AMD Radeon RX 9070 XT (`gfx1201` / RDNA4, [`ROCm/rocm-systems#13775`](https://github.com/ROCm/rocm-systems/issues/13775)), plus a host-kernel `amdgpu` patch exposing `amdgpu.mes_gang_quantum_us`.

## Files

| File | Purpose | Typical RX 9070 XT Result |
|---|---|---|
| `stall_repro.hip` | Minimal pure-HIP `wall_clock64()` `LPPP` reproducer (`L = 900 µs` vs. `1500 µs`); works apples-to-apples on `gfx1201` and `gfx942` (MI300X/MI308X) | **RX 9070 XT (`gfx1201`):** `3.8 µs` (`900 µs`) → **`265.6 µs`** (`1500 µs`, `STALL_PRESENT`) · **MI308X (`gfx942`):** **`0.0 µs`** (`OK`) |
| `gap_diag.hip` | `LLLL` duration sweep + `LPPP` + **2 independent non-blocking streams** (`S0`: `2000 µs` vs. `S1`: `500 µs`) | `S1` `gap_p50 = 2.2 µs`, **`gap_max = 2.4 µs`** (proves stall is per-queue, not GPU-wide) |
| `gap_raw_aql.hip` | 1-block HIP Eager vs. HIP Graph vs. High-Priority NonBlocking Stream + env-knob isolation | `P+2 gap = 264.8 – 268.4 µs` across all modes and env knobs |
| `gap_cumulative.hip` | Cumulative (`600 + 600 µs`) vs. per-dispatch `1.05 ms` timer check + `1500 + 500 µs` window absorption | `600 + 600 µs`: **`0/31`** stalls (`11.8 µs`); `1500 + 500 µs`: **`3.1 µs`** (absorbed) |
| `raw_kernels.hip` + `gap_hsa_direct.cpp` | Raw HSA AQL direct ring packets (zero HIP/CLR, single doorbell): `bar=0/1`, `fence=NONE/SYS`, `sig=0/1` | `bar=1, sig=0`: **`264.4 µs`** on `P+2`; `bar=1, sig=1`: **`281.7 µs`** on `P+1` (explains `rocprofv3` shift) |
| `test_hsa_prio.cpp` | Raw HSA AQL queue priority sweep (`HSA_AMD_QUEUE_PRIORITY_LOW` / `NORMAL` / `HIGH`) | `263.8 / 266.2 / 268.4 µs` (priority does not bypass the ~1 ms stall threshold) |
| `raw_bar_kernels.hip` + `test_bar_and.cpp` | Strictly sequential `L = 1500 µs → P+1 → P+2 → P+3` with `bar=0` + in-kernel atomic flag ordering | **`3.3 – 3.8 µs`** (`-99%` stall eliminated) |
| `gemm_gap_check.hip` | `8192³` FP8 GEMM (`per-iter-sync` vs. `back-to-back` vs. `b2b+per-ev` vs. `2-stream-pp`), unprofiled & `rocprofv3` | `per-iter-sync = 4.130 ms` vs. `b2b = 4.387 ms` (`+257 µs`); `rocprofv3`: `kernel_dur = 4,088–4,153 µs`, `gap = 282–310 µs` |
| `gemm_aql_bar0.hip` | `8192³` FP8 GEMM raw HSA AQL matrix: `fence=NONE/AGENT/SYSTEM` & `sig=0/1` | **`fence=NONE, sig=0`: `4.143 ms` (`265.4 T`, `+0.8%` vs. `per-iter-sync`)**; `AGENT/SYSTEM/sig=1`: `+283–331 µs` |
| `gemm_sub1ms_mitigation.hip` | Sub-1 ms M-chunking mitigation on `8192³` FP8 GEMM (`1×` vs. `4×` vs. `8×`, amortized batch time / chunks) | `8× 1024×8192×8192` (`0.557 ms/chunk` amortized): **`4.459 ms` (`246.6 T`)** vs. `4×` (`1.244 ms/chunk` amortized): `4.974 ms` (`-515 µs`) |
| `fork_join_bench.hip` | Standalone `fork+join` microbenchmark + 2-stream `8192³` FP8 GEMM fork/join granularity (`100` / `10` / `2` GEMMs) | Empty `fork+join = 54.4 µs`; 2-stream `8192³`: **`4.262–4.287 ms` (`256.5–258.0 T`, `63–72%` stall recovered)** |
| `amdgpu-mes-gang-quantum.patch` | Host `amdgpu` kernel patch exposing `amdgpu.mes_gang_quantum_us` and `amdgpu.mes_process_quantum_us` | Boot with `amdgpu.mes_gang_quantum_us=100000 amdgpu.mes_process_quantum_us=100000` on host |

> **Note (`LPPP` vs. `LLLL`):** `stall_repro.hip` / `gap_hsa_direct.cpp` use **`LPPP`** (1 Long + 3 tiny Probe kernels) to expose the `~265 µs` stall cleanly on a single queue. For **`LLLL`** (back-to-back `≥ 1.05 ms` kernels), use `gemm_gap_check.hip` / `gemm_aql_bar0.hip` (real HIP/PyTorch `LLLL` pays `+232–293 µs` on every `L → L` due to `fence = AGENT/SYSTEM` or `sig = 1`, whereas raw HSA `fence=NONE, sig=0` overlaps it) and `gap_cumulative.hip` (pure-ALU `spin1` `LLLL` overlap).

## Quick Start

```bash
cd scripts/dispatch-stall
mkdir -p build
ROCM_PATH=${ROCM_PATH:-/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel}

# 1. Minimal HIP reproducer (gfx1201: RX 9070 XT / R9700; gfx942: MI300X / MI308X)
"$ROCM_PATH/bin/hipcc" -O3 --offload-arch=gfx1201 stall_repro.hip -o build/stall_repro
HIP_VISIBLE_DEVICES=0 ./build/stall_repro

# 1b. Capture Perfetto trace (.pftrace) with rocprofv3 (open build/pftrace/*.pftrace in https://ui.perfetto.dev)
# Note: attaching rocprofv3 adds per-packet completion_signal, shifting the ~265-280 us stall from P+2 to P+1
HIP_VISIBLE_DEVICES=0 "$ROCM_PATH/bin/rocprofv3" --kernel-trace --hip-trace \
  -d build/pftrace -o stall_repro --output-format pftrace -- ./build/stall_repro

# 2. Multi-stream, HIP Eager/Graph/HighPrio, and cumulative vs. per-dispatch isolation
for f in gap_diag gap_raw_aql gap_cumulative; do
  "$ROCM_PATH/bin/hipcc" -O3 --offload-arch=gfx1201 "${f}.hip" -o "build/${f}"
done
HIP_VISIBLE_DEVICES=0 ./build/gap_diag
HIP_VISIBLE_DEVICES=0 ./build/gap_raw_aql
HIP_VISIBLE_DEVICES=0 ./build/gap_cumulative

# 3. Raw HSA AQL direct ring-packet isolation (gap_hsa_direct & test_hsa_prio)
"$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx1201 -O3 raw_kernels.hip -o build/raw_kernels.hsaco
"$ROCM_PATH/lib/llvm/bin/clang-offload-bundler" --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx1201 \
  --input=build/raw_kernels.hsaco --output=build/raw_kernels.elf --unbundle
for f in gap_hsa_direct test_hsa_prio; do
  g++ -O2 "${f}.cpp" -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
    -lhsa-runtime64 -Wl,-rpath,"$ROCM_PATH/lib" -o "build/${f}"
done
HIP_VISIBLE_DEVICES=0 ./build/gap_hsa_direct build/raw_kernels.elf
HIP_VISIBLE_DEVICES=0 ./build/test_hsa_prio build/raw_kernels.elf

# 4. bar=0 + in-kernel atomic flag ordering (strictly sequential L=1500us -> P1 -> P2 -> P3)
"$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx1201 -O3 raw_bar_kernels.hip -o build/raw_bar_kernels.hsaco
"$ROCM_PATH/lib/llvm/bin/clang-offload-bundler" --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx1201 \
  --input=build/raw_bar_kernels.hsaco --output=build/raw_bar_kernels.elf --unbundle
g++ -O2 test_bar_and.cpp -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
  -lhsa-runtime64 -Wl,-rpath,"$ROCM_PATH/lib" -o build/test_bar_and
HIP_VISIBLE_DEVICES=0 ./build/test_bar_and build/raw_bar_kernels.elf

# 5. 8192^3 FP8 GEMM raw HSA AQL fence/signal matrix (gemm_aql_bar0)
"$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx1201 -O3 ../fp8-gemm/fp8_gemm_gfx1201.hip -o build/fp8_gemm.hsaco
"$ROCM_PATH/lib/llvm/bin/clang-offload-bundler" --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx1201 \
  --input=build/fp8_gemm.hsaco --output=build/fp8_gemm.elf --unbundle
"$ROCM_PATH/bin/hipcc" -O3 --offload-arch=gfx1201 gemm_aql_bar0.hip \
  -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" -lhsa-runtime64 -Wl,-rpath,"$ROCM_PATH/lib" \
  -o build/gemm_aql_bar0
HIP_VISIBLE_DEVICES=0 ./build/gemm_aql_bar0 build/fp8_gemm.elf

# 6. 8192^3 FP8 GEMM unprofiled/rocprofv3 check, sub-1 ms M-chunking, and 2-stream fork/join
for f in gemm_gap_check gemm_sub1ms_mitigation fork_join_bench; do
  "$ROCM_PATH/bin/hipcc" -O3 --offload-arch=gfx1201 "${f}.hip" -o "build/${f}"
done
HIP_VISIBLE_DEVICES=0 ./build/gemm_gap_check
HIP_VISIBLE_DEVICES=0 ./build/gemm_sub1ms_mitigation
HIP_VISIBLE_DEVICES=0 ./build/fork_join_bench
```

For full root-cause analysis, `ROCm/amdgpu` source-of-truth links (`gfx1201` & `gfx1250`), host patch verification protocol, and userspace workarounds, see [`docs/kernel-dispatch-stall-gfx1201-investigation-1222.md`](../../docs/kernel-dispatch-stall-gfx1201-investigation-1222.md).

Archived raw logs (1-to-1 with Quick Start `# 1`–`# 6`) and summary diagram under [`logs/9070xt-1222-dispatch-stall/`](../../logs/9070xt-1222-dispatch-stall/):
- [`0_fp8_gemm_and_rocprofv3_rca.log`](../../logs/9070xt-1222-dispatch-stall/0_fp8_gemm_and_rocprofv3_rca.log) — Baseline FlyDSL & HIP `per-iter-sync` vs. `back-to-back` (`cold=80, iters=200/1000`) + `amd-smi` + `rocprofv3` `x.mul_` trace
- [`1_stall_repro_gfx1201_vs_gfx942.log`](../../logs/9070xt-1222-dispatch-stall/1_stall_repro_gfx1201_vs_gfx942.log) — Quick Start `# 1` (`stall_repro.hip` on RX 9070 XT Docker, RX 9070 XT bare metal, and MI308X `gfx942`)
- [`2_hip_multistream_and_cumulative.log`](../../logs/9070xt-1222-dispatch-stall/2_hip_multistream_and_cumulative.log) — Quick Start `# 2` (`amdgpu` params + `gap_diag` + `gap_raw_aql` + `gap_cumulative`)
- [`3_hsa_aql_direct_and_priority.log`](../../logs/9070xt-1222-dispatch-stall/3_hsa_aql_direct_and_priority.log) — Quick Start `# 3` (`gap_hsa_direct` + `test_hsa_prio`)
- [`4_hsa_aql_bar0_atomic.log`](../../logs/9070xt-1222-dispatch-stall/4_hsa_aql_bar0_atomic.log) — Quick Start `# 4` (`test_bar_and`, `bar=0` + in-kernel atomic flag ordering)
- [`5_gemm_8192_aql_fence_matrix.log`](../../logs/9070xt-1222-dispatch-stall/5_gemm_8192_aql_fence_matrix.log) — Quick Start `# 5` (`gemm_aql_bar0`, `8192³` `fence=NONE/AGENT/SYSTEM` & `sig=0/1`)
- [`6_gemm_8192_mitigations_and_trace.log`](../../logs/9070xt-1222-dispatch-stall/6_gemm_8192_mitigations_and_trace.log) — Quick Start `# 6` (`gemm_gap_check` unprofiled/`rocprofv3` + `gemm_sub1ms_mitigation` + `fork_join_bench`)
- [`gfx1201-dispatch-stall-summary.svg`](../../logs/9070xt-1222-dispatch-stall/gfx1201-dispatch-stall-summary.svg) — 4-panel visual summary diagram
- [`stall_repro_results_gfx1201.pftrace`](../../logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace) — Quick Start `# 1b` Perfetto trace (73 KB; [Open in Perfetto UI](https://ui.perfetto.dev/#!/?url=https://sammysun0711.github.io/rdna4-rocm-playbook/logs/9070xt-1222-dispatch-stall/stall_repro_results_gfx1201.pftrace))
