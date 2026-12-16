# FP8 GEMM Power, Clock & Thermal Analysis (`gfx1201`)

- **Generated:** 2026-12-16 10:50:32 UTC
- **GPU:** AMD Radeon RX 9070 XT (index `0`, 64 CUs, 2048 FP8 FLOPs/cycle/CU, 389.3 TFLOPS @ 2.97 GHz spec)
- **Command:** `/root/workspace/rdna4-rocm-playbook/scripts/fp8-gemm/build/fp8_gemm_gfx1201 --rotating 512 --cold_iters 80 --min_slots 2`
- **Run Duration:** 95.1s (`amd-smi` interval: 0.5s, 168 samples)
- **Numerical Accuracy:** `Accuracy check (512x512x512, random FP8 + per-tok/ch scales): max_abs_err=0.123688, max_rel_err=0.003784, non_finite=0 PASS`

## 1. Per-Shape Peak Throughput vs. Power & Clock Summary

| Shape | Best Kernel | Slots | Mean TFLOPS | Med TFLOPS | p10–p90 (ms) | Mean SCLK | Roof @ SCLK | WMMA Eff. | Mean Power | TFLOPS/W | Peak Hotspot / Mem |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096x4096x4096` | `B-Preshuffle 128x256x128_2x4_gn8` | 8 | **255.00** | 253.34 | `0.541–0.545` | 2285 MHz | 299.5 T | **85.1%** | 324 W | **0.79** | 62°C / 56°C |
| `8192x8192x8192` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **249.02** | 249.45 | `4.377–4.447` | 2300 MHz | 301.5 T | **82.6%** | 316 W | **0.79** | 70°C / 60°C |
| `16384x16384x8192` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **258.46** | 258.73 | `16.951–17.059` | 2219 MHz | 290.8 T | **88.9%** | 316 W | **0.82** | 77°C / 66°C |
| `16384x16384x16384` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **254.37** | 253.86 | `34.514–34.760` | 2235 MHz | 292.9 T | **86.8%** | 317 W | **0.80** | 83°C / 72°C |
| `16384x16384x32768` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **236.78** | 235.77 | `74.367–74.891` | 2218 MHz | 290.8 T | **81.4%** | 316 W | **0.75** | 83°C / 80°C |

## 2. All Kernel Benchmark Results

| Shape | Problem Size | Kernel | Slots | Mean (ms) | Mean TFLOPS | Median (ms) | Median TFLOPS | p10–p90 (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 8 | 0.546 | **251.65** | 0.555 | 247.50 | `0.554–0.558` |
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 8 | 0.539 | **255.00** | 0.543 | 253.34 | `0.541–0.545` |
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 8 | 0.554 | **248.15** | 0.560 | 245.45 | `0.557–0.563` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 4.564 | **240.91** | 4.570 | 240.57 | `4.518–4.608` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 4.415 | **249.02** | 4.408 | 249.45 | `4.377–4.447` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 4.507 | **243.97** | 4.524 | 243.01 | `4.488–4.565` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 17.694 | **248.57** | 17.643 | 249.28 | `17.514–17.817` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 17.016 | **258.46** | 16.999 | 258.73 | `16.951–17.059` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 17.418 | **252.49** | 17.467 | 251.79 | `17.425–17.512` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 39.603 | **222.11** | 39.689 | 221.63 | `39.086–40.381` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 34.581 | **254.37** | 34.650 | 253.86 | `34.514–34.760` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 35.644 | **246.77** | 35.713 | 246.30 | `35.606–35.840` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 79.537 | **221.18** | 79.269 | 221.93 | `78.894–79.705` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 74.299 | **236.78** | 74.617 | 235.77 | `74.367–74.891` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 76.611 | **229.63** | 76.600 | 229.66 | `76.364–76.920` |

## 3. Synchronized Power, Frequency & Thermal Timeline

| t (s) | Phase / Shape | SCLK | MCLK | Socket Power | `V_gfx` | Edge | Hotspot | Mem Temp | Throttle |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | `IDLE (pre)` | 997 MHz | 772 MHz | 34 W | 644 mV | 31 °C | 32 °C | 54 °C | `THROTTLED` |
| 1.1 | `4096x4096x4096` | 820 MHz | 1258 MHz | 104 W | 382 mV | 31 °C | 61 °C | 54 °C | `THROTTLED` |
| 1.7 | `4096x4096x4096` | 2285 MHz | 1258 MHz | 324 W | 811 mV | 35 °C | 62 °C | 56 °C | `THROTTLED` |
| 3.4 | `8192x8192x8192` | 2320 MHz | 1258 MHz | 316 W | 822 mV | 37 °C | 66 °C | 58 °C | `THROTTLED` |
| 5.1 | `8192x8192x8192` | 2298 MHz | 1258 MHz | 316 W | 813 mV | 38 °C | 70 °C | 58 °C | `THROTTLED` |
| 6.8 | `8192x8192x8192` | 2252 MHz | 1258 MHz | 317 W | 802 mV | 39 °C | 69 °C | 60 °C | `THROTTLED` |
| 8.6 | `16384x16384x8192` | 2320 MHz | 1258 MHz | 315 W | 821 mV | 40 °C | 72 °C | 62 °C | `THROTTLED` |
| 10.3 | `16384x16384x8192` | 2268 MHz | 1258 MHz | 317 W | 804 mV | 41 °C | 73 °C | 64 °C | `THROTTLED` |
| 12.0 | `16384x16384x8192` | 2258 MHz | 1258 MHz | 317 W | 800 mV | 42 °C | 74 °C | 66 °C | `THROTTLED` |
| 13.7 | `16384x16384x8192` | 2254 MHz | 1258 MHz | 316 W | 798 mV | 43 °C | 74 °C | 66 °C | `THROTTLED` |
| 15.4 | `16384x16384x8192` | 2219 MHz | 1258 MHz | 316 W | 786 mV | 44 °C | 75 °C | 66 °C | `THROTTLED` |
| 17.1 | `16384x16384x8192` | 2219 MHz | 1258 MHz | 316 W | 787 mV | 44 °C | 77 °C | 66 °C | `THROTTLED` |
| 18.9 | `16384x16384x8192` | 2216 MHz | 1258 MHz | 317 W | 785 mV | 45 °C | 77 °C | 66 °C | `THROTTLED` |
| 20.6 | `16384x16384x8192` | 2163 MHz | 1258 MHz | 317 W | 776 mV | 46 °C | 77 °C | 68 °C | `THROTTLED` |
| 22.3 | `16384x16384x8192` | 2163 MHz | 1258 MHz | 317 W | 775 mV | 46 °C | 77 °C | 68 °C | `THROTTLED` |
| 24.0 | `16384x16384x8192` | 2160 MHz | 1258 MHz | 317 W | 776 mV | 47 °C | 78 °C | 70 °C | `THROTTLED` |
| 25.7 | `16384x16384x16384` | 2456 MHz | 1258 MHz | 304 W | 860 mV | 47 °C | 78 °C | 70 °C | `THROTTLED` |
| 27.4 | `16384x16384x16384` | 2396 MHz | 1258 MHz | 316 W | 839 mV | 48 °C | 80 °C | 72 °C | `THROTTLED` |
| 29.1 | `16384x16384x16384` | 2393 MHz | 1258 MHz | 317 W | 837 mV | 48 °C | 81 °C | 72 °C | `THROTTLED` |
| 30.8 | `16384x16384x16384` | 2388 MHz | 1258 MHz | 316 W | 837 mV | 49 °C | 81 °C | 72 °C | `THROTTLED` |
| 32.6 | `16384x16384x16384` | 2393 MHz | 1258 MHz | 316 W | 837 mV | 49 °C | 81 °C | 74 °C | `THROTTLED` |
| 34.3 | `16384x16384x16384` | 2236 MHz | 1258 MHz | 317 W | 791 mV | 50 °C | 83 °C | 72 °C | `THROTTLED` |
| 36.0 | `16384x16384x16384` | 2232 MHz | 1258 MHz | 316 W | 791 mV | 50 °C | 81 °C | 72 °C | `THROTTLED` |
| 37.7 | `16384x16384x16384` | 2233 MHz | 1258 MHz | 317 W | 791 mV | 50 °C | 83 °C | 72 °C | `THROTTLED` |
| 39.4 | `16384x16384x16384` | 2236 MHz | 1258 MHz | 316 W | 792 mV | 50 °C | 81 °C | 72 °C | `THROTTLED` |
| 41.1 | `16384x16384x16384` | 2182 MHz | 1258 MHz | 316 W | 779 mV | 50 °C | 81 °C | 72 °C | `THROTTLED` |
| 42.8 | `16384x16384x16384` | 2185 MHz | 1258 MHz | 316 W | 780 mV | 50 °C | 82 °C | 72 °C | `THROTTLED` |
| 44.5 | `16384x16384x16384` | 2187 MHz | 1258 MHz | 317 W | 781 mV | 51 °C | 82 °C | 74 °C | `THROTTLED` |
| 46.2 | `16384x16384x16384` | 2190 MHz | 1258 MHz | 317 W | 781 mV | 51 °C | 82 °C | 74 °C | `THROTTLED` |
| 47.4 | `16384x16384x32768` | 2222 MHz | 1258 MHz | 307 W | 793 mV | 51 °C | 81 °C | 74 °C | `THROTTLED` |
| 47.9 | `16384x16384x32768` | 2590 MHz | 1258 MHz | 296 W | 896 mV | 51 °C | 83 °C | 76 °C | `THROTTLED` |
| 49.7 | `16384x16384x32768` | 2393 MHz | 1258 MHz | 317 W | 836 mV | 51 °C | 83 °C | 76 °C | `THROTTLED` |
| 51.3 | `16384x16384x32768` | 2387 MHz | 1258 MHz | 316 W | 835 mV | 51 °C | 83 °C | 76 °C | `THROTTLED` |
| 53.0 | `16384x16384x32768` | 2377 MHz | 1258 MHz | 316 W | 833 mV | 51 °C | 83 °C | 76 °C | `THROTTLED` |
| 54.7 | `16384x16384x32768` | 2376 MHz | 1258 MHz | 316 W | 832 mV | 51 °C | 83 °C | 76 °C | `THROTTLED` |
| 56.4 | `16384x16384x32768` | 2371 MHz | 1258 MHz | 317 W | 831 mV | 51 °C | 84 °C | 76 °C | `THROTTLED` |
| 58.1 | `16384x16384x32768` | 2374 MHz | 1258 MHz | 317 W | 832 mV | 52 °C | 83 °C | 76 °C | `THROTTLED` |
| 59.9 | `16384x16384x32768` | 2362 MHz | 1258 MHz | 317 W | 829 mV | 52 °C | 84 °C | 76 °C | `THROTTLED` |
| 61.6 | `16384x16384x32768` | 2371 MHz | 1258 MHz | 316 W | 831 mV | 52 °C | 84 °C | 76 °C | `THROTTLED` |
| 63.3 | `16384x16384x32768` | 2369 MHz | 1258 MHz | 317 W | 829 mV | 52 °C | 84 °C | 76 °C | `THROTTLED` |
| 65.0 | `16384x16384x32768` | 2220 MHz | 1258 MHz | 317 W | 788 mV | 52 °C | 83 °C | 78 °C | `THROTTLED` |
| 66.7 | `16384x16384x32768` | 2219 MHz | 1258 MHz | 317 W | 789 mV | 52 °C | 83 °C | 78 °C | `THROTTLED` |
| 68.4 | `16384x16384x32768` | 2221 MHz | 1258 MHz | 316 W | 789 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 70.1 | `16384x16384x32768` | 2218 MHz | 1258 MHz | 316 W | 789 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 71.8 | `16384x16384x32768` | 2219 MHz | 1258 MHz | 316 W | 789 mV | 53 °C | 83 °C | 80 °C | `THROTTLED` |
| 73.5 | `16384x16384x32768` | 2218 MHz | 1258 MHz | 317 W | 789 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 75.2 | `16384x16384x32768` | 2221 MHz | 1258 MHz | 317 W | 789 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 76.9 | `16384x16384x32768` | 2219 MHz | 1258 MHz | 317 W | 789 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 78.6 | `16384x16384x32768` | 2207 MHz | 1258 MHz | 317 W | 787 mV | 52 °C | 83 °C | 80 °C | `THROTTLED` |
| 80.4 | `16384x16384x32768` | 2192 MHz | 1258 MHz | 317 W | 783 mV | 52 °C | 82 °C | 80 °C | `THROTTLED` |
| 82.0 | `16384x16384x32768` | 2195 MHz | 1258 MHz | 317 W | 784 mV | 52 °C | 82 °C | 80 °C | `THROTTLED` |
| 83.7 | `16384x16384x32768` | 2193 MHz | 1258 MHz | 317 W | 783 mV | 53 °C | 82 °C | 80 °C | `THROTTLED` |
| 85.4 | `16384x16384x32768` | 2197 MHz | 1258 MHz | 316 W | 784 mV | 53 °C | 80 °C | 80 °C | `THROTTLED` |
| 87.1 | `16384x16384x32768` | 2194 MHz | 1258 MHz | 316 W | 784 mV | 53 °C | 84 °C | 80 °C | `THROTTLED` |
| 88.9 | `16384x16384x32768` | 2193 MHz | 1258 MHz | 317 W | 783 mV | 53 °C | 83 °C | 80 °C | `THROTTLED` |
| 90.6 | `16384x16384x32768` | 2193 MHz | 1258 MHz | 316 W | 784 mV | 53 °C | 83 °C | 80 °C | `THROTTLED` |
| 92.3 | `16384x16384x32768` | 2192 MHz | 1258 MHz | 317 W | 783 mV | 53 °C | 83 °C | 82 °C | `THROTTLED` |
| 94.0 | `IDLE (post)` | 831 MHz | 96 MHz | 84 W | 408 mV | 51 °C | 56 °C | 78 °C | `THROTTLED` |
| 95.1 | `IDLE (post)` | 9 MHz | 96 MHz | 17 W | 161 mV | 49 °C | 52 °C | 76 °C | `UNTHROTTLED` |

## 4. Key Telemetry Takeaways

- **Observed Socket Power:** Active samples ranged **104–324 W** (median **316 W**); `amd-smi` throttle status reported `THROTTLED`.
- **Sustained Clocks & Voltage:** Active SCLK ranged **820–2590 MHz** (median **2221 MHz**) at `V_gfx` **382–896 mV**.
- **Thermal Envelope:** Peak Hotspot reached **84 °C** and Peak Memory reached **82 °C**.
