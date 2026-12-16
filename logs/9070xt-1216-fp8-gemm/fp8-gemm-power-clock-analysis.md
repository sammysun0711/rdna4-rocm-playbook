# FP8 GEMM Power, Clock & Thermal Analysis (`gfx1201`)

- **Generated:** 2026-12-16 08:10:05 UTC
- **GPU:** AMD Radeon RX 9070 XT (index `0`, 64 CUs, 2048 FP8 FLOPs/cycle/CU, 389.3 TFLOPS @ 2.97 GHz spec)
- **Command:** `/root/workspace/rdna4-rocm-playbook/scripts/fp8-gemm/build/fp8_gemm_gfx1201 --rotating 512 --cold_iters 80 --min_slots 2`
- **Run Duration:** 94.5s (`amd-smi` interval: 0.5s, 167 samples)
- **Numerical Accuracy:** `Accuracy check (512x512x512, random FP8 + per-tok/ch scales): max_abs_err=0.123688, max_rel_err=0.003784 PASS`

## 1. Per-Shape Peak Throughput vs. Power & Clock Summary

| Shape | Best Kernel | Slots | Mean TFLOPS | Med TFLOPS | p10–p90 (ms) | Mean SCLK | Roof @ SCLK | WMMA Eff. | Mean Power | TFLOPS/W | Peak Hotspot / Mem |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096x4096x4096` | `B-Preshuffle 128x256x128_2x4_gm8` | 8 | **248.50** | 238.34 | `0.560–0.584` | 2289 MHz | 300.0 T | **82.8%** | 318 W | **0.78** | 80°C / 70°C |
| `8192x8192x8192` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **244.57** | 244.29 | `4.286–4.566` | 2262 MHz | 296.4 T | **82.5%** | 316 W | **0.77** | 84°C / 76°C |
| `16384x16384x8192` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **258.32** | 257.97 | `17.022–17.084` | 2252 MHz | 295.2 T | **87.5%** | 316 W | **0.82** | 87°C / 80°C |
| `16384x16384x16384` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **254.28** | 254.38 | `34.404–34.855` | 2293 MHz | 300.6 T | **84.6%** | 316 W | **0.80** | 88°C / 80°C |
| `16384x16384x32768` | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | **234.51** | 233.87 | `74.709–75.673` | 2201 MHz | 288.4 T | **81.3%** | 317 W | **0.74** | 84°C / 84°C |

## 2. All Kernel Benchmark Results

| Shape | Problem Size | Kernel | Slots | Mean (ms) | Mean TFLOPS | Median (ms) | Median TFLOPS | p10–p90 (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 8 | 0.553 | **248.50** | 0.577 | 238.34 | `0.560–0.584` |
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 8 | 0.558 | **246.25** | 0.555 | 247.53 | `0.546–0.577` |
| `4096x4096x4096` | 64 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 8 | 0.575 | **239.15** | 0.580 | 236.98 | `0.576–0.606` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 4.610 | **238.50** | 4.630 | 237.50 | `4.588–4.658` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 4.496 | **244.57** | 4.501 | 244.29 | `4.286–4.566` |
| `8192x8192x8192` | 256 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 4.677 | **235.10** | 4.724 | 232.73 | `4.644–4.793` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 17.777 | **247.40** | 17.840 | 246.52 | `17.759–17.924` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 17.026 | **258.32** | 17.048 | 257.97 | `17.022–17.084` |
| `16384x16384x8192` | 768 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 17.572 | **250.29** | 17.576 | 250.23 | `17.482–17.656` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 39.519 | **222.58** | 39.698 | 221.57 | `39.227–40.433` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 34.592 | **254.28** | 34.578 | 254.38 | `34.404–34.855` |
| `16384x16384x16384` | 1024 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 35.390 | **248.55** | 35.515 | 247.67 | `35.373–35.791` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x128_2x4_gm8` | 2 | 80.058 | **219.74** | 80.076 | 219.69 | `79.551–80.563` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x128_2x4_gn8` | 2 | 75.018 | **234.51** | 75.223 | 233.87 | `74.709–75.673` |
| `16384x16384x32768` | 1536 MiB | `B-Preshuffle 128x256x64_2x4_gn8` | 2 | 76.949 | **228.62** | 76.979 | 228.53 | `76.653–77.292` |

## 3. Synchronized Power, Frequency & Thermal Timeline

| t (s) | Phase / Shape | SCLK | MCLK | Socket Power | `V_gfx` | Edge | Hotspot | Mem Temp | Throttle |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | `IDLE (pre)` | 971 MHz | 772 MHz | 39 W | 641 mV | 44 °C | 46 °C | 64 °C | `THROTTLED` |
| 1.7 | `4096x4096x4096` | 2276 MHz | 1258 MHz | 322 W | 805 mV | 47 °C | 75 °C | 66 °C | `THROTTLED` |
| 3.4 | `4096x4096x4096` | 2306 MHz | 1258 MHz | 316 W | 814 mV | 49 °C | 80 °C | 70 °C | `THROTTLED` |
| 4.0 | `8192x8192x8192` | 2304 MHz | 1258 MHz | 316 W | 814 mV | 50 °C | 79 °C | 70 °C | `THROTTLED` |
| 5.1 | `8192x8192x8192` | 2294 MHz | 1258 MHz | 317 W | 810 mV | 50 °C | 83 °C | 70 °C | `THROTTLED` |
| 6.9 | `8192x8192x8192` | 2278 MHz | 1258 MHz | 316 W | 805 mV | 51 °C | 80 °C | 70 °C | `THROTTLED` |
| 8.6 | `8192x8192x8192` | 2242 MHz | 1258 MHz | 317 W | 792 mV | 52 °C | 82 °C | 74 °C | `THROTTLED` |
| 10.3 | `8192x8192x8192` | 2237 MHz | 1258 MHz | 316 W | 791 mV | 53 °C | 83 °C | 75 °C | `THROTTLED` |
| 12.0 | `8192x8192x8192` | 2236 MHz | 1258 MHz | 317 W | 791 mV | 53 °C | 84 °C | 76 °C | `THROTTLED` |
| 13.7 | `16384x16384x8192` | 2215 MHz | 1258 MHz | 316 W | 785 mV | 54 °C | 85 °C | 76 °C | `THROTTLED` |
| 15.4 | `16384x16384x8192` | 2202 MHz | 1258 MHz | 316 W | 780 mV | 54 °C | 86 °C | 76 °C | `THROTTLED` |
| 17.1 | `16384x16384x8192` | 2202 MHz | 1258 MHz | 316 W | 780 mV | 55 °C | 86 °C | 76 °C | `THROTTLED` |
| 18.9 | `16384x16384x8192` | 2199 MHz | 1258 MHz | 317 W | 780 mV | 55 °C | 86 °C | 78 °C | `THROTTLED` |
| 20.6 | `16384x16384x8192` | 2147 MHz | 1258 MHz | 317 W | 769 mV | 55 °C | 85 °C | 78 °C | `THROTTLED` |
| 22.3 | `16384x16384x8192` | 2146 MHz | 1258 MHz | 316 W | 768 mV | 56 °C | 84 °C | 78 °C | `THROTTLED` |
| 24.0 | `16384x16384x8192` | 2148 MHz | 1258 MHz | 317 W | 768 mV | 55 °C | 86 °C | 78 °C | `THROTTLED` |
| 25.7 | `16384x16384x8192` | 2349 MHz | 1258 MHz | 317 W | 825 mV | 55 °C | 87 °C | 79 °C | `THROTTLED` |
| 27.4 | `16384x16384x8192` | 2348 MHz | 1258 MHz | 317 W | 825 mV | 55 °C | 87 °C | 80 °C | `THROTTLED` |
| 29.1 | `16384x16384x8192` | 2358 MHz | 1258 MHz | 316 W | 828 mV | 55 °C | 86 °C | 80 °C | `THROTTLED` |
| 30.8 | `16384x16384x8192` | 2368 MHz | 1258 MHz | 317 W | 830 mV | 55 °C | 86 °C | 80 °C | `THROTTLED` |
| 32.5 | `16384x16384x8192` | 2364 MHz | 1258 MHz | 316 W | 829 mV | 55 °C | 87 °C | 80 °C | `THROTTLED` |
| 33.1 | `16384x16384x16384` | 2257 MHz | 1258 MHz | 317 W | 798 mV | 55 °C | 88 °C | 78 °C | `THROTTLED` |
| 34.2 | `16384x16384x16384` | 2232 MHz | 1258 MHz | 317 W | 790 mV | 55 °C | 87 °C | 78 °C | `THROTTLED` |
| 35.9 | `16384x16384x16384` | 2224 MHz | 1258 MHz | 317 W | 787 mV | 55 °C | 87 °C | 78 °C | `THROTTLED` |
| 37.7 | `16384x16384x16384` | 2226 MHz | 1258 MHz | 316 W | 788 mV | 55 °C | 86 °C | 78 °C | `THROTTLED` |
| 39.4 | `16384x16384x16384` | 2225 MHz | 1258 MHz | 316 W | 788 mV | 54 °C | 87 °C | 78 °C | `THROTTLED` |
| 41.1 | `16384x16384x16384` | 2155 MHz | 1258 MHz | 317 W | 770 mV | 54 °C | 85 °C | 78 °C | `THROTTLED` |
| 42.8 | `16384x16384x16384` | 2160 MHz | 1258 MHz | 316 W | 772 mV | 54 °C | 86 °C | 78 °C | `THROTTLED` |
| 44.5 | `16384x16384x16384` | 2165 MHz | 1258 MHz | 317 W | 773 mV | 54 °C | 85 °C | 78 °C | `THROTTLED` |
| 46.2 | `16384x16384x16384` | 2169 MHz | 1258 MHz | 316 W | 774 mV | 54 °C | 85 °C | 78 °C | `THROTTLED` |
| 47.9 | `16384x16384x16384` | 2375 MHz | 1258 MHz | 317 W | 831 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 49.6 | `16384x16384x16384` | 2380 MHz | 1258 MHz | 316 W | 833 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 51.3 | `16384x16384x16384` | 2375 MHz | 1258 MHz | 316 W | 832 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 53.0 | `16384x16384x16384` | 2370 MHz | 1258 MHz | 316 W | 830 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 54.7 | `16384x16384x16384` | 2374 MHz | 1258 MHz | 317 W | 831 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 56.4 | `16384x16384x16384` | 2363 MHz | 1258 MHz | 316 W | 829 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 58.1 | `16384x16384x16384` | 2371 MHz | 1258 MHz | 316 W | 831 mV | 54 °C | 84 °C | 80 °C | `THROTTLED` |
| 59.8 | `16384x16384x16384` | 2366 MHz | 1258 MHz | 317 W | 830 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 61.6 | `16384x16384x16384` | 2366 MHz | 1258 MHz | 317 W | 830 mV | 54 °C | 86 °C | 80 °C | `THROTTLED` |
| 63.3 | `16384x16384x32768` | 2244 MHz | 1258 MHz | 317 W | 797 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 65.0 | `16384x16384x32768` | 2208 MHz | 1258 MHz | 317 W | 787 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 66.7 | `16384x16384x32768` | 2204 MHz | 1258 MHz | 316 W | 787 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 68.3 | `16384x16384x32768` | 2212 MHz | 1258 MHz | 317 W | 788 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 70.0 | `16384x16384x32768` | 2211 MHz | 1258 MHz | 316 W | 787 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 71.8 | `16384x16384x32768` | 2210 MHz | 1258 MHz | 316 W | 787 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 73.5 | `16384x16384x32768` | 2212 MHz | 1258 MHz | 317 W | 787 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 75.2 | `16384x16384x32768` | 2214 MHz | 1258 MHz | 317 W | 788 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 76.9 | `16384x16384x32768` | 2214 MHz | 1258 MHz | 316 W | 788 mV | 54 °C | 84 °C | 82 °C | `THROTTLED` |
| 78.6 | `16384x16384x32768` | 2190 MHz | 1258 MHz | 316 W | 781 mV | 54 °C | 79 °C | 82 °C | `THROTTLED` |
| 80.3 | `16384x16384x32768` | 2188 MHz | 1258 MHz | 316 W | 782 mV | 54 °C | 81 °C | 82 °C | `THROTTLED` |
| 82.0 | `16384x16384x32768` | 2187 MHz | 1258 MHz | 316 W | 781 mV | 54 °C | 83 °C | 82 °C | `THROTTLED` |
| 83.7 | `16384x16384x32768` | 2188 MHz | 1258 MHz | 317 W | 781 mV | 54 °C | 84 °C | 84 °C | `THROTTLED` |
| 85.4 | `16384x16384x32768` | 2188 MHz | 1258 MHz | 316 W | 782 mV | 54 °C | 79 °C | 82 °C | `THROTTLED` |
| 87.1 | `16384x16384x32768` | 2190 MHz | 1258 MHz | 316 W | 782 mV | 54 °C | 83 °C | 83 °C | `THROTTLED` |
| 88.8 | `16384x16384x32768` | 2189 MHz | 1258 MHz | 317 W | 782 mV | 54 °C | 84 °C | 84 °C | `THROTTLED` |
| 90.5 | `16384x16384x32768` | 2186 MHz | 1258 MHz | 317 W | 781 mV | 55 °C | 84 °C | 84 °C | `THROTTLED` |
| 92.2 | `16384x16384x32768` | 2187 MHz | 1258 MHz | 316 W | 781 mV | 55 °C | 84 °C | 84 °C | `THROTTLED` |
| 93.4 | `IDLE (post)` | 1931 MHz | 96 MHz | 243 W | 752 mV | 55 °C | 79 °C | 84 °C | `THROTTLED` |
| 94.0 | `IDLE (post)` | 13 MHz | 96 MHz | 17 W | 165 mV | 52 °C | 58 °C | 81 °C | `UNTHROTTLED` |
| 94.5 | `IDLE (post)` | 12 MHz | 96 MHz | 17 W | 160 mV | 51 °C | 55 °C | 78 °C | `UNTHROTTLED` |

## 4. Key Telemetry Takeaways

- **Power Cap Saturation:** Active socket power ranged **283–322 W** (median **316 W**), confirming the workload is strictly TBP power-limited rather than thermally throttled.
- **Sustained Clocks & Voltage:** Active SCLK ranged **2145–2479 MHz** (median **2215 MHz**) at `V_gfx` **768–861 mV**.
- **Thermal Envelope:** Peak Hotspot reached **88 °C** and Peak Memory reached **84 °C**.
