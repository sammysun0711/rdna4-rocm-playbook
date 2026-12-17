// Standalone H2D, D2H, Bidirectional PCIe & GPU Internal D2D Memory Bandwidth Benchmark (gfx1201 / RDNA4)
//
// Measures:
//   1. H2D (Pinned hipHostMalloc & Pageable malloc) via hipMemcpyAsync
//   2. D2H (Pinned hipHostMalloc & Pageable malloc) via hipMemcpyAsync
//   3. Bidirectional Concurrent H2D + D2H (dual-stream full-duplex PCIe Gen5 x16)
//   4. GPU Internal D2D via hipMemcpyDtoDAsync (SDMA copy engine)
//   5. GPU Internal D2D via Vectorized uint4 Shader Copy Kernel (L3 Infinity Cache vs GDDR6 DRAM)
//
// All bandwidths reported in decimal GB/s (1e9 bytes/s) AND GiB/s (2^30 bytes/s).
// For D2D copies, effective bandwidth counts BOTH read + write (2 * size / time), matching STREAM / TransferBench.
//
// Compile:
//   hipcc -O3 --offload-arch=gfx1201 hip_mem_bandwidth_bench.hip -o build/hip_mem_bandwidth_bench
// Run:
//   HIP_VISIBLE_DEVICES=0 ./build/hip_mem_bandwidth_bench

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_HIP(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", err, hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

__global__ void vec4_copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n_vec4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

struct Stats {
    double mean_ms;
    double med_ms;
    double p10_ms;
    double p90_ms;
};

template <typename Fn>
Stats measure_op(Fn&& fn, hipStream_t stream, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<hipEvent_t> ev(iters + 1);
    for (int i = 0; i <= iters; ++i) CHECK_HIP(hipEventCreate(&ev[i]));

    CHECK_HIP(hipEventRecord(ev[0], stream));
    for (int i = 0; i < iters; ++i) {
        fn();
        CHECK_HIP(hipEventRecord(ev[i + 1], stream));
    }
    CHECK_HIP(hipEventSynchronize(ev[iters]));

    std::vector<float> ms(iters);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        CHECK_HIP(hipEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
        sum += ms[i];
    }
    for (int i = 0; i <= iters; ++i) CHECK_HIP(hipEventDestroy(ev[i]));

    std::sort(ms.begin(), ms.end());
    return {
        sum / iters,
        ms[iters / 2],
        ms[iters / 10],
        ms[(iters * 9) / 10],
    };
}

double to_gbps(size_t bytes, double ms) {
    return (double)bytes / (ms * 1e-3) / 1e9;
}

int main(int argc, char** argv) {
    int warmup = 10;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }
    if (warmup < 0 || iters <= 0) {
        fprintf(stderr, "Invalid arguments: --warmup must be >= 0 (got %d) and --iters must be > 0 (got %d)\n",
                warmup, iters);
        return 1;
    }

    int dev = 0;
    CHECK_HIP(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, dev));
    printf("Device %d: %s (%s) | VRAM: %.2f GiB | CUs: %d | MemClk: %d MHz | BusWidth: %d-bit\n",
           dev, prop.name, prop.gcnArchName, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.multiProcessorCount, prop.memoryClockRate / 1000, prop.memoryBusWidth);
    printf("Warmup: %d | Timed iters: %d | Bandwidth units: GB/s (1e9 B/s)\n\n", warmup, iters);
    fflush(stdout);

    const size_t sizes_mb[] = {1, 4, 16, 32, 64, 128, 256, 512, 1024};
    const size_t max_bytes = 1024ULL * 1024ULL * 1024ULL;

    void *d_a = nullptr, *d_b = nullptr;
    void *h_pin_a = nullptr, *h_pin_b = nullptr;
    void *h_page = nullptr;

    CHECK_HIP(hipMalloc(&d_a, max_bytes));
    CHECK_HIP(hipMalloc(&d_b, max_bytes));
    CHECK_HIP(hipHostMalloc(&h_pin_a, max_bytes, hipHostMallocDefault));
    CHECK_HIP(hipHostMalloc(&h_pin_b, max_bytes, hipHostMallocDefault));
    h_page = malloc(max_bytes);
    if (!h_page) { fprintf(stderr, "malloc failed\n"); return 1; }

    memset(h_pin_a, 0x5A, max_bytes);
    memset(h_pin_b, 0xA5, max_bytes);
    memset(h_page, 0x3C, max_bytes);
    CHECK_HIP(hipMemset(d_a, 0x11, max_bytes));
    CHECK_HIP(hipMemset(d_b, 0x22, max_bytes));
    CHECK_HIP(hipDeviceSynchronize());

    hipStream_t s0, s1;
    CHECK_HIP(hipStreamCreate(&s0));
    CHECK_HIP(hipStreamCreate(&s1));

    // 1. Host <-> Device (Pinned vs Pageable) + Bidirectional Concurrent
    printf("=== 1. PCIe Host <-> Device Bandwidth (GB/s, 1e9 B/s) ===\n");
    printf("%8s | %12s | %12s | %12s | %12s | %16s\n",
           "Size", "H2D Pinned", "D2H Pinned", "H2D Pageable", "D2H Pageable", "BiDir H2D+D2H");
    printf("---------+--------------+--------------+--------------+--------------+-----------------\n");

    for (size_t mb : sizes_mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        int cur_iters = (mb >= 512) ? std::min(iters, 15) : iters;

        auto st_h2d_pin = measure_op([&]() {
            CHECK_HIP(hipMemcpyAsync(d_a, h_pin_a, bytes, hipMemcpyHostToDevice, s0));
        }, s0, warmup, cur_iters);

        auto st_d2h_pin = measure_op([&]() {
            CHECK_HIP(hipMemcpyAsync(h_pin_b, d_a, bytes, hipMemcpyDeviceToHost, s0));
        }, s0, warmup, cur_iters);

        auto st_h2d_page = measure_op([&]() {
            CHECK_HIP(hipMemcpyAsync(d_a, h_page, bytes, hipMemcpyHostToDevice, s0));
        }, s0, std::min(warmup, 5), std::min(cur_iters, 10));

        auto st_d2h_page = measure_op([&]() {
            CHECK_HIP(hipMemcpyAsync(h_page, d_a, bytes, hipMemcpyDeviceToHost, s0));
        }, s0, std::min(warmup, 5), std::min(cur_iters, 10));

        // Bidirectional concurrent H2D (s0) + D2H (s1) using separate buffers
        for (int i = 0; i < warmup; ++i) {
            CHECK_HIP(hipMemcpyAsync(d_a, h_pin_a, bytes, hipMemcpyHostToDevice, s0));
            CHECK_HIP(hipMemcpyAsync(h_pin_b, d_b, bytes, hipMemcpyDeviceToHost, s1));
        }
        CHECK_HIP(hipDeviceSynchronize());

        // Measure wall time of both streams completing concurrently
        hipEvent_t wall_s, wall_e;
        CHECK_HIP(hipEventCreate(&wall_s));
        CHECK_HIP(hipEventCreate(&wall_e));
        CHECK_HIP(hipEventRecord(wall_s, 0));
        for (int i = 0; i < cur_iters; ++i) {
            CHECK_HIP(hipMemcpyAsync(d_a, h_pin_a, bytes, hipMemcpyHostToDevice, s0));
            CHECK_HIP(hipMemcpyAsync(h_pin_b, d_b, bytes, hipMemcpyDeviceToHost, s1));
        }
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipEventRecord(wall_e, 0));
        CHECK_HIP(hipEventSynchronize(wall_e));
        float bidir_ms = 0.f;
        CHECK_HIP(hipEventElapsedTime(&bidir_ms, wall_s, wall_e));
        bidir_ms /= cur_iters;
        double bidir_gbps = to_gbps(2 * bytes, bidir_ms); // H2D + D2H aggregate
        CHECK_HIP(hipEventDestroy(wall_s)); CHECK_HIP(hipEventDestroy(wall_e));

        printf("%5zu MiB | %9.2f GB/s | %9.2f GB/s | %9.2f GB/s | %9.2f GB/s | %11.2f GB/s\n",
               mb,
               to_gbps(bytes, st_h2d_pin.med_ms),
               to_gbps(bytes, st_d2h_pin.med_ms),
               to_gbps(bytes, st_h2d_page.med_ms),
               to_gbps(bytes, st_d2h_page.med_ms),
               bidir_gbps);
        fflush(stdout);
    }

    // 2. GPU Internal D2D Memory Bandwidth (SDMA hipMemcpyDtoD vs Vectorized Shader Copy)
    printf("\n=== 2. GPU Internal D2D Memory Bandwidth (Effective Read+Write = 2*Size/Time, GB/s) ===\n");
    printf("%8s | %18s | %18s | %18s\n",
           "Size", "hipMemcpyDtoD", "Shader uint4 Copy", "Shader Copy (p10-p90 ms)");
    printf("---------+--------------------+--------------------+-------------------------\n");

    int blocks = prop.multiProcessorCount * 32;
    int threads = 256;
    for (size_t mb : sizes_mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t n_vec4 = bytes / sizeof(uint4);
        int cur_iters = (mb >= 512) ? std::min(iters, 20) : iters;

        auto st_sdma = measure_op([&]() {
            CHECK_HIP(hipMemcpyDtoDAsync(d_b, d_a, bytes, s0));
        }, s0, warmup, cur_iters);

        auto st_kern = measure_op([&]() {
            hipLaunchKernelGGL(vec4_copy_kernel, dim3(blocks), dim3(threads), 0, s0,
                               reinterpret_cast<uint4*>(d_b), reinterpret_cast<const uint4*>(d_a), n_vec4);
        }, s0, warmup, cur_iters);

        // Verify correctness on 16 MiB
        if (mb == 16) {
            CHECK_HIP(hipMemcpy(h_pin_b, d_b, 4096, hipMemcpyDeviceToHost));
            uint8_t* p = reinterpret_cast<uint8_t*>(h_pin_b);
            for (int k = 0; k < 4096; ++k) {
                if (p[k] != 0x5A) { fprintf(stderr, "D2D verify mismatch at %d: %02x\n", k, p[k]); return 1; }
            }
        }

        // Effective R+W bandwidth = 2 * bytes / time (matches STREAM Copy & TransferBench)
        printf("%5zu MiB | %14.2f GB/s | %14.2f GB/s | %7.3f - %7.3f ms\n",
               mb,
               to_gbps(2 * bytes, st_sdma.med_ms),
               to_gbps(2 * bytes, st_kern.med_ms),
               st_kern.p10_ms, st_kern.p90_ms);
        fflush(stdout);
    }

    CHECK_HIP(hipStreamDestroy(s0));
    CHECK_HIP(hipStreamDestroy(s1));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipHostFree(h_pin_a));
    CHECK_HIP(hipHostFree(h_pin_b));
    free(h_page);
    return 0;
}
