// Pure Register-Resident FP8 WMMA Peak Ceiling Microbenchmark for gfx1201 (RX 9070 XT)
// Reproduces:
//   1. Constant 1.0 FP8 operands (low switching power -> ~391 TFLOPS @ 3.01-3.05 GHz / 317 W)
//   2. Random FP8 operands      (full bit-toggling   -> ~324-329 TFLOPS @ 2.61-2.63 GHz / 317 W)
//
// Compile:
//   hipcc -O3 --offload-arch=gfx1201 wmma_fp8_peak_bench.hip -o wmma_fp8_peak_bench
// Run:
//   ./wmma_fp8_peak_bench              # runs both const and rand
//   ./wmma_fp8_peak_bench --mode const # constant 1.0 only
//   ./wmma_fp8_peak_bench --mode rand  # random FP8 only

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using v2i32 = int __attribute__((ext_vector_type(2)));
using v8f32 = float __attribute__((ext_vector_type(8)));

__global__ void wmma_fp8_const_kernel(float* __restrict__ out, int iters) {
    v2i32 a0 = {0x38383838, 0x38383838}; // 1.0 in e4m3fn
    v2i32 a1 = {0x38383838, 0x38383838};
    v2i32 b0 = {0x38383838, 0x38383838};
    v2i32 b1 = {0x38383838, 0x38383838};
    v8f32 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    v8f32 c4 = {0}, c5 = {0}, c6 = {0}, c7 = {0};

    for (int i = 0; i < iters; ++i) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c3);
        c4 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c4);
        c5 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, c5);
        c6 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, c6);
        c7 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c7);
    }

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        out[0] = c0[0] + c1[0] + c2[0] + c3[0] + c4[0] + c5[0] + c6[0] + c7[0];
    }
}

__global__ void wmma_fp8_rand_kernel(const uint32_t* __restrict__ seed_buf, float* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = seed_buf[tid & 1023];
    v2i32 a0 = {(int)s, (int)(s ^ 0x13572468)};
    v2i32 a1 = {(int)(s ^ 0x24681357), (int)(s ^ 0x0f0f0f0f)};
    v2i32 b0 = {(int)(s ^ 0x33333333), (int)(s ^ 0x55555555)};
    v2i32 b1 = {(int)(s ^ 0x12345678), (int)(s ^ 0x21436587)};
    v8f32 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    v8f32 c4 = {0}, c5 = {0}, c6 = {0}, c7 = {0};

    for (int i = 0; i < iters; ++i) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c3);
        c4 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(b0, a0, c4);
        c5 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(b1, a0, c5);
        c6 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(b0, a1, c6);
        c7 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(b1, a1, c7);
    }

    if (tid == 0) {
        out[0] = c0[0] + c1[0] + c2[0] + c3[0] + c4[0] + c5[0] + c6[0] + c7[0];
    }
}

int main(int argc, char** argv) {
    const char* mode = "both";
    int blocks = 256, threads = 256, iters = 100000, runs = 35;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }

    uint32_t h_seed[1024];
    for (int i = 0; i < 1024; ++i) {
        uint32_t v = 0;
        for (int b = 0; b < 4; ++b) {
            uint32_t x = (i * 4 + b) * 1664525u + 1013904223u;
            uint8_t fp8 = ((x & 1) << 7) | ((3 + ((x >> 1) % 5)) << 3) | ((x >> 5) & 7);
            v |= ((uint32_t)fp8 << (b * 8));
        }
        h_seed[i] = v;
    }

    uint32_t* d_seed; float* d_out;
    (void)hipMalloc(&d_seed, sizeof(h_seed));
    (void)hipMalloc(&d_out, sizeof(float));
    (void)hipMemcpy(d_seed, h_seed, sizeof(h_seed), hipMemcpyHostToDevice);

    hipEvent_t s, e;
    (void)hipEventCreate(&s);
    (void)hipEventCreate(&e);
    double total_waves = (double)blocks * (threads / 32);
    double flops = total_waves * (double)iters * 8.0 * 8192.0;

    if (strcmp(mode, "const") == 0 || strcmp(mode, "both") == 0) {
        printf("=== Pure FP8 WMMA (constant 1.0, zero memory ops, operands stay strictly inside on-chip VGPR registers) ===\n");
        for (int r = 0; r < runs; ++r) {
            (void)hipEventRecord(s);
            hipLaunchKernelGGL(wmma_fp8_const_kernel, dim3(blocks), dim3(threads), 0, 0, d_out, iters);
            (void)hipEventRecord(e);
            (void)hipEventSynchronize(e);
            float ms = 0.f; (void)hipEventElapsedTime(&ms, s, e);
            if (r >= runs - 8) {
                printf("  Const Run %2d: %6.3f ms | %6.2f TFLOPS\n", r, ms, flops / (ms * 1e-3) / 1e12);
                fflush(stdout);
            }
        }
    }

    if (strcmp(mode, "rand") == 0 || strcmp(mode, "both") == 0) {
        printf("\n=== Pure FP8 WMMA (random FP8, zero memory ops, operands stay strictly inside on-chip VGPR registers) ===\n");
        for (int r = 0; r < runs; ++r) {
            (void)hipEventRecord(s);
            hipLaunchKernelGGL(wmma_fp8_rand_kernel, dim3(blocks), dim3(threads), 0, 0, d_seed, d_out, iters);
            (void)hipEventRecord(e);
            (void)hipEventSynchronize(e);
            float ms = 0.f; (void)hipEventElapsedTime(&ms, s, e);
            if (r >= runs - 8) {
                printf("  Rand  Run %2d: %6.3f ms | %6.2f TFLOPS\n", r, ms, flops / (ms * 1e-3) / 1e12);
                fflush(stdout);
            }
        }
    }

    (void)hipEventDestroy(s); (void)hipEventDestroy(e);
    (void)hipFree(d_seed); (void)hipFree(d_out);
    return 0;
}
