#define main orig_hip_main
#include "../fp8-gemm/fp8_gemm_gfx1201.hip"
#undef main
#include <cmath>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
  exit(1); } } while (0)

static void chk_ms(double ms, const char* lbl) {
    if (!(ms > 0.0 && std::isfinite(ms))) {
        fprintf(stderr, "Invalid timing %.6f ms for %s\n", ms, lbl);
        exit(1);
    }
}

__global__ void nop_k() {}

int main() {
    hipStream_t sm, s0, s1;
    CK(hipStreamCreateWithFlags(&sm, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    hipEvent_t ev_s, ev_e, ev_fork, ev_j0, ev_j1;
    CK(hipEventCreate(&ev_s)); CK(hipEventCreate(&ev_e));
    CK(hipEventCreate(&ev_fork)); CK(hipEventCreate(&ev_j0)); CK(hipEventCreate(&ev_j1));

    // 1. Pure fork + 2 nop kernels + join overhead (200 iters)
    for (int i = 0; i < 20; ++i) {
        CK(hipEventRecord(ev_fork, sm));
        CK(hipStreamWaitEvent(s0, ev_fork, 0));
        CK(hipStreamWaitEvent(s1, ev_fork, 0));
        nop_k<<<1, 32, 0, s0>>>(); nop_k<<<1, 32, 0, s1>>>();
        CK(hipEventRecord(ev_j0, s0)); CK(hipEventRecord(ev_j1, s1));
        CK(hipStreamWaitEvent(sm, ev_j0, 0)); CK(hipStreamWaitEvent(sm, ev_j1, 0));
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(ev_s, sm));
    for (int i = 0; i < 200; ++i) {
        CK(hipEventRecord(ev_fork, sm));
        CK(hipStreamWaitEvent(s0, ev_fork, 0));
        CK(hipStreamWaitEvent(s1, ev_fork, 0));
        nop_k<<<1, 32, 0, s0>>>(); nop_k<<<1, 32, 0, s1>>>();
        CK(hipEventRecord(ev_j0, s0)); CK(hipEventRecord(ev_j1, s1));
        CK(hipStreamWaitEvent(sm, ev_j0, 0)); CK(hipStreamWaitEvent(sm, ev_j1, 0));
    }
    CK(hipGetLastError());
    CK(hipEventRecord(ev_e, sm)); CK(hipEventSynchronize(ev_e));
    float fj_ms = 0; CK(hipEventElapsedTime(&fj_ms, ev_s, ev_e));
    chk_ms(fj_ms, "pure fork+join");
    printf("Pure fork + 2x nop_k + join (200 iters): %.2f us per fork/join cycle\n\n", fj_ms * 1e3 / 200);

    // 2. 8192^3 FP8 GEMM (100 launches) across fork/join granularities
    const int M = 8192, N = 8192, K = 8192, ns = 2, ITERS = 100;
    const double flops = 2.0 * M * N * K;
    size_t ba = (size_t)M * K, bb = (size_t)N * K, bc = (size_t)M * N * 2;
    uint8_t* dB_tmp = nullptr; CK(hipMalloc(&dB_tmp, bb));
    std::vector<uint8_t*> dA(ns); std::vector<uint4*> dB(ns);
    std::vector<float*> dsa(ns), dsb(ns); std::vector<uint16_t*> dC(ns);
    for (int sl = 0; sl < ns; ++sl) {
        CK(hipMalloc(&dA[sl], ba)); CK(hipMalloc(&dB[sl], bb));
        CK(hipMalloc(&dsa[sl], M * 4)); CK(hipMalloc(&dsb[sl], N * 4));
        CK(hipMalloc(&dC[sl], bc));
        hipLaunchKernelGGL(init_random_fp8, dim3((ba+255)/256), dim3(256), 0, 0, dA[sl], ba, 1234u+sl*97u);
        hipLaunchKernelGGL(init_random_fp8, dim3((bb+255)/256), dim3(256), 0, 0, dB_tmp, bb, 5678u+sl*131u);
        hipLaunchKernelGGL(preshuffle_b_n64k32_kernel, dim3(N/64, K/32), dim3(32, 4), 0, 0, dB_tmp, dB[sl], N, K);
        hipLaunchKernelGGL(init_scales, dim3((M+255)/256), dim3(256), 0, 0, dsa[sl], M, 111u+sl);
        hipLaunchKernelGGL(init_scales, dim3((N+255)/256), dim3(256), 0, 0, dsb[sl], N, 222u+sl);
        CK(hipGetLastError());
    }
    CK(hipFree(dB_tmp)); CK(hipDeviceSynchronize());
    dim3 grid((M/128)*(N/256)), block(256);

    auto launch = [&](int sl, hipStream_t st) {
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, st,
                           dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    };

    for (int i = 0; i < 80; ++i) launch(i & 1, sm);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());

    // A: 1-stream per-iter-sync
    double sum_s = 0;
    for (int i = 0; i < ITERS; ++i) {
        CK(hipEventRecord(ev_s, sm)); launch(i & 1, sm); CK(hipGetLastError()); CK(hipEventRecord(ev_e, sm));
        CK(hipEventSynchronize(ev_e)); float ms = 0; CK(hipEventElapsedTime(&ms, ev_s, ev_e)); sum_s += ms;
    }
    chk_ms(sum_s / ITERS, "A. 1-stream per-iter-sync");
    printf("A. 1-stream per-iter-sync              : %.3f ms (%.2f TFLOPS)\n", sum_s/ITERS, flops/(sum_s/ITERS*1e-3)/1e12);

    // B: 1-stream back-to-back
    CK(hipEventRecord(ev_s, sm));
    for (int i = 0; i < ITERS; ++i) launch(i & 1, sm);
    CK(hipGetLastError());
    CK(hipEventRecord(ev_e, sm)); CK(hipEventSynchronize(ev_e));
    float b_ms = 0; CK(hipEventElapsedTime(&b_ms, ev_s, ev_e));
    chk_ms(b_ms / ITERS, "B. 1-stream back-to-back");
    printf("B. 1-stream back-to-back               : %.3f ms (%.2f TFLOPS)\n", b_ms/ITERS, flops/(b_ms/ITERS*1e-3)/1e12);

    // C: 2-stream fork+join ONCE per 100 launches (50 each)
    CK(hipEventRecord(ev_s, sm));
    CK(hipEventRecord(ev_fork, sm));
    CK(hipStreamWaitEvent(s0, ev_fork, 0)); CK(hipStreamWaitEvent(s1, ev_fork, 0));
    for (int i = 0; i < ITERS / 2; ++i) { launch(0, s0); launch(1, s1); }
    CK(hipGetLastError());
    CK(hipEventRecord(ev_j0, s0)); CK(hipEventRecord(ev_j1, s1));
    CK(hipStreamWaitEvent(sm, ev_j0, 0)); CK(hipStreamWaitEvent(sm, ev_j1, 0));
    CK(hipEventRecord(ev_e, sm)); CK(hipEventSynchronize(ev_e));
    float c_ms = 0; CK(hipEventElapsedTime(&c_ms, ev_s, ev_e));
    chk_ms(c_ms / ITERS, "C. 2-stream ONCE");
    printf("C. 2-stream fork+join ONCE / 100 GEMMs : %.3f ms (%.2f TFLOPS)\n", c_ms/ITERS, flops/(c_ms/ITERS*1e-3)/1e12);

    // D: 2-stream fork+join EVERY 10 launches (5 each, 10 cycles)
    CK(hipEventRecord(ev_s, sm));
    for (int cyc = 0; cyc < 10; ++cyc) {
        CK(hipEventRecord(ev_fork, sm));
        CK(hipStreamWaitEvent(s0, ev_fork, 0)); CK(hipStreamWaitEvent(s1, ev_fork, 0));
        for (int i = 0; i < 5; ++i) { launch(0, s0); launch(1, s1); }
        CK(hipEventRecord(ev_j0, s0)); CK(hipEventRecord(ev_j1, s1));
        CK(hipStreamWaitEvent(sm, ev_j0, 0)); CK(hipStreamWaitEvent(sm, ev_j1, 0));
    }
    CK(hipGetLastError());
    CK(hipEventRecord(ev_e, sm)); CK(hipEventSynchronize(ev_e));
    float d_ms = 0; CK(hipEventElapsedTime(&d_ms, ev_s, ev_e));
    chk_ms(d_ms / ITERS, "D. 2-stream EVERY 10");
    printf("D. 2-stream fork+join EVERY 10 GEMMs   : %.3f ms (%.2f TFLOPS)\n", d_ms/ITERS, flops/(d_ms/ITERS*1e-3)/1e12);

    // E: 2-stream fork+join EVERY 2 launches (1 each, 50 cycles)
    CK(hipEventRecord(ev_s, sm));
    for (int cyc = 0; cyc < 50; ++cyc) {
        CK(hipEventRecord(ev_fork, sm));
        CK(hipStreamWaitEvent(s0, ev_fork, 0)); CK(hipStreamWaitEvent(s1, ev_fork, 0));
        launch(0, s0); launch(1, s1);
        CK(hipEventRecord(ev_j0, s0)); CK(hipEventRecord(ev_j1, s1));
        CK(hipStreamWaitEvent(sm, ev_j0, 0)); CK(hipStreamWaitEvent(sm, ev_j1, 0));
    }
    CK(hipGetLastError());
    CK(hipEventRecord(ev_e, sm)); CK(hipEventSynchronize(ev_e));
    float e_ms = 0; CK(hipEventElapsedTime(&e_ms, ev_s, ev_e));
    chk_ms(e_ms / ITERS, "E. 2-stream EVERY 2");
    printf("E. 2-stream fork+join EVERY 2 GEMMs    : %.3f ms (%.2f TFLOPS)\n", e_ms/ITERS, flops/(e_ms/ITERS*1e-3)/1e12);

    return 0;
}
