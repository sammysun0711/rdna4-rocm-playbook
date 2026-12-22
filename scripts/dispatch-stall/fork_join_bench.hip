#define main orig_hip_main
#include "../fp8-gemm/fp8_gemm_gfx1201.hip"
#undef main

__global__ void nop_k() {}

int main() {
    hipStream_t sm, s0, s1;
    (void)hipStreamCreateWithFlags(&sm, hipStreamNonBlocking);
    (void)hipStreamCreateWithFlags(&s0, hipStreamNonBlocking);
    (void)hipStreamCreateWithFlags(&s1, hipStreamNonBlocking);
    hipEvent_t ev_s, ev_e, ev_fork, ev_j0, ev_j1;
    (void)hipEventCreate(&ev_s); (void)hipEventCreate(&ev_e);
    (void)hipEventCreate(&ev_fork); (void)hipEventCreate(&ev_j0); (void)hipEventCreate(&ev_j1);

    // 1. Pure fork + 2 nop kernels + join overhead (200 iters)
    for (int i = 0; i < 20; ++i) {
        (void)hipEventRecord(ev_fork, sm);
        (void)hipStreamWaitEvent(s0, ev_fork, 0);
        (void)hipStreamWaitEvent(s1, ev_fork, 0);
        nop_k<<<1, 32, 0, s0>>>(); nop_k<<<1, 32, 0, s1>>>();
        (void)hipEventRecord(ev_j0, s0); (void)hipEventRecord(ev_j1, s1);
        (void)hipStreamWaitEvent(sm, ev_j0, 0); (void)hipStreamWaitEvent(sm, ev_j1, 0);
    }
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(ev_s, sm);
    for (int i = 0; i < 200; ++i) {
        (void)hipEventRecord(ev_fork, sm);
        (void)hipStreamWaitEvent(s0, ev_fork, 0);
        (void)hipStreamWaitEvent(s1, ev_fork, 0);
        nop_k<<<1, 32, 0, s0>>>(); nop_k<<<1, 32, 0, s1>>>();
        (void)hipEventRecord(ev_j0, s0); (void)hipEventRecord(ev_j1, s1);
        (void)hipStreamWaitEvent(sm, ev_j0, 0); (void)hipStreamWaitEvent(sm, ev_j1, 0);
    }
    (void)hipEventRecord(ev_e, sm); (void)hipEventSynchronize(ev_e);
    float fj_ms = 0; (void)hipEventElapsedTime(&fj_ms, ev_s, ev_e);
    printf("Pure fork + 2x nop_k + join (200 iters): %.2f us per fork/join cycle\n\n", fj_ms * 1e3 / 200);

    // 2. 8192^3 FP8 GEMM (100 launches) across fork/join granularities
    const int M = 8192, N = 8192, K = 8192, ns = 2, ITERS = 100;
    const double flops = 2.0 * M * N * K;
    size_t ba = (size_t)M * K, bb = (size_t)N * K, bc = (size_t)M * N * 2;
    uint8_t* dB_tmp = nullptr; (void)hipMalloc(&dB_tmp, bb);
    std::vector<uint8_t*> dA(ns); std::vector<uint4*> dB(ns);
    std::vector<float*> dsa(ns), dsb(ns); std::vector<uint16_t*> dC(ns);
    for (int sl = 0; sl < ns; ++sl) {
        (void)hipMalloc(&dA[sl], ba); (void)hipMalloc(&dB[sl], bb);
        (void)hipMalloc(&dsa[sl], M * 4); (void)hipMalloc(&dsb[sl], N * 4);
        (void)hipMalloc(&dC[sl], bc);
        hipLaunchKernelGGL(init_random_fp8, dim3((ba+255)/256), dim3(256), 0, 0, dA[sl], ba, 1234u+sl*97u);
        hipLaunchKernelGGL(init_random_fp8, dim3((bb+255)/256), dim3(256), 0, 0, dB_tmp, bb, 5678u+sl*131u);
        hipLaunchKernelGGL(preshuffle_b_n64k32_kernel, dim3(N/64, K/32), dim3(32, 4), 0, 0, dB_tmp, dB[sl], N, K);
        hipLaunchKernelGGL(init_scales, dim3((M+255)/256), dim3(256), 0, 0, dsa[sl], M, 111u+sl);
        hipLaunchKernelGGL(init_scales, dim3((N+255)/256), dim3(256), 0, 0, dsb[sl], N, 222u+sl);
    }
    (void)hipFree(dB_tmp); (void)hipDeviceSynchronize();
    dim3 grid((M/128)*(N/256)), block(256);

    auto launch = [&](int sl, hipStream_t st) {
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, st,
                           dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    };

    for (int i = 0; i < 80; ++i) launch(i & 1, sm);
    (void)hipDeviceSynchronize();

    // A: 1-stream per-iter-sync
    double sum_s = 0;
    for (int i = 0; i < ITERS; ++i) {
        (void)hipEventRecord(ev_s, sm); launch(i & 1, sm); (void)hipEventRecord(ev_e, sm);
        (void)hipEventSynchronize(ev_e); float ms = 0; (void)hipEventElapsedTime(&ms, ev_s, ev_e); sum_s += ms;
    }
    printf("A. 1-stream per-iter-sync              : %.3f ms (%.2f TFLOPS)\n", sum_s/ITERS, flops/(sum_s/ITERS*1e-3)/1e12);

    // B: 1-stream back-to-back
    (void)hipEventRecord(ev_s, sm);
    for (int i = 0; i < ITERS; ++i) launch(i & 1, sm);
    (void)hipEventRecord(ev_e, sm); (void)hipEventSynchronize(ev_e);
    float b_ms = 0; (void)hipEventElapsedTime(&b_ms, ev_s, ev_e);
    printf("B. 1-stream back-to-back               : %.3f ms (%.2f TFLOPS)\n", b_ms/ITERS, flops/(b_ms/ITERS*1e-3)/1e12);

    // C: 2-stream fork+join ONCE per 100 launches (50 each)
    (void)hipEventRecord(ev_s, sm);
    (void)hipEventRecord(ev_fork, sm);
    (void)hipStreamWaitEvent(s0, ev_fork, 0); (void)hipStreamWaitEvent(s1, ev_fork, 0);
    for (int i = 0; i < ITERS / 2; ++i) { launch(0, s0); launch(1, s1); }
    (void)hipEventRecord(ev_j0, s0); (void)hipEventRecord(ev_j1, s1);
    (void)hipStreamWaitEvent(sm, ev_j0, 0); (void)hipStreamWaitEvent(sm, ev_j1, 0);
    (void)hipEventRecord(ev_e, sm); (void)hipEventSynchronize(ev_e);
    float c_ms = 0; (void)hipEventElapsedTime(&c_ms, ev_s, ev_e);
    printf("C. 2-stream fork+join ONCE / 100 GEMMs : %.3f ms (%.2f TFLOPS)\n", c_ms/ITERS, flops/(c_ms/ITERS*1e-3)/1e12);

    // D: 2-stream fork+join EVERY 10 launches (5 each, 10 cycles)
    (void)hipEventRecord(ev_s, sm);
    for (int cyc = 0; cyc < 10; ++cyc) {
        (void)hipEventRecord(ev_fork, sm);
        (void)hipStreamWaitEvent(s0, ev_fork, 0); (void)hipStreamWaitEvent(s1, ev_fork, 0);
        for (int i = 0; i < 5; ++i) { launch(0, s0); launch(1, s1); }
        (void)hipEventRecord(ev_j0, s0); (void)hipEventRecord(ev_j1, s1);
        (void)hipStreamWaitEvent(sm, ev_j0, 0); (void)hipStreamWaitEvent(sm, ev_j1, 0);
    }
    (void)hipEventRecord(ev_e, sm); (void)hipEventSynchronize(ev_e);
    float d_ms = 0; (void)hipEventElapsedTime(&d_ms, ev_s, ev_e);
    printf("D. 2-stream fork+join EVERY 10 GEMMs   : %.3f ms (%.2f TFLOPS)\n", d_ms/ITERS, flops/(d_ms/ITERS*1e-3)/1e12);

    // E: 2-stream fork+join EVERY 2 launches (1 each, 50 cycles)
    (void)hipEventRecord(ev_s, sm);
    for (int cyc = 0; cyc < 50; ++cyc) {
        (void)hipEventRecord(ev_fork, sm);
        (void)hipStreamWaitEvent(s0, ev_fork, 0); (void)hipStreamWaitEvent(s1, ev_fork, 0);
        launch(0, s0); launch(1, s1);
        (void)hipEventRecord(ev_j0, s0); (void)hipEventRecord(ev_j1, s1);
        (void)hipStreamWaitEvent(sm, ev_j0, 0); (void)hipStreamWaitEvent(sm, ev_j1, 0);
    }
    (void)hipEventRecord(ev_e, sm); (void)hipEventSynchronize(ev_e);
    float e_ms = 0; (void)hipEventElapsedTime(&e_ms, ev_s, ev_e);
    printf("E. 2-stream fork+join EVERY 2 GEMMs    : %.3f ms (%.2f TFLOPS)\n", e_ms/ITERS, flops/(e_ms/ITERS*1e-3)/1e12);

    return 0;
}
