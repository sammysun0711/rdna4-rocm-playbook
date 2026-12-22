#define main orig_hip_main
#include "../fp8-gemm/fp8_gemm_gfx1201.hip"
#undef main

__global__ void stamp_k(unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = wall_clock64();
}

int main() {
    int M = 8192, N = 8192, K = 8192, ns = 2;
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

    // Warmup 80 iters
    for (int i = 0; i < 80; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    (void)hipDeviceSynchronize();

    // 1. per-iter-sync (40 iters)
    hipEvent_t s, e; (void)hipEventCreate(&s); (void)hipEventCreate(&e);
    double sum_sync = 0;
    for (int i = 0; i < 40; ++i) {
        int sl = i % ns;
        (void)hipEventRecord(s);
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
        (void)hipEventRecord(e); (void)hipEventSynchronize(e);
        float ms = 0; (void)hipEventElapsedTime(&ms, s, e);
        sum_sync += ms;
    }
    printf("per-iter-sync (40 iters): mean = %.3f ms\n", sum_sync / 40);

    // 2. back-to-back (40 iters)
    (void)hipEventRecord(s);
    for (int i = 0; i < 40; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    (void)hipEventRecord(e); (void)hipEventSynchronize(e);
    float tot_b2b = 0; (void)hipEventElapsedTime(&tot_b2b, s, e);
    printf("back-to-back  (40 iters): mean = %.3f ms (delta = %+.3f ms)\n", tot_b2b / 40, tot_b2b/40 - sum_sync/40);

    // 3. back-to-back with individual hipEvent around EVERY kernel (no host sync between!)
    std::vector<hipEvent_t> evs(41);
    for (int i = 0; i <= 40; ++i) (void)hipEventCreate(&evs[i]);
    (void)hipEventRecord(evs[0]);
    for (int i = 0; i < 40; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
        (void)hipEventRecord(evs[i+1]);
    }
    (void)hipEventSynchronize(evs[40]);
    double sum_ev = 0;
    for (int i = 0; i < 40; ++i) { float ms=0; (void)hipEventElapsedTime(&ms, evs[i], evs[i+1]); sum_ev += ms; }
    printf("b2b+per-ev    (40 iters): mean = %.3f ms (delta = %+.3f ms)\n", sum_ev / 40, sum_ev/40 - sum_sync/40);

    // 4. back-to-back on 2 ALTERNATING non-blocking streams (0, 1, 0, 1...) with event deps!
    hipStream_t st[2];
    (void)hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking);
    (void)hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking);
    hipEvent_t dep[2]; (void)hipEventCreate(&dep[0]); (void)hipEventCreate(&dep[1]);
    (void)hipEventRecord(s, st[0]);
    for (int i = 0; i < 40; ++i) {
        int sl = i % ns;
        hipStream_t cur = st[i & 1];
        if (i > 0) (void)hipStreamWaitEvent(cur, dep[(i-1) & 1], 0);
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, cur, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
        (void)hipEventRecord(dep[i & 1], cur);
    }
    (void)hipStreamWaitEvent(st[0], dep[1], 0);
    (void)hipEventRecord(e, st[0]); (void)hipEventSynchronize(e);
    float tot_2s = 0; (void)hipEventElapsedTime(&tot_2s, s, e);
    printf("2-stream ping-pong (40) : mean = %.3f ms (delta = %+.3f ms)\n", tot_2s / 40, tot_2s/40 - sum_sync/40);
    return 0;
}
