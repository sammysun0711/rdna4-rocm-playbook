#define main orig_hip_main
#include "../fp8-gemm/fp8_gemm_gfx1201.hip"
#undef main

int main() {
    const int M = 8192, N = 8192, K = 8192, ns = 2;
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

    // Warmup
    dim3 grid_full((M/128)*(N/256)), block(256);
    for (int i = 0; i < 80; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid_full, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    (void)hipDeviceSynchronize();

    hipEvent_t s, e; (void)hipEventCreate(&s); (void)hipEventCreate(&e);
    const int ITERS = 100;
    const double flops = 2.0 * M * N * K;

    // 1. Full 8192^3 per-iter-sync
    double sum_sync = 0;
    for (int i = 0; i < ITERS; ++i) {
        int sl = i % ns;
        (void)hipEventRecord(s);
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid_full, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
        (void)hipEventRecord(e); (void)hipEventSynchronize(e);
        float ms = 0; (void)hipEventElapsedTime(&ms, s, e); sum_sync += ms;
    }
    printf("1x 8192x8192x8192 (per-iter-sync) : %6.3f ms (%6.2f TFLOPS)\n", sum_sync/ITERS, flops/(sum_sync/ITERS*1e-3)/1e12);

    // 2. Full 8192^3 back-to-back (triggers >=1.05ms stall!)
    (void)hipEventRecord(s);
    for (int i = 0; i < ITERS; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid_full, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    (void)hipEventRecord(e); (void)hipEventSynchronize(e);
    float tot_b2b = 0; (void)hipEventElapsedTime(&tot_b2b, s, e);
    printf("1x 8192x8192x8192 (back-to-back)  : %6.3f ms (%6.2f TFLOPS)\n", tot_b2b/ITERS, flops/(tot_b2b/ITERS*1e-3)/1e12);

    // 3. Chunked M-split back-to-back: 8 x (1024 x 8192 x 8192) (~0.52 ms per launch, < 1.0 ms!)
    for (int chunks : {4, 8}) {
        int Mc = M / chunks;
        dim3 grid_c((Mc/128)*(N/256));
        (void)hipEventRecord(s);
        for (int i = 0; i < ITERS; ++i) {
            int sl = i % ns;
            for (int c = 0; c < chunks; ++c) {
                hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>),
                                   grid_c, block, 0, 0,
                                   dA[sl] + (size_t)c * Mc * K, dB[sl],
                                   dsa[sl] + c * Mc, dsb[sl],
                                   dC[sl] + (size_t)c * Mc * N, Mc, N, K);
            }
        }
        (void)hipEventRecord(e); (void)hipEventSynchronize(e);
        float tot_c = 0; (void)hipEventElapsedTime(&tot_c, s, e);
        double ms = tot_c / ITERS;
        printf("%dx %dx8192x8192 (back-to-back)  : %6.3f ms (%6.2f TFLOPS, %.3f ms/chunk)\n",
               chunks, Mc, ms, flops/(ms*1e-3)/1e12, ms / chunks);
    }
    return 0;
}
