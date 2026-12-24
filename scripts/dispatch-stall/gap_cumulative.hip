#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  fprintf(stderr, "HIP %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

__global__ void spin1(unsigned long long* ts, unsigned long long dur_ticks) {
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < dur_ticks) {}
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}
__global__ void probe1(unsigned long long* ts) {
    unsigned long long t0 = wall_clock64();
    __threadfence_block();
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}

int main() {
    const double tpu = 100.0;
    const int N = 32;
    unsigned long long* d_ts; CK(hipMalloc(&d_ts, 2 * N * 8));
    std::vector<unsigned long long> h(2 * N);
    spin1<<<1, 32>>>(d_ts, 50000); CK(hipDeviceSynchronize());

    // Test A: 30 back-to-back kernels of 600 us (cumulative 18 ms, each < 1 ms)
    // Test B: 30 back-to-back kernels of 900 us (cumulative 27 ms, each < 1 ms)
    // Test C: 10 groups of (600us + 600us + probe + probe) -> total 1.2 ms before probes!
    for (int du : {600, 900, 1020, 1050, 1100}) {
        unsigned long long dt = (unsigned long long)(du * tpu);
        for (int i = 0; i < N; ++i) spin1<<<1, 32>>>(d_ts + 2*i, dt);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h.data(), d_ts, 2 * N * 8, hipMemcpyDeviceToHost));
        int gt100 = 0;
        double max_g = 0, sum_g = 0;
        printf("Seq %4d us x %d | gaps(us):", du, N);
        for (int i = 1; i < N; ++i) {
            double g = (double)((long long)h[2*i] - (long long)h[2*(i-1)+1]) / tpu;
            if (g > 100.0) gt100++;
            if (g > max_g) max_g = g;
            sum_g += g;
            if (i <= 12) printf(" %.1f", g);
        }
        printf(" | gt100=%d/%d max=%.1f\n", gt100, N-1, max_g);
    }

    // Test C: (600us + 600us + P1 + P2) x 8 -> checks if 2 x 600us = 1.2ms cumulative triggers stall on P1/P2!
    printf("\n=== Test C: (600us + 600us + P1 + P2) x 8 ===\n");
    for (int g = 0; g < 8; ++g) {
        spin1<<<1, 32>>>(d_ts + 2*(4*g+0), 60000);
        spin1<<<1, 32>>>(d_ts + 2*(4*g+1), 60000);
        probe1<<<1, 32>>>(d_ts + 2*(4*g+2));
        probe1<<<1, 32>>>(d_ts + 2*(4*g+3));
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(h.data(), d_ts, 2 * 32 * 8, hipMemcpyDeviceToHost));
    int c_stalls = 0;
    for (int g = 1; g < 8; ++g) {
        double g0 = (double)((long long)h[2*(4*g+0)] - (long long)h[2*(4*g-1)+1])/tpu;
        double g1 = (double)((long long)h[2*(4*g+1)] - (long long)h[2*(4*g+0)+1])/tpu;
        double gp1 = (double)((long long)h[2*(4*g+2)] - (long long)h[2*(4*g+1)+1])/tpu;
        double gp2 = (double)((long long)h[2*(4*g+3)] - (long long)h[2*(4*g+2)+1])/tpu;
        if (gp1 > 100.0 || gp2 > 100.0) c_stalls++;
        if (g >= 2 && g < 6)
            printf("  grp %d: gaps = [600a:%.1f, 600b:%.1f, P1:%.1f, P2:%.1f]\n", g, g0, g1, gp1, gp2);
    }
    printf("  Test C probe stalls (>100 us across grps 1..7): %d/7\n", c_stalls);

    // Test D: (1500us + 500us + P1 + P2) x 8 -> checks if a 500us kernel at +1 absorbs the 265us stall window!
    printf("\n=== Test D: (1500us + 500us + P1 + P2) x 8 ===\n");
    for (int g = 0; g < 8; ++g) {
        spin1<<<1, 32>>>(d_ts + 2*(4*g+0), 150000);
        spin1<<<1, 32>>>(d_ts + 2*(4*g+1),  50000);
        probe1<<<1, 32>>>(d_ts + 2*(4*g+2));
        probe1<<<1, 32>>>(d_ts + 2*(4*g+3));
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(h.data(), d_ts, 2 * 32 * 8, hipMemcpyDeviceToHost));
    int d_stalls = 0;
    for (int g = 1; g < 8; ++g) {
        double g0 = (double)((long long)h[2*(4*g+0)] - (long long)h[2*(4*g-1)+1])/tpu;
        double g1 = (double)((long long)h[2*(4*g+1)] - (long long)h[2*(4*g+0)+1])/tpu;
        double gp1 = (double)((long long)h[2*(4*g+2)] - (long long)h[2*(4*g+1)+1])/tpu;
        double gp2 = (double)((long long)h[2*(4*g+3)] - (long long)h[2*(4*g+2)+1])/tpu;
        if (gp1 > 100.0 || gp2 > 100.0) d_stalls++;
        if (g >= 2 && g < 6)
            printf("  grp %d: gaps = [1500:%.1f, 500:%.1f, P1:%.1f, P2:%.1f] | durs=[%.1f, %.1f, %.1f, %.1f]\n", g,
                   g0, g1, gp1, gp2,
                   (h[2*(4*g+0)+1]-h[2*(4*g+0)])/tpu,
                   (h[2*(4*g+1)+1]-h[2*(4*g+1)])/tpu,
                   (h[2*(4*g+2)+1]-h[2*(4*g+2)])/tpu,
                   (h[2*(4*g+3)+1]-h[2*(4*g+3)])/tpu);
    }
    printf("  Test D probe stalls (>100 us across grps 1..7): %d/7\n", d_stalls);

    CK(hipFree(d_ts));
    return 0;
}
