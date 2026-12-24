// Keep-alive period discriminator for the gfx1201 ~1 ms post-dispatch stall.
// Runs LPPP (L = 1500 us) on stream S0 while an independent non-blocking stream S1
// submits repeated 1-block helper spins of period T (from 250 us up to 140 ms).
//
// If suppression vanishes right around T ~= 1 ms (and a continuous 140 ms kernel on S1
// does NOT suppress S0's stall), that favors a pipe-level ~1 ms dispatch-inactivity timer
// over a per-queue MES gang-quantum time slice.
//
// Build & Run:
//   hipcc -O3 --offload-arch=gfx1201 keepalive_sweep.hip -o build/keepalive_sweep
//   HIP_VISIBLE_DEVICES=0 ./build/keepalive_sweep
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
  exit(1); } } while (0)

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
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
    int clk_khz = 100000;
    CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeWallClockRate, 0));
    double tpu = clk_khz / 1000.0;
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    printf("Device: %s (%s), wall_clock=%.2f MHz\n", pr.name, pr.gcnArchName, tpu);

    hipStream_t s0, s1;
    CK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));

    const int G = 32, M = G * 4, MAX_S1 = 600;
    unsigned long long *d_s0 = nullptr, *d_s1 = nullptr;
    CK(hipMalloc(&d_s0, 2 * M * sizeof(unsigned long long)));
    CK(hipMalloc(&d_s1, 2 * MAX_S1 * sizeof(unsigned long long)));
    std::vector<unsigned long long> h0(2 * M);

    // Warmup
    spin1<<<1, 32, 0, s0>>>(d_s0, (unsigned long long)(500 * tpu));
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());

    const unsigned long long l_ticks = (unsigned long long)(1500 * tpu);
    // T = 0 means S1 is idle (baseline); T > 0 submits enough S1 spins to cover ~80 ms (> S0's ~57 ms batch)
    for (int T : {0, 250, 500, 750, 900, 1000, 1100, 1500, 2000, 140000}) {
        int n1 = (T == 0) ? 0 : std::min(MAX_S1, std::max(1, (80000 + T - 1) / T));
        unsigned long long s1_ticks = (unsigned long long)(T * tpu);
        for (int i = 0; i < n1; ++i)
            spin1<<<1, 32, 0, s1>>>(d_s1 + 2 * i, s1_ticks);
        for (int g = 0; g < G; ++g) {
            spin1<<<1, 32, 0, s0>>>(d_s0 + 2 * (4 * g + 0), l_ticks);
            probe1<<<1, 32, 0, s0>>>(d_s0 + 2 * (4 * g + 1));
            probe1<<<1, 32, 0, s0>>>(d_s0 + 2 * (4 * g + 2));
            probe1<<<1, 32, 0, s0>>>(d_s0 + 2 * (4 * g + 3));
        }
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h0.data(), d_s0, 2 * M * sizeof(unsigned long long), hipMemcpyDeviceToHost));

        std::vector<double> dl, dp1, gp1, gp2, grp;
        int stalls = 0;
        for (int g = 2; g < G; ++g) {
            dl.push_back((double)(h0[2*(4*g+0)+1] - h0[2*(4*g+0)]) / tpu);
            double d1 = (double)(h0[2*(4*g+1)+1] - h0[2*(4*g+1)]) / tpu;
            double g1 = (double)((long long)h0[2*(4*g+1)] - (long long)h0[2*(4*g+0)+1]) / tpu;
            double g2 = (double)((long long)h0[2*(4*g+2)] - (long long)h0[2*(4*g+1)+1]) / tpu;
            dp1.push_back(d1); gp1.push_back(g1); gp2.push_back(g2);
            if (d1 > 100.0 || g1 > 100.0 || g2 > 100.0) stalls++;
            if (g + 1 < G) grp.push_back((double)((long long)h0[2*(4*(g+1)+0)] - (long long)h0[2*(4*g+0)]) / tpu);
        }
        printf("S1 T=%6d us (n=%3d) | S0 L=%6.1f us | P+1 dur=%4.1f gap=%5.1f us | P+2=%6.1f us | grp=%6.1f us | stalls=%2d/%d\n",
               T, n1, med(dl), med(dp1), med(gp1), med(gp2), med(grp), stalls, G - 2);
    }

    CK(hipStreamDestroy(s0));
    CK(hipStreamDestroy(s1));
    CK(hipFree(d_s0));
    CK(hipFree(d_s1));
    return 0;
}
