// Minimal standalone reproducer for the gfx1201 >= 1.05 ms post-dispatch idle stall
// (ROCm/rocm-systems#13775). Uses the LPPP pattern (1 Long spin kernel L + 3 tiny Probe
// kernels P+1, P+2, P+3 recording wall_clock64()) at exact durations (900 us vs 1500 us)
// independent of memory bandwidth, working apples-to-apples on both gfx1201 and gfx942.
//
// Build & Run:
//   hipcc -O3 --offload-arch=gfx1201 stall_repro.hip -o stall_repro   # RX 9070 XT / R9700
//   hipcc -O3 --offload-arch=gfx942  stall_repro.hip -o stall_repro   # MI300X / MI308X
//   HIP_VISIBLE_DEVICES=0 ./stall_repro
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

int main(int argc, char** argv) {
    int clk_khz = 100000;
    CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeWallClockRate, 0));
    double tpu = clk_khz / 1000.0;
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    printf("Device: %s (%s), wall_clock=%.2f MHz\n", pr.name, pr.gcnArchName, tpu);

    std::vector<int> durs;
    if (argc > 1) {
        for (int a = 1; a < argc; ++a) {
            int v = atoi(argv[a]);
            if (v <= 0) { fprintf(stderr, "Invalid duration '%s' (expected positive us)\n", argv[a]); return 1; }
            durs.push_back(v);
        }
    } else {
        durs = {900, 1500};
    }

    const int G = 12, M = G * 4;
    unsigned long long* d_ts; CK(hipMalloc(&d_ts, 2 * M * 8));
    std::vector<unsigned long long> h(2 * M);
    spin1<<<1, 32>>>(d_ts, (unsigned long long)(500 * tpu));
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());

    for (int du : durs) {
        unsigned long long dt = (unsigned long long)(du * tpu);
        for (int g = 0; g < G; ++g) {
            spin1<<<1, 32>>>(d_ts + 2 * (4 * g + 0), dt);
            probe1<<<1, 32>>>(d_ts + 2 * (4 * g + 1));
            probe1<<<1, 32>>>(d_ts + 2 * (4 * g + 2));
            probe1<<<1, 32>>>(d_ts + 2 * (4 * g + 3));
        }
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h.data(), d_ts, 2 * M * 8, hipMemcpyDeviceToHost));
        std::vector<double> dl, dp1, gp1, gp2, grp;
        for (int g = 2; g < G; ++g) {
            dl.push_back((double)(h[2*(4*g+0)+1] - h[2*(4*g+0)]) / tpu);
            dp1.push_back((double)(h[2*(4*g+1)+1] - h[2*(4*g+1)]) / tpu);
            gp1.push_back((double)((long long)h[2*(4*g+1)] - (long long)h[2*(4*g+0)+1]) / tpu);
            gp2.push_back((double)((long long)h[2*(4*g+2)] - (long long)h[2*(4*g+1)+1]) / tpu);
            if (g + 1 < G) grp.push_back((double)((long long)h[2*(4*(g+1)+0)] - (long long)h[2*(4*g+0)]) / tpu);
        }
        double act_l = med(dl), m_dp1 = med(dp1), m_gp1 = med(gp1), m_gp2 = med(gp2), m_grp = med(grp);
        if (act_l <= 0.0) {
            fprintf(stderr, "Invalid measured L duration (%.2f us) for target %d us\n", act_l, du);
            return 1;
        }
        bool stalled = (m_dp1 > 50.0 || m_gp1 > 50.0 || m_gp2 > 50.0);
        printf("L=%5d us (actual=%7.1f us) | P+1 dur=%5.1f gap=%5.1f us | P+2 gap=%6.1f us | grp=%7.1f us | %s\n",
               du, act_l, m_dp1, m_gp1, m_gp2, m_grp, stalled ? "STALL_PRESENT" : "OK");
    }
    (void)hipFree(d_ts);
    return 0;
}
