// Tests: (A) HIP eager LPPP (1 block), (B) HIP Graph LPPP (1 block),
//        (C) Raw HSA AQL queue (ZERO HIP dispatch!) with:
//            - barrier=1, signal=0, fence=AGENT
//            - barrier=0, signal=0, fence=NONE
//            - barrier=1, signal=VALID, fence=SYSTEM
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void report_lppp(const char* label, const std::vector<unsigned long long>& h, int G, double tpu) {
    printf("  [%s]\n", label);
    const char* nm[] = {"L  ", "P+1", "P+2", "P+3"};
    for (int pos = 0; pos < 4; ++pos) {
        std::vector<double> vd, vg;
        for (int g = 2; g < G; ++g) {
            int idx = 4 * g + pos;
            vd.push_back((h[2*idx+1] - h[2*idx]) / tpu);
            vg.push_back((double)((long long)h[2*idx] - (long long)h[2*(idx-1)+1]) / tpu);
        }
        printf("    %s: dur_p50=%7.1f us | gap_before_p50=%7.1f us\n", nm[pos], med(vd), med(vg));
    }
}

int main() {
    int clk_khz = 100000;
    CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeWallClockRate, 0));
    double tpu = clk_khz / 1000.0;
    const int G = 12, M = G * 4;
    unsigned long long* d_ts; CK(hipMalloc(&d_ts, 2 * M * 8));
    std::vector<unsigned long long> h_ts(2 * M);

    // Warmup
    spin1<<<1, 32>>>(d_ts, (unsigned long long)(500 * tpu));
    CK(hipDeviceSynchronize());

    // (A) HIP Eager LPPP (L = 900 us vs 1500 us)
    printf("=== (A) HIP Eager LPPP (1 block, 32 threads) ===\n");
    for (int du : {900, 1500}) {
        unsigned long long dt = (unsigned long long)(du * tpu);
        for (int g = 0; g < G; ++g) {
            spin1<<<1, 32>>>(d_ts + 2*(4*g+0), dt);
            probe1<<<1, 32>>>(d_ts + 2*(4*g+1));
            probe1<<<1, 32>>>(d_ts + 2*(4*g+2));
            probe1<<<1, 32>>>(d_ts + 2*(4*g+3));
        }
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h_ts.data(), d_ts, 2 * M * 8, hipMemcpyDeviceToHost));
        char buf[64]; snprintf(buf, sizeof(buf), "HIP Eager L=%dus", du);
        report_lppp(buf, h_ts, G, tpu);
    }

    // (B) HIP Graph LPPP (L = 1500 us)
    printf("\n=== (B) HIP Graph LPPP (1 block, L=1500 us) ===\n");
    {
        hipStream_t st; CK(hipStreamCreate(&st));
        hipGraph_t gr; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
        unsigned long long dt = (unsigned long long)(1500 * tpu);
        for (int g = 0; g < G; ++g) {
            spin1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+0), dt);
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+1));
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+2));
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+3));
        }
        CK(hipStreamEndCapture(st, &gr));
        CK(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        CK(hipGraphLaunch(ge, st));
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(h_ts.data(), d_ts, 2 * M * 8, hipMemcpyDeviceToHost));
        report_lppp("HIP Graph L=1500us", h_ts, G, tpu);
        CK(hipGraphExecDestroy(ge)); CK(hipGraphDestroy(gr)); CK(hipStreamDestroy(st));
    }

    // (C) Test HIP Eager with hipStreamCreateWithPriority (high vs low) and hipStreamNonBlocking
    printf("\n=== (C) HIP High-Priority NonBlocking Stream (L=1500 us) ===\n");
    {
        int least, greatest;
        CK(hipDeviceGetStreamPriorityRange(&least, &greatest));
        hipStream_t st; CK(hipStreamCreateWithPriority(&st, hipStreamNonBlocking, greatest));
        unsigned long long dt = (unsigned long long)(1500 * tpu);
        for (int g = 0; g < G; ++g) {
            spin1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+0), dt);
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+1));
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+2));
            probe1<<<1, 32, 0, st>>>(d_ts + 2*(4*g+3));
        }
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(h_ts.data(), d_ts, 2 * M * 8, hipMemcpyDeviceToHost));
        report_lppp("HIP HighPrio Stream L=1500us", h_ts, G, tpu);
        CK(hipStreamDestroy(st));
    }

    CK(hipFree(d_ts));
    return 0;
}
