#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

__global__ void __launch_bounds__(256) spin_k(
    unsigned long long* ts, float* sink, unsigned long long dur_ticks
) {
    const unsigned long long t0 = wall_clock64();
    float a = (float)threadIdx.x + 1.0f, b = a * 0.99f;
    while (wall_clock64() - t0 < dur_ticks) {
        for (int u = 0; u < 16; ++u) { a = fmaf(a, 0.9999f, 0.5f); b = fmaf(b, 0.9998f, 0.4f); }
    }
    if (a + b == 123456.7f) sink[0] = a + b;
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMin(&ts[0], t0);
        atomicMax(&ts[1], wall_clock64());
    }
}

__global__ void probe_k(unsigned long long* ts) {
    unsigned long long t0 = wall_clock64();
    __threadfence_block();
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}

static double med(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    int clk_khz = 100000;
    CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeWallClockRate, 0));
    double ticks_per_us = clk_khz / 1000.0;
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    printf("Device: %s (%s), %d CUs, wall_clock=%.2f MHz\n", pr.name, pr.gcnArchName, pr.multiProcessorCount, ticks_per_us);

    float* sink; CK(hipMalloc(&sink, 4));
    const int N = 40;
    unsigned long long* d_ts; CK(hipMalloc(&d_ts, 2 * N * sizeof(unsigned long long)));
    std::vector<unsigned long long> h_ts(2 * N);

    // Warmup
    for (int i = 0; i < 5; ++i) spin_k<<<32, 256>>>(d_ts, sink, (unsigned long long)(500 * ticks_per_us));
    CK(hipDeviceSynchronize());

    // TEST 1: LLLL duration sweep (single stream, 32 blocks, no host sync)
    printf("\n=== TEST 1: Back-to-back LLLL duration sweep (single stream, 32 blocks, N=%d) ===\n", N);
    printf("%8s | %9s | %9s | %9s | %11s\n", "req_us", "dur_p50", "gap_p50", "s2s_p50", "event_ms/it");
    int durs[] = {500, 800, 950, 980, 1000, 1020, 1050, 1100, 1500, 2000, 4000};
    hipEvent_t ev0, ev1; CK(hipEventCreate(&ev0)); CK(hipEventCreate(&ev1));
    for (int du : durs) {
        for (int i = 0; i < N; ++i) { h_ts[2*i] = ~0ULL; h_ts[2*i+1] = 0ULL; }
        CK(hipMemcpy(d_ts, h_ts.data(), 2 * N * 8, hipMemcpyHostToDevice));
        unsigned long long dt = (unsigned long long)(du * ticks_per_us);
        CK(hipEventRecord(ev0));
        for (int i = 0; i < N; ++i) spin_k<<<32, 256>>>(d_ts + 2 * i, sink, dt);
        CK(hipEventRecord(ev1)); CK(hipEventSynchronize(ev1));
        float tot_ms = 0; CK(hipEventElapsedTime(&tot_ms, ev0, ev1));
        CK(hipMemcpy(h_ts.data(), d_ts, 2 * N * 8, hipMemcpyDeviceToHost));
        std::vector<double> vd, vg, vs;
        for (int i = 5; i < N; ++i) {
            vd.push_back((h_ts[2*i+1] - h_ts[2*i]) / ticks_per_us);
            vg.push_back((double)((long long)h_ts[2*i] - (long long)h_ts[2*(i-1)+1]) / ticks_per_us);
            vs.push_back((h_ts[2*i] - h_ts[2*(i-1)]) / ticks_per_us);
        }
        printf("%8d | %7.1f us | %7.1f us | %7.1f us | %9.1f us\n", du, med(vd), med(vg), med(vs), tot_ms * 1e3 / N);
    }

    // TEST 2: LPPP pattern (1 long + 3 tiny 1-thread probe kernels) for L = 900 us vs 2000 us
    printf("\n=== TEST 2: LPPP pattern (1 long + 3 1-thread probes, 10 groups) ===\n");
    for (int du : {900, 2000}) {
        const int G = 10, M = G * 4;
        for (int i = 0; i < M; ++i) { h_ts[2*i] = ~0ULL; h_ts[2*i+1] = 0ULL; }
        CK(hipMemcpy(d_ts, h_ts.data(), 2 * M * 8, hipMemcpyHostToDevice));
        unsigned long long dt = (unsigned long long)(du * ticks_per_us);
        for (int g = 0; g < G; ++g) {
            spin_k<<<32, 256>>>(d_ts + 2*(4*g+0), sink, dt);
            probe_k<<<1, 1>>>(d_ts + 2*(4*g+1));
            probe_k<<<1, 1>>>(d_ts + 2*(4*g+2));
            probe_k<<<1, 1>>>(d_ts + 2*(4*g+3));
        }
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h_ts.data(), d_ts, 2 * M * 8, hipMemcpyDeviceToHost));
        printf("  L=%d us:\n", du);
        for (int pos = 0; pos < 4; ++pos) {
            std::vector<double> vd, vg;
            for (int g = 2; g < G; ++g) {
                int idx = 4*g + pos;
                vd.push_back((h_ts[2*idx+1] - h_ts[2*idx]) / ticks_per_us);
                vg.push_back((double)((long long)h_ts[2*idx] - (long long)h_ts[2*(idx-1)+1]) / ticks_per_us);
            }
            const char* nm[] = {"L  ", "P+1", "P+2", "P+3"};
            printf("    %s: dur_p50=%7.1f us | gap_before_p50=%7.1f us\n", nm[pos], med(vd), med(vg));
        }
    }

    // TEST 3: Two independent non-blocking streams!
    // Stream 0 runs 10 back-to-back 2000 us kernels (16 blocks = half GPU);
    // Stream 1 concurrently runs 30 back-to-back 500 us kernels (16 blocks = other half of GPU).
    printf("\n=== TEST 3: Two independent streams (S0: 2000 us x 10, S1: 500 us x 30, 16 blocks each) ===\n");
    hipStream_t s0, s1;
    CK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    unsigned long long *ts0, *ts1;
    CK(hipMalloc(&ts0, 2 * 10 * 8)); CK(hipMalloc(&ts1, 2 * 30 * 8));
    std::vector<unsigned long long> h0(20, 0), h1(60, 0);
    for (int i = 0; i < 10; ++i) h0[2*i] = ~0ULL;
    for (int i = 0; i < 30; ++i) h1[2*i] = ~0ULL;
    CK(hipMemcpy(ts0, h0.data(), 20*8, hipMemcpyHostToDevice));
    CK(hipMemcpy(ts1, h1.data(), 60*8, hipMemcpyHostToDevice));
    for (int i = 0; i < 10; ++i) spin_k<<<16, 256, 0, s0>>>(ts0 + 2*i, sink, (unsigned long long)(2000 * ticks_per_us));
    for (int i = 0; i < 30; ++i) spin_k<<<16, 256, 0, s1>>>(ts1 + 2*i, sink, (unsigned long long)(500 * ticks_per_us));
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(h0.data(), ts0, 20*8, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), ts1, 60*8, hipMemcpyDeviceToHost));
    std::vector<double> g0, d0, g1, d1;
    for (int i = 1; i < 10; ++i) {
        d0.push_back((h0[2*i+1] - h0[2*i]) / ticks_per_us);
        g0.push_back((double)((long long)h0[2*i] - (long long)h0[2*(i-1)+1]) / ticks_per_us);
    }
    double g1_max = 0;
    for (int i = 1; i < 30; ++i) {
        d1.push_back((h1[2*i+1] - h1[2*i]) / ticks_per_us);
        double gp = (double)((long long)h1[2*i] - (long long)h1[2*(i-1)+1]) / ticks_per_us;
        g1.push_back(gp);
        if (gp > g1_max) g1_max = gp;
    }
    printf("  S0 (2000 us): dur_p50=%7.1f us | gap_p50=%7.1f us\n", med(d0), med(g0));
    printf("  S1 ( 500 us): dur_p50=%7.1f us | gap_p50=%7.1f us | gap_max=%7.1f us\n", med(d1), med(g1), g1_max);

    CK(hipStreamDestroy(s0)); CK(hipStreamDestroy(s1));
    CK(hipFree(ts0)); CK(hipFree(ts1)); CK(hipFree(d_ts)); CK(hipFree(sink));
    return 0;
}
