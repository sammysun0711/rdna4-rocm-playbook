#include <hip/hip_runtime.h>
extern "C" __global__ void spin1(unsigned long long* ts, unsigned long long dur_ticks) {
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < dur_ticks) {}
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}
extern "C" __global__ void probe1(unsigned long long* ts) {
    unsigned long long t0 = wall_clock64();
    __threadfence_block();
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}
