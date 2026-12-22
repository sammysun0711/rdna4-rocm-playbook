#include <hip/hip_runtime.h>
extern "C" __global__ void spin_flag(unsigned long long* ts, unsigned long long dur_ticks, volatile int* wait_flag, int wait_val, volatile int* done_flag, int done_val) {
    if (wait_flag && threadIdx.x == 0) {
        while (__hip_atomic_load((int*)wait_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < wait_val) {}
    }
    __syncthreads();
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < dur_ticks) {}
    unsigned long long t1 = wall_clock64();
    if (threadIdx.x == 0) {
        ts[0] = t0; ts[1] = t1;
        if (done_flag) __hip_atomic_store((int*)done_flag, done_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
