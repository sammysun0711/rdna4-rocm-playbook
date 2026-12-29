// Max-TFLOPS FP8 (E4M3FN) GEMM Kernel for AMD Radeon RX 9070 XT (gfx1201 / RDNA4)
//
// Computes: C[M, N] (bf16, row-major) = (A[M, K] * scale_a[M, 1]) @ (B[N, K] * scale_b[N, 1])^T
//           with FP32 WMMA accumulation (v_wmma_f32_16x16x16_fp8_fp8).
//
// Architecture Highlights:
// - Hybrid B-Preshuffle:
//     * A[M, K] (standard row-major FP8, no preshuffle) is double-buffered in LDS
//       with PAD=2 uint2 stride padding (zero LDS bank conflicts on both loads and stores,
//       preserving constant offsets for LLVM ds_load_2addr_b64 / ds_store_2addr_b64 fusion).
//     * B[N, K] (offline preshuffled once to B_shuf[N/64, K/32, 4, 32, 16B]) is loaded
//       directly from GMEM/L2/L1 -> VGPR via 100% coalesced global_load_b128 (2 KB contiguous
//       blocks per wave per k32 step, sequential +2 KB streaming, ZERO LDS for B).
// - Branchless 2-stage unrolled K-loop with peeled prologue/epilogue.
// - Per-token scale_a[M] and per-channel scale_b[N] fused into epilogue (zero K-loop overhead).
// - Achieves ~93% of theoretical WMMA peak at sustained power-capped SCLK (~261-271 TFLOPS on
//   random FP8 data @ 317 W TBP; >330 TFLOPS when not power-throttled).
//
// Compile:
//   hipcc -O3 --offload-arch=gfx1201 fp8_gemm_gfx1201.hip -o fp8_gemm_gfx1201

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>

using v2i32 = int __attribute__((ext_vector_type(2)));
using v8f32 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__global__ void init_random_fp8(uint8_t* dst, size_t n, uint32_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t x = (uint32_t)idx * 1664525u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
        uint8_t sign = (x & 1) << 7;
        uint8_t exp  = (3 + ((x >> 1) % 5)) << 3;
        uint8_t mant = (x >> 5) & 7;
        dst[idx] = sign | exp | mant;
    }
}

__global__ void init_scales(float* dst, int n, uint32_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t x = (uint32_t)idx * 1664525u + seed;
        x ^= x >> 16;
        dst[idx] = 0.5f + ((x & 0xFF) / 255.0f);
    }
}

// Offline weight preshuffle: B[N, K] (row-major FP8) -> B_shuf[N/64, K/32, 4, 32, 16B]
__global__ void preshuffle_b_n64k32_kernel(
    const uint8_t* __restrict__ B,
    uint4* __restrict__ B_shuf,
    int N, int K
) {
    int n64 = blockIdx.x;
    int k32 = blockIdx.y;
    int tn  = threadIdx.y;
    int lane = threadIdx.x;
    int idx16 = lane & 15;
    int half = lane >> 4;

    int row = (n64 * 4 + tn) * 16 + idx16;
    int k0 = k32 * 32 + half * 8;
    int k1 = k0 + 16;

    uint2 v0 = *reinterpret_cast<const uint2*>(B + (size_t)row * K + k0);
    uint2 v1 = *reinterpret_cast<const uint2*>(B + (size_t)row * K + k1);

    size_t out_idx = (((size_t)n64 * (K / 32) + k32) * 4 + tn) * 32 + lane;
    B_shuf[out_idx] = make_uint4(v0.x, v0.y, v1.x, v1.y);
}

template <int BM, int BN, int BK, int WM, int WN, int GROUP_SIZE, bool SWIZZLE_N, int PAD, int MIN_BLOCKS>
__global__ __launch_bounds__((WM * WN * 32), MIN_BLOCKS)
void fp8_gemm_bpreshuf_scaled(
    const uint8_t* __restrict__ A,
    const uint4* __restrict__ B_shuf,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    uint16_t* __restrict__ C,
    int M, int N, int K
) {
    static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
    constexpr int NUM_WAVES = WM * WN;
    constexpr int THREADS = NUM_WAVES * 32;
    constexpr int TM = BM / (WM * 16);
    constexpr int TN = BN / (WN * 16);
    static_assert(TN == 4, "B_shuf n64k32 layout requires TN == 4");
    constexpr int K_CHUNKS = BK / 8;
    constexpr int K_PAIRS = BK / 32;
    constexpr int K_VEC = BK / 16;
    constexpr int A_LOADS = (BM * BK) / (16 * THREADS);

    int num_tiles_m = M / BM;
    int num_tiles_n = N / BN;
    int pid = blockIdx.x;
    int tile_m, tile_n;
    if constexpr (!SWIZZLE_N) {
        int num_pid_in_group = GROUP_SIZE * num_tiles_n;
        int group_id = pid / num_pid_in_group;
        int first_pid_m = group_id * GROUP_SIZE;
        int group_size_m = min(num_tiles_m - first_pid_m, GROUP_SIZE);
        tile_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
        tile_n = (pid % num_pid_in_group) / group_size_m;
    } else {
        int num_pid_in_group = GROUP_SIZE * num_tiles_m;
        int group_id = pid / num_pid_in_group;
        int first_pid_n = group_id * GROUP_SIZE;
        int group_size_n = min(num_tiles_n - first_pid_n, GROUP_SIZE);
        tile_n = first_pid_n + ((pid % num_pid_in_group) % group_size_n);
        tile_m = (pid % num_pid_in_group) / group_size_n;
    }

    int tid = threadIdx.x;
    int wave_id = tid >> 5;
    int lane_id = tid & 31;
    int wave_m = wave_id / WN;
    int wave_n = wave_id % WN;
    int lane_idx16 = lane_id & 15;
    int lane_half = lane_id >> 4;

    __shared__ uint2 smem_A[2][K_CHUNKS][BM + PAD];

    v8f32 acc[TM][4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* A_tile = A + (size_t)(tile_m * BM) * K;
    uint32_t a_off[A_LOADS]; int a_row[A_LOADS], a_kv[A_LOADS];
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        int idx = tid + i * THREADS;
        a_row[i] = idx / K_VEC; a_kv[i] = idx % K_VEC;
        a_off[i] = (uint32_t)a_row[i] * (uint32_t)K + (uint32_t)a_kv[i] * 16u;
    }

    int n64 = (tile_n * BN) / 64 + wave_n;
    const uint4* b_ptr = B_shuf + ((size_t)n64 * (K >> 5)) * 128 + lane_id;

    uint4 reg_A[A_LOADS];
    uint4 reg_B[2][4];

    auto load_gmem_A = [&](int kt) __attribute__((always_inline)) {
        const uint8_t* Ac = A_tile + (uint32_t)kt * BK;
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i)
            reg_A[i] = *reinterpret_cast<const uint4*>(Ac + a_off[i]);
    };
    auto store_lds_A = [&](auto stage_tag) __attribute__((always_inline)) {
        constexpr int S = decltype(stage_tag)::value;
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            smem_A[S][a_kv[i] * 2 + 0][a_row[i]] = make_uint2(reg_A[i].x, reg_A[i].y);
            smem_A[S][a_kv[i] * 2 + 1][a_row[i]] = make_uint2(reg_A[i].z, reg_A[i].w);
        }
    };
    auto load_next_B = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            reg_B[buf][j] = b_ptr[j * 32];
        b_ptr += 128;
    };

    int wave_m_off = wave_m * (TM * 16) + lane_idx16;

    auto compute_stage_full = [&](auto stage_tag, int next_kt) __attribute__((always_inline)) {
        constexpr int S = decltype(stage_tag)::value;
        load_gmem_A(next_kt);
        #pragma unroll
        for (int kp = 0; kp < K_PAIRS; ++kp) {
            int cur_b = kp & 1, nxt_b = cur_b ^ 1;
            load_next_B(nxt_b);

            int kc0 = (kp * 4 + 0) + lane_half;
            int kc1 = (kp * 4 + 2) + lane_half;
            v2i32 a0[TM], a1[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                uint2 v = smem_A[S][kc0][wave_m_off + i * 16];
                a0[i] = {static_cast<int>(v.x), static_cast<int>(v.y)};
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                uint2 v = smem_A[S][kc1][wave_m_off + i * 16];
                a1[i] = {static_cast<int>(v.x), static_cast<int>(v.y)};
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v2i32 bf0 = {static_cast<int>(reg_B[cur_b][j].x), static_cast<int>(reg_B[cur_b][j].y)};
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0[i], bf0, acc[i][j]);
                }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v2i32 bf1 = {static_cast<int>(reg_B[cur_b][j].z), static_cast<int>(reg_B[cur_b][j].w)};
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1[i], bf1, acc[i][j]);
                }
        }
    };

    auto compute_stage_last = [&](auto stage_tag) __attribute__((always_inline)) {
        constexpr int S = decltype(stage_tag)::value;
        #pragma unroll
        for (int kp = 0; kp < K_PAIRS; ++kp) {
            int cur_b = kp & 1, nxt_b = cur_b ^ 1;
            if (kp + 1 < K_PAIRS) load_next_B(nxt_b);

            int kc0 = (kp * 4 + 0) + lane_half;
            int kc1 = (kp * 4 + 2) + lane_half;
            v2i32 a0[TM], a1[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                uint2 v = smem_A[S][kc0][wave_m_off + i * 16];
                a0[i] = {static_cast<int>(v.x), static_cast<int>(v.y)};
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                uint2 v = smem_A[S][kc1][wave_m_off + i * 16];
                a1[i] = {static_cast<int>(v.x), static_cast<int>(v.y)};
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v2i32 bf0 = {static_cast<int>(reg_B[cur_b][j].x), static_cast<int>(reg_B[cur_b][j].y)};
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0[i], bf0, acc[i][j]);
                }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v2i32 bf1 = {static_cast<int>(reg_B[cur_b][j].z), static_cast<int>(reg_B[cur_b][j].w)};
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1[i], bf1, acc[i][j]);
                }
        }
    };

    using S0 = std::integral_constant<int, 0>;
    using S1 = std::integral_constant<int, 1>;
    int num_k_tiles = K / BK;

    load_gmem_A(0);
    load_next_B(0);
    store_lds_A(S0{});
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles - 2; kt += 2) {
        compute_stage_full(S0{}, kt + 1);
        store_lds_A(S1{});
        __syncthreads();

        compute_stage_full(S1{}, kt + 2);
        store_lds_A(S0{});
        __syncthreads();
    }
    compute_stage_full(S0{}, num_k_tiles - 1);
    store_lds_A(S1{});
    __syncthreads();
    compute_stage_last(S1{});

    // Fused per-token scale_a[M] * per-channel scale_b[N] epilogue + coalesced BF16 store
    int c_m_base = tile_m * BM + wave_m * (TM * 16) + lane_half * 8;
    int c_n_base = tile_n * BN + wave_n * 64 + lane_idx16;

    float sb[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sb[j] = scale_b[c_n_base + j * 16];

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        float sa[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sa[r] = scale_a[c_m_base + i * 16 + r];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = c_n_base + j * 16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row = c_m_base + i * 16 + r;
                C[(size_t)row * N + col] = f32_to_bf16(acc[i][j][r] * sa[r] * sb[j]);
            }
        }
    }
}

float e4m3_to_f32(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 0xF, m = x & 0x7;
    float val = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return s ? -val : val;
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16; float f; std::memcpy(&f, &u, 4); return f;
}

template <int BM, int BN, int BK, int WM, int WN, int G, bool SN, int PAD, int MB>
double bench_rotating(
    const char* name,
    const std::vector<uint8_t*>& dA_slots,
    const std::vector<uint4*>& dB_slots,
    const std::vector<float*>& dsa_slots,
    const std::vector<float*>& dsb_slots,
    const std::vector<uint16_t*>& dC_slots,
    int M, int N, int K, int cold_iters, int iters, bool back_to_back = false
) {
    int grid = (M / BM) * (N / BN);
    int threads = WM * WN * 32;
    int num_slots = (int)dA_slots.size();

    // Cold warmup iterations (stabilize GPU SCLK, power, and thermal state)
    for (int i = 0; i < cold_iters; ++i) {
        int slot = i % num_slots;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<BM, BN, BK, WM, WN, G, SN, PAD, MB>),
                           dim3(grid), dim3(threads), 0, 0,
                           dA_slots[slot], dB_slots[slot], dsa_slots[slot], dsb_slots[slot], dC_slots[slot], M, N, K);
    }
    (void)hipDeviceSynchronize();

    // Default: per-iter-sync timing (isolates single-kernel compute efficiency without the
    // gfx1201 >= 1.05 ms post-dispatch idle stall tracked in ROCm/rocm-systems#13775).
    // Pass --back_to_back for queued back-to-back aggregate timing.
    printf("[BEGIN_KERNEL] %s\n", name);
    fflush(stdout);
    hipEvent_t s, e;
    (void)hipEventCreate(&s);
    (void)hipEventCreate(&e);
    double mean_ms = 0.0, med_ms = 0.0, p10_ms = 0.0, p90_ms = 0.0;
    if (back_to_back) {
        (void)hipEventRecord(s);
        for (int i = 0; i < iters; ++i) {
            int slot = i % num_slots;
            hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<BM, BN, BK, WM, WN, G, SN, PAD, MB>),
                               dim3(grid), dim3(threads), 0, 0,
                               dA_slots[slot], dB_slots[slot], dsa_slots[slot], dsb_slots[slot], dC_slots[slot], M, N, K);
        }
        (void)hipEventRecord(e);
        (void)hipEventSynchronize(e);
        printf("[END_KERNEL] %s\n", name);
        fflush(stdout);
        float total_ms = 0.f;
        (void)hipEventElapsedTime(&total_ms, s, e);
        mean_ms = total_ms / (double)iters;

        int stat_iters = std::min(iters, 100);
        std::vector<hipEvent_t> evs(stat_iters + 1);
        for (int i = 0; i <= stat_iters; ++i) (void)hipEventCreate(&evs[i]);
        (void)hipEventRecord(evs[0]);
        for (int i = 0; i < stat_iters; ++i) {
            int slot = i % num_slots;
            hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<BM, BN, BK, WM, WN, G, SN, PAD, MB>),
                               dim3(grid), dim3(threads), 0, 0,
                               dA_slots[slot], dB_slots[slot], dsa_slots[slot], dsb_slots[slot], dC_slots[slot], M, N, K);
            (void)hipEventRecord(evs[i + 1]);
        }
        (void)hipEventSynchronize(evs[stat_iters]);
        std::vector<float> times(stat_iters);
        for (int i = 0; i < stat_iters; ++i) (void)hipEventElapsedTime(&times[i], evs[i], evs[i + 1]);
        for (int i = 0; i <= stat_iters; ++i) (void)hipEventDestroy(evs[i]);
        std::sort(times.begin(), times.end());
        med_ms = times[stat_iters / 2];
        p10_ms = times[stat_iters / 10];
        p90_ms = times[(stat_iters * 9) / 10];
    } else {
        std::vector<float> times(iters);
        double sum_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            int slot = i % num_slots;
            (void)hipEventRecord(s);
            hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<BM, BN, BK, WM, WN, G, SN, PAD, MB>),
                               dim3(grid), dim3(threads), 0, 0,
                               dA_slots[slot], dB_slots[slot], dsa_slots[slot], dsb_slots[slot], dC_slots[slot], M, N, K);
            (void)hipEventRecord(e);
            (void)hipEventSynchronize(e);
            (void)hipEventElapsedTime(&times[i], s, e);
            sum_ms += times[i];
        }
        printf("[END_KERNEL] %s\n", name);
        fflush(stdout);
        mean_ms = sum_ms / (double)iters;
        std::sort(times.begin(), times.end());
        med_ms = times[iters / 2];
        p10_ms = times[iters / 10];
        p90_ms = times[(iters * 9) / 10];
    }
    double mean_tflops = (2.0 * M * N * K) / (mean_ms * 1e-3) / 1e12;
    double med_tflops = (2.0 * M * N * K) / (med_ms * 1e-3) / 1e12;

    printf("  %-36s | slots=%2d | mean %7.3f ms (%6.2f TFLOPS) | med %7.3f ms (%6.2f TFLOPS) | p10=%.3f p90=%.3f ms\n",
           name, num_slots, mean_ms, mean_tflops, med_ms, med_tflops, p10_ms, p90_ms);
    fflush(stdout);
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    return mean_tflops;
}

int main(int argc, char** argv) {
    int rotating_mib = 512;
    int cold_iters = 80;
    int iters_override = 0;
    int min_slots = 1;
    bool const_data = false;
    bool back_to_back = false;
    int filt_m = 0, filt_n = 0, filt_k = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--rotating") == 0 && i + 1 < argc) rotating_mib = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cold_iters") == 0 && i + 1 < argc) cold_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--min_slots") == 0 && i + 1 < argc) min_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--const_data") == 0) const_data = true;
        else if (strcmp(argv[i], "--back_to_back") == 0) back_to_back = true;
        else if (strcmp(argv[i], "--shape") == 0 && i + 1 < argc) sscanf(argv[++i], "%dx%dx%d", &filt_m, &filt_n, &filt_k);
    }

    // 1. Accuracy check with random FP8 + random per-token/per-channel scales
    {
        int M = 512, N = 512, K = 512;
        uint8_t *dA, *dB; uint4 *dB_shuf; float *dsa, *dsb; uint16_t *dC;
        (void)hipMalloc(&dA, M * K); (void)hipMalloc(&dB, N * K); (void)hipMalloc(&dB_shuf, N * K);
        (void)hipMalloc(&dsa, M * 4); (void)hipMalloc(&dsb, N * 4); (void)hipMalloc(&dC, M * N * 2);
        hipLaunchKernelGGL(init_random_fp8, dim3((M*K+255)/256), dim3(256), 0, 0, dA, (size_t)M*K, 1234u);
        hipLaunchKernelGGL(init_random_fp8, dim3((N*K+255)/256), dim3(256), 0, 0, dB, (size_t)N*K, 5678u);
        hipLaunchKernelGGL(init_scales, dim3((M+255)/256), dim3(256), 0, 0, dsa, M, 111u);
        hipLaunchKernelGGL(init_scales, dim3((N+255)/256), dim3(256), 0, 0, dsb, N, 222u);
        hipLaunchKernelGGL(preshuffle_b_n64k32_kernel, dim3(N/64, K/32), dim3(32, 4), 0, 0, dB, dB_shuf, N, K);
        (void)hipDeviceSynchronize();

        std::vector<uint8_t> hA(M * K), hB(N * K);
        std::vector<float> hsa(M), hsb(N);
        (void)hipMemcpy(hA.data(), dA, M * K, hipMemcpyDeviceToHost);
        (void)hipMemcpy(hB.data(), dB, N * K, hipMemcpyDeviceToHost);
        (void)hipMemcpy(hsa.data(), dsa, M * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(hsb.data(), dsb, N * 4, hipMemcpyDeviceToHost);

        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128, 256, 128, 2, 4, 8, true, 2, 1>),
                           dim3((M/128)*(N/256)), dim3(256), 0, 0, dA, dB_shuf, dsa, dsb, dC, M, N, K);
        (void)hipDeviceSynchronize();
        std::vector<uint16_t> hC(M * N);
        (void)hipMemcpy(hC.data(), dC, M * N * 2, hipMemcpyDeviceToHost);

        float max_err = 0.f, max_rel = 0.f;
        int non_finite = 0;
        for (int i = 0; i < 32; ++i)
            for (int j = 0; j < 32; ++j) {
                int r = (i * 17) % M, c = (j * 23) % N;
                float ref = 0.f;
                for (int k = 0; k < K; ++k) ref += e4m3_to_f32(hA[r * K + k]) * e4m3_to_f32(hB[c * K + k]);
                ref *= hsa[r] * hsb[c];
                float got = bf16_to_f32(hC[r * N + c]);
                if (!std::isfinite(got) || !std::isfinite(ref)) {
                    non_finite++;
                    continue;
                }
                float err = fabsf(got - ref);
                max_err = fmaxf(max_err, err);
                if (fabsf(ref) > 1.0f) max_rel = fmaxf(max_rel, err / fabsf(ref));
            }
        bool pass = (non_finite == 0) && (max_rel < 0.01f);
        printf("Accuracy check (512x512x512, random FP8 + per-tok/ch scales): max_abs_err=%.6f, max_rel_err=%.6f, non_finite=%d %s\n",
               max_err, max_rel, non_finite, pass ? "PASS" : "FAIL");
        fflush(stdout);
        (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dB_shuf); (void)hipFree(dsa); (void)hipFree(dsb); (void)hipFree(dC);
        if (!pass) return 1;
    }

    // 2. Rotating-buffer benchmark matching hipblaslt-bench (--rotating, --cold_iters, --iters)
    int shapes[][3] = {
        {4096, 4096, 4096},
        {8192, 1024, 2048},
        {8192, 8192, 8192},
        {16384, 16384, 8192},
        {16384, 16384, 16384},
        {16384, 16384, 32768},
    };
    for (auto& s : shapes) {
        int M = s[0], N = s[1], K = s[2];
        if (filt_m > 0 && (M != filt_m || N != filt_n || K != filt_k)) continue;
        size_t bytes_a = (size_t)M * K;
        size_t bytes_b = (size_t)N * K;
        size_t bytes_c = (size_t)M * N * 2;
        size_t problem_bytes = bytes_a + bytes_b + bytes_c;
        size_t rot_bytes = (size_t)rotating_mib * 1024ULL * 1024ULL;
        int num_slots = 1;
        if (rotating_mib > 0) {
            num_slots = (int)((rot_bytes + problem_bytes - 1) / problem_bytes);
            if (num_slots < min_slots) num_slots = min_slots;
            // Cap total allocation to <= 6 GB so it safely fits in 16 GB VRAM
            while (num_slots > 1 && (size_t)num_slots * problem_bytes > 6ULL * 1024 * 1024 * 1024) {
                num_slots--;
            }
        }

        int iters = iters_override > 0 ? iters_override : ((M <= 4096) ? 1000 : (M <= 8192 ? 200 : (K <= 8192 ? 150 : 60)));
        printf("\n=== Shape %dx%dx%d | problem=%.0f MiB | rotating=%d MiB => %d slots (total %.0f MiB) | cold=%d iters=%d ===\n",
               M, N, K, problem_bytes / (1024.0 * 1024.0), rotating_mib, num_slots,
               (num_slots * problem_bytes) / (1024.0 * 1024.0), cold_iters, iters);
        fflush(stdout);

        uint8_t* dB_tmp = nullptr;
        (void)hipMalloc(&dB_tmp, bytes_b);
        std::vector<uint8_t*> dA_slots(num_slots);
        std::vector<uint4*>   dB_slots(num_slots);
        std::vector<float*>   dsa_slots(num_slots), dsb_slots(num_slots);
        std::vector<uint16_t*> dC_slots(num_slots);

        for (int sl = 0; sl < num_slots; ++sl) {
            (void)hipMalloc(&dA_slots[sl], bytes_a);
            (void)hipMalloc(&dB_slots[sl], bytes_b);
            (void)hipMalloc(&dsa_slots[sl], M * 4);
            (void)hipMalloc(&dsb_slots[sl], N * 4);
            (void)hipMalloc(&dC_slots[sl], bytes_c);
            if (const_data) {
                (void)hipMemset(dA_slots[sl], 0x38, bytes_a); // 1.0 in e4m3fn
                (void)hipMemset(dB_tmp, 0x38, bytes_b);
            } else {
                hipLaunchKernelGGL(init_random_fp8, dim3((bytes_a + 255) / 256), dim3(256), 0, 0, dA_slots[sl], bytes_a, 1234u + sl * 97u);
                hipLaunchKernelGGL(init_random_fp8, dim3((bytes_b + 255) / 256), dim3(256), 0, 0, dB_tmp, bytes_b, 5678u + sl * 131u);
            }
            hipLaunchKernelGGL(preshuffle_b_n64k32_kernel, dim3(N / 64, K / 32), dim3(32, 4), 0, 0, dB_tmp, dB_slots[sl], N, K);
            hipLaunchKernelGGL(init_scales, dim3((M + 255) / 256), dim3(256), 0, 0, dsa_slots[sl], M, 111u + sl);
            hipLaunchKernelGGL(init_scales, dim3((N + 255) / 256), dim3(256), 0, 0, dsb_slots[sl], N, 222u + sl);
        }
        (void)hipFree(dB_tmp);
        (void)hipDeviceSynchronize();

        bench_rotating<128, 256, 128, 2, 4, 8, false, 2, 1>("B-Preshuffle 128x256x128_2x4_gm8", dA_slots, dB_slots, dsa_slots, dsb_slots, dC_slots, M, N, K, cold_iters, iters, back_to_back);
        bench_rotating<128, 256, 128, 2, 4, 8, true,  2, 1>("B-Preshuffle 128x256x128_2x4_gn8", dA_slots, dB_slots, dsa_slots, dsb_slots, dC_slots, M, N, K, cold_iters, iters, back_to_back);
        bench_rotating<128, 256,  64, 2, 4, 8, true,  2, 2>("B-Preshuffle 128x256x64_2x4_gn8",  dA_slots, dB_slots, dsa_slots, dsb_slots, dC_slots, M, N, K, cold_iters, iters, back_to_back);

        for (int sl = 0; sl < num_slots; ++sl) {
            (void)hipFree(dA_slots[sl]);
            (void)hipFree(dB_slots[sl]);
            (void)hipFree(dsa_slots[sl]);
            (void)hipFree(dsb_slots[sl]);
            (void)hipFree(dC_slots[sl]);
        }
    }
    return 0;
}
