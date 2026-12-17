// Standalone RDNA4 (gfx1201) P2P & PCIe Communication Microbenchmark
//
// Covers the key community validation checks for 1/2/4/8-GPU RDNA4 systems:
//   1. GPU & PCIe P2P Topology Matrix (hipDeviceCanAccessPeer + PCI BDF)
//   2. UVA Pinned-Host Row-Gather Latency (reproduces Radiance `embed-host` PR #56 on >=1 GPU)
//   3. Multi-GPU P2P Copy Bandwidth (hipMemcpyPeerAsync UniDir & BiDir, 16-256 MiB) [>=2 GPUs]
//   4. Multi-GPU Direct Shader Peer-Write vs. Peer-Read Bandwidth (catches broken PLX/ACS) [>=2 GPUs]
//   5. Multi-GPU System-Scope P2P All-Reduce Latency & Correctness (16 KiB - 1 MiB,
//      uses __HIP_MEMORY_SCOPE_SYSTEM release/acquire required on RDNA4 non-coherent PCIe) [>=2 GPUs]
//
// Compile:
//   hipcc -O3 --offload-arch=gfx1201 hip_p2p_comm_bench.hip -o build/hip_p2p_comm_bench
// Run:
//   ./build/hip_p2p_comm_bench

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_HIP(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", err, hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// -----------------------------------------------------------------------------
// 1. UVA Pinned-Host Row-Gather Kernel (simulates `embed-host` token lookup)
//    Reads `num_tokens` rows of `hidden_bytes` (multiple of 16B) from pinned host
//    memory directly over PCIe via UVA into device VRAM.
// -----------------------------------------------------------------------------
__global__ void uva_row_gather_kernel(
    uint4* __restrict__ dst_vram,
    const uint4* __restrict__ src_host_uva,
    const int32_t* __restrict__ token_ids,
    int num_tokens,
    int vec4_per_row
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int32_t row = token_ids[tok];
    const uint4* src_row = src_host_uva + (size_t)row * vec4_per_row;
    uint4* dst_row = dst_vram + (size_t)tok * vec4_per_row;
    for (int i = threadIdx.x; i < vec4_per_row; i += blockDim.x) {
        dst_row[i] = src_row[i];
    }
}

// -----------------------------------------------------------------------------
// 2. Direct Shader P2P Copy Kernel (Peer-Write when dst is remote, Peer-Read when src is remote)
// -----------------------------------------------------------------------------
__global__ void p2p_vec4_copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n_vec4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

// -----------------------------------------------------------------------------
// 3. 2-GPU System-Scope P2P One-Shot All-Reduce Kernel (float4 vectorized)
//    Uses system-scope atomic release/acquire flags required on RDNA4 non-coherent PCIe
//    (see vLLM PR #61848).
// -----------------------------------------------------------------------------
__global__ void p2p_oneshot_allreduce_2gpu(
    float* __restrict__ my_out,
    const float* __restrict__ my_in,
    const float* __restrict__ peer_in,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t step_seq,
    int n_floats
) {
    // Signal peer that our input buffer is ready (system-scope release)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __hip_atomic_store(peer_flag, step_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < step_seq) {}
    }
    // Note: single-WG kernel for low-latency small/medium AR (16 KiB - 1 MiB)
    __syncthreads();

    int n_vec = n_floats / 4;
    const float4* a = reinterpret_cast<const float4*>(my_in);
    const float4* b = reinterpret_cast<const float4*>(peer_in);
    float4* o = reinterpret_cast<float4*>(my_out);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        float4 va = a[i];
        float4 vb = b[i];
        o[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

static void bench_uva_embed_host(int dev) {
    CHECK_HIP(hipSetDevice(dev));
    // Simulate Qwen-27B/32B embedding table: 65536 vocab x 5120 BF16 = 640 MiB pinned host RAM
    const int vocab = 65536;
    const int hidden_elems = 5120; // BF16 => 10240 bytes/row (640 uint4s/row)
    const size_t row_bytes = (size_t)hidden_elems * 2;
    const int vec4_per_row = (int)(row_bytes / sizeof(uint4));
    const size_t table_bytes = (size_t)vocab * row_bytes;

    void* h_table = nullptr;
    CHECK_HIP(hipHostMalloc(&h_table, table_bytes, hipHostMallocMapped));
    memset(h_table, 0x3F, table_bytes);

    void* d_table_uva = nullptr;
    CHECK_HIP(hipHostGetDevicePointer(&d_table_uva, h_table, 0));

    const int max_tokens = 2048;
    void* d_out = nullptr;
    int32_t* d_ids = nullptr;
    CHECK_HIP(hipMalloc(&d_out, (size_t)max_tokens * row_bytes));
    CHECK_HIP(hipMalloc(&d_ids, (size_t)max_tokens * sizeof(int32_t)));

    std::vector<int32_t> h_ids(max_tokens);
    for (int i = 0; i < max_tokens; ++i) h_ids[i] = (i * 9973 + 17) % vocab;
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), (size_t)max_tokens * sizeof(int32_t), hipMemcpyHostToDevice));

    printf("\n=== 2. UVA Pinned-Host Row-Gather (`embed-host`, %d x %d BF16 = %.0f MiB host table) ===\n",
           vocab, hidden_elems, table_bytes / (1024.0 * 1024.0));
    printf("%10s | %12s | %12s | %14s\n", "Tokens", "Payload", "Median (us)", "Eff. BW (GB/s)");
    printf("-----------+--------------+--------------+---------------\n");

    int tok_counts[] = {1, 4, 8, 16, 64, 512, 2048};
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));

    for (int ntok : tok_counts) {
        int warmup = 10, iters = (ntok <= 64) ? 100 : 30;
        for (int i = 0; i < warmup; ++i) {
            hipLaunchKernelGGL(uva_row_gather_kernel, dim3(ntok), dim3(256), 0, 0,
                               reinterpret_cast<uint4*>(d_out), reinterpret_cast<const uint4*>(d_table_uva),
                               d_ids, ntok, vec4_per_row);
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            CHECK_HIP(hipEventRecord(e0, 0));
            hipLaunchKernelGGL(uva_row_gather_kernel, dim3(ntok), dim3(256), 0, 0,
                               reinterpret_cast<uint4*>(d_out), reinterpret_cast<const uint4*>(d_table_uva),
                               d_ids, ntok, vec4_per_row);
            CHECK_HIP(hipEventRecord(e1, 0));
            CHECK_HIP(hipEventSynchronize(e1));
            CHECK_HIP(hipEventElapsedTime(&times[i], e0, e1));
        }
        std::sort(times.begin(), times.end());
        double med_us = times[iters / 2] * 1000.0;
        size_t bytes = (size_t)ntok * row_bytes;
        double gbps = (double)bytes / (med_us * 1e-6) / 1e9;
        printf("%10d | %8.2f KiB | %9.2f us | %10.2f GB/s\n",
               ntok, bytes / 1024.0, med_us, gbps);
    }

    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipHostFree(h_table));
}

static void bench_multi_gpu_p2p(int g0, int g1) {
    int can01 = 0, can10 = 0;
    CHECK_HIP(hipDeviceCanAccessPeer(&can01, g0, g1));
    CHECK_HIP(hipDeviceCanAccessPeer(&can10, g1, g0));
    if (!can01 || !can10) {
        printf("\n[!] P2P access disabled between GPU %d and GPU %d (can01=%d, can10=%d).\n", g0, g1, can01, can10);
        return;
    }

    CHECK_HIP(hipSetDevice(g0));
    hipError_t e01 = hipDeviceEnablePeerAccess(g1, 0);
    if (e01 != hipSuccess && e01 != hipErrorPeerAccessAlreadyEnabled) CHECK_HIP(e01);
    CHECK_HIP(hipSetDevice(g1));
    hipError_t e10 = hipDeviceEnablePeerAccess(g0, 0);
    if (e10 != hipSuccess && e10 != hipErrorPeerAccessAlreadyEnabled) CHECK_HIP(e10);

    const size_t max_bytes = 256ULL * 1024ULL * 1024ULL;
    void *d0_a = nullptr, *d0_b = nullptr, *d1_a = nullptr, *d1_b = nullptr;
    hipStream_t s0, s1;
    CHECK_HIP(hipSetDevice(g0));
    CHECK_HIP(hipMalloc(&d0_a, max_bytes)); CHECK_HIP(hipMalloc(&d0_b, max_bytes));
    CHECK_HIP(hipMemset(d0_a, 0x3F, max_bytes));
    CHECK_HIP(hipStreamCreate(&s0));

    CHECK_HIP(hipSetDevice(g1));
    CHECK_HIP(hipMalloc(&d1_a, max_bytes)); CHECK_HIP(hipMalloc(&d1_b, max_bytes));
    CHECK_HIP(hipMemset(d1_a, 0x40, max_bytes));
    CHECK_HIP(hipStreamCreate(&s1));
    CHECK_HIP(hipDeviceSynchronize());

    // 3. hipMemcpyPeerAsync + Direct Shader Peer-Write vs Peer-Read
    printf("\n=== 3. Multi-GPU P2P Bandwidth (GPU %d <-> GPU %d) ===\n", g0, g1);
    printf("%8s | %14s | %14s | %15s | %15s\n",
           "Size", "PeerCopy Uni", "PeerCopy BiDir", "Shader Peer-Wr", "Shader Peer-Rd");
    printf("---------+----------------+----------------+-----------------+----------------\n");

    size_t sizes_mb[] = {16, 64, 256};
    for (size_t mb : sizes_mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        int iters = 20;
        hipEvent_t ev0, ev1;
        CHECK_HIP(hipSetDevice(g0));
        CHECK_HIP(hipEventCreate(&ev0)); CHECK_HIP(hipEventCreate(&ev1));

        // UniDir PeerCopy
        for (int i = 0; i < 5; ++i) CHECK_HIP(hipMemcpyPeerAsync(d1_b, g1, d0_a, g0, bytes, s0));
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipEventRecord(ev0, s0));
        for (int i = 0; i < iters; ++i) CHECK_HIP(hipMemcpyPeerAsync(d1_b, g1, d0_a, g0, bytes, s0));
        CHECK_HIP(hipEventRecord(ev1, s0));
        CHECK_HIP(hipEventSynchronize(ev1));
        float ms_uni = 0; CHECK_HIP(hipEventElapsedTime(&ms_uni, ev0, ev1));
        double bw_uni = (double)bytes / ((ms_uni / iters) * 1e-3) / 1e9;

        // BiDir PeerCopy
        for (int i = 0; i < 5; ++i) {
            CHECK_HIP(hipMemcpyPeerAsync(d1_b, g1, d0_a, g0, bytes, s0));
            CHECK_HIP(hipMemcpyPeerAsync(d0_b, g0, d1_a, g1, bytes, s1));
        }
        CHECK_HIP(hipStreamSynchronize(s0)); CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipEventRecord(ev0, s0));
        for (int i = 0; i < iters; ++i) {
            CHECK_HIP(hipMemcpyPeerAsync(d1_b, g1, d0_a, g0, bytes, s0));
            CHECK_HIP(hipMemcpyPeerAsync(d0_b, g0, d1_a, g1, bytes, s1));
        }
        CHECK_HIP(hipStreamSynchronize(s0)); CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipEventRecord(ev1, s0));
        CHECK_HIP(hipEventSynchronize(ev1));
        float ms_bi = 0; CHECK_HIP(hipEventElapsedTime(&ms_bi, ev0, ev1));
        double bw_bi = (double)(2 * bytes) / ((ms_bi / iters) * 1e-3) / 1e9;

        // Direct Shader Peer-Write (g0 reads local d0_a, writes remote d1_b)
        size_t n_vec4 = bytes / sizeof(uint4);
        CHECK_HIP(hipSetDevice(g0));
        for (int i = 0; i < 5; ++i)
            hipLaunchKernelGGL(p2p_vec4_copy_kernel, dim3(256), dim3(256), 0, s0, (uint4*)d1_b, (const uint4*)d0_a, n_vec4);
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipEventRecord(ev0, s0));
        for (int i = 0; i < iters; ++i)
            hipLaunchKernelGGL(p2p_vec4_copy_kernel, dim3(256), dim3(256), 0, s0, (uint4*)d1_b, (const uint4*)d0_a, n_vec4);
        CHECK_HIP(hipEventRecord(ev1, s0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_wr = 0; CHECK_HIP(hipEventElapsedTime(&ms_wr, ev0, ev1));
        double bw_wr = (double)bytes / ((ms_wr / iters) * 1e-3) / 1e9;

        // Direct Shader Peer-Read (g0 reads remote d1_a, writes local d0_b)
        for (int i = 0; i < 5; ++i)
            hipLaunchKernelGGL(p2p_vec4_copy_kernel, dim3(256), dim3(256), 0, s0, (uint4*)d0_b, (const uint4*)d1_a, n_vec4);
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipEventRecord(ev0, s0));
        for (int i = 0; i < iters; ++i)
            hipLaunchKernelGGL(p2p_vec4_copy_kernel, dim3(256), dim3(256), 0, s0, (uint4*)d0_b, (const uint4*)d1_a, n_vec4);
        CHECK_HIP(hipEventRecord(ev1, s0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_rd = 0; CHECK_HIP(hipEventElapsedTime(&ms_rd, ev0, ev1));
        double bw_rd = (double)bytes / ((ms_rd / iters) * 1e-3) / 1e9;

        printf("%5zu MiB | %11.2f GB/s | %11.2f GB/s | %12.2f GB/s | %12.2f GB/s\n",
               mb, bw_uni, bw_bi, bw_wr, bw_rd);
        CHECK_HIP(hipEventDestroy(ev0)); CHECK_HIP(hipEventDestroy(ev1));
    }

    // 4. System-Scope P2P One-Shot All-Reduce Latency & Correctness (16 KiB - 1 MiB)
    hipDeviceProp_t p0, p1;
    CHECK_HIP(hipGetDeviceProperties(&p0, g0));
    CHECK_HIP(hipGetDeviceProperties(&p1, g1));
    if (strcmp(p0.gcnArchName, p1.gcnArchName) != 0) {
        printf("\n[Info] Skipping Section 4 (System-Scope All-Reduce): heterogeneous pair GPU %d (%s) vs GPU %d (%s).\n",
               g0, p0.gcnArchName, g1, p1.gcnArchName);
        printf("       Section 4 requires homogeneous RDNA4 GPUs (e.g., 2x/4x/8x gfx1201).\n");
    } else {
    printf("\n=== 4. Pairwise 2-GPU System-Scope P2P One-Shot All-Reduce (GPU %d <-> GPU %d, vLLM #61848 pattern) ===\n", g0, g1);
    uint32_t *f0 = nullptr, *f1 = nullptr;
    CHECK_HIP(hipSetDevice(g0)); CHECK_HIP(hipExtMallocWithFlags((void**)&f0, 4, hipDeviceMallocUncached)); CHECK_HIP(hipMemset(f0, 0, 4));
    CHECK_HIP(hipSetDevice(g1)); CHECK_HIP(hipExtMallocWithFlags((void**)&f1, 4, hipDeviceMallocUncached)); CHECK_HIP(hipMemset(f1, 0, 4));

    std::vector<float> h_in0(262144, 1.5f), h_in1(262144, 2.25f), h_chk(262144);
    CHECK_HIP(hipSetDevice(g0)); CHECK_HIP(hipMemcpy(d0_a, h_in0.data(), 1048576, hipMemcpyHostToDevice));
    CHECK_HIP(hipSetDevice(g1)); CHECK_HIP(hipMemcpy(d1_a, h_in1.data(), 1048576, hipMemcpyHostToDevice));

    size_t ar_kb[] = {16, 64, 128, 256, 1024};
    uint32_t seq = 1;
    printf("%10s | %14s | %10s\n", "Message", "Latency (us)", "Verify");
    printf("-----------+----------------+-----------\n");
    for (size_t kb : ar_kb) {
        int n_floats = (int)((kb * 1024) / sizeof(float));
        int iters = 50;
        hipEvent_t ev0, ev1;
        CHECK_HIP(hipSetDevice(g0)); CHECK_HIP(hipEventCreate(&ev0)); CHECK_HIP(hipEventCreate(&ev1));
        for (int i = 0; i < 10; ++i, ++seq) {
            CHECK_HIP(hipSetDevice(g0));
            hipLaunchKernelGGL(p2p_oneshot_allreduce_2gpu, dim3(1), dim3(512), 0, s0, (float*)d0_b, (const float*)d0_a, (const float*)d1_a, f0, f1, seq, n_floats);
            CHECK_HIP(hipSetDevice(g1));
            hipLaunchKernelGGL(p2p_oneshot_allreduce_2gpu, dim3(1), dim3(512), 0, s1, (float*)d1_b, (const float*)d1_a, (const float*)d0_a, f1, f0, seq, n_floats);
        }
        CHECK_HIP(hipStreamSynchronize(s0)); CHECK_HIP(hipStreamSynchronize(s1));

        CHECK_HIP(hipSetDevice(g0)); CHECK_HIP(hipEventRecord(ev0, s0));
        for (int i = 0; i < iters; ++i, ++seq) {
            CHECK_HIP(hipSetDevice(g0));
            hipLaunchKernelGGL(p2p_oneshot_allreduce_2gpu, dim3(1), dim3(512), 0, s0, (float*)d0_b, (const float*)d0_a, (const float*)d1_a, f0, f1, seq, n_floats);
            CHECK_HIP(hipSetDevice(g1));
            hipLaunchKernelGGL(p2p_oneshot_allreduce_2gpu, dim3(1), dim3(512), 0, s1, (float*)d1_b, (const float*)d1_a, (const float*)d0_a, f1, f0, seq, n_floats);
        }
        CHECK_HIP(hipStreamSynchronize(s0)); CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipSetDevice(g0)); CHECK_HIP(hipEventRecord(ev1, s0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms = 0; CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));

        std::vector<float> h_chk1(n_floats);
        CHECK_HIP(hipSetDevice(g0));
        CHECK_HIP(hipMemcpy(h_chk.data(), d0_b, kb * 1024, hipMemcpyDeviceToHost));
        CHECK_HIP(hipSetDevice(g1));
        CHECK_HIP(hipMemcpy(h_chk1.data(), d1_b, kb * 1024, hipMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < n_floats; ++i) {
            if (!(fabsf(h_chk[i] - 3.75f) <= 1e-5f) || !(fabsf(h_chk1[i] - 3.75f) <= 1e-5f)) { ok = false; break; }
        }
        printf("%6zu KiB | %11.2f us | %s\n", kb, (ms * 1000.0) / iters, ok ? "PASS" : "FAIL");
        CHECK_HIP(hipEventDestroy(ev0)); CHECK_HIP(hipEventDestroy(ev1));
        if (!ok) {
            fprintf(stderr, "All-Reduce verification failed at %zu KiB\n", kb);
            exit(1);
        }
    }

    CHECK_HIP(hipFree(f0)); CHECK_HIP(hipFree(f1));
    }
    CHECK_HIP(hipStreamDestroy(s0)); CHECK_HIP(hipStreamDestroy(s1));
    CHECK_HIP(hipFree(d0_a)); CHECK_HIP(hipFree(d0_b));
    CHECK_HIP(hipFree(d1_a)); CHECK_HIP(hipFree(d1_b));
}

int main() {
    int count = 0;
    CHECK_HIP(hipGetDeviceCount(&count));
    printf("=== 1. Visible HIP GPU & P2P Topology (%d device(s)) ===\n", count);
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t p;
        CHECK_HIP(hipGetDeviceProperties(&p, i));
        printf("  GPU %d: %s (%s) | PCI %04x:%02x:%02x.0 | VRAM %.2f GiB\n",
               i, p.name, p.gcnArchName, p.pciDomainID, p.pciBusID, p.pciDeviceID,
               p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }
    if (count >= 2) {
        printf("  P2P Access Matrix (hipDeviceCanAccessPeer):\n");
        for (int i = 0; i < count; ++i) {
            printf("    GPU %d ->", i);
            for (int j = 0; j < count; ++j) {
                int can = 0;
                if (i != j) CHECK_HIP(hipDeviceCanAccessPeer(&can, i, j));
                printf(" [%d:%s]", j, (i == j) ? "-" : (can ? "YES" : "NO"));
            }
            printf("\n");
        }
    }

    // Always run UVA pinned-host row-gather (works on 1+ GPUs)
    bench_uva_embed_host(0);

    // Run pairwise 2-GPU P2P copy & system-scope All-Reduce across all visible P2P-capable pairs
    if (count >= 2) {
        int pairs_tested = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                int can_ij = 0, can_ji = 0;
                CHECK_HIP(hipDeviceCanAccessPeer(&can_ij, i, j));
                CHECK_HIP(hipDeviceCanAccessPeer(&can_ji, j, i));
                if (can_ij && can_ji) {
                    bench_multi_gpu_p2p(i, j);
                    pairs_tested++;
                }
            }
        }
        if (pairs_tested == 0) {
            printf("\n[!] No bidirectional P2P-capable GPU pairs found among %d visible GPUs.\n", count);
        }
    } else {
        printf("\n[Info] Single-GPU host detected (count=%d). Run on a 2/4/8-GPU RDNA4 host to execute Sections 3 & 4 (Pairwise 2-GPU P2P Copy, Peer-Read vs Peer-Write, and System-Scope All-Reduce).\n", count);
    }
    return 0;
}
