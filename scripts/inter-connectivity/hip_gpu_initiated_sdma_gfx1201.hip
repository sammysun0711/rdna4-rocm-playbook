// GPU-Initiated SDMA v7 Prototype on AMD Radeon RX 9070 XT (gfx1201 / RDNA4)
//
// Demonstrates true device-initiated SDMA transfers on RDNA4 (gfx1201) using ROCm 10.2's
// HSA_AMD_QUEUE_ENGINE_SDMA API (hsa_amd_queue_create):
//   - A 1-CU / 1-wave32 HIP kernel writes SDMA_OP_COPY (7 dwords) + SDMA_OP_FENCE (4 dwords)
//     packets directly into the KFD user-mode SDMA ring buffer, executes gfx12 `s_wait_storecnt 0x0`,
//     publishes write_dispatch_id, and rings the hardware SDMA doorbell from device code.
//   - Saturates PCIe Gen 5 x16 (~52 GB/s) using only 1 CU / 1 wave32 (leaving 63 CUs free for compute).
//
// Compile:
//   ROCM_PATH=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel
//   hipcc -O3 --offload-arch=gfx1201 -I$ROCM_PATH/include \
//     hip_gpu_initiated_sdma_gfx1201.hip -L$ROCM_PATH/lib -lhsa-runtime64 \
//     -o build/hip_gpu_initiated_sdma_gfx1201
// Run:
//   HIP_VISIBLE_DEVICES=0 ./build/hip_gpu_initiated_sdma_gfx1201

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define CHECK_HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d (%s) at %d\n", e, hipGetErrorString(e), __LINE__); exit(1); } } while(0)
#define CHECK_HSA(x) do { hsa_status_t s = (x); if (s != HSA_STATUS_SUCCESS) { const char* str=nullptr; hsa_status_string(s, &str); fprintf(stderr, "HSA err %d (%s) at %d\n", s, str?str:"", __LINE__); exit(1); } } while(0)

static constexpr uint32_t SDMA_OP_COPY  = 1;
static constexpr uint32_t SDMA_OP_FENCE = 5;

struct SdmaCopyLinearPkt {
    uint32_t header;     // op=1 (bits 0..7), sub_op=0 (bits 8..15)
    uint32_t count;      // bytes - 1 (30 bits)
    uint32_t param;      // 0 = default scope/temporal hints
    uint32_t src_lo;
    uint32_t src_hi;
    uint32_t dst_lo;
    uint32_t dst_hi;
};
static_assert(sizeof(SdmaCopyLinearPkt) == 28, "7 dwords");

struct SdmaFencePkt {
    uint32_t header;     // op=5 (bits 0..7), sub_op=0 (bits 8..15)
    uint32_t addr_lo;
    uint32_t addr_hi;
    uint32_t data;
};
static_assert(sizeof(SdmaFencePkt) == 16, "4 dwords");

struct SdmaQueueCtx {
    hsa_queue_t* q;
    uint8_t* ring_base;
    uint32_t ring_size;
    uint64_t* wptr_ptr;
    uint64_t* doorbell_ptr;
    uint64_t wptr;
};

__device__ __forceinline__ uint64_t post_sdma_copy_and_fence(
    uint8_t* ring_base, uint32_t ring_size, uint64_t* wptr_mem, uint64_t* doorbell_addr,
    uint64_t cur_wptr, uint64_t src_addr, uint64_t dst_addr, uint32_t copy_bytes,
    uint64_t fence_addr, uint32_t fence_val
) {
    uint32_t mask = ring_size - 1;
    uint64_t off = cur_wptr;

    if (copy_bytes > 0) {
        SdmaCopyLinearPkt pkt;
        pkt.header = SDMA_OP_COPY;
        pkt.count  = copy_bytes - 1;
        pkt.param  = 0;
        pkt.src_lo = (uint32_t)(src_addr & 0xFFFFFFFFull);
        pkt.src_hi = (uint32_t)(src_addr >> 32);
        pkt.dst_lo = (uint32_t)(dst_addr & 0xFFFFFFFFull);
        pkt.dst_hi = (uint32_t)(dst_addr >> 32);
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&pkt);
        #pragma unroll
        for (int i = 0; i < 7; ++i)
            *reinterpret_cast<uint32_t*>(ring_base + ((off + i * 4) & mask)) = words[i];
        off += sizeof(SdmaCopyLinearPkt);
    }

    SdmaFencePkt fpkt;
    fpkt.header  = SDMA_OP_FENCE;
    fpkt.addr_lo = (uint32_t)(fence_addr & 0xFFFFFFFFull);
    fpkt.addr_hi = (uint32_t)(fence_addr >> 32);
    fpkt.data    = fence_val;
    const uint32_t* fwords = reinterpret_cast<const uint32_t*>(&fpkt);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<uint32_t*>(ring_base + ((off + i * 4) & mask)) = fwords[i];
    off += sizeof(SdmaFencePkt);

    __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");
    __hip_atomic_store(wptr_mem, off, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");
    __hip_atomic_store(doorbell_addr, off, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return off;
}

__global__ void gpu_sdma_single_kernel(
    uint8_t* ring_base, uint32_t ring_size, uint64_t* wptr_mem, uint64_t* doorbell_addr,
    uint64_t cur_wptr, uint64_t src_addr, uint64_t dst_addr, uint32_t copy_bytes,
    uint64_t fence_addr, uint32_t fence_val
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    post_sdma_copy_and_fence(ring_base, ring_size, wptr_mem, doorbell_addr, cur_wptr,
                             src_addr, dst_addr, copy_bytes, fence_addr, fence_val);
    volatile uint32_t* fptr = reinterpret_cast<volatile uint32_t*>(fence_addr);
    while (__hip_atomic_load(const_cast<uint32_t*>(fptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != fence_val) {}
}

__global__ void gpu_sdma_persistent_loop_kernel(
    uint8_t* ring_base, uint32_t ring_size, uint64_t* wptr_mem, uint64_t* doorbell_addr,
    uint64_t cur_wptr, uint64_t src_addr, uint64_t dst_addr, uint32_t copy_bytes,
    uint64_t fence_addr, uint32_t start_seq, int iters, uint64_t* out_end_wptr
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    volatile uint32_t* fptr = reinterpret_cast<volatile uint32_t*>(fence_addr);
    uint64_t wptr = cur_wptr;
    for (int i = 0; i < iters; ++i) {
        uint32_t seq = start_seq + (uint32_t)i;
        wptr = post_sdma_copy_and_fence(ring_base, ring_size, wptr_mem, doorbell_addr, wptr,
                                        src_addr, dst_addr, copy_bytes, fence_addr, seq);
        while (__hip_atomic_load(const_cast<uint32_t*>(fptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {}
    }
    *out_end_wptr = wptr;
}

__global__ void gfx_uva_persistent_copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n_vec4, int iters) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = idx; i < n_vec4; i += stride) {
            dst[i] = src[i];
        }
        // Drain all coherent PCIe stores to system/host memory on every iteration
        __threadfence_system();
    }
}

// 1-CU kernel driving BOTH SDMA Engine 0 (H2D) and SDMA Engine 1 (D2H) concurrently!
__global__ void gpu_sdma_dual_bidir_kernel(
    uint8_t* ring0, uint32_t sz0, uint64_t* wptr0_mem, uint64_t* db0, uint64_t wptr0,
    uint64_t h2d_src, uint64_t h2d_dst, uint64_t f0_addr,
    uint8_t* ring1, uint32_t sz1, uint64_t* wptr1_mem, uint64_t* db1, uint64_t wptr1,
    uint64_t d2h_src, uint64_t d2h_dst, uint64_t f1_addr,
    uint32_t copy_bytes, uint32_t fence_val
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    post_sdma_copy_and_fence(ring0, sz0, wptr0_mem, db0, wptr0, h2d_src, h2d_dst, copy_bytes, f0_addr, fence_val);
    post_sdma_copy_and_fence(ring1, sz1, wptr1_mem, db1, wptr1, d2h_src, d2h_dst, copy_bytes, f1_addr, fence_val);
    volatile uint32_t* fp0 = reinterpret_cast<volatile uint32_t*>(f0_addr);
    volatile uint32_t* fp1 = reinterpret_cast<volatile uint32_t*>(f1_addr);
    while (__hip_atomic_load(const_cast<uint32_t*>(fp0), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != fence_val) {}
    while (__hip_atomic_load(const_cast<uint32_t*>(fp1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != fence_val) {}
}

struct TargetPci {
    int domain;
    int bus;
    int dev;
    hsa_agent_t agent;
};

static hsa_status_t find_matching_gfx1201_agent(hsa_agent_t agent, void* data) {
    auto* target = reinterpret_cast<TargetPci*>(data);
    hsa_device_type_t dtype;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dtype) == HSA_STATUS_SUCCESS && dtype == HSA_DEVICE_TYPE_GPU) {
        uint32_t domain = 0, bdfid = 0;
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain);
        hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdfid);
        int bus = (bdfid >> 8) & 0xFF;
        int dev = (bdfid >> 3) & 0x1F;
        if ((int)domain == target->domain && bus == target->bus && dev == target->dev) {
            char name[64] = {0};
            hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
            if (!strstr(name, "gfx1201")) {
                fprintf(stderr, "Selected HIP device %04x:%02x:%02x.0 is %s (expected gfx1201)\n",
                        domain, bus, dev, name);
                return HSA_STATUS_ERROR_INVALID_AGENT;
            }
            target->agent = agent;
            return HSA_STATUS_INFO_BREAK;
        }
    }
    return HSA_STATUS_SUCCESS;
}

static SdmaQueueCtx create_sdma_queue(hsa_agent_t agent, uint32_t engine_id, uint32_t ring_bytes) {
    hsa_amd_queue_create_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.engine_type = HSA_AMD_QUEUE_ENGINE_SDMA;
    desc.queue_size_bytes = ring_bytes;
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.engine.sdma.sdma_engine_id = engine_id;
    CHECK_HSA(hsa_amd_queue_create(agent, &desc, 1));
    hsa_queue_t* q = desc.queue;
    amd_queue_t* aq = reinterpret_cast<amd_queue_t*>(q);
    amd_signal_t* sig = reinterpret_cast<amd_signal_t*>(q->doorbell_signal.handle);
    SdmaQueueCtx ctx;
    ctx.q = q;
    ctx.ring_base = reinterpret_cast<uint8_t*>(q->base_address);
    ctx.ring_size = q->size;
    ctx.wptr_ptr = const_cast<uint64_t*>(&aq->write_dispatch_id);
    ctx.doorbell_ptr = reinterpret_cast<uint64_t*>(sig->value);
    ctx.wptr = *ctx.wptr_ptr;
    return ctx;
}

int main() {
    CHECK_HIP(hipSetDevice(0));
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    if (!strstr(prop.gcnArchName, "gfx1201")) {
        fprintf(stderr, "Selected HIP device 0 is %s (%s); this prototype requires gfx1201.\n",
                prop.name, prop.gcnArchName);
        return 1;
    }
    CHECK_HSA(hsa_init());

    TargetPci tp = {prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, {0}};
    hsa_iterate_agents(find_matching_gfx1201_agent, &tp);
    hsa_agent_t gpu_agent = tp.agent;
    if (gpu_agent.handle == 0) {
        fprintf(stderr, "Matching gfx1201 HSA agent not found for PCI %04x:%02x:%02x.0!\n",
                tp.domain, tp.bus, tp.dev);
        return 1;
    }

    SdmaQueueCtx q0 = create_sdma_queue(gpu_agent, 0, 65536);
    SdmaQueueCtx q1 = create_sdma_queue(gpu_agent, 1, 65536);
    printf("Created 2 user-mode SDMA queues on gfx1201 (Engine 0 & Engine 1, 64 KiB rings each)\n");

    uint32_t *h_f0 = nullptr, *h_f1 = nullptr;
    CHECK_HIP(hipHostMalloc(&h_f0, 64, hipHostMallocMapped));
    CHECK_HIP(hipHostMalloc(&h_f1, 64, hipHostMallocMapped));
    *h_f0 = 0; *h_f1 = 0;

    const size_t max_bytes = 256ULL * 1024ULL * 1024ULL;
    uint8_t *d_a = nullptr, *d_b = nullptr, *h_a = nullptr, *h_b = nullptr;
    CHECK_HIP(hipMalloc(&d_a, max_bytes));
    CHECK_HIP(hipMalloc(&d_b, max_bytes));
    CHECK_HIP(hipHostMalloc(&h_a, max_bytes, hipHostMallocMapped));
    CHECK_HIP(hipHostMalloc(&h_b, max_bytes, hipHostMallocMapped));
    CHECK_HIP(hipMemset(d_a, 0xAB, max_bytes));
    CHECK_HIP(hipMemset(d_b, 0x00, max_bytes));
    memset(h_a, 0x5C, max_bytes);
    memset(h_b, 0x00, max_bytes);
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0)); CHECK_HIP(hipEventCreate(&ev1));
    uint32_t seq = 1;

    // 1. Verify SDMA_OP_FENCE only
    hipLaunchKernelGGL(gpu_sdma_single_kernel, dim3(1), dim3(32), 0, 0,
                       q0.ring_base, q0.ring_size, q0.wptr_ptr, q0.doorbell_ptr, q0.wptr,
                       0, 0, 0, reinterpret_cast<uint64_t>(h_f0), 0x12345678u);
    CHECK_HIP(hipDeviceSynchronize());
    q0.wptr += sizeof(SdmaFencePkt);
    printf("[Verify] 1-CU GPU-initiated SDMA_OP_FENCE: 0x%08X %s\n", *h_f0, *h_f0 == 0x12345678u ? "PASS" : "FAIL");
    if (*h_f0 != 0x12345678u) return 1;

    // 2. Sweep 16 / 64 / 256 MiB: GPU-Initiated H2D, D2H, and Dual-Engine BiDir (1 CU, 1 wave32!)
    printf("\n=== GPU-Initiated SDMA v7 on gfx1201 (1 CU / 1 wave32) ===\n");
    printf("%8s | %14s | %14s | %18s | %8s\n", "Size", "H2D (Eng 0)", "D2H (Eng 1)", "Dual-Eng BiDir", "Verify");
    printf("---------+----------------+----------------+--------------------+---------\n");

    size_t sizes_mb[] = {16, 64, 256};
    for (size_t mb : sizes_mb) {
        uint32_t bytes = (uint32_t)(mb * 1024ULL * 1024ULL);
        int iters = (mb >= 256) ? 10 : 20;

        // H2D on Engine 0
        for (int i = 0; i < 3; ++i) {
            hipLaunchKernelGGL(gpu_sdma_single_kernel, dim3(1), dim3(32), 0, 0,
                               q0.ring_base, q0.ring_size, q0.wptr_ptr, q0.doorbell_ptr, q0.wptr,
                               reinterpret_cast<uint64_t>(h_a), reinterpret_cast<uint64_t>(d_b), bytes,
                               reinterpret_cast<uint64_t>(h_f0), seq++);
            q0.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(ev0, 0));
        for (int i = 0; i < iters; ++i) {
            hipLaunchKernelGGL(gpu_sdma_single_kernel, dim3(1), dim3(32), 0, 0,
                               q0.ring_base, q0.ring_size, q0.wptr_ptr, q0.doorbell_ptr, q0.wptr,
                               reinterpret_cast<uint64_t>(h_a), reinterpret_cast<uint64_t>(d_b), bytes,
                               reinterpret_cast<uint64_t>(h_f0), seq++);
            q0.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_h2d = 0; CHECK_HIP(hipEventElapsedTime(&ms_h2d, ev0, ev1));
        double bw_h2d = (double)bytes / ((ms_h2d / iters) * 1e-3) / 1e9;

        // D2H on Engine 1
        for (int i = 0; i < 3; ++i) {
            hipLaunchKernelGGL(gpu_sdma_single_kernel, dim3(1), dim3(32), 0, 0,
                               q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                               reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), bytes,
                               reinterpret_cast<uint64_t>(h_f1), seq++);
            q1.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(ev0, 0));
        for (int i = 0; i < iters; ++i) {
            hipLaunchKernelGGL(gpu_sdma_single_kernel, dim3(1), dim3(32), 0, 0,
                               q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                               reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), bytes,
                               reinterpret_cast<uint64_t>(h_f1), seq++);
            q1.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_d2h = 0; CHECK_HIP(hipEventElapsedTime(&ms_d2h, ev0, ev1));
        double bw_d2h = (double)bytes / ((ms_d2h / iters) * 1e-3) / 1e9;

        // Concurrent Dual-Engine BiDir (Engine 0 = H2D, Engine 1 = D2H) from 1 CU / 1 wave32!
        for (int i = 0; i < 3; ++i) {
            hipLaunchKernelGGL(gpu_sdma_dual_bidir_kernel, dim3(1), dim3(32), 0, 0,
                               q0.ring_base, q0.ring_size, q0.wptr_ptr, q0.doorbell_ptr, q0.wptr,
                               reinterpret_cast<uint64_t>(h_a), reinterpret_cast<uint64_t>(d_b), reinterpret_cast<uint64_t>(h_f0),
                               q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                               reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), reinterpret_cast<uint64_t>(h_f1),
                               bytes, seq++);
            q0.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
            q1.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipDeviceSynchronize());
        // Clear both destinations before timed BiDir run so verification checks this run (not prior UniDir runs)
        CHECK_HIP(hipMemset(d_b, 0x00, bytes));
        memset(h_b, 0x00, bytes);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(ev0, 0));
        for (int i = 0; i < iters; ++i) {
            hipLaunchKernelGGL(gpu_sdma_dual_bidir_kernel, dim3(1), dim3(32), 0, 0,
                               q0.ring_base, q0.ring_size, q0.wptr_ptr, q0.doorbell_ptr, q0.wptr,
                               reinterpret_cast<uint64_t>(h_a), reinterpret_cast<uint64_t>(d_b), reinterpret_cast<uint64_t>(h_f0),
                               q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                               reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), reinterpret_cast<uint64_t>(h_f1),
                               bytes, seq++);
            q0.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
            q1.wptr += sizeof(SdmaCopyLinearPkt) + sizeof(SdmaFencePkt);
        }
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_bi = 0; CHECK_HIP(hipEventElapsedTime(&ms_bi, ev0, ev1));
        double bw_bi = (double)(2ULL * bytes) / ((ms_bi / iters) * 1e-3) / 1e9;

        // Verify both D2H (0xAB across buffer) and H2D (0x5C at start, middle, and end 4 KiB)
        bool ok = true;
        for (size_t k = 0; k < bytes; k += 65536) {
            if (h_b[k] != 0xAB) { ok = false; break; }
        }
        uint8_t h2d_chk[4096];
        size_t check_offs[3] = {0, (bytes / 2) & ~4095ULL, bytes - sizeof(h2d_chk)};
        for (size_t off : check_offs) {
            CHECK_HIP(hipMemcpy(h2d_chk, d_b + off, sizeof(h2d_chk), hipMemcpyDeviceToHost));
            for (size_t j = 0; j < sizeof(h2d_chk); j += 64) {
                if (h2d_chk[j] != 0x5C) { ok = false; break; }
            }
            if (!ok) break;
        }

        printf("%5zu MiB | %11.2f GB/s | %11.2f GB/s | %15.2f GB/s | %s\n",
               mb, bw_h2d, bw_d2h, bw_bi, ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }

    // 3. Small-Message Latency Sweep (4 KiB -> 16 MiB):
    //    Host-Initiated hipMemcpyAsync (D2H) vs. In-Kernel GPU-Initiated SDMA v7 (1 CU) vs. Coherent GFX UVA Store (16 CUs)
    //    Note: h_b_coh uses hipHostMallocCoherent so GFX stores bypass GPU L2/L3 write-back cache and cross PCIe to host RAM!
    printf("\n=== Small-Message D2H Latency Sweep (4 KiB -> 16 MiB): Host SDMA vs. In-Kernel GPU SDMA vs. Coherent GFX UVA ===\n");
    printf("%10s | %16s | %16s | %18s | %12s\n",
           "Size", "Host hipMemcpy", "In-Kernel SDMA", "Coherent GFX UVA", "GPU SDMA BW");
    printf("-----------+------------------+------------------+--------------------+-------------\n");

    uint64_t* d_end_wptr = nullptr;
    uint8_t* h_b_coh = nullptr;
    CHECK_HIP(hipHostMalloc(&d_end_wptr, 8, hipHostMallocMapped));
    CHECK_HIP(hipHostMalloc(&h_b_coh, 16ULL * 1024 * 1024, hipHostMallocCoherent | hipHostMallocMapped));
    memset(h_b_coh, 0x00, 16ULL * 1024 * 1024);

    size_t small_kb[] = {4, 16, 64, 128, 256, 512, 1024, 4096, 16384};
    for (size_t kb : small_kb) {
        uint32_t bytes = (uint32_t)(kb * 1024ULL);
        int iters = (kb <= 256) ? 200 : (kb <= 1024 ? 100 : 30);

        // (a) Host-Initiated hipMemcpyAsync D2H
        for (int i = 0; i < 10; ++i) CHECK_HIP(hipMemcpyAsync(h_b, d_a, bytes, hipMemcpyDeviceToHost, 0));
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(ev0, 0));
        for (int i = 0; i < iters; ++i) CHECK_HIP(hipMemcpyAsync(h_b, d_a, bytes, hipMemcpyDeviceToHost, 0));
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_host = 0; CHECK_HIP(hipEventElapsedTime(&ms_host, ev0, ev1));
        double us_host = (ms_host * 1000.0) / iters;

        // (b) In-Kernel GPU-Initiated SDMA v7 D2H (persistent loop inside 1-CU kernel, zero per-copy launch tax!)
        hipLaunchKernelGGL(gpu_sdma_persistent_loop_kernel, dim3(1), dim3(32), 0, 0,
                           q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                           reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), bytes,
                           reinterpret_cast<uint64_t>(h_f1), seq, 10, d_end_wptr);
        CHECK_HIP(hipDeviceSynchronize());
        q1.wptr = *d_end_wptr; seq += 10;

        CHECK_HIP(hipEventRecord(ev0, 0));
        hipLaunchKernelGGL(gpu_sdma_persistent_loop_kernel, dim3(1), dim3(32), 0, 0,
                           q1.ring_base, q1.ring_size, q1.wptr_ptr, q1.doorbell_ptr, q1.wptr,
                           reinterpret_cast<uint64_t>(d_a), reinterpret_cast<uint64_t>(h_b), bytes,
                           reinterpret_cast<uint64_t>(h_f1), seq, iters, d_end_wptr);
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        q1.wptr = *d_end_wptr; seq += iters;
        float ms_gsdma = 0; CHECK_HIP(hipEventElapsedTime(&ms_gsdma, ev0, ev1));
        double us_gsdma = (ms_gsdma * 1000.0) / iters;
        double bw_gsdma = (double)bytes / (us_gsdma * 1e-6) / 1e9;

        // (c) Persistent Coherent GFX Direct UVA Store D2H (16 blocks x 256 threads, matched launch amortization)
        size_t n_vec4 = bytes / sizeof(uint4);
        memset(h_b_coh, 0x00, bytes);
        hipLaunchKernelGGL(gfx_uva_persistent_copy_kernel, dim3(16), dim3(256), 0, 0, (uint4*)h_b_coh, (const uint4*)d_a, n_vec4, 10);
        CHECK_HIP(hipDeviceSynchronize());
        memset(h_b_coh, 0x00, bytes);
        CHECK_HIP(hipEventRecord(ev0, 0));
        hipLaunchKernelGGL(gfx_uva_persistent_copy_kernel, dim3(16), dim3(256), 0, 0, (uint4*)h_b_coh, (const uint4*)d_a, n_vec4, iters);
        CHECK_HIP(hipEventRecord(ev1, 0)); CHECK_HIP(hipEventSynchronize(ev1));
        float ms_gfx = 0; CHECK_HIP(hipEventElapsedTime(&ms_gfx, ev0, ev1));
        double us_gfx = (ms_gfx * 1000.0) / iters;
        if (h_b_coh[0] != 0xAB || h_b_coh[bytes - 1] != 0xAB) {
            fprintf(stderr, "Coherent GFX UVA verify failed at %zu KiB\n", kb);
            return 1;
        }

        printf("%6zu KiB | %13.2f us | %13.2f us | %15.2f us | %8.2f GB/s\n",
               kb, us_host, us_gsdma, us_gfx, bw_gsdma);
    }
    CHECK_HIP(hipHostFree(h_b_coh));
    CHECK_HIP(hipHostFree(d_end_wptr));

    CHECK_HIP(hipEventDestroy(ev0)); CHECK_HIP(hipEventDestroy(ev1));
    CHECK_HSA(hsa_queue_destroy(q0.q)); CHECK_HSA(hsa_queue_destroy(q1.q));
    CHECK_HIP(hipFree(d_a)); CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipHostFree(h_a)); CHECK_HIP(hipHostFree(h_b));
    CHECK_HIP(hipHostFree(h_f0)); CHECK_HIP(hipHostFree(h_f1));
    return 0;
}
