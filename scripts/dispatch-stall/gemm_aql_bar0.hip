#define main orig_hip_main
#include "../fp8-gemm/fp8_gemm_gfx1201.hip"
#undef main
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
  exit(1); } } while (0)

#define HSA_CK(x) do { hsa_status_t _hs = (x); if (_hs != HSA_STATUS_SUCCESS) { \
  const char* _str = nullptr; hsa_status_string(_hs, &_str); \
  fprintf(stderr, "HSA err %d (%s) at line %d\n", (int)_hs, _str ? _str : "?", __LINE__); exit(1); } } while (0)

static void chk_ms(double ms, const char* lbl) {
    if (!(ms > 0.0 && std::isfinite(ms))) {
        fprintf(stderr, "Invalid timing %.6f ms for %s\n", ms, lbl);
        exit(1);
    }
}

static void wait_signal_zero(hsa_signal_t sig, int timeout_sec = 60) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 100000000ULL, HSA_WAIT_STATE_ACTIVE) != 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            fprintf(stderr, "Timed out after %ds waiting for HSA completion signal\n", timeout_sec);
            exit(1);
        }
    }
}

struct Ctx {
    hsa_agent_t gpu{};
    hsa_amd_memory_pool_t ka{};
    uint32_t target_domain = 0, target_bdf = 0;
    bool hg = false, hk = false;
};
static hsa_status_t fg(hsa_agent_t a, void* d) {
    auto* c = (Ctx*)d; hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS && t == HSA_DEVICE_TYPE_GPU) {
        uint32_t dom = 0, bdf = 0;
        if (hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &dom) == HSA_STATUS_SUCCESS &&
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf) == HSA_STATUS_SUCCESS &&
            dom == c->target_domain && bdf == c->target_bdf) {
            c->gpu = a; c->hg = true; return HSA_STATUS_INFO_BREAK;
        }
    }
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t fk(hsa_agent_t a, void* d) {
    auto* c=(Ctx*)d; hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t)==HSA_STATUS_SUCCESS && t==HSA_DEVICE_TYPE_CPU) {
        hsa_amd_agent_iterate_memory_pools(a, [](hsa_amd_memory_pool_t p, void* dd)->hsa_status_t {
            auto* cc=(Ctx*)dd; hsa_amd_segment_t s; uint32_t f=0;
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &s);
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
            if (s==HSA_AMD_SEGMENT_GLOBAL && (f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)) {
                cc->ka=p; cc->hk=true; return HSA_STATUS_INFO_BREAK;
            } return HSA_STATUS_SUCCESS;
        }, c);
        if (c->hk) return HSA_STATUS_INFO_BREAK;
    } return HSA_STATUS_SUCCESS;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <fp8_gemm.elf>\n", argv[0]);
        return 1;
    }
    const int M = 8192, N = 8192, K = 8192, ns = 2, ns_c = 8;
    size_t ba = (size_t)M * K, bb = (size_t)N * K, bc = (size_t)M * N * 2;
    uint8_t* dB_tmp = nullptr; CK(hipMalloc(&dB_tmp, bb));
    std::vector<uint8_t*> dA(ns); std::vector<uint4*> dB(ns);
    std::vector<float*> dsa(ns), dsb(ns); std::vector<uint16_t*> dC(ns_c);
    for (int sl = 0; sl < ns; ++sl) {
        CK(hipMalloc(&dA[sl], ba)); CK(hipMalloc(&dB[sl], bb));
        CK(hipMalloc(&dsa[sl], M * 4)); CK(hipMalloc(&dsb[sl], N * 4));
        hipLaunchKernelGGL(init_random_fp8, dim3((ba+255)/256), dim3(256), 0, 0, dA[sl], ba, 1234u+sl*97u);
        hipLaunchKernelGGL(init_random_fp8, dim3((bb+255)/256), dim3(256), 0, 0, dB_tmp, bb, 5678u+sl*131u);
        hipLaunchKernelGGL(preshuffle_b_n64k32_kernel, dim3(N/64, K/32), dim3(32, 4), 0, 0, dB_tmp, dB[sl], N, K);
        hipLaunchKernelGGL(init_scales, dim3((M+255)/256), dim3(256), 0, 0, dsa[sl], M, 111u+sl);
        hipLaunchKernelGGL(init_scales, dim3((N+255)/256), dim3(256), 0, 0, dsb[sl], N, 222u+sl);
        CK(hipGetLastError());
    }
    for (int sc = 0; sc < ns_c; ++sc) CK(hipMalloc(&dC[sc], bc));
    CK(hipFree(dB_tmp)); CK(hipDeviceSynchronize());

    // Match the HSA GPU agent to the current HIP device by PCI domain + BDF
    int hip_dev = 0;
    if (hipGetDevice(&hip_dev) != hipSuccess) { fprintf(stderr, "hipGetDevice failed\n"); return 1; }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, hip_dev) != hipSuccess) { fprintf(stderr, "hipGetDeviceProperties failed\n"); return 1; }
    Ctx c;
    c.target_domain = (uint32_t)prop.pciDomainID;
    c.target_bdf = ((uint32_t)prop.pciBusID << 8) | ((uint32_t)prop.pciDeviceID << 3);
    hsa_iterate_agents(fg, &c);
    hsa_iterate_agents(fk, &c);
    if (!c.hg || !c.hk) {
        fprintf(stderr, "Failed to match HSA agent to HIP device %d (%04x:%02x:%02x.0) or kernarg pool\n",
                hip_dev, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        return 1;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    std::vector<char> bin((std::istreambuf_iterator<char>(ifs)), {});
    hsa_code_object_reader_t rdr; HSA_CK(hsa_code_object_reader_create_from_memory(bin.data(), bin.size(), &rdr));
    hsa_executable_t exe; HSA_CK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe));
    HSA_CK(hsa_executable_load_agent_code_object(exe, c.gpu, rdr, nullptr, nullptr));
    HSA_CK(hsa_executable_freeze(exe, nullptr));
    hsa_executable_symbol_t sym; uint64_t ko = 0; uint32_t group_seg = 0, priv_seg = 0, ka_sz = 0;
    const char* kname = "_Z24fp8_gemm_bpreshuf_scaledILi128ELi256ELi128ELi2ELi4ELi8ELb1ELi2ELi1EEvPKhPK15HIP_vector_typeIjLj4EEPKfS7_Ptiii.kd";
    HSA_CK(hsa_executable_get_symbol_by_name(exe, kname, &c.gpu, &sym));
    HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko));
    HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_seg));
    HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv_seg));
    HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ka_sz));

    hsa_queue_t* q = nullptr;
    HSA_CK(hsa_queue_create(c.gpu, 1024, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));
    uint8_t* ka = nullptr;
    // 8 independent C output slots (1 GiB total) so even overlapping bar=0 dispatches never alias C
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, ns_c * 256, 0, (void**)&ka));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, ka));
    struct GemmArgs { uint64_t A, B, sa, sb, C; int M, N, K; };
    for (int sc = 0; sc < ns_c; ++sc) {
        int sl = sc % ns;
        memset(ka + sc*256, 0, 256);
        GemmArgs a{ (uint64_t)dA[sl], (uint64_t)dB[sl], (uint64_t)dsa[sl], (uint64_t)dsb[sl], (uint64_t)dC[sc], M, N, K };
        memcpy(ka + sc*256, &a, sizeof(a));
    }
    hsa_signal_t sig; HSA_CK(hsa_signal_create(1, 0, nullptr, &sig));

    const double flops = 2.0 * M * N * K;
    const uint32_t blocks = (M / 128) * (N / 256);
    const int ITERS = 200;

    // Warmup 80 iters via HIP
    dim3 grid(blocks), block(256);
    for (int i = 0; i < 80; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());

    // 1. HIP per-iter-sync
    hipEvent_t s, e; CK(hipEventCreate(&s)); CK(hipEventCreate(&e));
    double sum_sync = 0;
    for (int i = 0; i < ITERS; ++i) {
        int sl = i % ns;
        CK(hipEventRecord(s));
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
        CK(hipGetLastError());
        CK(hipEventRecord(e)); CK(hipEventSynchronize(e));
        float ms = 0; CK(hipEventElapsedTime(&ms, s, e)); sum_sync += ms;
    }
    chk_ms(sum_sync / ITERS, "HIP per-iter-sync");
    printf("1. HIP per-iter-sync  (200 iters)      : %6.3f ms (%6.2f TFLOPS) [HIP event]\n",
           sum_sync/ITERS, flops/(sum_sync/ITERS*1e-3)/1e12);

    // 2. HIP back-to-back
    CK(hipEventRecord(s));
    for (int i = 0; i < ITERS; ++i) {
        int sl = i % ns;
        hipLaunchKernelGGL((fp8_gemm_bpreshuf_scaled<128,256,128,2,4,8,true,2,1>), grid, block, 0, 0, dA[sl], dB[sl], dsa[sl], dsb[sl], dC[sl], M, N, K);
    }
    CK(hipGetLastError());
    CK(hipEventRecord(e)); CK(hipEventSynchronize(e));
    float tot_hb2b = 0; CK(hipEventElapsedTime(&tot_hb2b, s, e));
    chk_ms(tot_hb2b / ITERS, "HIP back-to-back");
    printf("2. HIP back-to-back   (200 iters)      : %6.3f ms (%6.2f TFLOPS) [HIP event]\n",
           tot_hb2b/ITERS, flops/(tot_hb2b/ITERS*1e-3)/1e12);

    // Capture reference HIP outputs for slots 0 and 1 to verify raw HSA output bytes
    std::vector<std::vector<uint8_t>> refC(ns, std::vector<uint8_t>(bc));
    for (int sl = 0; sl < ns; ++sl) CK(hipMemcpy(refC[sl].data(), dC[sl], bc, hipMemcpyDeviceToHost));
    std::vector<uint8_t> gotC(bc);

    std::vector<hsa_signal_t> psigs(ITERS);
    for (int i = 0; i < ITERS; ++i) HSA_CK(hsa_signal_create(1, 0, nullptr, &psigs[i]));
    struct AqlCfg { const char* name; int bar; int acq; int rel; bool per_sig; bool batch8; };
    AqlCfg cfgs[] = {
        {"3a.HSA AQL bar=1 acq=NONE rel=NONE s=0", 1, HSA_FENCE_SCOPE_NONE,   HSA_FENCE_SCOPE_NONE,   false, false},
        {"3b.HSA AQL bar=1 acq=NONE rel=AGT  s=0", 1, HSA_FENCE_SCOPE_NONE,   HSA_FENCE_SCOPE_AGENT,  false, false},
        {"3c.HSA AQL bar=1 acq=NONE rel=SYS  s=0", 1, HSA_FENCE_SCOPE_NONE,   HSA_FENCE_SCOPE_SYSTEM, false, false},
        {"4a.HSA AQL bar=1 acq=AGT  rel=NONE s=0", 1, HSA_FENCE_SCOPE_AGENT,  HSA_FENCE_SCOPE_NONE,   false, false},
        {"4b.HSA AQL bar=1 acq=SYS  rel=NONE s=0", 1, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_NONE,   false, false},
        {"4c.HSA AQL bar=1 acq=SYS  rel=SYS  s=0", 1, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, false, false},
        {"5. HSA AQL bar=0 (8-slot batched)  s=0", 0, HSA_FENCE_SCOPE_NONE,   HSA_FENCE_SCOPE_NONE,   false, true},
        {"6. HSA AQL bar=1 acq=SYS  rel=SYS  s=1", 1, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, true,  false},
        {"7. HSA AQL bar=1 acq=NONE rel=NONE s=1", 1, HSA_FENCE_SCOPE_NONE,   HSA_FENCE_SCOPE_NONE,   true,  false},
    };
    for (auto& cf : cfgs) {
        for (int sc = 0; sc < ns_c; ++sc) CK(hipMemset(dC[sc], 0xAA, bc));
        CK(hipDeviceSynchronize());
        hsa_signal_store_relaxed(sig, 1);
        for (int i = 0; i < ITERS; ++i) hsa_signal_store_relaxed(psigs[i], 1);

        int mid_bars = cf.batch8 ? ((ITERS - 1) / ns_c) : 0;
        int total_pkts = ITERS + mid_bars + 1;
        auto t0 = std::chrono::steady_clock::now();
        uint64_t bidx = hsa_queue_add_write_index_relaxed(q, total_pkts);
        uint64_t cur = 0;
        for (int i = 0; i < ITERS; ++i) {
            auto* p = ((hsa_kernel_dispatch_packet_t*)q->base_address) + ((bidx + cur) & (q->size - 1));
            // Clear only bytes after header so header stays INVALID (1) until release-store
            memset((char*)p + sizeof(p->header), 0, sizeof(*p) - sizeof(p->header));
            p->setup = 1;
            p->workgroup_size_x = 256; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
            p->grid_size_x = blocks * 256; p->grid_size_y = 1; p->grid_size_z = 1;
            p->group_segment_size = group_seg;
            p->private_segment_size = priv_seg;
            p->kernel_object = ko;
            p->kernarg_address = ka + (i % ns_c) * 256;
            if (cf.per_sig) p->completion_signal = psigs[i];
            uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                         | (cf.bar << HSA_PACKET_HEADER_BARRIER)
                         | (cf.acq << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                         | (cf.rel << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
            __atomic_store_n(&p->header, hdr, __ATOMIC_RELEASE);
            cur++;
            // For bar=0, insert an inter-batch barrier every ns_c dispatches so <= 8 C slots are in flight
            if (cf.batch8 && ((i + 1) % ns_c == 0) && (i + 1 < ITERS)) {
                auto* mb = ((hsa_barrier_and_packet_t*)q->base_address) + ((bidx + cur) & (q->size - 1));
                memset((char*)mb + sizeof(mb->header), 0, sizeof(*mb) - sizeof(mb->header));
                uint16_t mbhdr = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE)
                               | (1 << HSA_PACKET_HEADER_BARRIER)
                               | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                               | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
                __atomic_store_n(&mb->header, mbhdr, __ATOMIC_RELEASE);
                cur++;
            }
        }
        auto* bp = ((hsa_barrier_and_packet_t*)q->base_address) + ((bidx + cur) & (q->size - 1));
        memset((char*)bp + sizeof(bp->header), 0, sizeof(*bp) - sizeof(bp->header));
        bp->completion_signal = sig;
        uint16_t bhdr = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE)
                      | (1 << HSA_PACKET_HEADER_BARRIER)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
        __atomic_store_n(&bp->header, bhdr, __ATOMIC_RELEASE);

        hsa_signal_store_screlease(q->doorbell_signal, bidx + total_pkts - 1);
        wait_signal_zero(sig);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
        chk_ms(ms, cf.name);

        // Verify final output buffers match HIP reference byte-for-byte
        int matched = 0;
        for (int sc = 0; sc < ns_c; ++sc) {
            CK(hipMemcpy(gotC.data(), dC[sc], bc, hipMemcpyDeviceToHost));
            if (memcmp(gotC.data(), refC[sc % ns].data(), bc) == 0) matched++;
        }
        if (matched != ns_c) {
            fprintf(stderr, "Output mismatch for %s (%d/%d slots matched)\n", cf.name, matched, ns_c);
            return 1;
        }
        printf("%-38s : %6.3f ms (%6.2f TFLOPS) [host, %d/%d C ok]\n",
               cf.name, ms, flops/(ms*1e-3)/1e12, matched, ns_c);
    }

    hsa_queue_destroy(q);
    return 0;
}
