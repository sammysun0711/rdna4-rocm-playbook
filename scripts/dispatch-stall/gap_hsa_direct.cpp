#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define HSA_CK(x) do { hsa_status_t _hs = (x); if (_hs != HSA_STATUS_SUCCESS) { \
  const char* _str = nullptr; hsa_status_string(_hs, &_str); \
  fprintf(stderr, "HSA err %d (%s) at line %d\n", (int)_hs, _str ? _str : "?", __LINE__); exit(1); } } while (0)

struct Ctx {
    hsa_agent_t gpu{};
    hsa_amd_memory_pool_t kernarg_pool{};
    hsa_amd_memory_pool_t coarse_pool{};
    char gpu_name[64]{};
    uint32_t dom = 0, bdf = 0;
    bool has_gpu = false, has_ka = false, has_coarse = false;
};

static hsa_status_t find_gpu(hsa_agent_t a, void* d) {
    auto* c = (Ctx*)d;
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS && t == HSA_DEVICE_TYPE_GPU) {
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, c->gpu_name);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &c->dom);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &c->bdf);
        c->gpu = a; c->has_gpu = true; return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu_ka(hsa_agent_t a, void* d) {
    auto* c = (Ctx*)d;
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS && t == HSA_DEVICE_TYPE_CPU) {
        hsa_amd_agent_iterate_memory_pools(a, [](hsa_amd_memory_pool_t p, void* dd) -> hsa_status_t {
            auto* cc = (Ctx*)dd;
            hsa_amd_segment_t seg; uint32_t flags = 0;
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
            if (seg == HSA_AMD_SEGMENT_GLOBAL && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)) {
                cc->kernarg_pool = p; cc->has_ka = true; return HSA_STATUS_INFO_BREAK;
            }
            return HSA_STATUS_SUCCESS;
        }, c);
        if (c->has_ka) return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_pool(hsa_amd_memory_pool_t p, void* d) {
    auto* c = (Ctx*)d;
    hsa_amd_segment_t seg; uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) {
        c->coarse_pool = p; c->has_coarse = true; return HSA_STATUS_INFO_BREAK;
    }
    if (seg == HSA_AMD_SEGMENT_GLOBAL && !c->has_coarse) {
        c->coarse_pool = p; c->has_coarse = true;
    }
    return HSA_STATUS_SUCCESS;
}

static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static void wait_signal_zero(hsa_signal_t sig, int timeout_sec = 30) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 100000000ULL, HSA_WAIT_STATE_ACTIVE) != 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            fprintf(stderr, "Timed out after %ds waiting for HSA completion signal\n", timeout_sec);
            exit(1);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <raw_kernels.elf>\n", argv[0]);
        return 1;
    }
    const char* hsaco_path = argv[1];
    HSA_CK(hsa_init());
    Ctx ctx;
    hsa_iterate_agents(find_gpu, &ctx);
    hsa_iterate_agents(find_cpu_ka, &ctx);
    if (!ctx.has_gpu || !ctx.has_ka) { fprintf(stderr, "Missing visible GPU agent or kernarg pool (check ROCR_VISIBLE_DEVICES)\n"); return 1; }
    hsa_amd_agent_iterate_memory_pools(ctx.gpu, find_gpu_pool, &ctx);
    printf("HSA GPU agent: %s (%04x:%02x:%02x.%x)\n",
           ctx.gpu_name, ctx.dom, (ctx.bdf >> 8) & 0xff, (ctx.bdf >> 3) & 0x1f, ctx.bdf & 0x7);

    // Load HSACO
    std::ifstream ifs(hsaco_path, std::ios::binary);
    std::vector<char> bin((std::istreambuf_iterator<char>(ifs)), {});
    hsa_code_object_reader_t rdr;
    HSA_CK(hsa_code_object_reader_create_from_memory(bin.data(), bin.size(), &rdr));
    hsa_executable_t exe;
    HSA_CK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe));
    HSA_CK(hsa_executable_load_agent_code_object(exe, ctx.gpu, rdr, nullptr, nullptr));
    HSA_CK(hsa_executable_freeze(exe, nullptr));

    auto get_ko = [&](const char* sym) {
        hsa_executable_symbol_t s;
        HSA_CK(hsa_executable_get_symbol_by_name(exe, sym, &ctx.gpu, &s));
        uint64_t ko = 0;
        HSA_CK(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko));
        return ko;
    };
    uint64_t ko_spin = get_ko("spin1.kd");
    uint64_t ko_probe = get_ko("probe1.kd");

    hsa_queue_t* q = nullptr;
    HSA_CK(hsa_queue_create(ctx.gpu, 1024, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));

    const int G = 12, M = G * 4;
    uint64_t* ts = nullptr;
    HSA_CK(hsa_amd_memory_pool_allocate(ctx.kernarg_pool, 2 * M * sizeof(uint64_t), 0, (void**)&ts));
    HSA_CK(hsa_amd_agents_allow_access(1, &ctx.gpu, nullptr, ts));

    // Allocate kernargs (64 bytes aligned per dispatch)
    uint8_t* ka_base = nullptr;
    HSA_CK(hsa_amd_memory_pool_allocate(ctx.kernarg_pool, M * 64, 0, (void**)&ka_base));
    HSA_CK(hsa_amd_agents_allow_access(1, &ctx.gpu, nullptr, ka_base));

    hsa_signal_t sig_done;
    HSA_CK(hsa_signal_create(1, 0, nullptr, &sig_done));
    std::vector<hsa_signal_t> per_pkt_sigs(M);
    for (int i = 0; i < M; ++i) HSA_CK(hsa_signal_create(1, 0, nullptr, &per_pkt_sigs[i]));

    struct Mode { const char* name; int barrier; int fence; bool per_pkt_sig; int dur_us; };
    Mode modes[] = {
        {"RAW HSA: L=900us  bar=1 fence=SYS  sig=0", 1, HSA_FENCE_SCOPE_SYSTEM, false,  900},
        {"RAW HSA: L=1500us bar=1 fence=SYS  sig=0", 1, HSA_FENCE_SCOPE_SYSTEM, false, 1500},
        {"RAW HSA: L=1500us bar=1 fence=NONE sig=0", 1, HSA_FENCE_SCOPE_NONE,   false, 1500},
        {"RAW HSA: L=1500us bar=0 fence=NONE sig=0", 0, HSA_FENCE_SCOPE_NONE,   false, 1500},
        {"RAW HSA: L=1500us bar=1 fence=SYS  sig=1", 1, HSA_FENCE_SCOPE_SYSTEM, true,  1500},
    };

    for (auto& md : modes) {
        memset(ts, 0, 2 * M * sizeof(uint64_t));
        hsa_signal_store_relaxed(sig_done, 1);
        for (int i = 0; i < M; ++i) hsa_signal_store_relaxed(per_pkt_sigs[i], 1);

        uint64_t ticks = (uint64_t)md.dur_us * 100ULL; // 100 MHz wall_clock64
        // Reserve M kernel packets + 1 terminal BARRIER_AND packet (ensures all kernels finish even when bar=0)
        uint64_t base_idx = hsa_queue_add_write_index_relaxed(q, M + 1);
        for (int i = 0; i < M; ++i) {
            bool is_long = (i % 4 == 0);
            uint8_t* ka = ka_base + i * 64;
            memset(ka, 0, 64);
            uint64_t ptr = (uint64_t)(ts + 2 * i);
            memcpy(ka, &ptr, 8);
            if (is_long) memcpy(ka + 8, &ticks, 8);

            auto* pkt = ((hsa_kernel_dispatch_packet_t*)q->base_address) + ((base_idx + i) & (q->size - 1));
            // Clear only bytes after header so header stays INVALID (1) until release-store
            memset((char*)pkt + sizeof(pkt->header), 0, sizeof(*pkt) - sizeof(pkt->header));
            pkt->setup = 1;
            pkt->workgroup_size_x = 32; pkt->workgroup_size_y = 1; pkt->workgroup_size_z = 1;
            pkt->grid_size_x = 32;      pkt->grid_size_y = 1;      pkt->grid_size_z = 1;
            pkt->kernel_object = is_long ? ko_spin : ko_probe;
            pkt->kernarg_address = ka;
            if (md.per_pkt_sig) pkt->completion_signal = per_pkt_sigs[i];

            uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                         | ((md.barrier ? 1 : 0) << HSA_PACKET_HEADER_BARRIER)
                         | (md.fence << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                         | (md.fence << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
            __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);
        }
        // Terminal BARRIER_AND with SYSTEM fences so sig_done only fires after every kernel completes and flushes
        auto* bp = ((hsa_barrier_and_packet_t*)q->base_address) + ((base_idx + M) & (q->size - 1));
        memset((char*)bp + sizeof(bp->header), 0, sizeof(*bp) - sizeof(bp->header));
        bp->completion_signal = sig_done;
        uint16_t bhdr = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE)
                      | (1 << HSA_PACKET_HEADER_BARRIER)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
        __atomic_store_n(&bp->header, bhdr, __ATOMIC_RELEASE);

        // Ring doorbell ONCE for all M + 1 packets!
        hsa_signal_store_screlease(q->doorbell_signal, base_idx + M);
        wait_signal_zero(sig_done);

        printf("[%s]\n", md.name);
        const char* nm[] = {"L  ", "P+1", "P+2", "P+3"};
        for (int pos = 0; pos < 4; ++pos) {
            std::vector<double> vd, vg;
            for (int g = 2; g < G; ++g) {
                int idx = 4 * g + pos;
                vd.push_back((ts[2*idx+1] - ts[2*idx]) / 100.0);
                vg.push_back((double)((long long)ts[2*idx] - (long long)ts[2*(idx-1)+1]) / 100.0);
            }
            printf("  %s: dur_p50=%7.1f us | gap_before_p50=%7.1f us\n", nm[pos], med(vd), med(vg));
        }
    }

    hsa_queue_destroy(q);
    hsa_shut_down();
    return 0;
}
