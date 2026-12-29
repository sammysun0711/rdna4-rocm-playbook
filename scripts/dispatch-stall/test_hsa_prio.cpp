#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define HSA_CK(x) do { hsa_status_t _hs = (x); if (_hs != HSA_STATUS_SUCCESS) { \
  const char* _str = nullptr; hsa_status_string(_hs, &_str); \
  fprintf(stderr, "HSA err %d (%s) at line %d\n", (int)_hs, _str ? _str : "?", __LINE__); exit(1); } } while (0)

struct Ctx { hsa_agent_t gpu{}; hsa_amd_memory_pool_t ka{}; char name[64]{}; uint32_t dom=0, bdf=0; bool hg=false, hk=false; };
static hsa_status_t fg(hsa_agent_t a, void* d) {
    auto* c = (Ctx*)d; hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t)==HSA_STATUS_SUCCESS && t==HSA_DEVICE_TYPE_GPU) {
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, c->name);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &c->dom);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &c->bdf);
        c->gpu=a; c->hg=true; return HSA_STATUS_INFO_BREAK;
    } return HSA_STATUS_SUCCESS;
}
static hsa_status_t fk(hsa_agent_t a, void* d) {
    auto* c = (Ctx*)d; hsa_device_type_t t;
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
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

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
    HSA_CK(hsa_init());
    Ctx c; hsa_iterate_agents(fg, &c); hsa_iterate_agents(fk, &c);
    if (!c.hg || !c.hk) { fprintf(stderr, "Missing visible GPU agent or kernarg pool (check ROCR_VISIBLE_DEVICES)\n"); return 1; }
    printf("HSA GPU agent: %s (%04x:%02x:%02x.%x)\n",
           c.name, c.dom, (c.bdf >> 8) & 0xff, (c.bdf >> 3) & 0x1f, c.bdf & 0x7);
    std::ifstream ifs(argv[1], std::ios::binary);
    std::vector<char> bin((std::istreambuf_iterator<char>(ifs)), {});
    hsa_code_object_reader_t rdr; HSA_CK(hsa_code_object_reader_create_from_memory(bin.data(), bin.size(), &rdr));
    hsa_executable_t exe; HSA_CK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe));
    HSA_CK(hsa_executable_load_agent_code_object(exe, c.gpu, rdr, nullptr, nullptr));
    HSA_CK(hsa_executable_freeze(exe, nullptr));
    auto gko = [&](const char* s){ hsa_executable_symbol_t sym; uint64_t ko=0;
        HSA_CK(hsa_executable_get_symbol_by_name(exe, s, &c.gpu, &sym));
        HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko)); return ko; };
    uint64_t ko_spin = gko("spin1.kd"), ko_probe = gko("probe1.kd");

    const int G = 12, M = G * 4;
    uint64_t* ts; uint8_t* ka;
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, 2*M*8, 0, (void**)&ts));
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, M*64, 0, (void**)&ka));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, ts));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, ka));
    hsa_signal_t sig; HSA_CK(hsa_signal_create(1, 0, nullptr, &sig));

    // Test HSA_AMD_QUEUE_PRIORITY_LOW, NORMAL, HIGH + 2-slot independent bar=0 LLLL (2000us x 20)
    struct { const char* name; hsa_amd_queue_priority_t pr; } prios[] = {
        {"PRIORITY_LOW",    HSA_AMD_QUEUE_PRIORITY_LOW},
        {"PRIORITY_NORMAL", HSA_AMD_QUEUE_PRIORITY_NORMAL},
        {"PRIORITY_HIGH",   HSA_AMD_QUEUE_PRIORITY_HIGH},
    };
    for (auto& pr : prios) {
        hsa_queue_t* q = nullptr;
        HSA_CK(hsa_queue_create(c.gpu, 1024, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));
        HSA_CK(hsa_amd_queue_set_priority(q, pr.pr));
        memset(ts, 0, 2*M*8); hsa_signal_store_relaxed(sig, 1);
        uint64_t ticks = 150000;
        // Reserve M kernel packets + 1 terminal SYSTEM-scope BARRIER_AND packet for host timestamp visibility
        uint64_t bidx = hsa_queue_add_write_index_relaxed(q, M + 1);
        for (int i = 0; i < M; ++i) {
            bool is_l = (i % 4 == 0);
            uint8_t* k = ka + i*64; memset(k, 0, 64);
            uint64_t ptr = (uint64_t)(ts + 2*i); memcpy(k, &ptr, 8);
            if (is_l) memcpy(k+8, &ticks, 8);
            auto* p = ((hsa_kernel_dispatch_packet_t*)q->base_address) + ((bidx+i) & (q->size-1));
            memset((char*)p + sizeof(p->header), 0, sizeof(*p) - sizeof(p->header)); p->setup = 1;
            p->workgroup_size_x = 32; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
            p->grid_size_x = 32; p->grid_size_y = 1; p->grid_size_z = 1;
            p->kernel_object = is_l ? ko_spin : ko_probe; p->kernarg_address = k;
            uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                         | (1 << HSA_PACKET_HEADER_BARRIER)
                         | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                         | (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
            __atomic_store_n(&p->header, hdr, __ATOMIC_RELEASE);
        }
        auto* bp = ((hsa_barrier_and_packet_t*)q->base_address) + ((bidx + M) & (q->size - 1));
        memset((char*)bp + sizeof(bp->header), 0, sizeof(*bp) - sizeof(bp->header));
        bp->completion_signal = sig;
        uint16_t bhdr = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE)
                      | (1 << HSA_PACKET_HEADER_BARRIER)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE)
                      | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
        __atomic_store_n(&bp->header, bhdr, __ATOMIC_RELEASE);
        hsa_signal_store_screlease(q->doorbell_signal, bidx + M);
        wait_signal_zero(sig);
        std::vector<double> gp1, gp2;
        for (int g = 2; g < G; ++g) {
            gp1.push_back((double)((long long)ts[2*(4*g+1)] - (long long)ts[2*(4*g+0)+1])/100.0);
            gp2.push_back((double)((long long)ts[2*(4*g+2)] - (long long)ts[2*(4*g+1)+1])/100.0);
        }
        printf("%-16s | P+1 gap=%6.1f us | P+2 gap=%6.1f us\n", pr.name, med(gp1), med(gp2));
        hsa_queue_destroy(q);
    }
    hsa_shut_down();
    return 0;
}
