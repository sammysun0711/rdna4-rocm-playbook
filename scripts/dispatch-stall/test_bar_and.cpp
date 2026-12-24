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
    auto* c=(Ctx*)d; hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t)==HSA_STATUS_SUCCESS && t==HSA_DEVICE_TYPE_GPU) {
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, c->name);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &c->dom);
        hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &c->bdf);
        c->gpu=a; c->hg=true; return HSA_STATUS_INFO_BREAK;
    } return HSA_STATUS_SUCCESS;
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
static double med(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }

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
        fprintf(stderr, "Usage: %s <raw_bar_kernels.elf>\n", argv[0]);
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
    hsa_executable_symbol_t sym; uint64_t ko=0;
    HSA_CK(hsa_executable_get_symbol_by_name(exe, "spin_flag.kd", &c.gpu, &sym));
    HSA_CK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko));

    hsa_queue_t* q=nullptr;
    HSA_CK(hsa_queue_create(c.gpu, 1024, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));
    const int G = 10, M = G * 4;
    uint64_t* ts; uint8_t* ka; int* flag;
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, 2*M*8, 0, (void**)&ts));
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, M*64, 0, (void**)&ka));
    HSA_CK(hsa_amd_memory_pool_allocate(c.ka, 64, 0, (void**)&flag));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, ts));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, ka));
    HSA_CK(hsa_amd_agents_allow_access(1, &c.gpu, nullptr, flag));
    hsa_signal_t sig; HSA_CK(hsa_signal_create(1, 0, nullptr, &sig));

    // Mode 1: bar=0 + in-kernel atomic flag ordering (strictly sequential L -> P1 -> P2 -> P3, ZERO AQL barrier!)
    // Reserve M kernel packets + 1 terminal SYSTEM-scope BARRIER_AND packet so host reads of ts are guaranteed visible.
    memset(ts, 0, 2*M*8); *flag = 0; hsa_signal_store_relaxed(sig, 1);
    uint64_t bidx = hsa_queue_add_write_index_relaxed(q, M + 1);
    for (int i = 0; i < M; ++i) {
        uint64_t ticks = (i % 4 == 0) ? 150000ULL : 0ULL;
        struct Args { uint64_t ts_p; uint64_t dur; uint64_t wf; int wv; int pad1; uint64_t df; int dv; int pad2; };
        Args a{ (uint64_t)(ts + 2*i), ticks, (i>0 ? (uint64_t)flag : 0ULL), i, 0, (uint64_t)flag, i+1, 0 };
        memcpy(ka + i*64, &a, sizeof(a));
        auto* p = ((hsa_kernel_dispatch_packet_t*)q->base_address) + ((bidx+i) & (q->size-1));
        memset((char*)p + sizeof(p->header), 0, sizeof(*p) - sizeof(p->header)); p->setup = 1;
        p->workgroup_size_x=32; p->workgroup_size_y=1; p->workgroup_size_z=1;
        p->grid_size_x=32; p->grid_size_y=1; p->grid_size_z=1;
        p->kernel_object = ko; p->kernarg_address = ka + i*64;
        uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                     | (0 << HSA_PACKET_HEADER_BARRIER)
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
    printf("[bar=0 + in-kernel atomic ordering (strictly sequential L=1500us -> P1 -> P2 -> P3)]\n");
    const char* nm[] = {"L  ", "P+1", "P+2", "P+3"};
    for (int pos = 0; pos < 4; ++pos) {
        std::vector<double> vd, vg;
        for (int g = 2; g < G; ++g) {
            int idx = 4*g + pos;
            vd.push_back((ts[2*idx+1] - ts[2*idx]) / 100.0);
            vg.push_back((double)((long long)ts[2*idx] - (long long)ts[2*(idx-1)+1]) / 100.0);
        }
        printf("  %s: dur_p50=%7.1f us | gap_before_p50=%7.1f us\n", nm[pos], med(vd), med(vg));
    }
    hsa_queue_destroy(q); hsa_shut_down();
    return 0;
}
