// Benchmark-only bridge to the playbook's actual HIP kernels and input generators.
#include "fp8_gemm_gfx1201.hip"

extern "C" hipError_t init_slot(
    uint8_t* a, uint8_t* b, uint4* packed, float* sa, float* sb,
    int m, int n, int k, int slot, hipStream_t stream
) {
    size_t na = size_t(m) * k, nb = size_t(n) * k;
    init_random_fp8<<<(na + 255) / 256, 256, 0, stream>>>(a, na, 1234u + slot * 97u);
    init_random_fp8<<<(nb + 255) / 256, 256, 0, stream>>>(b, nb, 5678u + slot * 131u);
    preshuffle_b_n64k32_kernel<<<dim3(n / 64, k / 32), dim3(32, 4), 0, stream>>>(b, packed, n, k);
    init_scales<<<(m + 255) / 256, 256, 0, stream>>>(sa, m, 111u + slot);
    init_scales<<<(n + 255) / 256, 256, 0, stream>>>(sb, n, 222u + slot);
    return hipGetLastError();
}

extern "C" hipError_t run_hip(
    uint16_t* c, const uint8_t* a, const uint4* packed, const float* sa, const float* sb,
    int m, int n, int k, int variant, hipStream_t stream
) {
    int grid = (m / 128) * (n / 256);
    if (variant == 0)
        fp8_gemm_bpreshuf_scaled<128, 256, 128, 2, 4, 8, true, 2, 1>
            <<<grid, 256, 0, stream>>>(a, packed, sa, sb, c, m, n, k);
    else if (variant == 1)
        fp8_gemm_bpreshuf_scaled<128, 256, 128, 2, 4, 8, false, 2, 1>
            <<<grid, 256, 0, stream>>>(a, packed, sa, sb, c, m, n, k);
    else
        fp8_gemm_bpreshuf_scaled<128, 256, 64, 2, 4, 8, true, 2, 2>
            <<<grid, 256, 0, stream>>>(a, packed, sa, sb, c, m, n, k);
    return hipGetLastError();
}
