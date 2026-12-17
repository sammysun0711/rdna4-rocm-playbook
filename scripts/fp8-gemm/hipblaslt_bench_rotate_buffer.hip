#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CHECK_HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d at %d\n", e, __LINE__); exit(1); } } while(0)
#define CHECK_LT(x)  do { hipblasStatus_t s = (x); if (s != HIPBLAS_STATUS_SUCCESS) { fprintf(stderr, "hipBLASLt err %d at %d\n", s, __LINE__); exit(1); } } while(0)

__global__ void init_rand_fp8(uint8_t* dst, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t x = (uint32_t)i * 1664525u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
        dst[i] = ((x & 1) << 7) | ((3 + ((x >> 1) % 5)) << 3) | ((x >> 5) & 7);
    }
}

void run_case(hipblasLtHandle_t handle, void* workspace, size_t ws_size,
              int M, int N, int K, hipblasOperation_t opA, hipblasOperation_t opB,
              hipDataType outType, int rotating_mib, int cold_iters, int iters) {
    size_t out_elem = (outType == HIP_R_32F) ? 4 : 2;
    size_t bytes_a = (size_t)M * K;
    size_t bytes_b = (size_t)N * K;
    size_t bytes_c = (size_t)M * N * out_elem;
    size_t prob_bytes = bytes_a + bytes_b + bytes_c;
    size_t rot_bytes = (size_t)rotating_mib * 1024ULL * 1024ULL;
    int slots = (rotating_mib > 0) ? (int)((rot_bytes + prob_bytes - 1) / prob_bytes) : 1;
    if (slots < 1) slots = 1;

    std::vector<void*> dA(slots), dB(slots), dC(slots);
    for (int s = 0; s < slots; ++s) {
        CHECK_HIP(hipMalloc(&dA[s], bytes_a));
        CHECK_HIP(hipMalloc(&dB[s], bytes_b));
        CHECK_HIP(hipMalloc(&dC[s], bytes_c));
        hipLaunchKernelGGL(init_rand_fp8, dim3((bytes_a+255)/256), dim3(256), 0, 0, (uint8_t*)dA[s], bytes_a, 123u + s*17u);
        hipLaunchKernelGGL(init_rand_fp8, dim3((bytes_b+255)/256), dim3(256), 0, 0, (uint8_t*)dB[s], bytes_b, 456u + s*31u);
    }
    CHECK_HIP(hipDeviceSynchronize());

    hipblasLtMatmulDesc_t desc;
    CHECK_LT(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

    int64_t a_rows = (opA == HIPBLAS_OP_T) ? K : M, a_cols = (opA == HIPBLAS_OP_T) ? M : K;
    int64_t b_rows = (opB == HIPBLAS_OP_T) ? N : K, b_cols = (opB == HIPBLAS_OP_T) ? K : N;
    hipblasLtMatrixLayout_t layA, layB, layC;
    CHECK_LT(hipblasLtMatrixLayoutCreate(&layA, HIP_R_8F_E4M3, a_rows, a_cols, a_rows));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&layB, HIP_R_8F_E4M3, b_rows, b_cols, b_rows));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&layC, outType, M, N, M));

    hipblasLtMatmulPreference_t pref;
    CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
    CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

    hipblasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(handle, desc, layA, layB, layC, layC, pref, 1, &heur, &returned));
    if (returned == 0) {
        printf("  %5dx%5dx%5d %c,%c %-6s | NO ALGO\n", M, N, K, opA==HIPBLAS_OP_T?'T':'N', opB==HIPBLAS_OP_T?'T':'N', outType==HIP_R_32F?"f32_r":"bf16_r");
        return;
    }

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < cold_iters; ++i) {
        int sl = i % slots;
        CHECK_LT(hipblasLtMatmul(handle, desc, &alpha, dA[sl], layA, dB[sl], layB, &beta, dC[sl], layC, dC[sl], layC, &heur.algo, workspace, ws_size, 0));
    }
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        int sl = i % slots;
        CHECK_LT(hipblasLtMatmul(handle, desc, &alpha, dA[sl], layA, dB[sl], layB, &beta, dC[sl], layC, dC[sl], layC, &heur.algo, workspace, ws_size, 0));
    }
    CHECK_HIP(hipEventRecord(ev1));
    CHECK_HIP(hipEventSynchronize(ev1));
    float ms = 0;
    CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
    double us = (ms * 1000.0) / iters;
    double tflops = (2.0 * M * N * K) / (us * 1e-6) / 1e12;
    printf("  %5dx%5dx%5d | %c,%c | %-6s | slots=%d | cold=%2d iters=%3d | %9.1f us | %6.2f TFLOPS\n",
           M, N, K, opA==HIPBLAS_OP_T?'T':'N', opB==HIPBLAS_OP_T?'T':'N',
           outType==HIP_R_32F?"f32_r":"bf16_r", slots, cold_iters, iters, us, tflops);
    fflush(stdout);

    CHECK_HIP(hipEventDestroy(ev0)); CHECK_HIP(hipEventDestroy(ev1));
    CHECK_LT(hipblasLtMatmulPreferenceDestroy(pref));
    CHECK_LT(hipblasLtMatrixLayoutDestroy(layA)); CHECK_LT(hipblasLtMatrixLayoutDestroy(layB)); CHECK_LT(hipblasLtMatrixLayoutDestroy(layC));
    CHECK_LT(hipblasLtMatmulDescDestroy(desc));
    for (int s = 0; s < slots; ++s) { CHECK_HIP(hipFree(dA[s])); CHECK_HIP(hipFree(dB[s])); CHECK_HIP(hipFree(dC[s])); }
}

int main() {
    hipblasLtHandle_t handle;
    CHECK_LT(hipblasLtCreate(&handle));
    size_t ws_size = 32 * 1024 * 1024;
    void* ws = nullptr;
    CHECK_HIP(hipMalloc(&ws, ws_size));

    printf("=== hipBLASLt C++ API Rotating-Buffer Benchmark (--rotating 512 --cold_iters 80) ===\n");
    int shapes[][3] = {
        {8192, 8192, 8192},
        {8192, 10240, 8192},
        {8192, 28672, 8192},
        {3072, 4096, 8192},
        {16384, 16384, 8192},
    };
    for (auto& s : shapes) {
        int M = s[0], N = s[1], K = s[2];
        int iters = (M >= 16384 || N >= 28672) ? 200 : 500;
        run_case(handle, ws, ws_size, M, N, K, HIPBLAS_OP_T, HIPBLAS_OP_N, HIP_R_32F,  512, 80, iters);
        run_case(handle, ws, ws_size, M, N, K, HIPBLAS_OP_N, HIPBLAS_OP_N, HIP_R_16BF, 512, 80, iters);
    }
    CHECK_HIP(hipFree(ws));
    CHECK_LT(hipblasLtDestroy(handle));
    return 0;
}
