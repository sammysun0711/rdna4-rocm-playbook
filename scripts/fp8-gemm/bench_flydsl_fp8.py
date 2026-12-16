#!/usr/bin/env python3
"""Benchmark ROCm/FlyDSL rdna_fp8_preshuffle_gemm.py (zero-LDS decode vs large-M) on gfx1201.

Usage:
    git clone --depth 1 https://github.com/ROCm/FlyDSL.git build/FlyDSL
    HIP_VISIBLE_DEVICES=0 PYTHONPATH=build/FlyDSL python3 bench_flydsl_fp8.py
"""
import torch
from kernels.gemm.rdna_fp8_preshuffle_gemm import (
    compile_fp8_gemm,
    preshuffle_b_fp8,
    fp8_quantize_per_token,
    fp8_quantize_per_channel,
)

def main():
    shapes = [
        (32, 8192, 6144, 32, 128, 32, 2),
        (1024, 8192, 8192, 128, 128, 32, 2),
        (4096, 4096, 4096, 128, 128, 64, 2),
        (8192, 8192, 8192, 128, 128, 64, 2),
        (16384, 16384, 8192, 128, 128, 64, 1),
    ]
    for M, N, K, tm, tn, tk, ku in shapes:
        fn = compile_fp8_gemm(M=M, N=N, K=K, tile_m=tm, tile_n=tn, tile_k=tk, k_unroll=ku)
        A = torch.randn(M, K, device="cuda") * 0.1
        B = torch.randn(K, N, device="cuda") * 0.1
        A_fp8, sa = fp8_quantize_per_token(A)
        B_fp8, sb = fp8_quantize_per_channel(B)
        B_shuf = preshuffle_b_fp8(B_fp8).view(torch.float32).contiguous()
        A_v = A_fp8.view(torch.float32).contiguous()
        C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        stream = torch.cuda.current_stream()

        for _ in range(10):
            fn(C, A_v, B_shuf, sa.contiguous(), sb.contiguous(), stream)
        torch.cuda.synchronize()

        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        iters = 30
        s.record()
        for _ in range(iters):
            fn(C, A_v, B_shuf, sa.contiguous(), sb.contiguous(), stream)
        e.record()
        torch.cuda.synchronize()

        ms = s.elapsed_time(e) / iters
        tflops = (2 * M * N * K) / (ms * 1e-3) / 1e12
        print(f"FlyDSL FP8 {M}x{N}x{K} (tile={tm}x{tn}x{tk}, u={ku}): {ms:.3f} ms | {tflops:.2f} TFLOPS", flush=True)

if __name__ == "__main__":
    main()
