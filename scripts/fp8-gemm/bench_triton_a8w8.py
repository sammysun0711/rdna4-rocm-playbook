#!/usr/bin/env python3
"""Benchmark aiter Triton gemm_a8w8 (128x128x128, random FP8) with rotating buffers & amd-smi telemetry."""
import argparse
import math
import os
import subprocess
import threading
import time
import torch
from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("CU_NUM", "32")

def monitor_smi(gpu_id, stop_evt, samples):
    while not stop_evt.is_set():
        out = subprocess.check_output(["amd-smi", "metric", "-g", str(gpu_id), "-c", "-p"], text=True)
        clk = pwr = None
        for line in out.splitlines():
            if "SOCKET_POWER:" in line:
                pwr = line.strip()
            if "CLK:" in line and "MIN_CLK" not in line and "MAX_CLK" not in line and clk is None:
                clk = line.strip()
        samples.append((clk, pwr))
        time.sleep(0.3)

def main():
    parser = argparse.ArgumentParser(description="Rotating-buffer aiter Triton gemm_a8w8 FP8 benchmark")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rotating", type=int, default=512, help="Rotating buffer pool size in MiB (0 = disable)")
    parser.add_argument("--cold_iters", type=int, default=80, help="Warmup iterations")
    parser.add_argument("--min_slots", type=int, default=2, help="Minimum rotating buffer slots")
    parser.add_argument("--iters", type=int, default=0, help="Override timed iterations (0 = auto)")
    args = parser.parse_args()

    shapes = [(4096, 4096, 4096), (8192, 8192, 8192), (16384, 16384, 8192)]
    for M, N, K in shapes:
        # Problem size: A (M*K*1B) + B (N*K*1B) + C (M*N*2B)
        prob_bytes = M * K + N * K + M * N * 2
        rot_bytes = args.rotating * 1024 * 1024
        num_slots = math.ceil(rot_bytes / prob_bytes) if args.rotating > 0 else 1
        num_slots = max(num_slots, args.min_slots)
        # Cap total allocation to <= 6 GiB for 16 GB RX 9070 XT
        while num_slots > 1 and num_slots * prob_bytes > 6 * 1024**3:
            num_slots -= 1

        xs_slots = [(torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn) for _ in range(num_slots)]
        ws_slots = [(torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn) for _ in range(num_slots)]
        sa_slots = [torch.ones(M, 1, device="cuda", dtype=torch.float32) for _ in range(num_slots)]
        sb_slots = [torch.ones(1, N, device="cuda", dtype=torch.float32) for _ in range(num_slots)]
        y_slots  = [torch.empty(M, N, device="cuda", dtype=torch.bfloat16) for _ in range(num_slots)]

        cfg = {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 4, "num_warps": 8, "num_stages": 2,
            "waves_per_eu": 1, "matrix_instr_nonkdim": 16,
            "cache_modifier": None, "NUM_KSPLIT": 1, "SPLITK_BLOCK_SIZE": K,
        }

        # Cold warmup
        for i in range(args.cold_iters):
            sl = i % num_slots
            gemm_a8w8(xs_slots[sl], ws_slots[sl], sa_slots[sl], sb_slots[sl], dtype=torch.bfloat16, y=y_slots[sl], config=cfg)
        torch.cuda.synchronize()

        samples = []
        stop_evt = threading.Event()
        th = threading.Thread(target=monitor_smi, args=(args.gpu, stop_evt, samples), daemon=True)
        th.start()

        iters = args.iters if args.iters > 0 else (200 if M <= 4096 else (100 if M <= 8192 else 50))
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for i in range(iters):
            sl = i % num_slots
            gemm_a8w8(xs_slots[sl], ws_slots[sl], sa_slots[sl], sb_slots[sl], dtype=torch.bfloat16, y=y_slots[sl], config=cfg)
        e.record()
        torch.cuda.synchronize()
        stop_evt.set()
        th.join()

        ms = s.elapsed_time(e) / iters
        tflops = (2 * M * N * K) / (ms * 1e-3) / 1e12
        last_sample = samples[-1] if samples else ("N/A", "N/A")
        print(
            f"aiter Triton gemm_a8w8 {M}x{N}x{K} | slots={num_slots:2d} ({num_slots * prob_bytes // (1024**2):4d} MiB) "
            f"| cold={args.cold_iters} iters={iters:3d} | {ms:6.3f} ms | {tflops:6.2f} TFLOPS | {last_sample}",
            flush=True,
        )

        # Free VRAM before next shape
        del xs_slots, ws_slots, sa_slots, sb_slots, y_slots
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
