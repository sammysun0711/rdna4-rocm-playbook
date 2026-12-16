#!/usr/bin/env python3
"""Benchmark aiter Triton gemm_a8w8 (128x128x128, random FP8) with rotating buffers & amd-smi telemetry."""
import argparse
import math
import os
import re
import statistics
import subprocess
import threading
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Rotating-buffer aiter Triton gemm_a8w8 FP8 benchmark")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index for both HIP execution and amd-smi")
    parser.add_argument("--rotating", type=int, default=512, help="Rotating buffer pool size in MiB (0 = disable)")
    parser.add_argument("--cold_iters", type=int, default=80, help="Warmup iterations")
    parser.add_argument("--min_slots", type=int, default=2, help="Minimum rotating buffer slots when --rotating > 0")
    parser.add_argument("--iters", type=int, default=0, help="Override timed iterations (0 = auto, >=1s per shape)")
    return parser.parse_args()

def parse_num(s):
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None

def monitor_smi(gpu_id, stop_evt, samples):
    while not stop_evt.is_set():
        out = subprocess.check_output(["amd-smi", "metric", "-g", str(gpu_id), "-c", "-p"], text=True)
        sclk = pwr = None
        sec = ""
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("GFX_0:"): sec = "GFX"
            elif s.startswith("POWER:"): sec = "PWR"
            elif s.startswith(("MEM_0:", "VCLK_", "DCLK_", "FCLK_", "SOCCLK_")): sec = "OTHER"
            if sec == "GFX" and s.startswith("CLK:"):
                sclk = parse_num(s.split(":", 1)[1])
            elif sec == "PWR" and s.startswith("SOCKET_POWER:"):
                pwr = parse_num(s.split(":", 1)[1])
        if sclk is not None or pwr is not None:
            samples.append((sclk, pwr))
        time.sleep(0.25)

def main():
    args = parse_args()

    # Bind the requested physical GPU BEFORE importing/initializing torch and aiter
    os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("CU_NUM", "32")

    import torch
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

    shapes = [(4096, 4096, 4096), (8192, 8192, 8192), (16384, 16384, 8192)]
    for M, N, K in shapes:
        prob_bytes = M * K + N * K + M * N * 2
        if args.rotating > 0:
            rot_bytes = args.rotating * 1024 * 1024
            num_slots = max(math.ceil(rot_bytes / prob_bytes), args.min_slots)
            while num_slots > 1 and num_slots * prob_bytes > 6 * 1024**3:
                num_slots -= 1
        else:
            # --rotating 0 explicitly disables buffer rotation
            num_slots = 1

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

        # Sustain timed workload >= ~1.0s so amd-smi captures multiple active samples during the timed window
        iters = args.iters if args.iters > 0 else (2000 if M <= 4096 else (250 if M <= 8192 else 80))

        samples = []
        stop_evt = threading.Event()
        th = threading.Thread(target=monitor_smi, args=(args.gpu, stop_evt, samples), daemon=True)
        th.start()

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
        active = [(c, p) for (c, p) in samples if p is not None and p >= 150.0] or samples
        sclks = [c for (c, _) in active if c is not None]
        pwrs  = [p for (_, p) in active if p is not None]
        clk_str = f"{statistics.mean(sclks):.0f} MHz" if sclks else "N/A"
        pwr_str = f"{statistics.mean(pwrs):.0f} W" if pwrs else "N/A"
        print(
            f"aiter Triton gemm_a8w8 {M}x{N}x{K} | slots={num_slots:2d} ({num_slots * prob_bytes // (1024**2):4d} MiB) "
            f"| cold={args.cold_iters} iters={iters:4d} | {ms:6.3f} ms | {tflops:6.2f} TFLOPS "
            f"| SCLK={clk_str}, Power={pwr_str} (n={len(active)})",
            flush=True,
        )

        del xs_slots, ws_slots, sa_slots, sb_slots, y_slots
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
