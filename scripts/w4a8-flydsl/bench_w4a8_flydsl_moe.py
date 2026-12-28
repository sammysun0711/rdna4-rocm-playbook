#!/usr/bin/env python3
"""Benchmark of the FlyDSL W4A8 MXFP4 MoE (w4a8_moe_rdna4.py) with the problem and method of
scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py (docs/mxfp4-moe-r9700-pr74379-pr72625-repro.md):

  E=256, top-k 8, hidden 2048, intermediate 256; MXFP4 weights drawn N(0, 0.05^2) per weight set
  (seed 1000 + s, 16 experts at a time) and quantized by the OCP MX rule (exact midpoints to the
  smaller value: 35 of 402.7M values per weight set differ from ties-to-even); BF16 hidden states and
  random routings from seed 100_000 * M + r.  One timed round = --routings calls alternating over
  --weight-sets weight sets, captured in one CUDA graph; per-call time = replay time / calls,
  median of --trials trials of at least --trial-ms each.

Each M also gets one checked call (weight set 0, routing 0): relative L2 error against an fp32
reference with dequantized weights and unquantized activations, and against the torch emulation
of the kernels' numerics (w4a8_moe_rdna4.emulate), which should be 0.

Roofline (as in the report): max(bytes / 599 GB/s, FLOPs / 250 TFLOPS), bytes = routed experts x
835,584 B + BF16 input and output; FLOPs = 2 * M * top-k * (2I*H + H*I).  The two terms are also
written separately (mem_us, compute_us) with vs_mem_plus_compute = time / (mem_us + compute_us).
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w4a8_moe_rdna4 as w4a8  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--M", action="append", type=int, default=[])
p.add_argument("--N", type=int, default=256, help="intermediate size")
p.add_argument("--K", type=int, default=2048, help="hidden size")
p.add_argument("--E", type=int, default=256)
p.add_argument("--topk", type=int, default=8)
p.add_argument("--routings", type=int, default=32)
p.add_argument("--weight-sets", type=int, default=2)
p.add_argument("--trials", type=int, default=10)
p.add_argument("--trial-ms", type=float, default=50.0)
p.add_argument("--w-std", type=float, default=0.05)
p.add_argument("--no-check", action="store_true", help="skip the checked call")
p.add_argument("--slot-fp8", action="store_true",
               help="FP8 slot rows with a power-of-two scale per 64 columns (not moe_sum numerics)")
p.add_argument("--out", required=True, help="JSONL file; results are appended")
args = p.parse_args()
ARM = "flydsl-w4a8" + ("-s8" if args.slot_fp8 else "")

E, N, K, TOPK, GROUP = args.E, args.N, args.K, args.topk, 32
Ms = args.M or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
EXPERT_BYTES = 3 * N * K // 2 + 3 * N * K // GROUP

# Roofline references measured on this card, not spec peaks:
# - BW: the measured copy (read + write) bandwidth, 94% of the 640 GB/s GDDR6 spec.  It is not a
#   read ceiling (a streaming-read Triton kernel over 2 GiB reaches about 619 GB/s): calls that
#   mostly read weights (M=32-128) run at 599-603 GB/s, so roofline_frac can be slightly above
#   1.0.  Not from Infinity Cache reuse: the same holds with --weight-sets 16
#   (logs/w4a8-flydsl-r9700/ws16/), where no weights stay in the 64 MB cache between calls.
# - PEAK: sustained FP8 GEMM at the 317 W cap (docs/fp8-gemm-gfx1201-investigation-1216.md:
#   249-259 TFLOPS for its HIP GEMM; 264-273 for the FlyDSL port on main), not the 389.3 spec.
BW, PEAK = 599e9, 250e12
E2M1_MIDPOINTS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")


def quant_mxfp4(w):  # identical to bench_pr74379_pr72625_mxfp4_moe.py
    blocks = w.unflatten(-1, (-1, GROUP))
    exp = torch.floor(torch.log2(blocks.abs().amax(-1, keepdim=True))) - 2
    v = blocks * torch.exp2(-exp)
    codes = torch.bucketize(v.abs().clamp(max=6.0), E2M1_MIDPOINTS) | (v < 0).long() << 3
    codes = codes.flatten(-2).to(torch.uint8)
    return (codes[..., 0::2] | codes[..., 1::2] << 4).contiguous(), (exp.squeeze(-1) + 127).to(torch.uint8)


def random_mxfp4(g, rows, cols):
    codes = torch.empty((E, rows, cols // 2), dtype=torch.uint8, device="cuda")
    scales = torch.empty((E, rows, cols // GROUP), dtype=torch.uint8, device="cuda")
    for e in range(0, E, 16):
        w = torch.randn((min(16, E - e), rows, cols), device="cuda", generator=g) * args.w_std
        codes[e:e + 16], scales[e:e + 16] = quant_mxfp4(w)
    return codes, scales


def make_weights(s):
    g = torch.Generator(device="cuda").manual_seed(1000 + s)
    raw = {}
    raw["w13"], raw["w13_scale"] = random_mxfp4(g, 2 * N, K)
    raw["w2"], raw["w2_scale"] = random_mxfp4(g, K, N)
    moe = w4a8.W4A8MoE(raw["w13"], raw["w13_scale"], raw["w2"], raw["w2_scale"], TOPK,
                       slot_fp8=args.slot_fp8)
    return dict(raw=raw, moe=moe)


def make_inputs(M, r):  # identical seeds and draws
    g = torch.Generator(device="cuda").manual_seed(100_000 * M + r)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, generator=g)
    topk_ids = torch.rand((M, E), device="cuda", generator=g).topk(TOPK, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((M, TOPK), device="cuda", generator=g), dim=-1)
    return x, topk_weights, topk_ids


def reference(raw, x, topk_weights, topk_ids):
    out = torch.zeros((x.shape[0], K), device="cuda")
    W13 = w4a8.dequant_prepared(raw["w13"], raw["w13_scale"])  # flushed groups: none at w_std 0.05
    W2 = w4a8.dequant_prepared(raw["w2"], raw["w2_scale"])
    for e in topk_ids.unique().tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        gu = x[tok].float() @ W13[e].T
        h = torch.nn.functional.silu(gu[:, :N]) * gu[:, N:]
        out.index_add_(0, tok, (h @ W2[e].T) * topk_weights[tok, slot, None])
    return out


def rel_err(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def time_round(calls):  # as in bench_pr74379_pr72625_mxfp4_moe.py
    for _ in range(2):
        for c in calls:
            c()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for c in calls:
            c()
    replay = graph.replay
    replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    replay()
    torch.cuda.synchronize()
    reps = max(1, min(1000, math.ceil(args.trial_ms / 1e3 / max(time.perf_counter() - t0, 1e-6))))
    times = []
    for _ in range(args.trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / (reps * len(calls)))
    return times


from importlib.metadata import version  # noqa: E402

with torch.no_grad():
    weight_sets = [make_weights(s) for s in range(args.weight_sets)]
    print(json.dumps({"arm": ARM, "flydsl": version("flydsl"), "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name(), "E": E, "N": N, "K": K, "topk": TOPK}), flush=True)
    n_calls = max(args.routings, args.weight_sets)
    for M in Ms:
        inputs = [make_inputs(M, r) for r in range(args.routings)]
        plan = [(weight_sets[i % args.weight_sets], inputs[i % args.routings]) for i in range(n_calls)]
        experts = statistics.mean(len(a[2].unique()) for a in inputs)
        mem_us = (experts * EXPERT_BYTES + M * K * 4) / BW * 1e6
        compute_us = 2 * M * TOPK * (2 * N * K + K * N) / PEAK * 1e6
        roof_us = max(mem_us, compute_us)
        err = err_emu = None
        if not args.no_check:
            w, (x, tw, ids) = plan[0]
            out = w["moe"](x, tw, ids).clone()
            err = rel_err(out, reference(w["raw"], x, tw, ids))
            emu = w4a8.emulate(x, tw, ids, w["raw"]["w13"], w["raw"]["w13_scale"], w["raw"]["w2"],
                               w["raw"]["w2_scale"], slot_fp8=w["moe"].last.get("slot8", False))
            err_emu = rel_err(out, emu)
        times = time_round([lambda w=w, a=a: w["moe"](*a) for w, a in plan])
        med = statistics.median(times)
        row = {"arm": ARM, "M": M, "median_us": med, "min_us": min(times), "max_us": max(times),
               "trials": len(times), "routings": args.routings, "weight_sets": args.weight_sets,
               "E": E, "N": N, "K": K, "topk": TOPK,
               "experts_per_call": experts, "roofline_us": roof_us, "roofline_frac": roof_us / med,
               "mem_us": mem_us, "compute_us": compute_us, "vs_mem_plus_compute": med / (mem_us + compute_us),
               "path": w4a8.W4A8MoE.path_name(M, TOPK, args.slot_fp8, K, N), "rel_err": err,
               "rel_err_vs_emulation": err_emu}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        del inputs, plan
        torch.cuda.empty_cache()
