#!/usr/bin/env python3
"""Block-FP8 (W8A8, 128x128 blocks) MoE-layer benchmark for the PR 74902 / 75022 / 72047 comparison.

Run one arm per process, in the container with the matching vLLM build:

  base   base nightly vLLM
  74902  base nightly vLLM + the PR 74902 tuned JSON (--config-dir, read via VLLM_TUNED_CONFIG_FOLDER)
  75022  vLLM built from PR 75022
  72047  vLLM built from PR 72047

The layer runs through vLLM's modular kernel (make_fp8_moe_kernel) with the experts class that
vLLM's FP8 oracle lists first for the Triton backend on this GPU, as in a served model:
TritonExperts, or Rdna4Fp8BlockDecodeExperts in the PR 72047 build. fused_experts() is not used
because it never reaches the PR 72047 kernel.

Timing: one round is --routings calls, each with its own hidden states and routing, alternating
over --weight-sets weight sets so the touched expert weights do not stay in the 64 MB Infinity
Cache. The round is captured in one CUDA graph and replayed, so host launch gaps are not timed.
The reported per-call time is the median over --trials.

Each M also gets one checked call (weight set 0, routing 0). It records the Triton config that
was actually used, whether the PR 72047 HIP kernel ran, and the relative L2 error against an
fp32 reference with dequantized weights and unquantized activations.
"""

import argparse
import contextlib
import inspect
import json
import math
import os
import statistics
import time

import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arm", choices=["base", "74902", "75022", "72047"], required=True)
parser.add_argument("--config-dir", default="", help="folder with the PR 74902 JSON (arm 74902 only)")
parser.add_argument("--M", action="append", type=int, default=[], help="number of tokens; repeat the flag")
parser.add_argument("--N", type=int, default=256, help="intermediate size")
parser.add_argument("--K", type=int, default=2048, help="hidden size")
parser.add_argument("--E", type=int, default=256, help="number of experts")
parser.add_argument("--topk", type=int, default=8)
parser.add_argument("--routings", type=int, default=32, help="hidden-state/routing sets per round")
parser.add_argument("--weight-sets", type=int, default=2)
parser.add_argument("--trials", type=int, default=10)
parser.add_argument("--trial-ms", type=float, default=50.0, help="minimum timed GPU time per trial")
parser.add_argument("--out", required=True, help="JSONL file; results are appended")
args = parser.parse_args()

if args.arm == "74902":
    if not args.config_dir:
        parser.error("--config-dir is required for --arm 74902")
    os.environ["VLLM_TUNED_CONFIG_FOLDER"] = args.config_dir
else:
    os.environ.pop("VLLM_TUNED_CONFIG_FOLDER", None)

from importlib.metadata import version

import vllm._custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import triton_moe
from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle
from vllm.v1.worker import workspace

E, N, K, TOPK, BLOCK = args.E, args.N, args.K, args.topk, 128
Ms = args.M or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
EXPERT_BYTES = 3 * N * K  # fp8 w13 [2N, K] + w2 [K, N]
HIP_OP = "moe_fp8_block_decode_rdna4"  # added by PR 72047
EXPECTED_EXPERTS = {"72047": "Rdna4Fp8BlockDecodeExperts"}  # other arms: TritonExperts


def call(fn, **kw):
    """Pass only the keyword arguments fn accepts; signatures differ slightly between vLLM trees."""
    params = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in kw.items() if k in params})


class Spy:
    """Record the return value of every call to obj.attr inside a with-block."""

    def __init__(self, obj, attr):
        self.obj, self.attr, self.results = obj, attr, []

    def __enter__(self):
        real = self.real = getattr(self.obj, self.attr)

        def wrapper(*a, **k):
            r = real(*a, **k)
            self.results.append(r)
            return r

        setattr(self.obj, self.attr, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.obj, self.attr, self.real)


def experts_class():
    """First experts class vLLM's FP8 oracle lists for the Triton backend that supports this GPU."""
    for cls in fp8_oracle.backend_to_kernel_cls(fp8_oracle.Fp8MoeBackend.TRITON):
        supported = getattr(cls, "_supports_current_device", None)
        if supported is None or supported():
            return cls
    raise SystemExit("no Triton FP8 MoE experts class supports this GPU")


def make_weights(s, cls, moe_config):
    g = torch.Generator(device="cuda").manual_seed(1000 + s)
    w = dict(
        w1=torch.randn((E, 2 * N, K), device="cuda", dtype=torch.bfloat16, generator=g).to(torch.float8_e4m3fn),
        w2=torch.randn((E, K, N), device="cuda", dtype=torch.bfloat16, generator=g).to(torch.float8_e4m3fn),
        s1=0.01 + 0.09 * torch.rand((E, 2 * N // BLOCK, K // BLOCK), device="cuda", generator=g),
        s2=0.01 + 0.09 * torch.rand((E, K // BLOCK, N // BLOCK), device="cuda", generator=g),
    )
    quant = fp8_w8a8_moe_quant_config(w1_scale=w["s1"], w2_scale=w["s2"], block_shape=[BLOCK, BLOCK])
    w["kernel"] = call(fp8_oracle.make_fp8_moe_kernel, moe_quant_config=quant, moe_config=moe_config,
                       experts_cls=cls, fp8_backend=fp8_oracle.Fp8MoeBackend.TRITON, routing_tables=None)
    return w


def make_inputs(M, r):
    g = torch.Generator(device="cuda").manual_seed(100_000 * M + r)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, generator=g)
    topk_ids = torch.rand((M, E), device="cuda", generator=g).topk(TOPK, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((M, TOPK), device="cuda", generator=g), dim=-1)
    return x, topk_weights, topk_ids


def run(w, x, topk_weights, topk_ids):
    return w["kernel"].apply(hidden_states=x, w1=w["w1"], w2=w["w2"], topk_weights=topk_weights,
                             topk_ids=topk_ids, activation=MoEActivation.SILU, global_num_experts=E,
                             expert_map=None, apply_router_weight_on_input=False)


def reference(w, x, topk_weights, topk_ids):
    """fp32 MoE layer with dequantized weights and unquantized activations."""
    out = torch.zeros((x.shape[0], K), device="cuda")
    for e in topk_ids.unique().tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        w13 = w["w1"][e].float() * w["s1"][e].repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
        w2 = w["w2"][e].float() * w["s2"][e].repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
        gate_up = x[tok].float() @ w13.T
        h = F.silu(gate_up[:, :N]) * gate_up[:, N:]
        out.index_add_(0, tok, (h @ w2.T) * topk_weights[tok, slot, None])
    return out


def time_round(calls):
    """Per-call GPU time in µs for each trial, and whether the round ran as a CUDA graph."""
    for _ in range(2):  # Triton compilation and workspace growth happen before capture
        for c in calls:
            c()
    torch.cuda.synchronize()
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for c in calls:
                c()
        replay, mode = graph.replay, "graph"
    except Exception as e:  # noqa: BLE001
        torch.cuda.synchronize()
        mode = f"eager ({type(e).__name__}: {e})"

        def replay():
            for c in calls:
                c()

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
    return times, mode


with torch.no_grad(), set_current_vllm_config(VllmConfig()):
    if not workspace.is_workspace_manager_initialized():
        workspace.init_workspace_manager(torch.cuda.current_device())

    cls = experts_class()
    expected = EXPECTED_EXPERTS.get(args.arm, "TritonExperts")
    if cls.__name__ != expected:
        raise SystemExit(f"arm {args.arm} expects {expected}, but this vLLM selects {cls.__name__}: wrong container?")
    tuned_json = triton_moe.get_moe_configs(E, N, "fp8_w8a8", BLOCK, BLOCK) is not None
    if tuned_json != (args.arm == "74902"):
        raise SystemExit(f"arm {args.arm}: tuned JSON for E={E},N={N} found={tuned_json}, expected {not tuned_json}")

    vllm_version = version("vllm")
    print(json.dumps({"arm": args.arm, "vllm": vllm_version, "torch": torch.__version__, "hip": torch.version.hip,
                      "triton": version("triton"), "gpu": torch.cuda.get_device_name(),
                      "arch": torch.cuda.get_device_properties(0).gcnArchName, "E": E, "N": N, "K": K,
                      "topk": TOPK, "experts_class": cls.__name__, "tuned_json": tuned_json}), flush=True)

    moe_config = call(FusedMoEConfig, num_experts=E, experts_per_token=TOPK, hidden_dim=K, intermediate_size=N,
                      num_local_experts=E, num_logical_experts=E,
                      moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                      activation=MoEActivation.SILU, in_dtype=torch.bfloat16, device="cuda",
                      routing_method=RoutingMethodType.Renormalize, has_bias=False,
                      hidden_dim_unpadded=K, intermediate_size_per_partition_unpadded=N)
    weight_sets = [make_weights(s, cls, moe_config) for s in range(args.weight_sets)]
    n_calls = max(args.routings, args.weight_sets)

    for M in Ms:
        inputs = [make_inputs(M, r) for r in range(args.routings)]
        plan = [(weight_sets[i % args.weight_sets], inputs[i % args.routings]) for i in range(n_calls)]
        # distinct (weight set, expert) pairs one round reads; should be well above the 64 MB Infinity Cache
        experts = [a[2].unique().tolist() for a in inputs]
        touched = {(i % args.weight_sets, e) for i in range(n_calls) for e in experts[i % args.routings]}

        w, (x, topk_weights, topk_ids) = plan[0]
        hip = Spy(ops, HIP_OP) if hasattr(ops, HIP_OP) else None
        with Spy(triton_moe, "try_get_optimal_moe_config") as cfg, (hip or contextlib.nullcontext()):
            out = run(w, x, topk_weights, topk_ids)
        ref = reference(w, x, topk_weights, topk_ids)
        rel_err = ((out.float() - ref).norm() / ref.norm()).item()

        times, mode = time_round([lambda w=w, a=a: run(w, *a) for w, a in plan])
        row = {
            "arm": args.arm, "M": M,
            "median_us": statistics.median(times), "min_us": min(times), "max_us": max(times),
            "trials": len(times), "mode": mode, "routings": args.routings, "weight_sets": args.weight_sets,
            "E": args.E, "N": args.N, "K": args.K, "topk": args.topk,
            "footprint_mb": round(len(touched) * EXPERT_BYTES / 2**20, 1),
            "experts_class": cls.__name__,
            "kernel_hit": bool(hip.results) if hip else None,
            "selected_config": cfg.results[0] if cfg.results else None,
            "rel_err": rel_err, "vllm": vllm_version,
        }
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        del inputs, plan, out, ref
        torch.cuda.empty_cache()
