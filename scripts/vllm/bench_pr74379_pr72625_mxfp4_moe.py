#!/usr/bin/env python3
"""MXFP4 MoE-layer benchmark for PR 74379 (W4A8) and PR 72613 + PR 72625 (W4A4).

Same problem and method as bench_pr74902_pr75022_fp8_moe.py, with MXFP4 weights. Run one arm per
process, in the container with the matching vLLM build:

  74379  vLLM built from PR 74379: MXFP4 weights, activations quantized to FP8 per token (W4A8),
         HIP GEMM kernels. vLLM selects it with --moe-backend rdna4.
  72625  vLLM built from PR 72625, which contains PR 72613: MXFP4 weights and MXFP4 activations
         (W4A4), a HIP decode kernel up to 64 tokens and FlyDSL kernels above. vLLM selects it by
         default for W4A4 MXFP4 (Quark w_mxfp4_a_mxfp4) layers on RDNA4.

The layer is built as vLLM's MXFP4 MoE quantization methods build it: select_mxfp4_moe_backend picks
the backend and experts class (moe_backend="rdna4" for arm 74379, activation key kMxfp4Dynamic for
arm 72625), convert_weight_to_mxfp4_moe_kernel_format converts the checkpoint-layout weights, the
quant config is the one Quark's OCP MX MoE method builds (w_mxfp4, w_mxfp4_a_mxfp4), and
make_mxfp4_moe_kernel builds the modular kernel that FusedMoEKernel.apply() runs.

Weights: each weight set draws N(0, --w-std^2) weights and quantizes them to MXFP4 by the OCP MX rule
(E2M1 codes, one E8M0 scale 2^(floor(log2(amax)) - 2) per 32 values along K), in the checkpoint
layout: codes [E, rows, K/2] uint8 (low nibble = even k), scales [E, rows, K/32] uint8.  Exact
E2M1 midpoints go to the smaller value (OCP: 0.75, 1.75, 3.5 up to the even code), 35 of the
402.7M values of a weight set at the default shapes.

Timing: as in the FP8 benchmark. One round is --routings calls, each with its own hidden states and
routing, alternating over --weight-sets weight sets so the touched expert weights do not stay in the
64 MB Infinity Cache. The round is captured in one CUDA graph and replayed, so host launch gaps are
not timed. The reported per-call time is the median over --trials.

Each M also gets one checked call (weight set 0, routing 0). It records which of the PR's kernels
ran, and the relative L2 error against an fp32 reference with dequantized weights and unquantized
activations. Arm 72625 is also compared with vLLM's OCP MX emulation experts, which its kernels
replace and whose W4A4 numerics they reproduce.
"""

import argparse
import contextlib
import inspect
import json
import math
import statistics
import time

import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arm", choices=["74379", "72625"], required=True)
parser.add_argument("--M", action="append", type=int, default=[], help="number of tokens; repeat the flag")
parser.add_argument("--N", type=int, default=256, help="intermediate size")
parser.add_argument("--K", type=int, default=2048, help="hidden size")
parser.add_argument("--E", type=int, default=256, help="number of experts")
parser.add_argument("--topk", type=int, default=8)
parser.add_argument("--routings", type=int, default=32, help="hidden-state/routing sets per round")
parser.add_argument("--weight-sets", type=int, default=2)
parser.add_argument("--trials", type=int, default=10)
parser.add_argument("--trial-ms", type=float, default=50.0, help="minimum timed GPU time per trial")
parser.add_argument("--w-std", type=float, default=0.05, help="standard deviation of the weights before quantization")
parser.add_argument("--out", required=True, help="JSONL file; results are appended")
args = parser.parse_args()

from importlib.metadata import PackageNotFoundError, version

import vllm._rocm_C  # noqa: F401  (registers torch.ops._rocm_C)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.v1.worker import workspace

E, N, K, TOPK, GROUP = args.E, args.N, args.K, args.topk, 32
Ms = args.M or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
EXPERT_BYTES = 3 * N * K // 2 + 3 * N * K // GROUP  # E2M1 codes + E8M0 scales of w13 [2N, K] and w2 [K, N]
EXPECTED = {"74379": ("RDNA4_MXFP4", "RDNA4Mxfp4Experts"), "72625": ("EMULATION", "RDNA4Mxfp4W4A4Experts")}
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MIDPOINTS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")
E2M1_LUT = torch.tensor(E2M1 + tuple(-v for v in E2M1), device="cuda")  # code = sign << 3 | magnitude


def call(fn, **kw):
    """Pass only the keyword arguments fn accepts; signatures differ between vLLM trees."""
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


def quant_mxfp4(w):
    """fp32 [..., cols] -> E2M1 codes [..., cols/2] uint8 (low nibble = even column) and E8M0 scales
    [..., cols/32] uint8: scale 2^(floor(log2(amax)) - 2) per 32 values, nearest E2M1 value."""
    blocks = w.unflatten(-1, (-1, GROUP))
    exp = torch.floor(torch.log2(blocks.abs().amax(-1, keepdim=True))) - 2
    v = blocks * torch.exp2(-exp)
    codes = torch.bucketize(v.abs().clamp(max=6.0), E2M1_MIDPOINTS) | (v < 0).long() << 3
    codes = codes.flatten(-2).to(torch.uint8)
    return (codes[..., 0::2] | codes[..., 1::2] << 4).contiguous(), (exp.squeeze(-1) + 127).to(torch.uint8)


def dequant_mxfp4(codes, scales):
    """Codes and scales in quant_mxfp4's layout -> fp32 [..., cols]."""
    c = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    return (E2M1_LUT[c].unflatten(-1, (-1, GROUP)) * torch.exp2(scales.float() - 127).unsqueeze(-1)).flatten(-2)


def random_mxfp4(g, rows, cols):
    """E experts of N(0, w_std^2) [rows, cols] weights in MXFP4, drawn 16 experts at a time."""
    codes = torch.empty((E, rows, cols // 2), dtype=torch.uint8, device="cuda")
    scales = torch.empty((E, rows, cols // GROUP), dtype=torch.uint8, device="cuda")
    for e in range(0, E, 16):
        w = torch.randn((min(16, E - e), rows, cols), device="cuda", generator=g) * args.w_std
        codes[e:e + 16], scales[e:e + 16] = quant_mxfp4(w)
    return codes, scales


def build_kernel(raw, backend, experts_cls, moe_config):
    """Weight conversion, quant config, and modular kernel, in the order vLLM's MXFP4 MoE methods use."""
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        layer.register_parameter(name, torch.nn.Parameter(raw[name], requires_grad=False))
    w13, w2, s13, s2, _, _ = call(mxfp4_oracle.convert_weight_to_mxfp4_moe_kernel_format, mxfp4_backend=backend,
                                  experts_cls=experts_cls, layer=layer, w13_weight=layer.w13_weight,
                                  w2_weight=layer.w2_weight, w13_weight_scale=layer.w13_weight_scale,
                                  w2_weight_scale=layer.w2_weight_scale, w13_bias=None, w2_bias=None,
                                  activation=MoEActivation.SILU)
    if args.arm == "74379":  # weight-only MXFP4 (Quark w_mxfp4)
        quant = call(mxfp4_oracle.make_mxfp4_moe_quant_config, mxfp4_backend=backend, w1_scale=s13, w2_scale=s2,
                     layer=layer, moe_config=moe_config)
    else:  # W4A4 MXFP4 (Quark w_mxfp4_a_mxfp4)
        quant = ocp_mx_moe_quant_config(quant_dtype="mxfp4", weight_dtype="mxfp4", w1_scale=s13, w2_scale=s2)
    kernel = call(mxfp4_oracle.make_mxfp4_moe_kernel, moe_quant_config=quant, moe_config=moe_config,
                  experts_cls=experts_cls, mxfp4_backend=backend, routing_tables=None)
    kernel.fused_experts.keep_constants(layer)
    kernel.fused_experts.process_weights_after_loading(layer)
    return dict(kernel=kernel, w1=w13, w2=w2)


def make_weights(s, backend, experts_cls, moe_config):
    g = torch.Generator(device="cuda").manual_seed(1000 + s)
    raw = {}
    raw["w13_weight"], raw["w13_weight_scale"] = random_mxfp4(g, 2 * N, K)
    raw["w2_weight"], raw["w2_weight_scale"] = random_mxfp4(g, K, N)
    return dict(raw=raw, **build_kernel(raw, backend, experts_cls, moe_config))


def make_inputs(M, r):
    g = torch.Generator(device="cuda").manual_seed(100_000 * M + r)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, generator=g)
    topk_ids = torch.rand((M, E), device="cuda", generator=g).topk(TOPK, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(torch.randn((M, TOPK), device="cuda", generator=g), dim=-1)
    return x, topk_weights, topk_ids


def run(w, x, topk_weights, topk_ids, kernel=None):
    return call((kernel or w["kernel"]).apply, hidden_states=x, w1=w["w1"], w2=w["w2"], topk_weights=topk_weights,
                topk_ids=topk_ids, activation=MoEActivation.SILU, global_num_experts=E, expert_map=None,
                apply_router_weight_on_input=False)


def reference(raw, x, topk_weights, topk_ids):
    """fp32 MoE layer with dequantized weights and unquantized activations."""
    out = torch.zeros((x.shape[0], K), device="cuda")
    for e in topk_ids.unique().tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        w13 = dequant_mxfp4(raw["w13_weight"][e], raw["w13_weight_scale"][e])
        w2 = dequant_mxfp4(raw["w2_weight"][e], raw["w2_weight_scale"][e])
        gate_up = x[tok].float() @ w13.T
        h = F.silu(gate_up[:, :N]) * gate_up[:, N:]
        out.index_add_(0, tok, (h @ w2.T) * topk_weights[tok, slot, None])
    return out


def rel_err(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def time_round(calls):
    """Per-call GPU time in µs for each trial, and whether the round ran as a CUDA graph."""
    for _ in range(2):  # kernel compilation and workspace growth happen before capture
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


def pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


with torch.no_grad(), set_current_vllm_config(VllmConfig()):
    if not workspace.is_workspace_manager_initialized():
        workspace.init_workspace_manager(torch.cuda.current_device())

    moe_config = call(FusedMoEConfig, num_experts=E, experts_per_token=TOPK, hidden_dim=K, intermediate_size=N,
                      num_local_experts=E, num_logical_experts=E,
                      moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                      activation=MoEActivation.SILU, in_dtype=torch.bfloat16, device="cuda",
                      routing_method=RoutingMethodType.Renormalize, has_bias=False,
                      hidden_dim_unpadded=K, intermediate_size_per_partition_unpadded=N,
                      moe_backend="rdna4" if args.arm == "74379" else "auto")
    # --moe-backend rdna4 (arm 74379); a W4A4 checkpoint declares MXFP4 activations (arm 72625)
    backend, cls = mxfp4_oracle.select_mxfp4_moe_backend(
        moe_config, activation_key=kMxfp4Dynamic if args.arm == "72625" else None)
    if (backend.name, cls.__name__) != EXPECTED[args.arm]:
        raise SystemExit(f"arm {args.arm} expects {EXPECTED[args.arm]}, but this vLLM selects "
                         f"({backend.name}, {cls.__name__}): wrong container?")

    rocm = torch.ops._rocm_C
    if args.arm == "74379":
        spies = {"gemm_rdna4": (rocm, "moe_mxfp4_gemm_rdna4"), "block_size_m": (rocm, "mxfp4_moe_block_size_rdna4")}
    else:
        from vllm.model_executor.layers.fused_moe.experts import rdna4_mxfp4_w4a4_moe_flydsl as flydsl_moe
        from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
            OCP_MXQuantizationEmulationTritonExperts,
        )

        spies = {"decode_rdna4": (rocm, "moe_mxfp4_decode_rdna4"), "flydsl": (flydsl_moe, "mxfp4_moe")}

    weight_sets = [make_weights(s, backend, cls, moe_config) for s in range(args.weight_sets)]
    if args.arm == "72625":
        # kernel limits chosen from the weight scales at load time
        experts = weight_sets[0]["kernel"].fused_experts
        limits = {"decode_max_tokens": experts.decode_max_tokens, "prefill_max_tokens": experts.prefill_max_tokens,
                  "w13_folded": experts._w13_fold_ref is not None, "w2_folded": experts._w2_fold_ref is not None}
        emulation = build_kernel(weight_sets[0]["raw"], backend, OCP_MXQuantizationEmulationTritonExperts,
                                 moe_config)["kernel"]
    else:
        limits = None

    vllm_version = version("vllm")
    print(json.dumps({"arm": args.arm, "vllm": vllm_version, "torch": torch.__version__, "hip": torch.version.hip,
                      "triton": pkg_version("triton"), "flydsl": pkg_version("flydsl"),
                      "gpu": torch.cuda.get_device_name(), "arch": torch.cuda.get_device_properties(0).gcnArchName,
                      "E": E, "N": N, "K": K, "topk": TOPK, "w_std": args.w_std, "backend": backend.name,
                      "experts_class": cls.__name__, "limits": limits}), flush=True)
    n_calls = max(args.routings, args.weight_sets)

    for M in Ms:
        inputs = [make_inputs(M, r) for r in range(args.routings)]
        plan = [(weight_sets[i % args.weight_sets], inputs[i % args.routings]) for i in range(n_calls)]
        # distinct (weight set, expert) pairs one round reads; should be well above the 64 MB Infinity Cache
        routed = [a[2].unique().tolist() for a in inputs]
        touched = {(i % args.weight_sets, e) for i in range(n_calls) for e in routed[i % args.routings]}

        w, (x, topk_weights, topk_ids) = plan[0]
        with contextlib.ExitStack() as stack:
            hits = {name: stack.enter_context(Spy(obj, attr)) for name, (obj, attr) in spies.items()}
            out = run(w, x, topk_weights, topk_ids).clone()  # the emulation call below must not overwrite it
        calls = {name: len(spy.results) for name, spy in hits.items() if name != "block_size_m"}
        if args.arm == "74379":
            path = "gemm_rdna4" if calls["gemm_rdna4"] else "other"
            selected = {"block_size_m": int(hits["block_size_m"].results[0])} if hits["block_size_m"].results else None
            err_emu = None
        else:
            path = "decode_rdna4" if calls["decode_rdna4"] else "flydsl" if calls["flydsl"] else "emulation"
            selected = None
            err_emu = rel_err(out, run(w, x, topk_weights, topk_ids, kernel=emulation))
        err = rel_err(out, reference(w["raw"], x, topk_weights, topk_ids))

        times, mode = time_round([lambda w=w, a=a: run(w, *a) for w, a in plan])
        row = {
            "arm": args.arm, "M": M,
            "median_us": statistics.median(times), "min_us": min(times), "max_us": max(times),
            "trials": len(times), "mode": mode, "routings": args.routings, "weight_sets": args.weight_sets,
            "E": args.E, "N": args.N, "K": args.K, "topk": args.topk,
            "footprint_mb": round(len(touched) * EXPERT_BYTES / 2**20, 1),
            "backend": backend.name, "experts_class": cls.__name__,
            "kernel_hit": path != "other" and path != "emulation", "path": path, "kernel_calls": calls,
            "selected_config": selected,
            "rel_err": err, "rel_err_vs_emulation": err_emu, "vllm": vllm_version,
        }
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        del inputs, plan, out
        torch.cuda.empty_cache()
