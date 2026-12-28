"""Correctness check of w4a8_moe_rdna4 against its torch emulation and an fp32 reference.
Exits with status 1 if any check fails."""
import argparse
import sys
import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import w4a8_moe_rdna4 as m  # noqa: E402


@flyc.kernel
def silu_all(gin: fx.Tensor, out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    g_ = m.g_ld(m.buf(gin), i, 1, fx.Float32)[0]
    m.g_st(m.buf(out), i, m.vec([m.silu_mul(g_, fx.Float32(1.0))]), 1, fx.Float32)


@flyc.jit
def silu_launch(gin: fx.Tensor, out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
    silu_all(gin, out).launch(grid=(256,), block=(256,), stream=stream)


p = argparse.ArgumentParser()
p.add_argument("--M", type=int, action="append", default=[])
p.add_argument("--E", type=int, default=256)
p.add_argument("--H", type=int, default=2048)
p.add_argument("--I", type=int, default=256)
p.add_argument("--topk", type=int, default=8)
p.add_argument("--slot-fp8", action="store_true", help="FP8 slot rows (W4A8MoE(slot_fp8=True))")
p.add_argument("--ticket", action="store_true", help="small-M roles by ticket (W4A8MoE(ticket=True))")
args = p.parse_args()
Ms = args.M or [1, 4, 8, 64, 512, 4096]
E, H, I, TOPK = args.E, args.H, args.I, args.topk
GROUP = 32
MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")
fails = []


def check(ok, what):
    """Record a failed check; the script exits with status 1 at the end if any failed."""
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}", flush=True)


# the kernels' SiLU (silu_mul with u = 1) vs torch's, rounded to bf16, for every finite bf16 g
g_all = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16).float()
s_k = torch.empty_like(g_all)
m.run(silu_launch, g_all, s_k, torch.cuda.current_stream())
torch.cuda.synchronize()
fin = torch.isfinite(g_all)
s_t = torch.nn.functional.silu(g_all).to(torch.bfloat16).float()
silu_mm = int(((s_k != s_t) & fin).sum())
print(f"silu_mul vs torch silu over all {int(fin.sum())} finite bf16 inputs: {silu_mm} mismatches",
      flush=True)
check(silu_mm == 0, f"silu_mul: {silu_mm} mismatches")


def quant_mxfp4(w):
    blocks = w.unflatten(-1, (-1, GROUP))
    exp = torch.floor(torch.log2(blocks.abs().amax(-1, keepdim=True))) - 2
    v = blocks * torch.exp2(-exp)
    codes = torch.bucketize(v.abs().clamp(max=6.0), MID) | (v < 0).long() << 3
    codes = codes.flatten(-2).to(torch.uint8)
    return (codes[..., 0::2] | codes[..., 1::2] << 4).contiguous(), (exp.squeeze(-1) + 127).to(torch.uint8)


g = torch.Generator(device="cuda").manual_seed(1000)
w13 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
s13 = torch.empty((E, 2 * I, H // 32), dtype=torch.uint8, device="cuda")
w2 = torch.empty((E, H, I // 2), dtype=torch.uint8, device="cuda")
s2 = torch.empty((E, H, I // 32), dtype=torch.uint8, device="cuda")
for e in range(0, E, 16):
    w13[e:e + 16], s13[e:e + 16] = quant_mxfp4(torch.randn((min(16, E - e), 2 * I, H), device="cuda", generator=g) * 0.05)
    w2[e:e + 16], s2[e:e + 16] = quant_mxfp4(torch.randn((min(16, E - e), H, I), device="cuda", generator=g) * 0.05)
moe = m.W4A8MoE(w13, s13, w2, s2, TOPK, slot_fp8=args.slot_fp8, ticket=args.ticket)
W13 = m.dequant_prepared(w13, s13)
W2 = m.dequant_prepared(w2, s2)
streams = [torch.cuda.Stream(), torch.cuda.Stream()]

for M in Ms:
    gi = torch.Generator(device="cuda").manual_seed(100_000 * M)
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16, generator=gi)
    ids = torch.rand((M, E), device="cuda", generator=gi).topk(TOPK, dim=-1).indices.to(torch.int32)
    tw = torch.softmax(torch.randn((M, TOPK), device="cuda", generator=gi), dim=-1)
    t0 = time.time()
    out = moe(x, tw, ids)
    torch.cuda.synchronize()
    t1 = time.time()
    emu = m.emulate(x, tw, ids, w13, s13, w2, s2, slot_fp8=moe.last.get("slot8", False))
    ref = torch.zeros((M, H), device="cuda")
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        gu = x[tok].float() @ W13[e].T
        hh = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        ref.index_add_(0, tok, (hh @ W2[e].T) * tw[tok, slot, None])
    d_emu = (out.float() - emu.float())
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
    # intermediates: xq/xs must be bit-exact; hq/hs from the kernel's xq (fp32 sum order differs)
    L = moe.last
    xq_e, xs_e = m.quant_rows(x.float())
    xq_ok = None  # the small-M kernels quantize x inside gate_up: checked through hq below
    if "xq" in L:
        xq_ok = bool((L["xq"].float() == xq_e).all()) and bool((L["xs"] == xs_e).all())
    else:
        L = dict(L, xq=xq_e.to(torch.float8_e4m3fn), xs=xs_e)
    hrow = torch.empty((M * TOPK, I), device="cuda")
    flat = ids.view(-1).long()
    tokv = torch.arange(M * TOPK, device="cuda") // TOPK
    for e in flat.unique().tolist():
        rows = (flat == e).nonzero().flatten()
        gu = (L["xq"].float()[tokv[rows]] @ W13[e].T) * L["xs"][tokv[rows], None]
        g_ = gu[:, :I].to(torch.bfloat16).float()
        u_ = gu[:, I:].to(torch.bfloat16).float()
        hrow[rows] = (torch.nn.functional.silu(g_).to(torch.bfloat16).float() * u_).to(torch.bfloat16).float()
    hq_e, hs_e = m.quant_rows(hrow)
    hq_k = L["hq"].float()
    nflip = int((hq_k != hq_e).sum())
    hs_rel = ((L["hs"] - hs_e).abs() / hs_e).max().item()
    hs_rows = int((L["hs"] != hs_e).sum())
    print(f"M={M:5d}  xq/xs exact {'n/a' if xq_ok is None else xq_ok}  hq mismatches {nflip}/{hq_e.numel()} "
          f"(max |d| {(hq_k - hq_e).abs().max().item():.3g})  hs max rel {hs_rel:.2e} in {hs_rows} rows")
    check(xq_ok is not False, f"M={M}: xq/xs not bit-exact")
    # the fp32 sum order of gate_up differs from torch's: rare one-step FP8 flips of hq (0-12 in
    # 2-34M values, H=2048-8192), and rare rows whose maximum lands a bf16 step apart, which
    # moves their hs by 2^-8 and can flip more of their values (one row, 16 flips at H=4096)
    check(hs_rel <= 2**-7 and hs_rows <= max(1, hs_e.numel() // 10**4),
          f"M={M}: hs max rel {hs_rel:.2e} in {hs_rows} rows")
    check(nflip <= max(1, hq_e.numel() // 10**6) + I * hs_rows, f"M={M}: {nflip} hq mismatches")
    if L.get("sort") is not None:  # routing sort vs vLLM's (any order within an expert)
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
        S, BM = L["sort"], L["sort"]["BM"]
        s_v, e_v, n_v = moe_align_block_size(ids, BM, E)
        n = int(S["num_post"][0])
        nb = n // BM
        same_blocks = n == int(n_v[0]) and torch.equal(S["expert_ids"][:nb], e_v[:nb])
        key = lambda s, e: (e[:nb].repeat_interleave(BM).long() * (M * TOPK + 1)  # noqa: E731
                            + s[:n].long()).sort().values
        same_slots = same_blocks and torch.equal(key(S["sorted_ids"], S["expert_ids"]), key(s_v, e_v))
        pad_last = bool(((S["sorted_ids"][:n] == M * TOPK).view(nb, BM).int().diff(dim=1) >= 0).all())
        print(f"M={M:5d}  sort vs moe_align_block_size: blocks {same_blocks}  slots per expert "
              f"{same_slots}  padding after the rows of a block {pad_last}")
        check(same_blocks and same_slots and pad_last, f"M={M}: routing sort differs from vLLM's")
    e_emu, e_ref = rel(out, emu), rel(out, ref)
    print(f"M={M:5d}  vs emulation: rel {e_emu:.2e} max|d| {d_emu.abs().max().item():.3e} "
          f"(|emu| max {emu.float().abs().max().item():.3f})  vs fp32 ref: rel {e_ref:.4f} "
          f"(emu vs ref {rel(emu, ref):.4f})  first call {t1 - t0:.1f}s", flush=True)
    check(bool(torch.isfinite(out).all()), f"M={M}: non-finite output")
    # 0 unless hq flips (at most 9.9e-5: H=4096, M=3000); the fp32 reference differs by the
    # quantization error (0.035-0.053)
    check(e_emu <= 1e-3, f"M={M}: vs emulation rel {e_emu:.2e}")
    check(e_ref <= 0.1, f"M={M}: vs fp32 reference rel {e_ref:.4f}")
    # the instance on two streams at once (each stream has its own counters): the outputs of
    # one-stream calls.  Both streams wait behind a GPU sleep while the calls are queued, so
    # that they overlap; every call has its own input (stale reads would go unnoticed otherwise)
    xs2 = [torch.randn((M, H), device="cuda", dtype=torch.bfloat16, generator=gi) for _ in range(12)]
    want = [moe(xi, tw, ids) for xi in xs2]
    torch.cuda._sleep(50_000_000)
    got = []
    for j, xi in enumerate(xs2):
        streams[j % 2].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(streams[j % 2]):
            got.append(moe(xi, tw, ids))
    torch.cuda.synchronize()
    same = sum(torch.equal(a, b) for a, b in zip(got, want))
    print(f"M={M:5d}  two streams at once: {same}/{len(want)} outputs equal", flush=True)
    check(same == len(want), f"M={M}: two streams at once: {len(want) - same} outputs differ")

if fails:
    print(f"{len(fails)} check(s) failed", flush=True)
    sys.exit(1)
print("all checks passed", flush=True)
