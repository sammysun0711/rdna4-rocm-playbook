# SPDX-License-Identifier: Apache-2.0
"""W4A8 MXFP4 MoE for RDNA4 (gfx1201) in FlyDSL, following the computation flow of the
gfx942 A8W4 GEMM in luocheng25/aiter@luocheng/gemm-a8w4 (aiter/ops/flydsl/kernels/gemm_a8w4_ptpc):

* Activations are quantized per token to FP8 E4M3: scale = amax / 448 (IEEE division, 1 for an
  all-zero row), q = RNE(x / scale).  The SiLU-and-mul output (BF16, as vLLM's silu_and_mul
  rounds it) is quantized the same way, per slot row, before the down projection.
* Weights are the checkpoint MXFP4 (E2M1 codes + one E8M0 code per 32 K).  They are converted
  once at load time (prepare_weight) to an "fd2"-like layout for gfx12 WMMA:
    q  E2M1 codes, in the per-lane order of the 16x16x16 FP8 WMMA operand: one 16-byte load
       per lane gives the codes of 4 WMMA K blocks (64 K), packed so that one dword decodes to
       the 8 FP8 bytes of one operand: byte i holds |k_i| (bits 0-2), sign k_i (bit 7),
       |k_(i+4)| (bits 4-6) and the sign of k_((i+3) % 4 + 4) (bit 3), so the dword rotated
       right by 4 has the same form for k_4..k_7 (-0 stored as +0);
    d  per 32-K group delta = row max E8M0 code - group code, min(delta, 11), one nibble each
       (half the bytes of the E8M0 codes);
    s  per row factor 2^(row max code - 133) (bf16, exact).
  A magnitude m decodes, through a per-group 8-entry v_perm table, to the E4M3 value
  m * 2^(6 - delta), exact for delta <= 11, so decoded * s is the MXFP4 value; groups more than
  11 codes below the row maximum are stored as zero.
* GEMMs run FP8 x FP8 WMMA (v_wmma_f32_16x16x16_fp8_fp8) with fp32 accumulation over all K
  (no per-group FMA: the group scale is in the decoded weight, the token scale is per row);
  epilogues multiply by the row factor and the token scale.

MoE structure (E experts, top-k, hidden H, intermediate I):
  quant      x [M, H] bf16 -> xq fp8 [M, H], xs f32 [M]
  routing    sorted 16/32/64-row blocks in the layout of vLLM's moe_align_block_size, computed
             by the first workgroups of the quant launch (compile_quant)
  gate_up    grouped GEMM over all 2I rows of w13; epilogue: scale, bf16, SiLU-and-mul (bf16),
             per-row amax over the I outputs (across the WG's waves), FP8 quant -> hq, hs
  down       grouped GEMM; epilogue scale * router weight -> bf16 slot rows; top-k sum fused:
             the last workgroup to write a token's slot rows of a column group sums them in
             slot order (vLLM moe_sum numerics).  Option W4A8MoE(slot_fp8=True): FP8 slot rows
             with a power-of-two scale per 64 columns (half the slot bytes, not moe_sum numerics)

Kernels by slot rows M * top-k (W4A8MoE.config):
  <= 128     one launch (compile_small_fused): split-K gate_up per slot with the x quant in
             each workgroup, then token-major down workgroups that prefetch W2 and wait on a
             per-token flag; top-k sum in LDS
  <= 8192    quant + sort (one launch), gate_up (16/32-row blocks, X straight from global),
             down (one launch, column-group-major)
  <= 16384   as above, down with the block's hq rows in LDS, one launch per 512 columns
  larger     64-row blocks with X in LDS for gate_up and down, padding row tiles skipped, down
             one launch per 256 columns so the [rows, 256] slot buffer stays in the 64 MB
             Infinity Cache
  From 2048 tokens the weight code loads are non-temporal in the Infinity Cache (MALL_NT),
  2-3% faster at 4096-8192 tokens.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.math import as_ir_value

FP8_MAX = 448.0
MAX_DELTA = 11
TOPK_MAX = 8
SORT_SLOTS = 2048   # routing-sort slots per workgroup (8 per thread)
SORT_WG_MAX = 128   # sort workgroups that must be resident together
MALL_NT = 5         # gfx12 load TH_LOAD_RT_NT: regular in L0 / L2, non-temporal in the MALL
LOG2E = 1.4426950408889634
SLOT_SEG = 64       # FP8 slot rows (slot_fp8): one power-of-two scale per 64 columns of a row

# ----------------------------------------------------------------------------- helpers


def _ld(ptr, off, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    fx.copy(fx.make_copy_atom(atom, dt), view, frag)
    return frag.load()


def _st(ptr, off, vec, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    frag.store(vec)
    fx.copy(fx.make_copy_atom(atom, dt), frag, view)


def g_ld(it, off, n, dt):
    """Global (buffer) load of n elements of dt at element offset off (<= 128 bits)."""
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def g_ldc(it, off, n, dt, cm):
    """g_ld with cache policy cm (gfx12: temporal hint in bits 0-2, scope in bits 3-4; e.g. 5 =
    regular in L0/L2, non-temporal in the Infinity Cache)."""
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width, cm))


def g_st(it, off, vec, n, dt):
    _st(it, off, vec, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def lds_ld(ptr, off, n, dt):
    return _ld(ptr, off, n, dt, fx.UniversalCopy(n * dt.width))


def lds_st(ptr, off, vec, n, dt):
    _st(ptr, off, vec, n, dt, fx.UniversalCopy(n * dt.width))


def lds_barrier():
    """Workgroup barrier that orders LDS only, so prefetched global loads stay in flight."""
    gpu.barrier(address_spaces=gpu.ir.ArrayAttr.get([gpu.lds_space()]))


def vec(values, dt=fx.Float32):
    return fx.Vector.from_elements(list(values), dtype=dt)


def buf(t):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(t))


def wmma(a, b, c):
    """16x16x16 FP8 WMMA, fp32 accumulate. a, b: 2 dwords (8 FP8) per lane."""
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    cf = fx.make_rmem_tensor(8, fx.Float32)
    cf.store(fx.Vector(c))
    af = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    af.store(vec(a, fx.Int32).bitcast(fx.Float8E4M3FN))
    bf = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    bf.store(vec(b, fx.Int32).bitcast(fx.Float8E4M3FN))
    fx.gemm(atom, cf, af, bf, cf)
    return fx.Vector(cf.load())


def perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(hi, lo, sel))


def lut(dword, n):
    """FP8 E4M3 table of |E2M1| m * 2^(6 - delta) for the delta in nibble n of dword.
    lo = entries 0..3 (entry 0 is zero), hi = entries 4..7."""
    d8 = ((dword >> (n * 4)) & fx.Int32(15)) << 3
    d = perm(d8, d8, fx.Int32(0))  # delta * 8 in every byte
    lo = (fx.Int32(0x6C686080) - d) & fx.Int32(-256)
    hi = fx.Int32(0x7C787470) - d
    return lo, hi


def decode(raw, lo, hi):
    """One q dword (8 E2M1 codes) -> 2 dwords of FP8 E4M3 (K 0..3, K 4..7)."""
    sign = fx.Int32(-2139062144)  # 0x80808080
    mag = fx.Int32(0x07070707)
    u = fx.Uint32(raw)
    rot = fx.Int32((u >> 4) | (u << 28))
    even = (raw & sign) | perm(hi, lo, raw & mag)
    odd = (rot & sign) | perm(hi, lo, rot & mag)
    return [even, odd]


def delta_words(bd, tile, h, l16, NKC):
    """Delta dwords of lane (l16, h) of 16-row tile `tile` (= expert * N/16 + block):
    returns kc -> (dword, nibble) for chunks kc = 0..NKC-1 (Python ints).  The nibbles of a
    (tile, lane row) are ordered h * NKC + kc, 8 per dword."""
    if NKC == 4:
        w = g_ld(bd, tile * 16 + l16, 1, fx.Int32)[0] >> (h * 16)
        return lambda kc: (w, kc)
    base = (tile * (NKC // 4) + h * (NKC // 8)) * 16 + l16
    words = [g_ld(bd, base + j * 16, 1, fx.Int32)[0] for j in range(NKC // 8)]
    return lambda kc: (words[kc // 8], kc % 8)


def row_factors(bs, base):
    """The 8 row factors (bf16) at element offset base, as fp32."""
    v = g_ld(bs, base, 8, fx.BFloat16)
    return [v[i].to(fx.Float32) for i in range(8)]


def round_bf16(v):
    """fp32 v rounded to bf16 (RNE), as fp32; v must not be NaN (three integer ops, where
    the compiler's conversion adds a NaN check)."""
    b = vec([v]).bitcast(fx.Int32)[0]
    r = (b + ((b >> 16) & fx.Int32(1)) + fx.Int32(0x7FFF)) & fx.Int32(-65536)
    return vec([r], fx.Int32).bitcast(fx.Float32)[0]


def rcp(x):
    """v_rcp_f32: 1/x within 1 ulp, denormal results flushed."""
    return fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, as_ir_value(x)))


def pack_fp8(v):
    """4 fp32 -> one dword of 4 FP8 E4M3 bytes (RNE), two v_cvt_pk_fp8_f32."""
    lo = fx.rocdl.cvt_pk_fp8_f32(fx.Int32.ir_type, v[0], v[1], fx.Int32(0), False)
    return fx.Int32(fx.rocdl.cvt_pk_fp8_f32(fx.Int32.ir_type, v[2], v[3], lo, True))


def recip(s):
    """1/s refined by one Newton step (FlyDSL lowers `/` to an approximate reciprocal)."""
    r0 = fx.Float32(1.0) / s
    return fx.fma(fx.fma(-s, r0, fx.Float32(1.0)), r0, r0)


def div_exact(a, s, r):
    """a / s as the IEEE quotient: q0 = a*r, one FMA residual correction (r = recip(s))."""
    q0 = a * r
    return fx.fma(fx.fma(-q0, s, a), r, q0)


R448 = 1.0 / FP8_MAX  # exact in fp32 is not needed: div_exact corrects the quotient


def row_scale(amax):
    """amax / 448 (IEEE), 1 for an all-zero row."""
    s = div_exact(amax, fx.Float32(FP8_MAX), fx.Float32(R448))
    return (amax == fx.Float32(0.0)).select(fx.Float32(1.0), s)


def silu_mul(g, u):
    """bf16(bf16(silu(g)) * u) for finite bf16 values g, u held in fp32 (vLLM silu_and_mul).
    silu(g) = g / (1 + exp(-g)) is computed as (g/4) / (d/4): d/4 = 2^(-g log2(e) - 2) + 1/4 by
    v_exp_f32 (exponent clamped at 127 so d/4 stays finite), the quotient by v_rcp_f32 and one
    FMA residual correction; with d/4 the reciprocal stays normal while d < 2^128.  Equal to
    torch's silu rounded to bf16 for every finite bf16 g (test_w4a8_moe.py checks all of them),
    at about half the instructions of exp() and an IEEE division."""
    g4 = g * fx.Float32(0.25)
    t = fx.fma(g, fx.Float32(-LOG2E), fx.Float32(-2.0)).minimumf(fx.Float32(127.0))
    d4 = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, as_ir_value(t))) + fx.Float32(0.25)
    s = round_bf16(div_exact(g4, d4, rcp(d4)))
    return round_bf16(s * u)


def f32_bits(b):
    """The fp32 with bit pattern b (Int32)."""
    return vec([b], fx.Int32).bitcast(fx.Float32)[0]


def slot_scale_bits(amax):
    """Bit pattern of the scale of a 64-column FP8 slot segment with maximum |value| amax: the
    smallest power of two p with amax / p <= 448, at least 2^-126 (the smallest normal)."""
    ab = vec([amax]).bitcast(fx.Int32)[0]
    pe = (ab & fx.Int32(0x7F800000)) - fx.Int32(8 << 23)        # 2^(e - 8), amax = m 2^e
    pe = pe + ((ab & fx.Int32(0x7FFFFF)) > fx.Int32(0x600000)).select(fx.Int32(1 << 23),
                                                                      fx.Int32(0))  # m > 1.75
    return (pe < fx.Int32(1 << 23)).select(fx.Int32(1 << 23), pe)


def slot8_scales(ys, TW, MT, CW, wave, l16, pam, BM):
    """Scales of the FP8 slot rows written by a down epilogue (slot_fp8).  ys[mt][t]: the lane's
    8 slot values (bf16-rounded, as fp32) of token tile mt, 16-column tile t: columns
    wave * CW + 16t + 8h + i of row 16mt + l16.  Returns pe[mt][s], the bit pattern of the scale
    of the wave's 64-column segment s (CW >= 64), or of the segment the wave is part of
    (CW < 64: the maxima of its 64 / CW waves are combined in LDS at pam, NW * BM floats, after
    a workgroup barrier, so every wave must call this)."""
    amx = []
    for mt in range_constexpr(MT):
        row = []
        for s in range_constexpr(max(1, TW // 4)):
            a_ = fx.Float32(0.0)
            for t in range_constexpr(4 * s, min(TW, 4 * s + 4)):
                for i in range_constexpr(8):
                    a_ = a_.maximumf(abs(ys[mt][t][i]))
            row.append(a_.maximumf(a_.shuffle_xor(16, 32)))   # the lane holding 8h + 8 .. 15
        amx.append(row)
    if CW < 64:
        WPS = 64 // CW
        for mt in range_constexpr(MT):   # both lanes of a pair store the same value
            lds_st(pam, wave * BM + mt * 16 + l16, vec([amx[mt][0]]), 1, fx.Float32)
        gpu.barrier()
        lead = (wave // WPS) * WPS
        for mt in range_constexpr(MT):
            a_ = fx.Float32(0.0)
            for w_ in range_constexpr(WPS):
                a_ = a_.maximumf(lds_ld(pam, (lead + w_) * BM + mt * 16 + l16, 1, fx.Float32)[0])
            amx[mt] = [a_]
    return [[slot_scale_bits(a_) for a_ in row] for row in amx]


def slot8_words(y8, pe):
    """8 slot values -> 2 dwords of FP8 E4M3 (RNE) of y / p (exact power-of-two scaling)."""
    inv = f32_bits(fx.Int32(0x7F000000) - pe)   # 1 / p
    q = [y_ * inv for y_ in y8]
    return [pack_fp8(q[0:4]), pack_fp8(q[4:8])]


def slot8_values(words, p):
    """2 dwords of FP8 slot values and their scale p (fp32) -> 8 fp32 values (exact).
    One v_cvt_f32_fp8 with a byte select per value: the generic FP8 -> f32 conversion extracts
    each byte and converts it with a two-value v_cvt_pk_f32_fp8 (about 3 instructions per
    value, 5 us per 256-column down launch at 8192 tokens), and v_cvt_pk_f32_fp8 called
    directly is emitted in a VOP1 form that does not assemble for gfx1201."""
    return [fx.Float32(fx.rocdl.cvt_f32_fp8(fx.Float32.ir_type, as_ir_value(w_), i)) * p
            for w_ in words for i in range(4)]


def run(launcher, *args):
    """Launch, compiling on the first call (cached on the launcher)."""
    compiled = getattr(launcher, "_cf", None)
    if compiled is not None:
        compiled(*args)
        return
    launcher._cf = flyc.compile(launcher, *args)


# ----------------------------------------------------------------------- weight layout


def prepare_weight(codes: torch.Tensor, scales: torch.Tensor, gate_up_order: bool = False):
    """Checkpoint MXFP4 [E, N, K/2] codes (low nibble = even k) + [E, N, K/32] E8M0 codes ->
    dict(q int32, d int32, s bf16 [E, N]) in the layout the kernels read (run once at load).

    q is [E, N/16, K/64, 2, 16, 4] (16-row tile, 64-K chunk, lane half, row, dword j) or, with
    gate_up_order, chunk-major [E, K/64, N/16, 2, 16, 4] with the 16-row tiles in the order the
    gate_up waves read them (wave w: gate tiles 2w, 2w+1, up tiles N/32 + 2w, N/32 + 2w + 1), so
    a workgroup's 64-K chunk of all N rows is one contiguous block.  d is [E, N/16, K/256, 16]:
    nibble h * K/64 + kc of row r's deltas (group 2 kc + h) is nibble (h K/64 + kc) % 8 of dword
    (h K/64 + kc) // 8."""
    E, N, K2 = codes.shape
    K = K2 * 2
    NKC = K // 64
    assert N % 16 == 0 and K % 256 == 0 and (NKC == 4 or NKC % 8 == 0)
    sc = scales.to(torch.int32)
    assert not bool((sc == 255).any()), "E8M0 NaN scale"
    cmax = sc.amax(-1)
    diff = cmax[..., None] - sc                                   # [E, N, K/32]
    nib = torch.stack([codes & 0xF, codes >> 4], -1).view(E, N, K // 32, 32)
    nib = nib.masked_fill(nib == 8, 0).masked_fill((diff > MAX_DELTA)[..., None], 0)
    nib = nib.view(E, N, K // 8, 8).to(torch.int32)
    mag, sgn = nib & 7, nib >> 3
    byte = (mag[..., :4] | (torch.roll(sgn[..., 4:], 1, -1) << 3) | (mag[..., 4:] << 4)
            | (sgn[..., :4] << 7))                                 # [E, N, K/8, 4]
    dw = (byte[..., 0] | (byte[..., 1] << 8) | (byte[..., 2] << 16) | (byte[..., 3] << 24))
    # K/8 = (K/64 chunks, 2 halves h, 4 blocks j): K = 64*kc + 32*h + 8*j
    q = dw.view(E, N // 16, 16, K // 64, 2, 4).permute(0, 1, 3, 4, 2, 5).contiguous()
    if gate_up_order:
        nb = N // 16
        order = [b for w in range(nb // 4) for b in (2 * w, 2 * w + 1, nb // 2 + 2 * w, nb // 2 + 2 * w + 1)]
        q = q[:, order].permute(0, 2, 1, 3, 4, 5).contiguous()
    # deltas: lane (h, r) of chunk kc covers group 2*kc + h
    dl = diff.clamp(max=MAX_DELTA).to(torch.int64).view(E, N, NKC, 2)
    dl = dl.transpose(-1, -2).reshape(E, N, NKC // 4, 8)          # nibble h * NKC + kc
    words = (dl << (4 * torch.arange(8, device=dl.device))).sum(-1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    d = words.view(E, N // 16, 16, NKC // 4).permute(0, 1, 3, 2).contiguous()
    s = torch.ldexp(torch.ones_like(cmax, dtype=torch.float64), cmax - 133).to(torch.bfloat16)
    return dict(q=q.view(-1), d=d.view(-1), s=s.contiguous(), E=E, N=N, K=K)


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_prepared(codes, scales):
    """fp32 [E, N, K] weights exactly as the kernels see them (decoded * s, flushed groups 0)."""
    E, N, K2 = codes.shape
    K = K2 * 2
    lut_t = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=codes.device)
    nib = torch.stack([codes & 0xF, codes >> 4], -1).view(E, N, K // 32, 32).long()
    sc = scales.to(torch.int32)
    cmax = sc.amax(-1, keepdim=True)
    diff = cmax - sc
    val = lut_t[nib] * torch.exp2((sc - 127).float())[..., None]
    val = val.masked_fill((diff > MAX_DELTA)[..., None], 0.0)
    return val.view(E, N, K)


# ----------------------------------------------------------------------------- kernels


@functools.cache
def compile_quant(H: int, NG: int, E: int = 256, BM: int = 16):
    """Per-token FP8 quant: one row per wave, 8 rows per workgroup.  Also zeroes the row's
    NG arrival counters of the down kernel (ctr [NG, M]).

    The first KS workgroups (KS > 0) run the routing sort instead, next to the quant ones: the
    layout of vLLM's moe_align_block_size for BM-row blocks (sorted_ids [numel + E (BM - 1)]
    with padding value numel, expert_ids, num_post), in any order within an expert.  Sort
    workgroup k takes slots k * SORT_SLOTS + j * 256 + tid (j < SORT_SLOTS / 256), ranks them
    within their expert by LDS atomics, and (KS > 1) adds its count of each expert to a global
    counter (sws[32 e], one 128-byte line per expert) to get its base there; after a barrier
    among the KS workgroups (they are dispatched first, and W4A8MoE keeps KS within two per
    multiprocessor, so all are resident), each scans the
    padded expert counts and scatters its slots, and workgroup e % KS writes expert e's block
    ids and padding.  The last workgroup to finish resets the counters, so sws [32 E + 64]
    must start at zero."""
    NJ = H // 256
    SPT = SORT_SLOTS // 256
    ARRIVE, DEPART = 32 * E, 32 * E + 32
    assert E <= 256

    @fx.struct
    class Storage:
        lcnt: fx.Array[fx.Int32, 256]
        wbase: fx.Array[fx.Int32, 256]
        scan: fx.Array[fx.Int32, 256]
        wtot: fx.Array[fx.Int32, 8]
        flag: fx.Array[fx.Int32, 1]

    @flyc.kernel
    def w4a8_quant(x: fx.Tensor, xq: fx.Tensor, xs: fx.Tensor, ctr: fx.Tensor, M: fx.Int32,
                   topk: fx.Tensor, sorted_ids: fx.Tensor, expert_ids: fx.Tensor,
                   num_post: fx.Tensor, sws: fx.Tensor, numel: fx.Int32, KS: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        bid = fx.block_idx.x
        if bid < KS:
            btk, bsid, beid, bnp, bws = [
                buf(t) for t in (topk, sorted_ids, expert_ids, num_post, sws)
            ]
            agent = fx.rocdl.SyncScope.Agent
            i32p = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
            wsb = fx.ptrtoint(fx.get_iter(sws))
            storage = fx.SharedAllocator().allocate(Storage).peek()
            plc, pwb = storage.lcnt.ptr, storage.wbase.ptr
            psc, pwt, pfl = storage.scan.ptr, storage.wtot.ptr, storage.flag.ptr
            slot = [bid * SORT_SLOTS + j * 256 + tid for j in range(SPT)]
            # buf() has no bounds checking: clamp the load, expert 0 past numel
            es = [(s_ < numel).select(g_ld(btk, fx.min(s_, numel - 1), 1, fx.Int32)[0], fx.Int32(0))
                  for s_ in slot]
            lds_st(plc, tid, vec([fx.Int32(0)], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            lr = []
            for j in range_constexpr(SPT):
                r_ = fx.Int32(0)
                if slot[j] < numel:
                    r_ = fx.atomic_add(plc + es[j], fx.Int32(1),
                                       syncscope=fx.rocdl.SyncScope.Workgroup,
                                       ordering=fx.AtomicOrdering.Monotonic)
                lr.append(r_)
            gpu.barrier()
            c = lds_ld(plc, tid, 1, fx.Int32)[0]   # this workgroup's slots of expert tid
            if KS > 1:
                wb = fx.Int32(0)
                if c > 0:
                    cp = fx.inttoptr(i32p, wsb + fx.Int64(tid * 32) * 4)
                    wb = fx.atomic_add(cp, c, syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)
                lds_st(pwb, tid, vec([wb], fx.Int32), 1, fx.Int32)
                # barrier among the KS sort workgroups
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
                gpu.barrier()
                if tid == 0:
                    ap = fx.inttoptr(i32p, wsb + fx.Int64(ARRIVE) * 4)
                    fx.atomic_add(ap, fx.Int32(1), syncscope=agent,
                                  ordering=fx.AtomicOrdering.Release)
                    v = fx.atomic_add(ap, fx.Int32(0), syncscope=agent,
                                      ordering=fx.AtomicOrdering.Acquire)
                    while v < KS:
                        fx.rocdl.s_sleep(1)
                        v = fx.atomic_add(ap, fx.Int32(0), syncscope=agent,
                                          ordering=fx.AtomicOrdering.Acquire)
                gpu.barrier()
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
                c = (tid < E).select(g_ld(bws, fx.min(tid, fx.Int32(E - 1)) * 32, 1, fx.Int32)[0],
                                     fx.Int32(0))
            else:
                lds_st(pwb, tid, vec([fx.Int32(0)], fx.Int32), 1, fx.Int32)
            # exclusive scan of the padded counts, thread t = expert t
            pc = (c + (BM - 1)) // BM * BM
            lds_st(psc, tid, vec([pc], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            off = fx.Int32(0)
            for j in range_constexpr(32):
                v = lds_ld(psc, wave * 32 + j, 1, fx.Int32)[0]
                off = off + (fx.Int32(j) < lane).select(v, fx.Int32(0))
            if lane == 31:
                lds_st(pwt, wave, vec([off + pc], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            tot = fx.Int32(0)
            for w_ in range_constexpr(8):
                v = lds_ld(pwt, fx.Int32(w_), 1, fx.Int32)[0]
                off = off + (fx.Int32(w_) < wave).select(v, fx.Int32(0))
                tot = tot + v
            lds_st(psc, tid, vec([off], fx.Int32), 1, fx.Int32)   # each thread reads only its own
            gpu.barrier()
            if (bid == 0) & (tid == 0):
                g_st(bnp, 0, vec([tot], fx.Int32), 1, fx.Int32)
            if (tid < E) & (tid % KS == bid):
                b0 = off // BM
                for j in range(b0, b0 + pc // BM, fx.Int32(1)):
                    g_st(beid, j, vec([tid], fx.Int32), 1, fx.Int32)
                for p in range(off + c, off + pc, fx.Int32(1)):
                    g_st(bsid, p, vec([numel], fx.Int32), 1, fx.Int32)
            for j in range_constexpr(SPT):
                pos = (lds_ld(psc, es[j], 1, fx.Int32)[0] + lds_ld(pwb, es[j], 1, fx.Int32)[0]
                       + lr[j])
                if slot[j] < numel:
                    g_st(bsid, pos, vec([slot[j]], fx.Int32), 1, fx.Int32)
            if KS > 1:
                # the last workgroup out resets the counters for the next call
                gpu.barrier()
                if tid == 0:
                    dp = fx.inttoptr(i32p, wsb + fx.Int64(DEPART) * 4)
                    old = fx.atomic_add(dp, fx.Int32(1), syncscope=agent,
                                        ordering=fx.AtomicOrdering.AcqRel)
                    lds_st(pfl, 0, vec([(old == KS - 1).select(fx.Int32(1), fx.Int32(0))], fx.Int32),
                           1, fx.Int32)
                gpu.barrier()
                if lds_ld(pfl, 0, 1, fx.Int32)[0] == 1:
                    if tid < E:
                        g_st(bws, tid * 32, vec([fx.Int32(0)], fx.Int32), 1, fx.Int32)
                    if tid == 0:
                        g_st(bws, fx.Int32(ARRIVE), vec([fx.Int32(0)], fx.Int32), 1, fx.Int32)
                        g_st(bws, fx.Int32(DEPART), vec([fx.Int32(0)], fx.Int32), 1, fx.Int32)
        else:
            row = (bid - KS) * 8 + wave
            bx, bq, bs, bc = buf(x), buf(xq), buf(xs), buf(ctr)
            if row < M:
                for g0 in range_constexpr((NG + 31) // 32):   # one counter per column group
                    if lane + g0 * 32 < NG:
                        g_st(bc, (lane + g0 * 32) * M + row, vec([fx.Int32(0)], fx.Int32), 1,
                             fx.Int32)
                vals = []
                for j in range_constexpr(NJ):
                    v = g_ld(bx, row * H + (j * 32 + lane) * 8, 8, fx.BFloat16)
                    vals.extend(v[i].to(fx.Float32) for i in range(8))
                amax = fx.Float32(0.0)
                for v in vals:
                    amax = amax.maximumf(abs(v))
                for off in (1, 2, 4, 8, 16):
                    amax = amax.maximumf(amax.shuffle_xor(off, 32))
                s = row_scale(amax)
                r = recip(s)
                for j in range_constexpr(NJ):
                    q = [div_exact(vals[j * 8 + i], s, r).to(fx.Float8E4M3FN) for i in range(8)]
                    g_st(bq, row * H + (j * 32 + lane) * 8, vec(q, fx.Float8E4M3FN), 8,
                         fx.Float8E4M3FN)
                if lane == 0:
                    g_st(bs, row, vec([s]), 1, fx.Float32)

    @flyc.jit
    def launch(x: fx.Tensor, xq: fx.Tensor, xs: fx.Tensor, ctr: fx.Tensor, M: fx.Int32,
               topk: fx.Tensor, sorted_ids: fx.Tensor, expert_ids: fx.Tensor,
               num_post: fx.Tensor, sws: fx.Tensor, numel: fx.Int32, KS: fx.Int32,
               grid: fx.Int32, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_quant(x, xq, xs, ctr, M, topk, sorted_ids, expert_ids, num_post, sws, numel,
                   KS).launch(grid=(grid,), block=(256,), stream=stream)

    return launch


@functools.cache
def compile_gate_up(H: int, I: int, BM: int, TOPK: int, DIRECT: bool, WCM: int = 0):
    """gate_up over one row block (BM slot rows of one expert) x all 2I rows of w13.

    8 waves for I = 256: wave w owns gate rows 32w..32w+31 and the matching up rows (4 WMMA
    row tiles); all BM tokens (BM/16 column tiles).  Epilogue: SiLU-and-mul, per-row amax over
    the I outputs (LDS across waves), FP8 quant -> hq [rows, I] fp8, hs [rows] f32.
    DIRECT: block b is slot row b (no routing sort), BM must be 16.
    """
    N = 2 * I
    NW = I // 32
    MT = BM // 16
    NKC = H // 64
    NB16 = N // 16
    QB = (H // 64) * 128      # q dwords per (expert, 16-row block)
    NDW = NKC // 4            # d dwords per (expert, 16-row block, row)
    HW = H // 4               # xq int32 words per row
    IW = I // 4               # hq int32 words per row
    assert I % 32 == 0 and H % 512 == 0 and (not DIRECT or BM == 16)

    @fx.struct
    class Storage:
        amax: fx.Array[fx.Float32, NW * BM]

    @flyc.kernel
    def w4a8_gate_up(xq: fx.Tensor, xs: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor,
                     s13: fx.Tensor, sorted_ids: fx.Tensor, expert_ids: fx.Tensor,
                     num_post: fx.Tensor, hq: fx.Tensor, hs: fx.Tensor, numel: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        b = fx.block_idx.x
        bxq, bxs, bq, bd, bs, bsid, beid, bnp, bhq, bhs = [
            buf(t) for t in (xq, xs, q13, d13, s13, sorted_ids, expert_ids, num_post, hq, hs)
        ]
        if const_expr(DIRECT):
            npost = numel
        else:
            npost = g_ld(bnp, 0, 1, fx.Int32)[0]
        if b * (1 if DIRECT else BM) < npost:
            if const_expr(DIRECT):
                e = g_ld(beid, b, 1, fx.Int32)[0]  # expert_ids = topk_ids flattened
                sid = [(l16 == 0).select(b, numel)]
            else:
                e = g_ld(beid, b, 1, fx.Int32)[0]
                sid = [g_ld(bsid, b * BM + mt * 16 + l16, 1, fx.Int32)[0] for mt in range(MT)]
            valid = [s_ < numel for s_ in sid]
            tok = [v_.select(s_ // TOPK, fx.Int32(0)) for v_, s_ in zip(valid, sid)]
            nblk = [2 * wave, 2 * wave + 1, NB16 // 2 + 2 * wave, NB16 // 2 + 2 * wave + 1]
            # chunk-major w13 (prepare_weight gate_up_order): the wave's 4 tiles are slots 4w..4w+3
            wbase = [e * (NB16 * QB) + (4 * wave + t) * 128 + h * 64 + l16 * 4 for t in range(4)]
            dbase = [((e * NB16 + nb) * NDW + h * (NKC // 8)) * 16 + l16 for nb in nblk]
            xbase = [t_ * HW + h * 8 for t_ in tok]

            def load(kc):
                w = []
                for t in range_constexpr(4):
                    v = g_ldc(bq, wbase[t] + kc * (NB16 * 128), 4, fx.Int32, WCM)
                    w.extend(v[i] for i in range(4))
                for t in range_constexpr(4):
                    w.append(g_ld(bd, dbase[t] + (kc // 8) * 16, 1, fx.Int32)[0])
                for mt in range_constexpr(MT):
                    for p in range_constexpr(2):
                        v = g_ld(bxq, xbase[mt] + kc * 16 + p * 4, 4, fx.Int32)
                        w.extend(v[i] for i in range(4))
                return w

            def compute(out, st, kc):
                luts = [lut(st[16 + t], kc & 7) for t in range(4)]
                xw = st[20:]
                for j in range_constexpr(4):
                    a = [decode(st[4 * t + j], *luts[t]) for t in range(4)]
                    for mt in range_constexpr(MT):
                        bop = [xw[8 * mt + 2 * j], xw[8 * mt + 2 * j + 1]]
                        for t in range_constexpr(4):
                            o = (t * MT + mt) * 8
                            r = wmma(a[t], bop, vec(out[o:o + 8]))
                            out[o:o + 8] = [r[i] for i in range(8)]
                    fx.rocdl.sched_barrier(0)  # K block j+1's WMMAs stay after j's
                return out

            # Two chunks per iteration; the loads of chunk k+2 are issued before chunk k is
            # computed (sched_barrier keeps them there), so a load has ~1.5 chunks to land.
            acc0 = fx.Vector.filled(32 * MT, 0.0, fx.Float32)
            c0 = load(fx.Int32(0))
            c1 = load(fx.Int32(1))
            NL = len(c0)
            for it, state in range(0, NKC // 2, 1, init=[acc0, *c0, *c1]):  # ty: ignore
                kc = fx.Int32(it) * 2
                accv = fx.Vector(state[0])
                cur = [fx.Int32(v_) for v_ in state[1:1 + NL]]
                nx = [fx.Int32(v_) for v_ in state[1 + NL:]]
                n0 = load(fx.min(kc + 2, fx.Int32(NKC - 1)))
                fx.rocdl.sched_barrier(0)
                out = compute([accv[i] for i in range(32 * MT)], cur, kc)
                n1 = load(fx.min(kc + 3, fx.Int32(NKC - 1)))
                fx.rocdl.sched_barrier(0)
                out = compute(out, nx, kc + 1)
                res = yield [vec(out), *n0, *n1]
            accv = fx.Vector(res[0])

            # epilogue: lane holds token 16*mt + l16 and channels 8h + i of each row tile
            storage = fx.SharedAllocator().allocate(Storage).peek()
            pam = storage.amax.ptr
            xsv = [valid[mt].select(g_ld(bxs, tok[mt], 1, fx.Float32)[0], fx.Float32(0.0))
                   for mt in range(MT)]
            fs = []
            for t in range_constexpr(4):
                fs.append(row_factors(bs, e * N + nblk[t] * 16 + h * 8))
            hv = []
            for mt in range_constexpr(MT):
                vals = []
                am = fx.Float32(0.0)
                for t in range_constexpr(2):
                    for i in range_constexpr(8):
                        g = round_bf16(accv[(t * MT + mt) * 8 + i] * fs[t][i] * xsv[mt])
                        u = round_bf16(accv[((2 + t) * MT + mt) * 8 + i] * fs[2 + t][i] * xsv[mt])
                        hval = silu_mul(g, u)
                        vals.append(hval)
                        am = am.maximumf(abs(hval))
                am = am.maximumf(am.shuffle_xor(16, 32))
                hv.append(vals)
                if h == 0:
                    lds_st(pam, wave * BM + mt * 16 + l16, vec([am]), 1, fx.Float32)
            gpu.barrier()
            for mt in range_constexpr(MT):
                rm = fx.Float32(0.0)
                for w_ in range_constexpr(NW):
                    rm = rm.maximumf(lds_ld(pam, fx.Int32(w_ * BM + mt * 16) + l16, 1, fx.Float32)[0])
                scl = row_scale(rm)
                rcl = recip(scl)
                if valid[mt]:
                    for t in range_constexpr(2):
                        q = [div_exact(hv[mt][t * 8 + i], scl, rcl) for i in range(8)]
                        g_st(bhq, sid[mt] * IW + (32 * wave + 16 * t + 8 * h) // 4,
                             vec([pack_fp8(q[0:4]), pack_fp8(q[4:8])], fx.Int32), 2, fx.Int32)
                    if (wave == 0) & (h == 0):
                        g_st(bhs, sid[mt], vec([scl]), 1, fx.Float32)

    @flyc.jit
    def launch(xq: fx.Tensor, xs: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor, s13: fx.Tensor,
               sorted_ids: fx.Tensor, expert_ids: fx.Tensor, num_post: fx.Tensor,
               hq: fx.Tensor, hs: fx.Tensor, numel: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_gate_up(xq, xs, q13, d13, s13, sorted_ids, expert_ids, num_post, hq, hs,
                     numel).launch(grid=(grid,), block=(NW * 32,), stream=stream)

    return launch


@functools.cache
def compile_down(H: int, I: int, BM: int, TOPK: int, DIRECT: bool, CW: int = 64,
                 PER_LAUNCH: bool = False, WCM: int = 0, SLOT8: bool = False):
    """down over one row block x CG = 8 * CW output channels and the top-k sum.

    Slot rows y[sid] = bf16(acc * s2 * hs[sid] * w[sid]) go to out_slots; the workgroups run
    column-group-major (group g = CG columns), and after writing its rows a workgroup adds one
    to the arrival counter of each of its tokens for g (ctr [NG, M], zeroed by the quant
    kernel); the one that brings a token to top-k sums its top-k slot rows over the group's
    columns (fp32, slot order) into out [M, H] bf16 -- vLLM's moe_sum, fused.
    PER_LAUNCH: one launch per column group (g is an argument) and out_slots [numel, CG] is
    reused by every launch, so it can stay in the 64 MB Infinity Cache between write and read
    (and is overwritten there instead of written back).
    SLOT8: the slot rows are stored as FP8 E4M3 (out_slots: int32 words, 4 values each) with
    one power-of-two scale per 64 columns (slot_scale, fp32 [numel, row length / 64]), half the
    bytes of BF16; the sum dequantizes them.  Not vLLM's moe_sum numerics any more."""
    NW = 8
    CG = NW * CW
    NG = H // CG
    TW = CW // 16             # row tiles per wave
    MT = BM // 16
    NKC = I // 64
    NB16 = H // 16
    QB = (I // 64) * 128
    IW = I // 4
    THREADS = NW * 32
    SW = CG if PER_LAUNCH else H   # out_slots row length
    RP = THREADS // (CG // 8)  # token rows summed in parallel (CG/8 threads x 8 columns per row)
    assert I % 256 == 0 and H % CG == 0 and (not DIRECT or BM == 16) and BM % RP == 0
    assert not SLOT8 or CW % SLOT_SEG == 0

    @fx.struct
    class Storage:
        flag: fx.Array[fx.Int32, BM]

    @flyc.kernel
    def w4a8_down(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor, s2: fx.Tensor,
                  sorted_ids: fx.Tensor, expert_ids: fx.Tensor, num_post: fx.Tensor,
                  topk_w: fx.Tensor, out_slots: fx.Tensor, slot_scale: fx.Tensor, ctr: fx.Tensor,
                  out: fx.Tensor, numel: fx.Int32, blocks: fx.Int32, g0: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        bid = fx.block_idx.x
        if const_expr(PER_LAUNCH):
            b, g = bid, g0
        else:
            b, g = bid % blocks, bid // blocks
        bhq, bhs, bq, bd, bs, bsid, beid, bnp, btw, bo, bsc, bout = [
            buf(t) for t in (hq, hs, q2, d2, s2, sorted_ids, expert_ids, num_post, topk_w,
                             out_slots, slot_scale, out)
        ]
        if const_expr(DIRECT):
            npost = numel
        else:
            npost = g_ld(bnp, 0, 1, fx.Int32)[0]
        if b * (1 if DIRECT else BM) < npost:
            e = g_ld(beid, b, 1, fx.Int32)[0]
            if const_expr(DIRECT):
                sid = [(l16 == 0).select(b, numel)]
            else:
                sid = [g_ld(bsid, b * BM + mt * 16 + l16, 1, fx.Int32)[0] for mt in range(MT)]
            valid = [s_ < numel for s_ in sid]
            srow = [v_.select(s_, fx.Int32(0)) for v_, s_ in zip(valid, sid)]
            c0 = g * CG + wave * CW
            nblk = [c0 // 16 + t for t in range(TW)]
            scol0 = (0 if PER_LAUNCH else g * CG) + wave * CW   # column of the wave in out_slots
            # all of the wave's W2 (TW tiles x I/64 chunks x 16 B) and the deltas
            w = []
            for kc in range_constexpr(NKC):
                for t in range_constexpr(TW):
                    v = g_ldc(bq, (e * NB16 + nblk[t]) * QB + kc * 128 + h * 64 + l16 * 4, 4,
                              fx.Int32, WCM)
                    w.append([v[i] for i in range(4)])
            dd = [delta_words(bd, e * NB16 + nblk[t], h, l16, NKC) for t in range(TW)]
            acc = [[fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(MT)] for _ in range(TW)]
            for kc in range_constexpr(NKC):
                xw = []
                for mt in range_constexpr(MT):
                    for p in range_constexpr(2):
                        v = g_ld(bhq, srow[mt] * IW + kc * 16 + h * 8 + p * 4, 4, fx.Int32)
                        xw.extend(v[i] for i in range(4))
                luts = [lut(*dd[t](kc)) for t in range(TW)]
                for j in range_constexpr(4):
                    a = [decode(w[kc * TW + t][j], *luts[t]) for t in range(TW)]
                    for mt in range_constexpr(MT):
                        bop = [xw[8 * mt + 2 * j], xw[8 * mt + 2 * j + 1]]
                        for t in range_constexpr(TW):
                            acc[t][mt] = wmma(a[t], bop, acc[t][mt])
            if const_expr(SLOT8):
                fs8 = [row_factors(bs, e * H + nblk[t] * 16 + h * 8) for t in range(TW)]
                ys = []
                for mt in range_constexpr(MT):
                    f8 = g_ld(bhs, srow[mt], 1, fx.Float32)[0] * g_ld(btw, srow[mt], 1, fx.Float32)[0]
                    ys.append([[round_bf16(acc[t][mt][i] * fs8[t][i] * f8) for i in range(8)]
                               for t in range(TW)])
                pes = slot8_scales(ys, TW, MT, CW, wave, l16, None, BM)
                scol4 = (0 if PER_LAUNCH else g * (CG // 4)) + wave * (CW // 4)
                sseg = (0 if PER_LAUNCH else g * (CG // SLOT_SEG)) + wave * (CW // SLOT_SEG)
                for mt in range_constexpr(MT):
                    if valid[mt]:
                        for t in range_constexpr(TW):
                            g_st(bo, srow[mt] * (SW // 4) + scol4 + t * 4 + h * 2,
                                 vec(slot8_words(ys[mt][t], pes[mt][t // 4]), fx.Int32), 2, fx.Int32)
                        for s in range_constexpr(TW // 4):
                            g_st(bsc, srow[mt] * (SW // SLOT_SEG) + sseg + s,
                                 vec([f32_bits(pes[mt][s])]), 1, fx.Float32)
            else:
                for mt in range_constexpr(MT):
                    if valid[mt]:
                        f = g_ld(bhs, srow[mt], 1, fx.Float32)[0] * g_ld(btw, srow[mt], 1, fx.Float32)[0]
                        for t in range_constexpr(TW):
                            fsv = row_factors(bs, e * H + nblk[t] * 16 + h * 8)
                            y = [(acc[t][mt][i] * fsv[i] * f).to(fx.BFloat16) for i in range(8)]
                            g_st(bo, srow[mt] * SW + scol0 + t * 16 + h * 8, vec(y, fx.BFloat16), 8,
                                 fx.BFloat16)

            # fused top-k sum: the last workgroup to write a token's slot rows for this
            # column group sums them.
            agent = fx.rocdl.SyncScope.Agent
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
            gpu.barrier()
            storage = fx.SharedAllocator().allocate(Storage).peek()
            pflag = storage.flag.ptr
            M_tok = numel // TOPK
            if tid < BM:
                if const_expr(DIRECT):
                    srow_t = (tid == 0).select(b, numel)
                else:
                    srow_t = g_ld(bsid, b * BM + tid, 1, fx.Int32)[0]
                tok = fx.Int32(-1)
                if srow_t < numel:
                    t_ = srow_t // TOPK
                    ptr = fx.inttoptr(
                        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                        fx.ptrtoint(fx.get_iter(ctr)) + fx.Int64(g * M_tok + t_) * 4,
                    )
                    old = fx.atomic_add(ptr, fx.Int32(1), syncscope=agent,
                                        ordering=fx.AtomicOrdering.AcqRel)
                    if old == TOPK - 1:
                        tok = t_
                lds_st(pflag, tid, vec([tok], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
            cin = (tid % (CG // 8)) * 8
            col = g * CG + cin
            scol = (0 if PER_LAUNCH else g * CG) + cin
            for r0 in range_constexpr(0, BM, RP):
                tk = lds_ld(pflag, fx.Int32(r0) + tid // (CG // 8), 1, fx.Int32)[0]
                if tk >= 0:
                    s8 = [fx.Float32(0.0)] * 8
                    for k in range_constexpr(TOPK):
                        if const_expr(SLOT8):
                            rk = tk * TOPK + k
                            qv = g_ld(bo, rk * (SW // 4) + scol // 4, 2, fx.Int32)
                            p = g_ld(bsc, rk * (SW // SLOT_SEG) + scol // SLOT_SEG, 1, fx.Float32)[0]
                            v = slot8_values([qv[0], qv[1]], p)
                            s8 = [s8[i] + v[i] for i in range(8)]
                        else:
                            v = g_ld(bo, (tk * TOPK + k) * SW + scol, 8, fx.BFloat16)
                            s8 = [s8[i] + v[i].to(fx.Float32) for i in range(8)]
                    g_st(bout, tk * H + col, vec([s_.to(fx.BFloat16) for s_ in s8], fx.BFloat16),
                         8, fx.BFloat16)

    @flyc.jit
    def launch(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor, s2: fx.Tensor,
               sorted_ids: fx.Tensor, expert_ids: fx.Tensor, num_post: fx.Tensor,
               topk_w: fx.Tensor, out_slots: fx.Tensor, slot_scale: fx.Tensor, ctr: fx.Tensor,
               out: fx.Tensor, numel: fx.Int32, blocks: fx.Int32, g0: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_down(hq, hs, q2, d2, s2, sorted_ids, expert_ids, num_post, topk_w, out_slots,
                  slot_scale, ctr, out, numel, blocks, g0).launch(grid=(grid,), block=(THREADS,),
                                                                stream=stream)

    return launch


# ------------------------------------------------------- large-M kernels (X tile in LDS)


def _gemm_tile_compute(out, wst, bufw, nib, TW, MT, l16, h, px, XPW):
    """One 64-K chunk: TW weight row tiles (dwords wst[4t + j], delta words wst[4TW + t], the
    chunk's delta in nibble nib) times MT token tiles read from the LDS X buffer at dword
    offset bufw.  The WMMAs of K block j all come before those of j+1 (sched_barrier): left
    alone, the scheduler interleaves blocks j and j+1 so that WMMAs on the same accumulator
    are only TW apart."""
    luts = [lut(wst[TW * 4 + t], nib) for t in range(TW)]
    for j in range_constexpr(4):
        a = [decode(wst[4 * t + j], *luts[t]) for t in range(TW)]
        for mt in range_constexpr(MT):
            xv = lds_ld(px, bufw + (mt * 16 + l16) * XPW + h * 8 + 2 * j, 2, fx.Int32)
            bop = [xv[0], xv[1]]
            for t in range_constexpr(TW):
                o = (t * MT + mt) * 8
                r = wmma(a[t], bop, vec(out[o:o + 8]))
                out[o:o + 8] = [r[i] for i in range(8)]
        fx.rocdl.sched_barrier(0)
    return out


@functools.cache
def compile_gate_up_lds(H: int, I: int, BM: int, CW: int, TOPK: int, WCM: int = 0):
    """gate_up for large blocks: BM slot rows x all 2I rows of w13; the block's X rows go
    through LDS (double-buffered 64-K chunks) and wave w owns CW/2 gate + CW/2 up rows (TW = CW/16
    row tiles) for all BM/16 token tiles, so each decoded weight fragment feeds BM/16 WMMAs.
    Same epilogue as compile_gate_up."""
    N = 2 * I
    TW = CW // 16
    TG = TW // 2
    NW = I // (16 * TG)
    THREADS = NW * 32
    MT = BM // 16
    NKC = H // 64
    NB16 = N // 16
    QB = (H // 64) * 128
    NDW = NKC // 4
    HW = H // 4
    IW = I // 4
    XPW = 20                  # LDS row pitch of a 64-byte X chunk row, in dwords (80 B)
    XBW = BM * XPW            # dwords per X buffer
    assert BM * 4 <= THREADS and NKC % 8 == 0 and TW == 4  # chunk-major w13: 4 tiles per wave

    @fx.struct
    class Storage:
        xbuf: fx.Array[fx.Int32, 2 * XBW]
        amax: fx.Array[fx.Float32, NW * BM]

    @flyc.kernel
    def w4a8_gate_up_lds(xq: fx.Tensor, xs: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor,
                         s13: fx.Tensor, sorted_ids: fx.Tensor, expert_ids: fx.Tensor,
                         num_post: fx.Tensor, hq: fx.Tensor, hs: fx.Tensor, numel: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        b = fx.block_idx.x
        bxq, bxs, bq, bd, bs, bsid, beid, bnp, bhq, bhs = [
            buf(t) for t in (xq, xs, q13, d13, s13, sorted_ids, expert_ids, num_post, hq, hs)
        ]
        npost = g_ld(bnp, 0, 1, fx.Int32)[0]
        if b * BM < npost:
            e = g_ld(beid, b, 1, fx.Int32)[0]
            storage = fx.SharedAllocator().allocate(Storage).peek()
            px, pam = storage.xbuf.ptr, storage.amax.ptr
            # loader: thread -> (row, 16-byte piece) of the 64-byte X chunk row
            lrow, lp = tid // 4, tid % 4
            lsid = (tid < BM * 4).select(g_ld(bsid, b * BM + (tid // 4) % BM, 1, fx.Int32)[0], numel)
            ltok = (lsid < numel).select(lsid // TOPK, fx.Int32(0))
            lxb = ltok * HW + lp * 4
            loff = lrow * XPW + lp * 4
            nblk = [wave * TG + t for t in range(TG)] + [NB16 // 2 + wave * TG + t for t in range(TG)]
            wbase = [e * (NB16 * QB) + (4 * wave + t) * 128 + h * 64 + l16 * 4 for t in range(TW)]
            dbase = [((e * NB16 + nb) * NDW + h * (NKC // 8)) * 16 + l16 for nb in nblk]

            def wload(kc):
                w = []
                for t in range_constexpr(TW):
                    v = g_ldc(bq, wbase[t] + kc * (NB16 * 128), 4, fx.Int32, WCM)
                    w.extend(v[i] for i in range(4))
                for t in range_constexpr(TW):
                    w.append(g_ld(bd, dbase[t] + (kc // 8) * 16, 1, fx.Int32)[0])
                return w

            def xload(kc):
                v = g_ld(bxq, lxb + kc * 16, 4, fx.Int32)
                return [v[i] for i in range(4)]

            def xstore(words, bi):
                if tid < BM * 4:
                    lds_st(px, bi * XBW + loff, vec(words, fx.Int32), 4, fx.Int32)

            def kloop(nt):
                """The K loop over the first nt token tiles (the block's rows beyond 16*nt are
                all padding); returns the TW x MT x 8 accumulators (skipped tiles zero)."""
                acc0 = fx.Vector.filled(TW * nt * 8, 0.0, fx.Float32)
                w0, w1 = wload(fx.Int32(0)), wload(fx.Int32(1))
                xstore(xload(fx.Int32(0)), 0)
                x1 = xload(fx.Int32(1))
                lds_barrier()
                NLW = len(w0)
                for it, state in range(0, NKC // 2, 1, init=[acc0, *w0, *w1, *x1]):  # ty: ignore
                    kc = fx.Int32(it) * 2
                    accv = fx.Vector(state[0])
                    wc = [fx.Int32(v_) for v_ in state[1:1 + NLW]]
                    wn = [fx.Int32(v_) for v_ in state[1 + NLW:1 + 2 * NLW]]
                    xr = [fx.Int32(v_) for v_ in state[1 + 2 * NLW:]]
                    nw0 = wload(fx.min(kc + 2, fx.Int32(NKC - 1)))
                    nx0 = xload(fx.min(kc + 2, fx.Int32(NKC - 1)))
                    fx.rocdl.sched_barrier(0)
                    out = _gemm_tile_compute([accv[i] for i in range(TW * nt * 8)], wc, 0, kc & 7,
                                             TW, nt, l16, h, px, XPW)
                    xstore(xr, 1)
                    lds_barrier()
                    nw1 = wload(fx.min(kc + 3, fx.Int32(NKC - 1)))
                    nx1 = xload(fx.min(kc + 3, fx.Int32(NKC - 1)))
                    fx.rocdl.sched_barrier(0)
                    out = _gemm_tile_compute(out, wn, XBW, (kc + 1) & 7, TW, nt, l16, h, px, XPW)
                    xstore(nx0, 0)
                    lds_barrier()
                    res = yield [vec(out), *nw0, *nw1, *nx1]
                a_ = fx.Vector(res[0])
                full = [a_[(t * nt + mt) * 8 + i] if mt < nt else fx.Float32(0.0)
                        for t in range(TW) for mt in range(MT) for i in range(8)]
                return vec(full)

            # valid 16-row tiles: padding rows are at the end of the block
            nt = fx.Int32(0)
            for mt in range_constexpr(MT):
                nt = nt + (g_ld(bsid, b * BM + mt * 16, 1, fx.Int32)[0] < numel).select(fx.Int32(1), fx.Int32(0))
            accv = fx.Vector.filled(TW * MT * 8, 0.0, fx.Float32)
            if const_expr(MT == 4):
                if nt == 4:
                    accv = kloop(4)
                elif nt == 3:
                    accv = kloop(3)
                elif nt == 2:
                    accv = kloop(2)
                else:
                    accv = kloop(1)
            else:
                accv = kloop(MT)

            sid = [g_ld(bsid, b * BM + mt * 16 + l16, 1, fx.Int32)[0] for mt in range(MT)]
            valid = [s_ < numel for s_ in sid]
            tok = [v_.select(s_ // TOPK, fx.Int32(0)) for v_, s_ in zip(valid, sid)]
            xsv = [valid[mt].select(g_ld(bxs, tok[mt], 1, fx.Float32)[0], fx.Float32(0.0))
                   for mt in range(MT)]
            fs = [row_factors(bs, e * N + nblk[t] * 16 + h * 8) for t in range(TW)]
            hv = []
            for mt in range_constexpr(MT):
                vals = []
                am = fx.Float32(0.0)
                for t in range_constexpr(TG):
                    for i in range_constexpr(8):
                        g = round_bf16(accv[(t * MT + mt) * 8 + i] * fs[t][i] * xsv[mt])
                        u = round_bf16(accv[((TG + t) * MT + mt) * 8 + i] * fs[TG + t][i] * xsv[mt])
                        hval = silu_mul(g, u)
                        vals.append(hval)
                        am = am.maximumf(abs(hval))
                am = am.maximumf(am.shuffle_xor(16, 32))
                hv.append(vals)
                if h == 0:
                    lds_st(pam, wave * BM + mt * 16 + l16, vec([am]), 1, fx.Float32)
            gpu.barrier()
            for mt in range_constexpr(MT):
                rm = fx.Float32(0.0)
                for w_ in range_constexpr(NW):
                    rm = rm.maximumf(lds_ld(pam, fx.Int32(w_ * BM + mt * 16) + l16, 1, fx.Float32)[0])
                scl = row_scale(rm)
                rcl = recip(scl)
                if valid[mt]:
                    for t in range_constexpr(TG):
                        q = [div_exact(hv[mt][t * 8 + i], scl, rcl) for i in range(8)]
                        g_st(bhq, sid[mt] * IW + (nblk[t] * 16 + 8 * h) // 4,
                             vec([pack_fp8(q[0:4]), pack_fp8(q[4:8])], fx.Int32), 2, fx.Int32)
                    if (wave == 0) & (h == 0):
                        g_st(bhs, sid[mt], vec([scl]), 1, fx.Float32)

    @flyc.jit
    def launch(xq: fx.Tensor, xs: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor, s13: fx.Tensor,
               sorted_ids: fx.Tensor, expert_ids: fx.Tensor, num_post: fx.Tensor,
               hq: fx.Tensor, hs: fx.Tensor, numel: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_gate_up_lds(xq, xs, q13, d13, s13, sorted_ids, expert_ids, num_post, hq, hs,
                         numel).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch


@functools.cache
def compile_down_lds(H: int, I: int, BM: int, CW: int, TOPK: int, DBUF: bool = False,
                     WCM: int = 0, SLOT8: bool = False):
    """down for large blocks, one launch per column group of CG = 8*CW columns: the block's
    BM hq rows (all of K = I) go to LDS once; wave w owns CW columns (TW row tiles of W2) for all
    BM/16 token tiles.  Slot rows go to out_slots [numel, CG] (reused by every launch), then the
    fused top-k sum as in compile_down.
    DBUF: launch g uses half g % 2 of out_slots [2, numel, CG], so that two launches can run at
    once (one per stream): most top-k sums of a launch run in its last tenth, when a token's
    last slot row is written, and the other launch keeps the GPU busy then.
    WCM: cache policy of the W2 code loads (g_ldc).
    SLOT8: FP8 slot rows with one power-of-two scale per 64 columns, as in compile_down (with
    CW = 32 the two waves of a 64-column segment combine their maxima in LDS)."""
    NW = 8
    TW = CW // 16
    CG = NW * CW
    MT = BM // 16
    NKC = I // 64
    NB16 = H // 16
    QB = (I // 64) * 128
    IW = I // 4
    THREADS = NW * 32
    XPW = IW + 4              # LDS row pitch in dwords (I + 16 bytes)
    PIECES = BM * (I // 16)   # 16-byte pieces of the block's hq rows
    PPT = PIECES // THREADS
    RP = THREADS // (CG // 8)
    NSR = CG // SLOT_SEG      # FP8 slot scales per row
    assert PIECES % THREADS == 0 and I % 256 == 0 and BM % RP == 0
    assert not SLOT8 or (CW % SLOT_SEG == 0 or SLOT_SEG % CW == 0)

    @fx.struct
    class Storage:
        xbuf: fx.Array[fx.Int32, BM * XPW]
        flag: fx.Array[fx.Int32, BM]
        amx: fx.Array[fx.Float32, NW * BM if SLOT8 and CW < SLOT_SEG else 1]

    @flyc.kernel
    def w4a8_down_lds(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor,
                      s2: fx.Tensor, sorted_ids: fx.Tensor, expert_ids: fx.Tensor,
                      num_post: fx.Tensor, topk_w: fx.Tensor, out_slots: fx.Tensor,
                      slot_scale: fx.Tensor, ctr: fx.Tensor, out: fx.Tensor, numel: fx.Int32,
                      g: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        b = fx.block_idx.x
        bhq, bhs, bq, bd, bs, bsid, beid, bnp, btw, bo, bsc, bout = [
            buf(t) for t in (hq, hs, q2, d2, s2, sorted_ids, expert_ids, num_post, topk_w,
                             out_slots, slot_scale, out)
        ]
        npost = g_ld(bnp, 0, 1, fx.Int32)[0]
        if b * BM < npost:
            sbase = ((g % 2) * (numel * CG)) if DBUF else fx.Int32(0)   # this launch's slots
            if const_expr(SLOT8):
                sbase = sbase // 4                                       # in int32 words
                ssbase = ((g % 2) * (numel * NSR)) if DBUF else fx.Int32(0)
            e = g_ld(beid, b, 1, fx.Int32)[0]
            storage = fx.SharedAllocator().allocate(Storage).peek()
            px, pflag = storage.xbuf.ptr, storage.flag.ptr
            c0 = g * CG + wave * CW
            nblk = [c0 // 16 + t for t in range(TW)]
            w = []
            for kc in range_constexpr(NKC):
                for t in range_constexpr(TW):
                    v = g_ldc(bq, (e * NB16 + nblk[t]) * QB + kc * 128 + h * 64 + l16 * 4, 4,
                              fx.Int32, WCM)
                    w.extend(v[i] for i in range(4))
            dd = [delta_words(bd, e * NB16 + nblk[t], h, l16, NKC) for t in range(TW)]
            # the block's hq rows -> LDS (piece p of thread: row (p*THREADS+tid) // (I/16))
            xs_ = []
            for p in range_constexpr(PPT):
                pc = p * THREADS + tid
                r, cpos = pc // (I // 16), pc % (I // 16)
                s_ = g_ld(bsid, b * BM + r, 1, fx.Int32)[0]
                srow_ = (s_ < numel).select(s_, fx.Int32(0))
                v = g_ld(bhq, srow_ * IW + cpos * 4, 4, fx.Int32)
                xs_.append((r * XPW + cpos * 4, [v[i] for i in range(4)]))
            for off, words in xs_:
                lds_st(px, off, vec(words, fx.Int32), 4, fx.Int32)
            lds_barrier()
            def dcompute(nt):
                o_ = [fx.Float32(0.0)] * (TW * nt * 8)
                for kc in range_constexpr(NKC):
                    dk = [dd[t](kc) for t in range(TW)]
                    wst = w[kc * TW * 4:(kc + 1) * TW * 4] + [x_[0] for x_ in dk]
                    o_ = _gemm_tile_compute(o_, wst, kc * 16, dk[0][1], TW, nt, l16, h, px, XPW)
                return vec([o_[(t * nt + mt) * 8 + i] if mt < nt else fx.Float32(0.0)
                            for t in range(TW) for mt in range(MT) for i in range(8)])

            nt = fx.Int32(0)
            for mt in range_constexpr(MT):
                nt = nt + (g_ld(bsid, b * BM + mt * 16, 1, fx.Int32)[0] < numel).select(fx.Int32(1), fx.Int32(0))
            outv = fx.Vector.filled(TW * MT * 8, 0.0, fx.Float32)
            if const_expr(MT == 4):
                if nt == 4:
                    outv = dcompute(4)
                elif nt == 3:
                    outv = dcompute(3)
                elif nt == 2:
                    outv = dcompute(2)
                else:
                    outv = dcompute(1)
            else:
                outv = dcompute(MT)
            out_ = [outv[i] for i in range(TW * MT * 8)]
            sid = [g_ld(bsid, b * BM + mt * 16 + l16, 1, fx.Int32)[0] for mt in range(MT)]
            valid = [s_ < numel for s_ in sid]
            if const_expr(SLOT8):
                srow = [v_.select(s_, fx.Int32(0)) for v_, s_ in zip(valid, sid)]
                fs8 = [row_factors(bs, e * H + nblk[t] * 16 + h * 8) for t in range(TW)]
                ys = []
                for mt in range_constexpr(MT):
                    f8 = g_ld(bhs, srow[mt], 1, fx.Float32)[0] * g_ld(btw, srow[mt], 1, fx.Float32)[0]
                    ys.append([[round_bf16(out_[(t * MT + mt) * 8 + i] * fs8[t][i] * f8)
                                for i in range(8)] for t in range(TW)])
                pes = slot8_scales(ys, TW, MT, CW, wave, l16, storage.amx.ptr, BM)
                sseg = (wave * CW) // SLOT_SEG
                for mt in range_constexpr(MT):
                    if valid[mt]:
                        for t in range_constexpr(TW):
                            g_st(bo, sbase + sid[mt] * (CG // 4) + wave * (CW // 4) + t * 4 + h * 2,
                                 vec(slot8_words(ys[mt][t], pes[mt][t // 4]), fx.Int32), 2, fx.Int32)
                        for s in range_constexpr(max(1, TW // 4)):
                            g_st(bsc, ssbase + sid[mt] * NSR + sseg + s,
                                 vec([f32_bits(pes[mt][s])]), 1, fx.Float32)
            else:
                for mt in range_constexpr(MT):
                    if valid[mt]:
                        f = g_ld(bhs, sid[mt], 1, fx.Float32)[0] * g_ld(btw, sid[mt], 1, fx.Float32)[0]
                        for t in range_constexpr(TW):
                            fsv = row_factors(bs, e * H + nblk[t] * 16 + h * 8)
                            y = [(out_[(t * MT + mt) * 8 + i] * fsv[i] * f).to(fx.BFloat16) for i in range(8)]
                            g_st(bo, sbase + sid[mt] * CG + wave * CW + t * 16 + h * 8, vec(y, fx.BFloat16), 8,
                                 fx.BFloat16)
            agent = fx.rocdl.SyncScope.Agent
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
            gpu.barrier()
            M_tok = numel // TOPK
            if tid < BM:
                srow_t = g_ld(bsid, b * BM + tid, 1, fx.Int32)[0]
                tok = fx.Int32(-1)
                if srow_t < numel:
                    t_ = srow_t // TOPK
                    ptr = fx.inttoptr(
                        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                        fx.ptrtoint(fx.get_iter(ctr)) + fx.Int64(g * M_tok + t_) * 4,
                    )
                    old = fx.atomic_add(ptr, fx.Int32(1), syncscope=agent,
                                        ordering=fx.AtomicOrdering.AcqRel)
                    if old == TOPK - 1:
                        tok = t_
                lds_st(pflag, tid, vec([tok], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
            cin = (tid % (CG // 8)) * 8
            for r0 in range_constexpr(0, BM, RP):
                tk = lds_ld(pflag, fx.Int32(r0) + tid // (CG // 8), 1, fx.Int32)[0]
                if tk >= 0:
                    s8 = [fx.Float32(0.0)] * 8
                    for k in range_constexpr(TOPK):
                        if const_expr(SLOT8):
                            rk = tk * TOPK + k
                            qv = g_ld(bo, sbase + rk * (CG // 4) + cin // 4, 2, fx.Int32)
                            p = g_ld(bsc, ssbase + rk * NSR + cin // SLOT_SEG, 1, fx.Float32)[0]
                            v = slot8_values([qv[0], qv[1]], p)
                            s8 = [s8[i] + v[i] for i in range(8)]
                        else:
                            v = g_ld(bo, sbase + (tk * TOPK + k) * CG + cin, 8, fx.BFloat16)
                            s8 = [s8[i] + v[i].to(fx.Float32) for i in range(8)]
                    g_st(bout, tk * H + g * CG + cin,
                         vec([s_.to(fx.BFloat16) for s_ in s8], fx.BFloat16), 8, fx.BFloat16)

    @flyc.jit
    def launch(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor, s2: fx.Tensor,
               sorted_ids: fx.Tensor, expert_ids: fx.Tensor, num_post: fx.Tensor,
               topk_w: fx.Tensor, out_slots: fx.Tensor, slot_scale: fx.Tensor, ctr: fx.Tensor,
               out: fx.Tensor, numel: fx.Int32, g: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_down_lds(hq, hs, q2, d2, s2, sorted_ids, expert_ids, num_post, topk_w, out_slots,
                      slot_scale, ctr, out, numel, g).launch(grid=(grid,), block=(THREADS,),
                                                             stream=stream)

    return launch


# ------------------------------------------------- small-M kernels (no routing, 2 launches)


@functools.cache
def compile_gate_up_sk(H: int, I: int, TOPK: int, KS: int):
    """gate_up for few slot rows: workgroup (slot, K split ks) computes all 2I rows of w13 over
    H/KS of K for one slot row, quantizing its token's x itself (full-row amax, same rule as
    compile_quant).  Partial sums go to part [KS, numel, 2I] f32; the last of a slot's KS
    workgroups (arrival counter cnt[slot], reset by it) sums them in ks order and runs the
    SiLU-and-mul / FP8 epilogue -> hq, hs."""
    N = 2 * I
    NW = I // 32
    THREADS = NW * 32
    KSL = H // KS
    NKC = KSL // 64
    NB16 = N // 16
    QB = (H // 64) * 128
    NKCT = H // 64            # chunks of the whole K
    NXL = H // (THREADS * 8)   # 16-byte x loads per thread for the row amax
    assert KSL % 64 == 0 and H % (THREADS * 8) == 0 and I == THREADS and NKCT % 8 == 0

    @fx.struct
    class Storage:
        red: fx.Array[fx.Float32, NW]
        flag: fx.Array[fx.Int32, 1]

    @flyc.kernel
    def w4a8_gate_up_sk(x: fx.Tensor, ids: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor,
                        s13: fx.Tensor, part: fx.Tensor, cnt: fx.Tensor, hq: fx.Tensor,
                        hs: fx.Tensor, numel: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        bid = fx.block_idx.x
        slot, ks = bid // KS, bid % KS
        bx, bids, bq, bd, bs, bp, bhq, bhs = [buf(t) for t in (x, ids, q13, d13, s13, part, hq, hs)]
        storage = fx.SharedAllocator().allocate(Storage).peek()
        pred, pflag = storage.red.ptr, storage.flag.ptr
        e = g_ld(bids, slot, 1, fx.Int32)[0]
        tok = slot // TOPK
        nblk = [2 * wave, 2 * wave + 1, NB16 // 2 + 2 * wave, NB16 // 2 + 2 * wave + 1]
        # weights of the K split first (they do not depend on x)
        w = []
        for c in range_constexpr(NKC):
            kc = ks * NKC + c
            for t in range_constexpr(4):
                v = g_ld(bq, e * (NB16 * QB) + kc * (NB16 * 128) + (4 * wave + t) * 128 + h * 64 +
                         l16 * 4, 4, fx.Int32)
                w.append([v[i] for i in range(4)])
        dd = []
        for c in range_constexpr(NKC):
            kg = ks * NKC + c
            dd.append(([g_ld(bd, ((e * NB16 + nblk[t]) * (NKCT // 4) + h * (NKCT // 8) + kg // 8) * 16
                             + l16, 1, fx.Int32)[0] for t in range(4)], kg % 8))
        # token scale: amax of the full row
        am = fx.Float32(0.0)
        for j in range_constexpr(NXL):
            v = g_ld(bx, tok * H + (j * THREADS + tid) * 8, 8, fx.BFloat16)
            for i in range_constexpr(8):
                am = am.maximumf(abs(v[i].to(fx.Float32)))
        for off in (1, 2, 4, 8, 16):
            am = am.maximumf(am.shuffle_xor(off, 32))
        if lane == 0:
            lds_st(pred, wave, vec([am]), 1, fx.Float32)
        gpu.barrier()
        rm = fx.Float32(0.0)
        for w_ in range_constexpr(NW):
            rm = rm.maximumf(lds_ld(pred, fx.Int32(w_), 1, fx.Float32)[0])
        s = row_scale(rm)
        r = recip(s)
        acc = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(4)]
        for c in range_constexpr(NKC):
            kc = ks * NKC + c
            # B operand: token row 0 of the tile (lanes l16 == 0), 32 K per lane half
            xv = []
            for p in range_constexpr(4):
                v = g_ld(bx, tok * H + kc * 64 + h * 32 + p * 8, 8, fx.BFloat16)
                q = [div_exact(v[i].to(fx.Float32), s, r).to(fx.Float8E4M3FN) for i in range(8)]
                qw = vec(q, fx.Float8E4M3FN).bitcast(fx.Int32)
                xv.extend([(l16 == 0).select(qw[0], fx.Int32(0)), (l16 == 0).select(qw[1], fx.Int32(0))])
            luts = [lut(dd[c][0][t], dd[c][1]) for t in range(4)]
            for j in range_constexpr(4):
                a = [decode(w[c * 4 + t][j], *luts[t]) for t in range(4)]
                for t in range_constexpr(4):
                    acc[t] = wmma(a[t], [xv[2 * j], xv[2 * j + 1]], acc[t])
        # partial sums of token row 0 (lanes 0 and 16): rows nblk*16 + 8h + i
        if l16 == 0:
            for t in range_constexpr(4):
                base = (ks * numel + slot) * N + nblk[t] * 16 + h * 8
                g_st(bp, base, vec([acc[t][i] for i in range(4)]), 4, fx.Float32)
                g_st(bp, base + 4, vec([acc[t][i] for i in range(4, 8)]), 4, fx.Float32)
        agent = fx.rocdl.SyncScope.Agent
        fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
        gpu.barrier()
        if tid == 0:
            ptr = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                              fx.ptrtoint(fx.get_iter(cnt)) + fx.Int64(slot) * 4)
            old = fx.atomic_add(ptr, fx.Int32(1), syncscope=agent, ordering=fx.AtomicOrdering.AcqRel)
            last = (old == KS - 1).select(fx.Int32(1), fx.Int32(0))
            if old == KS - 1:
                fx.atomic_add(ptr, fx.Int32(-KS), syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)
            lds_st(pflag, fx.Int32(0), vec([last], fx.Int32), 1, fx.Int32)
        gpu.barrier()
        if lds_ld(pflag, fx.Int32(0), 1, fx.Int32)[0] == 1:
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
            # thread tid -> intermediate channel tid (gate row tid, up row I + tid)
            gs, us = fx.Float32(0.0), fx.Float32(0.0)
            for k_ in range_constexpr(KS):
                pv = (k_ * numel + slot) * N
                gs = gs + g_ld(bp, pv + tid, 1, fx.Float32)[0]
                us = us + g_ld(bp, pv + I + tid, 1, fx.Float32)[0]
            g = round_bf16(gs * g_ld(bs, e * N + tid, 1, fx.BFloat16)[0].to(fx.Float32) * s)
            u = round_bf16(us * g_ld(bs, e * N + I + tid, 1, fx.BFloat16)[0].to(fx.Float32) * s)
            hval = silu_mul(g, u)
            a2 = abs(hval)
            for off in (1, 2, 4, 8, 16):
                a2 = a2.maximumf(a2.shuffle_xor(off, 32))
            gpu.barrier()
            if lane == 0:
                lds_st(pred, wave, vec([a2]), 1, fx.Float32)
            gpu.barrier()
            hm = fx.Float32(0.0)
            for w_ in range_constexpr(NW):
                hm = hm.maximumf(lds_ld(pred, fx.Int32(w_), 1, fx.Float32)[0])
            scl = row_scale(hm)
            qb = div_exact(hval, scl, recip(scl)).to(fx.Float8E4M3FN)
            g_st(bhq, slot * I + tid, vec([qb], fx.Float8E4M3FN), 1, fx.Float8E4M3FN)
            if tid == 0:
                g_st(bhs, slot, vec([scl]), 1, fx.Float32)

    @flyc.jit
    def launch(x: fx.Tensor, ids: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor, s13: fx.Tensor,
               part: fx.Tensor, cnt: fx.Tensor, hq: fx.Tensor, hs: fx.Tensor, numel: fx.Int32,
               grid: fx.Int32, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_gate_up_sk(x, ids, q13, d13, s13, part, cnt, hq, hs, numel).launch(
            grid=(grid,), block=(THREADS,), stream=stream)

    return launch


@functools.cache
def compile_down_tok(H: int, I: int, TOPK: int, CWT: int):
    """down + top-k sum for few tokens: workgroup (token, CWT-column tile); wave k computes slot
    k of the token (its expert's W2 tile), slot rows rounded to bf16 and summed in slot order in
    LDS -> out [M, H]."""
    NW = TOPK
    TW = CWT // 16
    NKC = I // 64
    NB16 = H // 16
    QB = (I // 64) * 128
    IW = I // 4
    NT = H // CWT
    assert I % 256 == 0 and CWT <= NW * 32

    @fx.struct
    class Storage:
        red: fx.Array[fx.Float32, NW * CWT]

    @flyc.kernel
    def w4a8_down_tok(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor,
                      s2: fx.Tensor, ids: fx.Tensor, topk_w: fx.Tensor, out: fx.Tensor):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        bid = fx.block_idx.x
        t_, ct = bid // NT, bid % NT
        sid = t_ * TOPK + wave
        bhq, bhs, bq, bd, bs, bids, btw, bout = [buf(v) for v in (hq, hs, q2, d2, s2, ids, topk_w, out)]
        storage = fx.SharedAllocator().allocate(Storage).peek()
        pred = storage.red.ptr
        e = g_ld(bids, sid, 1, fx.Int32)[0]
        nblk = [ct * TW + t for t in range(TW)]
        w = []
        for kc in range_constexpr(NKC):
            for t in range_constexpr(TW):
                v = g_ld(bq, (e * NB16 + nblk[t]) * QB + kc * 128 + h * 64 + l16 * 4, 4, fx.Int32)
                w.append([v[i] for i in range(4)])
        dd = [delta_words(bd, e * NB16 + nblk[t], h, l16, NKC) for t in range(TW)]
        acc = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(TW)]
        for kc in range_constexpr(NKC):
            xv = []
            for p in range_constexpr(2):
                v = g_ld(bhq, sid * IW + kc * 16 + h * 8 + p * 4, 4, fx.Int32)
                xv.extend((l16 == 0).select(v[i], fx.Int32(0)) for i in range(4))
            luts = [lut(*dd[t](kc)) for t in range(TW)]
            for j in range_constexpr(4):
                for t in range_constexpr(TW):
                    acc[t] = wmma(decode(w[kc * TW + t][j], *luts[t]), [xv[2 * j], xv[2 * j + 1]], acc[t])
        if l16 == 0:
            f = g_ld(bhs, sid, 1, fx.Float32)[0] * g_ld(btw, sid, 1, fx.Float32)[0]
            for t in range_constexpr(TW):
                fsv = row_factors(bs, e * H + nblk[t] * 16 + h * 8)
                y = [round_bf16(acc[t][i] * fsv[i] * f) for i in range(8)]
                lds_st(pred, wave * CWT + t * 16 + h * 8, vec(y[:4]), 4, fx.Float32)
                lds_st(pred, wave * CWT + t * 16 + h * 8 + 4, vec(y[4:]), 4, fx.Float32)
        gpu.barrier()
        if tid < CWT:
            s_ = lds_ld(pred, tid, 1, fx.Float32)[0]
            for k in range_constexpr(1, TOPK):
                s_ = s_ + lds_ld(pred, fx.Int32(k * CWT) + tid, 1, fx.Float32)[0]
            g_st(bout, t_ * H + ct * CWT + tid, vec([s_.to(fx.BFloat16)], fx.BFloat16), 1, fx.BFloat16)

    @flyc.jit
    def launch(hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor, d2: fx.Tensor, s2: fx.Tensor,
               ids: fx.Tensor, topk_w: fx.Tensor, out: fx.Tensor, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_down_tok(hq, hs, q2, d2, s2, ids, topk_w, out).launch(
            grid=(grid,), block=(NW * 32,), stream=stream)

    return launch


@functools.cache
def compile_small_fused(H: int, I: int, TOPK: int, KS: int, CWT: int, TICKET: bool = False):
    """compile_gate_up_sk and compile_down_tok in one launch: workgroups [0, G1) are the split-K
    gate_up (G1 = numel * KS), the rest the token-major down.  A down workgroup issues its W2
    loads, then waits (thread 0 spins on done[token], which the last gate_up workgroup of each
    of the token's slots increments after writing hq/hs) before it reads hq.  Workgroups are
    dispatched in order, so every gate_up workgroup is resident or done before a down one spins.
    done/dcnt [2, Mmax] start at zero; the last down workgroup of a token resets both.
    TICKET: a workgroup's role comes from a ticket (atomic counter done[2 Mmax], reset by the
    workgroup that takes the last of the NWG tickets) instead of its block index, so a down
    workgroup only waits for gate_up work held by workgroups that are already running, whatever
    the dispatch order."""
    N = 2 * I
    NW = I // 32
    THREADS = NW * 32
    KSL = H // KS
    NKC = KSL // 64
    NB16 = N // 16
    QB = (H // 64) * 128
    NKCT = H // 64
    NXL = H // (THREADS * 8)
    TW = CWT // 16
    NKC2 = I // 64
    NB16_2 = H // 16
    QB2 = (I // 64) * 128
    IW = I // 4
    NT = H // CWT
    assert (KSL % 64 == 0 and H % (THREADS * 8) == 0 and I == THREADS and NW == TOPK
            and NKCT % 8 == 0)

    @fx.struct
    class Storage:
        red: fx.Array[fx.Float32, max(NW, TOPK * CWT)]
        flag: fx.Array[fx.Int32, 1]
        tkt: fx.Array[fx.Int32, 1]

    @flyc.kernel
    def w4a8_small(x: fx.Tensor, ids: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor, s13: fx.Tensor,
                   part: fx.Tensor, cnt: fx.Tensor, hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor,
                   d2: fx.Tensor, s2: fx.Tensor, topk_w: fx.Tensor, out: fx.Tensor,
                   done: fx.Tensor, numel: fx.Int32, G1: fx.Int32, Mmax: fx.Int32, NWG: fx.Int32):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        bx, bids, bq, bd, bs, bp, bhq, bhs = [buf(t) for t in (x, ids, q13, d13, s13, part, hq, hs)]
        bq2, bd2, bs2, btw, bout = [buf(t) for t in (q2, d2, s2, topk_w, out)]
        storage = fx.SharedAllocator().allocate(Storage).peek()
        pred, pflag = storage.red.ptr, storage.flag.ptr
        agent = fx.rocdl.SyncScope.Agent
        i32p = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
        if const_expr(TICKET):
            ptkt = storage.tkt.ptr
            if tid == 0:
                tp = fx.inttoptr(i32p, fx.ptrtoint(fx.get_iter(done)) + fx.Int64(2 * Mmax) * 4)
                tk_ = fx.atomic_add(tp, fx.Int32(1), syncscope=agent,
                                    ordering=fx.AtomicOrdering.Monotonic)
                if tk_ == NWG - 1:   # every ticket is taken: reset for the next call
                    fx.atomic_add(tp, -NWG, syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)
                lds_st(ptkt, 0, vec([tk_], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            # wave-uniform for LLVM: the role branches below hold barriers
            bid = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type,
                                                  lds_ld(ptkt, 0, 1, fx.Int32)[0]))
        else:
            bid = fx.block_idx.x
        if bid < G1:
            slot, ks = bid // KS, bid % KS
            e = g_ld(bids, slot, 1, fx.Int32)[0]
            tok = slot // TOPK
            nblk = [2 * wave, 2 * wave + 1, NB16 // 2 + 2 * wave, NB16 // 2 + 2 * wave + 1]
            w = []
            for c in range_constexpr(NKC):
                kc = ks * NKC + c
                for t in range_constexpr(4):
                    v = g_ld(bq, e * (NB16 * QB) + kc * (NB16 * 128) + (4 * wave + t) * 128 + h * 64 +
                             l16 * 4, 4, fx.Int32)
                    w.append([v[i] for i in range(4)])
            dd = []
            for c in range_constexpr(NKC):
                kg = ks * NKC + c
                dd.append(([g_ld(bd, ((e * NB16 + nblk[t]) * (NKCT // 4) + h * (NKCT // 8) + kg // 8)
                                 * 16 + l16, 1, fx.Int32)[0] for t in range(4)], kg % 8))
            am = fx.Float32(0.0)
            for j in range_constexpr(NXL):
                v = g_ld(bx, tok * H + (j * THREADS + tid) * 8, 8, fx.BFloat16)
                for i in range_constexpr(8):
                    am = am.maximumf(abs(v[i].to(fx.Float32)))
            for off in (1, 2, 4, 8, 16):
                am = am.maximumf(am.shuffle_xor(off, 32))
            if lane == 0:
                lds_st(pred, wave, vec([am]), 1, fx.Float32)
            gpu.barrier()
            rm = fx.Float32(0.0)
            for w_ in range_constexpr(NW):
                rm = rm.maximumf(lds_ld(pred, fx.Int32(w_), 1, fx.Float32)[0])
            s = row_scale(rm)
            r = recip(s)
            acc = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(4)]
            for c in range_constexpr(NKC):
                kc = ks * NKC + c
                xv = []
                for p in range_constexpr(4):
                    v = g_ld(bx, tok * H + kc * 64 + h * 32 + p * 8, 8, fx.BFloat16)
                    q = [div_exact(v[i].to(fx.Float32), s, r).to(fx.Float8E4M3FN) for i in range(8)]
                    qw = vec(q, fx.Float8E4M3FN).bitcast(fx.Int32)
                    xv.extend([(l16 == 0).select(qw[0], fx.Int32(0)), (l16 == 0).select(qw[1], fx.Int32(0))])
                luts = [lut(dd[c][0][t], dd[c][1]) for t in range(4)]
                for j in range_constexpr(4):
                    a = [decode(w[c * 4 + t][j], *luts[t]) for t in range(4)]
                    for t in range_constexpr(4):
                        acc[t] = wmma(a[t], [xv[2 * j], xv[2 * j + 1]], acc[t])
            if l16 == 0:
                for t in range_constexpr(4):
                    base = (ks * numel + slot) * N + nblk[t] * 16 + h * 8
                    g_st(bp, base, vec([acc[t][i] for i in range(4)]), 4, fx.Float32)
                    g_st(bp, base + 4, vec([acc[t][i] for i in range(4, 8)]), 4, fx.Float32)
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
            gpu.barrier()
            if tid == 0:
                ptr = fx.inttoptr(i32p, fx.ptrtoint(fx.get_iter(cnt)) + fx.Int64(slot) * 4)
                old = fx.atomic_add(ptr, fx.Int32(1), syncscope=agent, ordering=fx.AtomicOrdering.AcqRel)
                last = (old == KS - 1).select(fx.Int32(1), fx.Int32(0))
                if old == KS - 1:
                    fx.atomic_add(ptr, fx.Int32(-KS), syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)
                lds_st(pflag, fx.Int32(0), vec([last], fx.Int32), 1, fx.Int32)
            gpu.barrier()
            if lds_ld(pflag, fx.Int32(0), 1, fx.Int32)[0] == 1:
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
                gs, us = fx.Float32(0.0), fx.Float32(0.0)
                for k_ in range_constexpr(KS):
                    pv = (k_ * numel + slot) * N
                    gs = gs + g_ld(bp, pv + tid, 1, fx.Float32)[0]
                    us = us + g_ld(bp, pv + I + tid, 1, fx.Float32)[0]
                g = round_bf16(gs * g_ld(bs, e * N + tid, 1, fx.BFloat16)[0].to(fx.Float32) * s)
                u = round_bf16(us * g_ld(bs, e * N + I + tid, 1, fx.BFloat16)[0].to(fx.Float32) * s)
                hval = silu_mul(g, u)
                a2 = abs(hval)
                for off in (1, 2, 4, 8, 16):
                    a2 = a2.maximumf(a2.shuffle_xor(off, 32))
                gpu.barrier()
                if lane == 0:
                    lds_st(pred, wave, vec([a2]), 1, fx.Float32)
                gpu.barrier()
                hm = fx.Float32(0.0)
                for w_ in range_constexpr(NW):
                    hm = hm.maximumf(lds_ld(pred, fx.Int32(w_), 1, fx.Float32)[0])
                scl = row_scale(hm)
                qb = div_exact(hval, scl, recip(scl)).to(fx.Float8E4M3FN)
                g_st(bhq, slot * I + tid, vec([qb], fx.Float8E4M3FN), 1, fx.Float8E4M3FN)
                if tid == 0:
                    g_st(bhs, slot, vec([scl]), 1, fx.Float32)
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
                gpu.barrier()
                if tid == 0:
                    dptr = fx.inttoptr(i32p, fx.ptrtoint(fx.get_iter(done)) + fx.Int64(tok) * 4)
                    fx.atomic_add(dptr, fx.Int32(1), syncscope=agent, ordering=fx.AtomicOrdering.Release)
        else:
            b2 = bid - G1
            t_, ct = b2 // NT, b2 % NT
            sid = t_ * TOPK + wave
            e = g_ld(bids, sid, 1, fx.Int32)[0]
            nblk = [ct * TW + t for t in range(TW)]
            w = []
            for kc in range_constexpr(NKC2):
                for t in range_constexpr(TW):
                    v = g_ld(bq2, (e * NB16_2 + nblk[t]) * QB2 + kc * 128 + h * 64 + l16 * 4, 4, fx.Int32)
                    w.append([v[i] for i in range(4)])
            dd = [delta_words(bd2, e * NB16_2 + nblk[t], h, l16, NKC2) for t in range(TW)]
            tw_ = g_ld(btw, sid, 1, fx.Float32)[0]
            fsv = [row_factors(bs2, e * H + nblk[t] * 16 + h * 8) for t in range(TW)]
            dptr = fx.inttoptr(i32p, fx.ptrtoint(fx.get_iter(done)) + fx.Int64(t_) * 4)
            if tid == 0:
                v = fx.atomic_add(dptr, fx.Int32(0), syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
                while v < TOPK:
                    fx.rocdl.s_sleep(1)
                    v = fx.atomic_add(dptr, fx.Int32(0), syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
            gpu.barrier()
            fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
            acc = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(TW)]
            for kc in range_constexpr(NKC2):
                xv = []
                for p in range_constexpr(2):
                    v = g_ld(bhq, sid * I + kc * 64 + h * 32 + p * 16, 16, fx.Float8E4M3FN)
                    vw = fx.Vector(v).bitcast(fx.Int32)
                    xv.extend((l16 == 0).select(vw[i], fx.Int32(0)) for i in range(4))
                luts = [lut(*dd[t](kc)) for t in range(TW)]
                for j in range_constexpr(4):
                    for t in range_constexpr(TW):
                        acc[t] = wmma(decode(w[kc * TW + t][j], *luts[t]), [xv[2 * j], xv[2 * j + 1]], acc[t])
            if l16 == 0:
                f = g_ld(bhs, sid, 1, fx.Float32)[0] * tw_
                for t in range_constexpr(TW):
                    y = [round_bf16(acc[t][i] * fsv[t][i] * f) for i in range(8)]
                    lds_st(pred, wave * CWT + t * 16 + h * 8, vec(y[:4]), 4, fx.Float32)
                    lds_st(pred, wave * CWT + t * 16 + h * 8 + 4, vec(y[4:]), 4, fx.Float32)
            gpu.barrier()
            if tid < CWT:
                s_ = lds_ld(pred, tid, 1, fx.Float32)[0]
                for k in range_constexpr(1, TOPK):
                    s_ = s_ + lds_ld(pred, fx.Int32(k * CWT) + tid, 1, fx.Float32)[0]
                g_st(bout, t_ * H + ct * CWT + tid, vec([s_.to(fx.BFloat16)], fx.BFloat16), 1, fx.BFloat16)
            if tid == 0:
                cptr = fx.inttoptr(i32p, fx.ptrtoint(fx.get_iter(done)) + fx.Int64(Mmax + t_) * 4)
                old = fx.atomic_add(cptr, fx.Int32(1), syncscope=agent, ordering=fx.AtomicOrdering.AcqRel)
                if old == NT - 1:
                    fx.atomic_add(dptr, fx.Int32(-TOPK), syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)
                    fx.atomic_add(cptr, fx.Int32(-NT), syncscope=agent, ordering=fx.AtomicOrdering.Monotonic)

    @flyc.jit
    def launch(x: fx.Tensor, ids: fx.Tensor, q13: fx.Tensor, d13: fx.Tensor, s13: fx.Tensor,
               part: fx.Tensor, cnt: fx.Tensor, hq: fx.Tensor, hs: fx.Tensor, q2: fx.Tensor,
               d2: fx.Tensor, s2: fx.Tensor, topk_w: fx.Tensor, out: fx.Tensor, done: fx.Tensor,
               numel: fx.Int32, G1: fx.Int32, Mmax: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        w4a8_small(x, ids, q13, d13, s13, part, cnt, hq, hs, q2, d2, s2, topk_w, out, done,
                   numel, G1, Mmax, grid).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch


# ------------------------------------------------------------------------------- host


class W4A8MoE:
    """Prepared weights + launches.  w13: codes [E, 2I, H/2], scales [E, 2I, H/32];
    w2: codes [E, H, I/2], scales [E, H, I/32] (checkpoint MXFP4 layout).
    slot_fp8: the down kernels store their slot rows as FP8 with one power-of-two scale per 64
    columns instead of BF16 (half the slot traffic; the top-k sum then no longer has vLLM's
    moe_sum numerics).  Applies above 128 slot rows (16 tokens at top-k 8); the small-M
    kernels sum in LDS.
    ticket: the fused small-M kernel (up to 16 tokens) assigns roles by ticket and no longer
    relies on in-order workgroup dispatch (compile_small_fused; 0.2-1.4 us slower)."""

    def __init__(self, w13, w13_scale, w2, w2_scale, top_k: int, slot_fp8: bool = False,
                 ticket: bool = False):
        self.E, N, H2 = w13.shape
        self.H, self.I, self.top_k = H2 * 2, N // 2, top_k
        self.slot_fp8, self.ticket = slot_fp8, ticket
        self.w13 = prepare_weight(w13, w13_scale, gate_up_order=True)
        self.w2 = prepare_weight(w2, w2_scale)
        self.MMAX_SMALL = 32
        self._ctrs = {}
        # the routing sort's KS workgroups wait for each other, so all must be resident at once:
        # at most two per multiprocessor (a WGP on RDNA, with room for two 256-thread
        # workgroups at any VGPR count: one per CU in CU mode).  Larger KS: vLLM's sort
        self.sort_wg_max = min(SORT_WG_MAX, 2 * torch.cuda.get_device_properties(
            w13.device).multi_processor_count)

    def _counters(self, stream, dev):
        """The self-resetting counters of calls on `stream`: split-K arrivals (cnt), the fused
        small-M kernel's per-token flags and ticket (done), and the routing sort's workspace
        (sws).  Calls on one stream run in order and leave them at zero; calls on different
        streams get their own, so concurrent calls cannot mix their counts.  A CUDA graph keeps
        the counters of the stream it was captured on, so graphs captured on one stream must not
        be replayed concurrently."""
        st = self._ctrs.get(stream.cuda_stream)
        if st is None:
            st = self._ctrs[stream.cuda_stream] = dict(
                cnt=torch.zeros(256, dtype=torch.int32, device=dev),
                done=torch.zeros(2 * self.MMAX_SMALL + 32, dtype=torch.int32, device=dev),
                sws=torch.zeros(32 * self.E + 64, dtype=torch.int32, device=dev))
        return st

    @staticmethod
    def config(M, top_k, slot_fp8=False):
        """Kernel choices by token count: routing, row block, down columns per workgroup and
        whether the down kernel runs one launch per column group.  w13cm / w2cm: cache policy
        of the weight code loads (MALL_NT from 2048 tokens: 1-3% faster there; smaller M: no
        gain or slower with 16 weight sets).  slot8: FP8 slot rows (W4A8MoE(slot_fp8=True))."""
        rows = M * top_k
        if rows <= 64:
            return dict(small=True, KS=16, CWT=16, fused=True)
        if rows <= 128:
            return dict(small=True, KS=4, CWT=32, fused=True)
        if rows <= 4096:
            c = dict(W4A8MoE.SORTED_SMALL)
        elif rows <= 8192:
            c = dict(direct=False, BM=32, CW=64, per_launch=False, lds=False)
            if slot_fp8:   # half-size slot halves make the LDS down + dbuf pay off (-4% at 1024)
                c.update(per_launch=True, ldsd=True, CWD=64, dbuf=True)
        elif rows <= 16384:
            # two [rows, 512] slot buffers fit the cache (2 x 16.8 MB in BF16 at 2048 tokens)
            c = dict(direct=False, BM=32, CW=64, per_launch=True, lds=False, ldsd=True, CWD=64,
                     dbuf=True, w13cm=MALL_NT, w2cm=MALL_NT)
        else:
            # two [rows, 256] slot buffers fit the cache: 2 x 16.8 MB at 4096 tokens in BF16,
            # 2 x 17.8 MB at 8192 tokens in FP8
            c = dict(direct=False, BM=64, CW=64, per_launch=True, lds=True, BMD=64, CWD=32,
                     dbuf=rows <= (65536 if slot_fp8 else 32768), w13cm=MALL_NT, w2cm=MALL_NT)
        c["slot8"] = slot_fp8
        return c

    # the sorted path's config up to 4096 slot rows
    SORTED_SMALL = dict(direct=False, BM=16, CW=64, per_launch=False, lds=False)

    @staticmethod
    def fit(c, H, I, top_k, slot_fp8=False):
        """A config() entry for a layer's shapes.  The small-M kernels need H a multiple of 8 I
        (2048 at I = 256), the fused one also top-k = I / 32 (one wave per slot); other shapes
        take the unfused small-M kernels, or the sorted path."""
        if c.get("small") and H % (8 * I):
            return dict(W4A8MoE.SORTED_SMALL, slot8=slot_fp8)
        if c.get("fused") and top_k != I // 32:
            return dict(c, fused=False)
        return c

    @staticmethod
    def path_name(M, top_k, slot_fp8=False, H=2048, I=256):
        c = W4A8MoE.fit(W4A8MoE.config(M, top_k, slot_fp8), H, I, top_k, slot_fp8)
        if c.get("small"):
            return f"small-ks{c['KS']}-cwt{c['CWT']}" + ("-fused" if c.get("fused") else "")
        return (("direct" if c["direct"] else f"sorted-bm{c['BM']}") + f"-cw{c['CW']}"
                + (f"-d{c.get('BMD', c['BM'])}x{8 * c.get('CWD', c['CW'])}")
                + ("-perlaunch" if c["per_launch"] else "") + ("-lds" if c["lds"] else "")
                + ("-ldsd" if c.get("ldsd", c["lds"]) else "") + ("-dbuf" if c.get("dbuf") else "")
                + ("-wnt" if c.get("w2cm") else "") + ("-s8" if c.get("slot8") else ""))

    @staticmethod
    def _slot_buffers(shape, slot8, dev):
        """The down kernels' slot rows: (tensor, kernel argument, scales).  BF16, or FP8 bytes
        passed as int32 words with fp32 scales per 64 columns (BF16: a 1-element dummy)."""
        if not slot8:
            s = torch.empty(shape, dtype=torch.bfloat16, device=dev)
            return s, s.view(-1), torch.empty((1,), dtype=torch.float32, device=dev)
        s = torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev)
        sc = torch.empty(shape[:-1] + (shape[-1] // SLOT_SEG,), dtype=torch.float32, device=dev)
        return s, s.view(torch.int32).view(-1), sc

    def _small(self, x, topk_weights, topk_ids, out, cfg):
        M, H = x.shape
        TOPK, I = self.top_k, self.I
        numel = M * TOPK
        dev = x.device
        stream = torch.cuda.current_stream(dev)
        KS, CWT = cfg["KS"], cfg["CWT"]
        part = torch.empty((KS * numel * 2 * I,), dtype=torch.float32, device=dev)
        hq = torch.empty((numel, I), dtype=torch.float8_e4m3fn, device=dev)
        hs = torch.empty((numel,), dtype=torch.float32, device=dev)
        ids = topk_ids.view(-1)
        w13, w2 = self.w13, self.w2
        if out is None:
            out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        tw = topk_weights.float().contiguous().view(-1)
        ctrs = self._counters(stream, dev)
        assert numel <= ctrs["cnt"].numel(), "too many slot rows for the small-M kernels"
        if cfg.get("fused"):
            assert M <= self.MMAX_SMALL
            G1 = numel * KS
            run(compile_small_fused(H, I, TOPK, KS, CWT, cfg.get("ticket", self.ticket)), x.view(-1),
                ids, w13["q"], w13["d"], w13["s"].view(-1), part, ctrs["cnt"], hq.view(-1), hs,
                w2["q"], w2["d"], w2["s"].view(-1), tw, out.view(-1), ctrs["done"], numel, G1,
                self.MMAX_SMALL, G1 + M * (H // CWT), stream)
            self.last = dict(hq=hq, hs=hs)
            return out
        run(compile_gate_up_sk(H, I, TOPK, KS), x.view(-1), ids, w13["q"], w13["d"],
            w13["s"].view(-1), part, ctrs["cnt"], hq.view(-1), hs, numel, numel * KS, stream)
        run(compile_down_tok(H, I, TOPK, CWT), hq.view(torch.int32).view(-1), hs, w2["q"],
            w2["d"], w2["s"].view(-1), ids, tw, out.view(-1), M * (H // CWT), stream)
        self.last = dict(hq=hq, hs=hs)
        return out

    def __call__(self, x, topk_weights, topk_ids, out=None):
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        M, H = x.shape
        TOPK, I, E = self.top_k, self.I, self.E
        numel = M * TOPK
        cfg = self.fit(self.config(M, TOPK, self.slot_fp8), H, I, TOPK, self.slot_fp8)
        if cfg.get("small"):
            return self._small(x, topk_weights, topk_ids, out, cfg)
        slot8 = cfg.get("slot8", False)
        # down may use its own row block (BMD), columns per wave (CWD) and kernel (ldsd)
        BMD, CWD = cfg.get("BMD", cfg["BM"]), cfg.get("CWD", cfg["CW"])
        ldsd = cfg.get("ldsd", cfg["lds"])
        CG = 8 * CWD
        NG = H // CG
        dev = x.device
        stream = torch.cuda.current_stream(dev)
        direct, BM = cfg["direct"], cfg["BM"]
        xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.empty((M,), dtype=torch.float32, device=dev)
        ctr = torch.empty((NG * M,), dtype=torch.int32, device=dev)
        ids = topk_ids.view(-1)
        assert ids.dtype == torch.int32
        KS = (numel + SORT_SLOTS - 1) // SORT_SLOTS
        if not direct and BMD == BM and KS <= self.sort_wg_max:
            # the routing sort runs in the quant launch (its first KS workgroups), in the
            # layout of vLLM's moe_align_block_size
            npad = numel + E * (BM - 1)
            if numel < E:
                npad = min(numel * BM, npad)
            sorted_ids = torch.empty((npad,), dtype=torch.int32, device=dev)
            expert_ids = torch.empty(((npad + BM - 1) // BM,), dtype=torch.int32, device=dev)
            num_post = torch.empty((1,), dtype=torch.int32, device=dev)
            run(compile_quant(H, NG, E, BM), x.view(-1), xq.view(-1), xs, ctr, M, ids,
                sorted_ids, expert_ids, num_post, self._counters(stream, dev)["sws"], numel, KS,
                KS + (M + 7) // 8, stream)
            aligned = [(sorted_ids, expert_ids, num_post)]
        else:
            if not direct:
                aligned = [moe_align_block_size(topk_ids, bm, E) for bm in dict.fromkeys((BM, BMD))]
            run(compile_quant(H, NG, E, BM), x.view(-1), xq.view(-1), xs, ctr, M, ids, ctr, ctr,
                ctr, ctr, numel, 0, (M + 7) // 8, stream)
        if direct:
            sorted_ids = topk_ids.view(-1)  # unused
            expert_ids = topk_ids.view(-1).to(torch.int32)
            num_post = expert_ids  # unused
            blocks = numel
        else:
            sorted_ids, expert_ids, num_post = aligned[0]
            blocks = expert_ids.numel()
        sort = None if direct else dict(sorted_ids=sorted_ids, expert_ids=expert_ids,
                                        num_post=num_post, BM=BM)
        hq = torch.empty((numel, I), dtype=torch.float8_e4m3fn, device=dev)
        hs = torch.empty((numel,), dtype=torch.float32, device=dev)
        w13, w2 = self.w13, self.w2
        gate_up = (compile_gate_up_lds(H, I, BM, cfg["CW"], TOPK, cfg.get("w13cm", 0)) if cfg["lds"]
                   else compile_gate_up(H, I, BM, TOPK, direct, cfg.get("w13cm", 0)))
        run(gate_up, xq.view(torch.int32).view(-1), xs, w13["q"],
            w13["d"], w13["s"].view(-1), sorted_ids, expert_ids, num_post,
            hq.view(torch.int32).view(-1), hs, numel, blocks, stream)
        if out is None:
            out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        tw = topk_weights.float().contiguous().view(-1)
        if BMD != BM:
            sorted_ids, expert_ids, num_post = aligned[1]
            blocks = expert_ids.numel()
        if ldsd:
            dbuf = cfg.get("dbuf", False)
            down = compile_down_lds(H, I, BMD, CWD, TOPK, dbuf, cfg.get("w2cm", 0), slot8)
            slots, sarg, sscale = self._slot_buffers((2 if dbuf else 1, numel, CG), slot8, dev)
            if dbuf:
                # launch g on stream g % 2 into slot half g % 2: two launches run at once and
                # fill each other's tails
                if getattr(self, "side2", None) is None:
                    self.side2 = torch.cuda.Stream(device=dev)
                self.side2.wait_stream(stream)
            for g in range(NG):
                st = self.side2 if dbuf and g % 2 else stream
                with torch.cuda.stream(st):
                    run(down, hq.view(torch.int32).view(-1), hs, w2["q"], w2["d"], w2["s"].view(-1),
                        sorted_ids, expert_ids, num_post, tw, sarg, sscale, ctr, out.view(-1),
                        numel, g, blocks, st)
            if dbuf:
                stream.wait_stream(self.side2)
                for t in (hq, hs, tw, slots, sscale, ctr, out, sorted_ids, expert_ids, num_post):
                    t.record_stream(self.side2)
            self.last = dict(xq=xq, xs=xs, hq=hq, hs=hs, slots=slots, slot_scale=sscale,
                             slot8=slot8, sort=sort)
            return out
        down = compile_down(H, I, BMD, TOPK, direct, CWD, cfg["per_launch"], cfg.get("w2cm", 0),
                            slot8)
        if cfg["per_launch"]:
            slots, sarg, sscale = self._slot_buffers((numel, CG), slot8, dev)
            for g in range(NG):
                run(down, hq.view(torch.int32).view(-1), hs, w2["q"], w2["d"], w2["s"].view(-1),
                    sorted_ids, expert_ids, num_post, tw, sarg, sscale, ctr, out.view(-1),
                    numel, blocks, g, blocks, stream)
        else:
            slots, sarg, sscale = self._slot_buffers((numel, H), slot8, dev)
            run(down, hq.view(torch.int32).view(-1), hs, w2["q"], w2["d"], w2["s"].view(-1),
                sorted_ids, expert_ids, num_post, tw, sarg, sscale, ctr, out.view(-1), numel,
                blocks, 0, blocks * NG, stream)
        self.last = dict(xq=xq, xs=xs, hq=hq, hs=hs, slots=slots, slot_scale=sscale, slot8=slot8,
                         sort=sort)
        return out


# ------------------------------------------------------------------------ emulation


def quant_rows(v):
    """Per-row FP8 quant as the kernels do it: scale = amax / 448 (1 if 0), q = RNE(v / s)."""
    amax = v.abs().amax(-1, keepdim=True)
    # tensor / tensor: torch turns a division by a Python scalar into a reciprocal multiply
    s = torch.where(amax == 0, torch.ones_like(amax), amax / torch.full_like(amax, FP8_MAX))
    return (v / s).to(torch.float8_e4m3fn).float(), s.squeeze(-1)


def slot8_round(v):
    """FP8 slot rows as the down kernels store and read them (slot_fp8): per 64 columns a
    power-of-two scale p, the smallest with amax / p <= 448 and at least 2^-126; values
    RNE(v / p) in FP8 E4M3, times p."""
    seg = v.unflatten(-1, (-1, SLOT_SEG))
    ab = seg.abs().amax(-1).contiguous().view(torch.int32)
    pe = (ab & 0x7F800000) - (8 << 23) + ((ab & 0x7FFFFF) > 0x600000).int() * (1 << 23)
    pe = pe.clamp(min=1 << 23)
    p = pe.view(torch.float32)
    inv = (0x7F000000 - pe).view(torch.float32)
    q = (seg * inv[..., None]).to(torch.float8_e4m3fn).float()
    return (q * p[..., None]).flatten(-2)


def emulate(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, slot_fp8=False):
    """Torch emulation of the kernels' numerics (fp32 sums in a different order).  slot_fp8:
    the slot rows go through slot8_round (what W4A8MoE(slot_fp8=True) does above 128 slot rows)."""
    M, H = x.shape
    TOPK = topk_ids.shape[1]
    W13 = dequant_prepared(w13, w13_scale)     # decoded * s, flushed groups 0
    W2 = dequant_prepared(w2, w2_scale)
    I = W13.shape[1] // 2
    xq, xs = quant_rows(x.float())
    slots = torch.zeros((M, TOPK, H), device=x.device)
    for e in topk_ids.unique().tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        gu = (xq[tok] @ W13[e].T) * xs[tok, None]
        g = gu[:, :I].to(torch.bfloat16).float()
        u = gu[:, I:].to(torch.bfloat16).float()
        hh = (torch.nn.functional.silu(g).to(torch.bfloat16).float() * u).to(torch.bfloat16).float()
        hq, hsc = quant_rows(hh)
        y = (hq @ W2[e].T) * (hsc * topk_weights[tok, slot].float())[:, None]
        slots[tok, slot] = y.to(torch.bfloat16).float()
    if slot_fp8:
        slots = slot8_round(slots)
    out = slots[:, 0].clone()
    for k in range(1, TOPK):  # fp32 sum in slot order, as the kernel (and vLLM moe_sum) does
        out += slots[:, k]
    return out.to(torch.bfloat16)
