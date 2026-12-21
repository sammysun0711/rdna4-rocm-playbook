#!/usr/bin/env python3
"""Custom FlyDSL Hybrid B-Preshuffle FP8 (E4M3FN) -> BF16 GEMM for AMD RX 9070 XT (gfx1201).

Direct FlyDSL port of ``scripts/fp8-gemm/fp8_gemm_gfx1201.hip``:
  Computes: C[M, N] (bf16, row-major) = (A[M, K] * scale_a[M, 1]) @ (B[N, K] * scale_b[N, 1])^T
            with FP32 WMMA accumulation (v_wmma_f32_16x16x16_fp8_fp8).

Architecture Highlights:
  - A[M, K] (standard row-major FP8) double-buffered in LDS with PAD=2 uint2 stride padding.
  - B[N, K] (offline preshuffled once to B_shuf[N/64, K/32, 4, 32, 16B]) streamed directly
    from GMEM/L2 -> VGPR via 128-bit buffer_load_b128 (zero LDS for B).
  - 2-stage unrolled K-loop with peeled prologue/epilogue, LDS-only barrier
    (gpu.barrier(address_spaces=[lds])), and per-k32-pair sched_barrier(0).
  - Fused per-token scale_a[M] * per-channel scale_b[N] -> BF16 epilogue.

Requirements:
  - ROCm 10.x + PyTorch + flydsl >= 0.5.5 (pip install flydsl==0.5.5)

Usage:
  HIP_VISIBLE_DEVICES=0 python3 flydsl_fp8_gemm_gfx1201.py --rotating 512 --cold_iters 80 --min_slots 2 --smi
  HIP_VISIBLE_DEVICES=0 python3 flydsl_fp8_gemm_gfx1201.py --const_data --rotating 512 --cold_iters 80 --min_slots 2 --smi
  HIP_VISIBLE_DEVICES=0 python3 flydsl_fp8_gemm_gfx1201.py --shapes 8192x1024x2048 --cold_iters 400 --iters 2000
"""
import argparse
import functools
import re
import statistics
import subprocess
import sys
import threading
import time
from importlib.metadata import PackageNotFoundError, version

import torch


def _check_flydsl_version() -> str:
    try:
        ver = version("flydsl")
    except PackageNotFoundError:
        ver = "unknown"
    parts = [int(x) for x in re.findall(r"\d+", ver)[:3]]
    if parts and tuple(parts) < (0, 5, 5):
        raise SystemExit(
            f"flydsl >= 0.5.5 is required for gfx1201 FP8 WMMA lowering (found {ver}). "
            "Install via: pip install flydsl==0.5.5"
        )
    return ver


FLYDSL_VER = _check_flydsl_version()

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr import gpu, range_constexpr  # noqa: E402
from flydsl.expr.typing import const_expr  # noqa: E402


def _ld(ptr, off, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    fx.copy(fx.make_copy_atom(atom, dt), view, frag)
    return frag.load()


def _st(ptr, off, v, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    frag.store(v)
    fx.copy(fx.make_copy_atom(atom, dt), frag, view)


def g_ld(it, off, n, dt):
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def g_st(it, off, v, n, dt):
    _st(it, off, v, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def lds_ld(ptr, off, n, dt):
    return _ld(ptr, off, n, dt, fx.UniversalCopy(n * dt.width))


def lds_st(ptr, off, v, n, dt):
    _st(ptr, off, v, n, dt, fx.UniversalCopy(n * dt.width))


def lds_barrier():
    gpu.barrier(address_spaces=gpu.ir.ArrayAttr.get([gpu.lds_space()]))


def vec(values, dt=fx.Float32):
    return fx.Vector.from_elements(list(values), dtype=dt)


def buf(t):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(t))


def wmma(a, b, c):
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    cf = fx.make_rmem_tensor(8, fx.Float32)
    cf.store(fx.Vector(c))
    af = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    af.store(vec(a, fx.Int32).bitcast(fx.Float8E4M3FN))
    bf = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    bf.store(vec(b, fx.Int32).bitcast(fx.Float8E4M3FN))
    fx.gemm(atom, cf, af, bf, cf)
    return fx.Vector(cf.load())


def preshuffle_b_n64k32(B_u8: torch.Tensor) -> torch.Tensor:
    """Offline preshuffle matching preshuffle_b_n64k32_kernel in fp8_gemm_gfx1201.hip:
    B[N, K] (uint8 / fp8) -> B_shuf[N/64, K/32, 4, 32, 4] int32 (16B per lane)."""
    N, K = B_u8.shape
    assert N % 64 == 0 and K % 32 == 0, f"B shape ({N}, {K}) must be divisible by (64, 32)"
    b32 = B_u8.view(torch.int32).view(N // 64, 4, 16, K // 32, 2, 2, 2)
    return b32.permute(0, 3, 1, 5, 2, 4, 6).contiguous().view(-1)


@functools.cache
def compile_fp8_gemm(BM: int = 128, BN: int = 256, BK: int = 128,
                     WM: int = 2, WN: int = 4, GROUP_SIZE: int = 8,
                     SWIZZLE_N: bool = True, PAD: int = 2):
    assert BK in (64, 128), "BK must be 64 or 128"
    NUM_WAVES = WM * WN
    THREADS = NUM_WAVES * 32
    TM = BM // (WM * 16)
    TN = BN // (WN * 16)
    assert TN == 4, "B_shuf n64k32 layout requires TN == 4"
    K_CHUNKS = BK // 8          # 8B chunks (each = 2 int32)
    K_PAIRS = BK // 32          # 32-K pairs (each = 4 uint4 B loads = 2 WMMA k16 steps)
    K_VEC = BK // 16            # 16B vectors per row of A tile
    A_LOADS = (BM * BK) // (16 * THREADS)
    STRIDE_A = (BM + PAD) * 2   # in int32 (each uint2 = 2 int32)
    STAGE_DW = K_CHUNKS * STRIDE_A

    @fx.struct
    class Storage:
        smem_A: fx.Array[fx.Int32, 2 * STAGE_DW]

    @flyc.kernel
    def fp8_gemm_kernel(A: fx.Tensor, B_shuf: fx.Tensor,
                        scale_a: fx.Tensor, scale_b: fx.Tensor, C: fx.Tensor,
                        M: fx.Int32, N: fx.Int32, K: fx.Int32):
        bA, bB, bSa, bSb, bC = [buf(t) for t in (A, B_shuf, scale_a, scale_b, C)]
        num_tiles_m = M // BM
        num_tiles_n = N // BN
        pid = fx.block_idx.x
        if const_expr(SWIZZLE_N):
            num_pid_in_group = GROUP_SIZE * num_tiles_m
            group_id = pid // num_pid_in_group
            first_pid_n = group_id * GROUP_SIZE
            rem_n = num_tiles_n - first_pid_n
            group_size_n = (rem_n < GROUP_SIZE).select(rem_n, fx.Int32(GROUP_SIZE))
            pid_in_grp = pid % num_pid_in_group
            tile_n = first_pid_n + (pid_in_grp % group_size_n)
            tile_m = pid_in_grp // group_size_n
        else:
            num_pid_in_group = GROUP_SIZE * num_tiles_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE
            rem_m = num_tiles_m - first_pid_m
            group_size_m = (rem_m < GROUP_SIZE).select(rem_m, fx.Int32(GROUP_SIZE))
            pid_in_grp = pid % num_pid_in_group
            tile_m = first_pid_m + (pid_in_grp % group_size_m)
            tile_n = pid_in_grp // group_size_m

        tid = fx.thread_idx.x
        wave_id = tid // 32
        lane_id = tid % 32
        wave_m = wave_id // WN
        wave_n = wave_id % WN
        lane_idx16 = lane_id % 16
        lane_half = lane_id // 16

        storage = fx.SharedAllocator().allocate(Storage).peek()
        pA = storage.smem_A.ptr

        K_dw = K // 4
        A_tile_dw = (tile_m * BM) * K_dw
        a_off, a_row, a_kv = [], [], []
        for i in range_constexpr(A_LOADS):
            idx = tid + i * THREADS
            r = idx // K_VEC
            kv = idx % K_VEC
            a_row.append(r)
            a_kv.append(kv)
            a_off.append(A_tile_dw + r * K_dw + kv * 4)

        n64 = (tile_n * BN) // 64 + wave_n
        b_base0 = (n64 * (K // 32)) * 512 + lane_id * 4
        wave_m_off = wave_m * (TM * 16) + lane_idx16

        def load_gmem_A(kt):
            k_dw = kt * (BK // 4)
            return [g_ld(bA, a_off[i] + k_dw, 4, fx.Int32) for i in range(A_LOADS)]

        def store_lds_A(S, reg_A):
            s_off = S * STAGE_DW
            for i in range_constexpr(A_LOADS):
                v = reg_A[i]
                lds_st(pA, s_off + (a_kv[i] * 2 + 0) * STRIDE_A + a_row[i] * 2,
                       vec([v[0], v[1]], fx.Int32), 2, fx.Int32)
                lds_st(pA, s_off + (a_kv[i] * 2 + 1) * STRIDE_A + a_row[i] * 2,
                       vec([v[2], v[3]], fx.Int32), 2, fx.Int32)

        def load_B(k32_idx):
            off = b_base0 + k32_idx * 512
            return [g_ld(bB, off + j * 128, 4, fx.Int32) for j in range(4)]

        def compute_stage(S, acc, reg_B_cur, next_kt, k32_base, is_last):
            s_off = S * STAGE_DW
            reg_A_nxt = None if is_last else load_gmem_A(next_kt)
            for kp in range_constexpr(K_PAIRS):
                cur_b = reg_B_cur
                if const_expr((not is_last) or (kp + 1 < K_PAIRS)):
                    reg_B_nxt = load_B(k32_base + kp + 1)
                else:
                    reg_B_nxt = cur_b

                kc0 = (kp * 4 + 0) + lane_half
                kc1 = (kp * 4 + 2) + lane_half
                a0 = [lds_ld(pA, s_off + kc0 * STRIDE_A + (wave_m_off + i * 16) * 2, 2, fx.Int32)
                      for i in range(TM)]
                a1 = [lds_ld(pA, s_off + kc1 * STRIDE_A + (wave_m_off + i * 16) * 2, 2, fx.Int32)
                      for i in range(TM)]

                for i in range_constexpr(TM):
                    ai = [a0[i][0], a0[i][1]]
                    for j in range_constexpr(4):
                        bj = [cur_b[j][0], cur_b[j][1]]
                        o = (i * 4 + j) * 8
                        r = wmma(ai, bj, vec(acc[o:o + 8]))
                        acc[o:o + 8] = [r[t] for t in range(8)]
                for i in range_constexpr(TM):
                    ai = [a1[i][0], a1[i][1]]
                    for j in range_constexpr(4):
                        bj = [cur_b[j][2], cur_b[j][3]]
                        o = (i * 4 + j) * 8
                        r = wmma(ai, bj, vec(acc[o:o + 8]))
                        acc[o:o + 8] = [r[t] for t in range(8)]
                fx.rocdl.sched_barrier(0)
                reg_B_cur = reg_B_nxt
            return acc, reg_B_cur, reg_A_nxt

        acc = [fx.Float32(0.0)] * (TM * 4 * 8)
        num_k_tiles = K // BK

        reg_A0 = load_gmem_A(0)
        reg_B0 = load_B(0)
        store_lds_A(0, reg_A0)
        lds_barrier()

        acc_v = vec(acc)
        b_v = vec([reg_B0[j][t] for j in range(4) for t in range(4)], fx.Int32)

        for kt in range(0, num_k_tiles - 2, 2):
            acc_l = [acc_v[t] for t in range(TM * 4 * 8)]
            b_l = [vec([b_v[j * 4 + t] for t in range(4)], fx.Int32) for j in range(4)]

            acc_l, b_l, reg_A1 = compute_stage(0, acc_l, b_l, kt + 1, kt * K_PAIRS, False)
            store_lds_A(1, reg_A1)
            lds_barrier()

            acc_l, b_l, reg_A2 = compute_stage(1, acc_l, b_l, kt + 2, (kt + 1) * K_PAIRS, False)
            store_lds_A(0, reg_A2)
            lds_barrier()

            acc_v = vec(acc_l)
            b_v = vec([b_l[j][t] for j in range(4) for t in range(4)], fx.Int32)

        acc_l = [acc_v[t] for t in range(TM * 4 * 8)]
        b_l = [vec([b_v[j * 4 + t] for t in range(4)], fx.Int32) for j in range(4)]
        kt_last = num_k_tiles - 2
        acc_l, b_l, reg_Al = compute_stage(0, acc_l, b_l, num_k_tiles - 1, kt_last * K_PAIRS, False)
        store_lds_A(1, reg_Al)
        lds_barrier()
        acc_l, b_l, _ = compute_stage(1, acc_l, b_l, 0, (num_k_tiles - 1) * K_PAIRS, True)

        c_m_base = tile_m * BM + wave_m * (TM * 16) + lane_half * 8
        c_n_base = tile_n * BN + wave_n * 64 + lane_idx16
        sb = [g_ld(bSb, c_n_base + j * 16, 1, fx.Float32)[0] for j in range(4)]
        for i in range_constexpr(TM):
            sa = [g_ld(bSa, c_m_base + i * 16 + r, 1, fx.Float32)[0] for r in range(8)]
            for j in range_constexpr(4):
                col = c_n_base + j * 16
                o = (i * 4 + j) * 8
                for r in range_constexpr(8):
                    row = c_m_base + i * 16 + r
                    val = (acc_l[o + r] * sa[r] * sb[j]).to(fx.BFloat16)
                    g_st(bC, row * N + col, vec([val], fx.BFloat16), 1, fx.BFloat16)

    @flyc.jit
    def launch(A: fx.Tensor, B_shuf: fx.Tensor, scale_a: fx.Tensor, scale_b: fx.Tensor,
               C: fx.Tensor, M: fx.Int32, N: fx.Int32, K: fx.Int32, grid: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        fp8_gemm_kernel(A, B_shuf, scale_a, scale_b, C, M, N, K).launch(
            grid=(grid,), block=(THREADS,), stream=stream)

    return launch


def run_kernel(launcher, *args):
    if not hasattr(launcher, "_cf"):
        launcher._cf = flyc.compile(launcher, *args)
    launcher._cf(*args)


def make_fp8_tensor(shape, seed: int, const_data: bool = False) -> torch.Tensor:
    """Matches init_random_fp8() / --const_data in fp8_gemm_gfx1201.hip for identical switching power."""
    if const_data:
        return torch.full(shape, 0x38, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    g = torch.Generator(device="cuda").manual_seed(seed)
    sign = torch.randint(0, 2, shape, device="cuda", dtype=torch.uint8, generator=g) << 7
    exp = torch.randint(3, 8, shape, device="cuda", dtype=torch.uint8, generator=g) << 3
    mant = torch.randint(0, 8, shape, device="cuda", dtype=torch.uint8, generator=g)
    return (sign | exp | mant).view(torch.float8_e4m3fn)


def _sample_amd_smi(stop_ev: threading.Event, samples: list[str]):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["amd-smi", "metric", "-g", "0", "-p", "-c", "-t"], text=True, timeout=2
            )
            samples.append(out)
        except Exception:
            pass
        time.sleep(0.5)


def _parse_amd_smi(samples: list[str]):
    pwrs, sclks, temps = [], [], []
    for s in samples:
        pm = re.search(r"AVERAGE_SOCKET_POWER:\s*(\d+)", s) or re.search(r"SOCKET_POWER:\s*(\d+)", s)
        cm = re.search(r"GFX_0:.*?CLK:\s*(\d+)", s, re.S)
        tm = re.search(r"HOTSPOT:\s*(\d+)", s) or re.search(r"EDGE:\s*(\d+)", s)
        if pm:
            pwrs.append(int(pm.group(1)))
        if cm:
            sclks.append(int(cm.group(1)))
        if tm:
            temps.append(int(tm.group(1)))
    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    return avg(pwrs), avg(sclks), avg(temps), len(pwrs)


def accuracy_check():
    M, N, K = 512, 512, 512
    A = make_fp8_tensor((M, K), 1234, const_data=False)
    B = make_fp8_tensor((N, K), 5678, const_data=False)
    sa = torch.rand(M, device="cuda", dtype=torch.float32) + 0.5
    sb = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
    B_shuf = preshuffle_b_n64k32(B.view(torch.uint8))
    ref = (A.float() @ B.float().T) * sa[:, None] * sb[None, :]
    ref_bf16 = ref.to(torch.bfloat16)
    stream = torch.cuda.current_stream()
    for bk in (128, 64):
        C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        kern = compile_fp8_gemm(128, 256, bk, 2, 4, 8, True, 2)
        run_kernel(kern, A.view(torch.int32).view(-1), B_shuf, sa, sb, C.view(-1),
                   M, N, K, (M // 128) * (N // 256), stream)
        torch.cuda.synchronize()
        non_finite = (~torch.isfinite(C.float())).sum().item()
        diff = (C.float() - ref).abs()
        mask = ref.abs() > 1.0
        max_abs = diff.max().item()
        max_rel = (diff[mask] / ref.abs()[mask]).max().item()
        rel_l2 = (diff.norm() / ref.norm()).item()
        bf16_mm = (C != ref_bf16).sum().item()
        ok = (non_finite == 0) and (max_rel < 0.01)
        print(
            f"Accuracy check (512x512x512, BK={bk}, random FP8 + per-tok/ch scales): "
            f"max_abs={max_abs:.6f}, max_rel={max_rel:.6f}, rel_l2={rel_l2:.6f}, "
            f"bf16_mismatches={bf16_mm}/{M*N}, non_finite={non_finite} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            sys.exit(1)


def parse_shapes(shape_args: list[str]) -> list[tuple[int, int, int]]:
    if not shape_args:
        return [
            (4096, 4096, 4096),
            (8192, 1024, 2048),
            (8192, 8192, 8192),
            (16384, 16384, 8192),
            (16384, 16384, 16384),
            (16384, 16384, 32768),
        ]
    out = []
    for s in shape_args:
        parts = [int(x) for x in s.lower().split("x")]
        if len(parts) != 3:
            raise ValueError(f"Invalid shape {s!r}; expected MxNxK")
        out.append(tuple(parts))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rotating", type=int, default=512, help="Rotating buffer target in MiB (0 = single slot)")
    p.add_argument("--cold_iters", type=int, default=80, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=0, help="Override timed iterations (0 = shape-adaptive default)")
    p.add_argument("--min_slots", type=int, default=2, help="Minimum rotating buffer slots")
    p.add_argument("--const_data", action="store_true", help="Fill A/B with constant 1.0 (0x38) instead of random FP8")
    p.add_argument("--shapes", nargs="*", default=[], help="Shapes as MxNxK (default: 6-shape suite)")
    p.add_argument("--smi", action="store_true", help="Sample amd-smi power/SCLK/temp during timed loop")
    p.add_argument("--back_to_back", action="store_true",
                   help="Use queued back-to-back aggregate timing (default: per-iter-sync for true single-kernel efficiency)")
    args = p.parse_args()

    print(
        f"FlyDSL Hybrid B-Preshuffle FP8 GEMM | GPU: {torch.cuda.get_device_name(0)} | "
        f"torch {torch.__version__} | flydsl {FLYDSL_VER} | "
        f"data={'const_1.0' if args.const_data else 'random_fp8'}",
        flush=True,
    )
    accuracy_check()

    stream = torch.cuda.current_stream()
    shapes = parse_shapes(args.shapes)
    variants = [
        ("FlyDSL B-Preshuffle 128x256x128_2x4_gn8", 128, True),
        ("FlyDSL B-Preshuffle 128x256x64_2x4_gn8 ",  64, True),
    ]

    for M, N, K in shapes:
        assert M % 128 == 0 and N % 256 == 0 and K % 256 == 0, f"Shape {M}x{N}x{K} must be divisible by 128x256x256"
        problem_bytes = M * K + N * K + M * N * 2
        if args.rotating > 0:
            rot_bytes = args.rotating * 1024 * 1024
            num_slots = max(args.min_slots, (rot_bytes + problem_bytes - 1) // problem_bytes)
            while num_slots > 1 and num_slots * problem_bytes > 6 * 1024**3:
                num_slots -= 1
        else:
            num_slots = 1

        iters = args.iters if args.iters > 0 else (
            1000 if M <= 4096 else (200 if M <= 8192 else (150 if K <= 8192 else 60))
        )
        print(
            f"\n=== Shape {M}x{N}x{K} | problem={problem_bytes/1048576:.0f} MiB | "
            f"rotating={args.rotating} MiB => {num_slots} slots (total {num_slots*problem_bytes/1048576:.0f} MiB) | "
            f"cold={args.cold_iters} iters={iters} ===",
            flush=True,
        )

        slots = []
        for sl in range(num_slots):
            A = make_fp8_tensor((M, K), 1234 + sl * 97, args.const_data).view(torch.int32).view(-1)
            B = make_fp8_tensor((N, K), 5678 + sl * 131, args.const_data)
            B_shuf = preshuffle_b_n64k32(B.view(torch.uint8))
            del B
            sa = torch.rand(M, device="cuda", dtype=torch.float32) + 0.5
            sb = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
            C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16).view(-1)
            slots.append((A, B_shuf, sa, sb, C))
        torch.cuda.synchronize()

        grid = (M // 128) * (N // 256)
        flops = 2.0 * M * N * K

        for name, bk, swizzle_n in variants:
            kern = compile_fp8_gemm(128, 256, bk, 2, 4, 8, swizzle_n, 2)
            run_kernel(kern, *slots[0], M, N, K, grid, stream)
            torch.cuda.synchronize()

            for i in range(args.cold_iters):
                run_kernel(kern, *slots[i % num_slots], M, N, K, grid, stream)
            torch.cuda.synchronize()

            samples: list[str] = []
            stop_ev = threading.Event()
            th = None
            if args.smi:
                th = threading.Thread(target=_sample_amd_smi, args=(stop_ev, samples), daemon=True)
                th.start()

            times = []
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            if args.back_to_back:
                s.record()
                for i in range(iters):
                    run_kernel(kern, *slots[i % num_slots], M, N, K, grid, stream)
                e.record()
                e.synchronize()
                mean_ms = s.elapsed_time(e) / iters
                med_ms = p10 = p90 = mean_ms
            else:
                for i in range(iters):
                    s.record()
                    run_kernel(kern, *slots[i % num_slots], M, N, K, grid, stream)
                    e.record()
                    e.synchronize()
                    times.append(s.elapsed_time(e))
                mean_ms = sum(times) / len(times)
                med_ms = statistics.median(times)
                st = sorted(times)
                p10, p90 = st[len(st) // 10], st[(len(st) * 9) // 10]

            smi_str = ""
            if th is not None:
                stop_ev.set()
                th.join(timeout=2)
                pwr, sclk, temp, ns = _parse_amd_smi(samples)
                if ns > 0:
                    util_str = f" util={100.0 * (flops/(mean_ms*1e-3)/1e12) / (131.072 * (sclk/1000.0)):.1f}%" if sclk > 0 else ""
                    smi_str = f" | smi({ns}): {pwr:.0f}W {sclk:.0f}MHz {temp:.0f}C{util_str}"

            print(
                f"  {name} | slots={num_slots:2d} | mean {mean_ms:7.3f} ms ({flops/(mean_ms*1e-3)/1e12:6.2f} TFLOPS) | "
                f"med {med_ms:7.3f} ms ({flops/(med_ms*1e-3)/1e12:6.2f} TFLOPS) | "
                f"p10={p10:.3f} p90={p90:.3f} ms{smi_str}",
                flush=True,
            )

        del slots
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
