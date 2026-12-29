#!/usr/bin/env python3
"""Custom FlyDSL Hybrid B-Preshuffle FP8 (E4M3FN) -> BF16 GEMM for AMD RX 9070 XT (gfx1201).

Direct FlyDSL port of ``scripts/fp8-gemm/fp8_gemm_gfx1201.hip`` with scalar-soffset
buffer loads, 2-stage B register prefetch (ahead=2), and ds_load_2addr_b64 LDS pairing:
  Computes: C[M, N] (bf16, row-major) = (A[M, K] * scale_a[M, 1]) @ (B[N, K] * scale_b[N, 1])^T
            with FP32 WMMA accumulation (v_wmma_f32_16x16x16_fp8_fp8).

Architecture Highlights:
  - A[M, K] (standard row-major FP8) double-buffered in LDS with PAD=2 uint2 stride padding
    and 16-row-apart ds_load_2addr_b64 reads.
  - B[N, K] (offline preshuffled once to HIP-compatible B_shuf[N/64, K/32, 4, 32, 16B])
    streamed directly from GMEM/L2 -> VGPR via scalar-soffset raw_ptr_buffer_load (zero LDS for B)
    with ahead=2 K32 register prefetching.
  - Compile-time (M, N, K) specialization, peeled last 2 K-tiles (zero hot-loop bounds checks),
    s_wait_dscnt(0) + s_barrier() LDS handoff, and per-k32-pair sched_barrier(0).
  - Fused per-token scale_a[M] * per-channel scale_b[N] -> round-to-nearest-even BF16 epilogue.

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


FLYDSL_VER = "unknown"

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl  # noqa: E402


def preshuffle_b_n64k32(B_u8: torch.Tensor) -> torch.Tensor:
    """Offline preshuffle matching preshuffle_b_n64k32_kernel in fp8_gemm_gfx1201.hip:
    B[N, K] (uint8 / fp8) -> B_shuf[N/64, K/32, 4, 32, 4] int32 (16B per lane)."""
    N, K = B_u8.shape
    assert N % 64 == 0 and K % 32 == 0, f"B shape ({N}, {K}) must be divisible by (64, 32)"
    b32 = B_u8.view(torch.int32).view(N // 64, 4, 16, K // 32, 2, 2, 2)
    return b32.permute(0, 3, 1, 5, 2, 4, 6).contiguous().view(N, K // 4)


@functools.cache
def compile_fp8_gemm(M: int, N: int, K: int,
                     BM: int = 128, BN: int = 256, BK: int = 128,
                     WM: int = 2, WN: int = 4, GROUP_SIZE: int = 8,
                     PAD: int = 2, AHEAD: int = 2):
    # Note: BK=128 uses 255 VGPRs (0 spills); epilogue/prefetch changes should check VGPR count.
    assert BK in (64, 128), "BK must be 64 or 128"
    assert BM == WM * 64 and BN == WN * 64, (
        f"Each wave computes a fixed 64x64 output tile; expected BM=WM*64, BN=WN*64 "
        f"(got BM={BM}, BN={BN}, WM={WM}, WN={WN})"
    )
    assert M % BM == 0 and N % BN == 0 and K % (2 * BK) == 0, (
        f"Shape {M}x{N}x{K} must be divisible by {BM}x{BN}x{2 * BK}"
    )
    assert max(M * K, N * K, M * N * 2) < 2**31, "Matrix byte offsets must fit signed 32-bit"

    THREADS = WM * WN * 32
    assert (BM * BK) % (16 * THREADS) == 0 and (THREADS * 16) % BK == 0, (
        f"A-tile load geometry ({BM}x{BK}) must divide evenly across {THREADS} threads"
    )
    GM, GN = M // BM, N // BN
    GROUP = min(GROUP_SIZE, GN)
    assert GROUP >= 1, "GROUP_SIZE must be >= 1"
    PAIRS = BK // 32
    assert 1 <= AHEAD <= PAIRS, f"AHEAD must be in [1, {PAIRS}]"
    STRIDE = BM + PAD              # in 8-byte units
    LDS_BYTES = 2 * BK * STRIDE
    LOADS = (BM * BK) // (16 * THREADS)
    ROW_STEP = (THREADS * 16) // BK
    QUEUE_END = 16 + 4 * AHEAD     # 16 accumulators + 4*AHEAD packed B vectors

    @flyc.kernel
    def fp8_gemm_kernel(C: fx.Tensor, A: fx.Tensor, B_shuf: fx.Tensor,
                        scale_a: fx.Tensor, scale_b: fx.Tensor):
        tid = fx.Uint32(gpu.thread_id("x"))
        pid = fx.Uint32(gpu.block_id("x"))
        # Matches fp8_gemm_gfx1201.hip partial-last-group N-swizzle (handles GN % GROUP != 0)
        num_pid_in_group = GROUP * GM
        group_id = pid // num_pid_in_group
        first_pid_n = group_id * GROUP
        rem_n = fx.Uint32(GN) - first_pid_n
        group_size_n = (rem_n < GROUP).select(rem_n, fx.Uint32(GROUP))
        pid_in_grp = pid % num_pid_in_group
        by = first_pid_n + (pid_in_grp % group_size_n)
        bx = pid_in_grp // group_size_n

        lane = tid % 32
        lo, hi = lane % 16, lane // 16
        wave_m, wave_n = tid // (32 * WN), (tid // 32) % WN
        row = tid // (BK // 16)
        kv = tid % (BK // 16)
        a_off = (bx * BM + row) * K + kv * 16
        b_off = (by * BN + wave_n * 64) * K + lane * 16
        a_buf = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(A)))
        b_buf = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(B_shuf)))
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, LDS_BYTES // 4, 16]).peek().ptr
        write = row + kv * 2 * STRIDE
        read = wave_m * 64 + lo + hi * STRIDE

        # Keep advancing K offset in SGPR (soffset) so inner loop avoids VGPR address math.
        def load128(buf_rsrc, voff, soff):
            return fx.Vector(
                rocdl.raw_ptr_buffer_load(
                    fx.T.i32x4, buf_rsrc, fx.Int32(voff).ir_value(), fx.Int32(soff).ir_value(), aux=0
                )
            )

        def load_a(base):
            return [load128(a_buf, a_off + i * ROW_STEP * K, base) for i in range_constexpr(LOADS)]

        def load_b(base):
            return [load128(b_buf, b_off + j * 512, base * 64) for j in range_constexpr(4)]

        def split(vec_val, part):
            return fx.Vector(vec_val).shuffle(vec_val, [part * 2, part * 2 + 1])

        def stage_a(regs, stage):
            for i in range_constexpr(LOADS):
                for part in range_constexpr(2):
                    dest = write + i * ROW_STEP + (stage * (BK // 8) + part) * STRIDE
                    fx.generic_store(lds + dest * 2, split(regs[i], part))

        def handoff():
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier()

        def compute(state, base, stage, remaining):
            acc = list(state[:16])
            queue = list(state[16:QUEUE_END])
            if const_expr(remaining > 0):
                next_a = load_a(base + BK)
            for p in range_constexpr(PAIRS):
                if const_expr(remaining > 0 or p + AHEAD < PAIRS):
                    queue.extend(load_b(base + (p + AHEAD) * 32))
                for part in range_constexpr(2):
                    src = read + (stage * (BK // 8) + p * 4 + part * 2) * STRIDE
                    aa = [fx.generic_load(lds + (src + i * 16) * 2, count=2) for i in range_constexpr(4)]
                    bb = [split(queue[j], part) for j in range_constexpr(4)]
                    for i in range_constexpr(4):
                        for j in range_constexpr(4):
                            idx = i * 4 + j
                            acc[idx] = rocdl.wmma_f32_16x16x16_fp8_fp8(
                                acc[idx].type, aa[i], bb[j], acc[idx]
                            ).result
                rocdl.sched_barrier(0)
                queue = queue[4:]
            if const_expr(remaining > 0):
                stage_a(next_a, 1 - stage)
                handoff()
            return acc + queue

        # Prime stage 0 and the AHEAD B register queue; peel final 2 stages.
        first = load_a(0)
        init = [fx.full(8, 0.0, fx.Float32) for _ in range_constexpr(16)]
        for p in range_constexpr(AHEAD):
            init.extend(load_b(p * 32))
        stage_a(first, 0)
        handoff()
        result = init
        for iv, state in range(0, K - 2 * BK, 2 * BK, init=init):
            mid = compute(state, fx.Int32(iv), 0, 2)
            result = yield compute(mid, fx.Int32(iv) + BK, 1, 2)
        mid = compute(result, K - 2 * BK, 0, 1)
        acc = compute(mid, K - BK, 1, 0)

        # Round-to-nearest-even FP32 -> BF16 (intentionally bit-identical to fp8_gemm_gfx1201.hip
        # f32_to_bf16 for finite inputs; add an explicit NaN guard if NaN payloads must be preserved).
        def to_bf16(val):
            bits = val.bitcast(fx.Uint32)
            rounded = bits + 32767 + ((bits >> 16) & 1)
            return (rounded >> 16).to(fx.Uint16).bitcast(fx.BFloat16)

        row0 = bx * BM + wave_m * 64 + hi * 8
        col0 = by * BN + wave_n * 64 + lo
        cols = [fx.get_iter(scale_b)[col0 + 16 * j] for j in range_constexpr(4)]
        for i in range_constexpr(4):
            rows = [fx.get_iter(scale_a)[row0 + 16 * i + r] for r in range_constexpr(8)]
            for j in range_constexpr(4):
                for r in range_constexpr(8):
                    offset = (row0 + i * 16 + r) * N + col0 + j * 16
                    val = fx.Vector(acc[i * 4 + j])[r] * rows[r] * cols[j]
                    fx.get_iter(C)[offset] = to_bf16(val)

    @flyc.jit
    def launch(C: fx.Tensor, A: fx.Tensor, B_shuf: fx.Tensor,
               scale_a: fx.Tensor, scale_b: fx.Tensor, stream: fx.Stream):
        fp8_gemm_kernel(C, A, B_shuf, scale_a, scale_b).launch(
            grid=(GM * GN, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch


def run_kernel(launcher, *args):
    if not hasattr(launcher, "_cf"):
        launcher._cf = flyc.compile(launcher, *args, compile_only=True)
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


def _resolve_amd_smi_gpu(explicit_gpu: int = -1) -> int | None:
    """Match active PyTorch CUDA device 0 to its amd-smi GPU index by PCI domain:bus:dev."""
    if explicit_gpu >= 0:
        return explicit_gpu
    try:
        props = torch.cuda.get_device_properties(0)
        dom = getattr(props, "pci_domain_id", 0)
        bus = getattr(props, "pci_bus_id", -1)
        dev = getattr(props, "pci_device_id", -1)
        if bus < 0 or dev < 0:
            return 0
        target_bdf = f"{dom:04x}:{bus:02x}:{dev:02x}.0"
        out = subprocess.check_output(["amd-smi", "list"], text=True, timeout=3)
        cur_gpu = None
        for line in out.splitlines():
            gm = re.search(r"GPU:\s*(\d+)", line)
            if gm:
                cur_gpu = int(gm.group(1))
            bm = re.search(r"BDF:\s*([0-9a-fA-F:]+)\.(\d+)", line)
            if bm and cur_gpu is not None:
                if f"{bm.group(1).lower()}.{bm.group(2)}" == target_bdf:
                    return cur_gpu
    except Exception:
        pass
    return None


def _sample_amd_smi(gpu_id: int, stop_ev: threading.Event, samples: list[str]):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["amd-smi", "metric", "-g", str(gpu_id), "-p", "-c", "-t"], text=True, timeout=2
            )
            if not stop_ev.is_set():
                samples.append(out)
        except Exception:
            pass
        stop_ev.wait(0.2)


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
    stream = torch.cuda.current_stream()
    cases = [
        (512, 512, 512, 128),
        (512, 512, 512, 64),
        (2048, 2048, 512, 128),    # exercises GROUP=8 swizzle
        (8192, 1024, 2048, 128),   # exercises benchmark shape (GROUP=4)
        (128, 2304, 256, 128),     # exercises partial last N-group (GN=9, GROUP=8)
    ]
    for M, N, K, bk in cases:
        A = make_fp8_tensor((M, K), 1234, const_data=False)
        B = make_fp8_tensor((N, K), 5678, const_data=False)
        sa = torch.rand(M, device="cuda", dtype=torch.float32) + 0.5
        sb = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
        B_shuf = preshuffle_b_n64k32(B.view(torch.uint8))
        ref = (A.float() @ B.float().T) * sa[:, None] * sb[None, :]
        ref_bf16 = ref.to(torch.bfloat16)
        C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        kern = compile_fp8_gemm(M, N, K, 128, 256, bk, 2, 4, 8, 2, 2)
        run_kernel(kern, C, A.view(torch.int32), B_shuf, sa, sb, stream)
        torch.cuda.synchronize()
        non_finite = (~torch.isfinite(C.float())).sum().item()
        diff = (C.float() - ref).abs()
        mask = ref.abs() > 1.0
        max_abs = diff.max().item()
        max_rel = (diff[mask] / ref.abs()[mask]).max().item() if mask.any() else 0.0
        rel_l2 = (diff.norm() / ref.norm()).item()
        bf16_mm = (C != ref_bf16).sum().item()
        ok = (non_finite == 0) and (bf16_mm == 0) and (max_rel < 0.01)
        print(
            f"Accuracy check ({M}x{N}x{K}, BK={bk}, ahead=2, random FP8 + per-tok/ch scales): "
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
    p.add_argument("--smi_gpu", type=int, default=-1, help="Explicit amd-smi GPU index (-1 = auto-match by PCI BDF)")
    p.add_argument("--back_to_back", action="store_true",
                   help="Use queued back-to-back aggregate timing (default: per-iter-sync for single-kernel efficiency)")
    args = p.parse_args()

    global FLYDSL_VER
    FLYDSL_VER = _check_flydsl_version()
    smi_gpu = _resolve_amd_smi_gpu(args.smi_gpu) if args.smi else None
    if args.smi and smi_gpu is None:
        print("WARNING: could not match active CUDA device to amd-smi GPU index; disabling --smi", file=sys.stderr)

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
        ("FlyDSL B-Preshuffle 128x256x128_2x4_gn8_p2", 128),
        ("FlyDSL B-Preshuffle 128x256x64_2x4_gn8_p2 ",  64),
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
            A = make_fp8_tensor((M, K), 1234 + sl * 97, args.const_data).view(torch.int32)
            B = make_fp8_tensor((N, K), 5678 + sl * 131, args.const_data)
            B_shuf = preshuffle_b_n64k32(B.view(torch.uint8))
            del B
            sa = torch.rand(M, device="cuda", dtype=torch.float32) + 0.5
            sb = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
            C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            slots.append((C, A, B_shuf, sa, sb, stream))
        torch.cuda.synchronize()

        flops = 2.0 * M * N * K

        for name, bk in variants:
            kern = compile_fp8_gemm(M, N, K, 128, 256, bk, 2, 4, 8, 2, 2)
            run_kernel(kern, *slots[0])
            torch.cuda.synchronize()

            for i in range(args.cold_iters):
                run_kernel(kern, *slots[i % num_slots])
            torch.cuda.synchronize()

            samples: list[str] = []
            stop_ev = threading.Event()
            th = None
            t_wall0 = time.monotonic()
            if smi_gpu is not None:
                th = threading.Thread(target=_sample_amd_smi, args=(smi_gpu, stop_ev, samples), daemon=True)
                th.start()

            times = []
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            if args.back_to_back:
                s.record()
                for i in range(iters):
                    run_kernel(kern, *slots[i % num_slots])
                e.record()
                e.synchronize()
                mean_ms = s.elapsed_time(e) / iters
                med_str = "med     N/A (   N/A TFLOPS) | p10=  N/A p90=  N/A ms"
            else:
                for i in range(iters):
                    s.record()
                    run_kernel(kern, *slots[i % num_slots])
                    e.record()
                    e.synchronize()
                    times.append(s.elapsed_time(e))
                mean_ms = sum(times) / len(times)
                med_ms = statistics.median(times)
                st = sorted(times)
                p10, p90 = st[len(st) // 10], st[(len(st) * 9) // 10]
                med_str = f"med {med_ms:7.3f} ms ({flops/(med_ms*1e-3)/1e12:6.2f} TFLOPS) | p10={p10:.3f} p90={p90:.3f} ms"

            elapsed_s = time.monotonic() - t_wall0
            smi_str = ""
            if th is not None:
                stop_ev.set()
                th.join(timeout=2)
                pwr, sclk, temp, ns = _parse_amd_smi(samples)
                if ns > 0:
                    util_val = 100.0 * (flops / (mean_ms * 1e-3) / 1e12) / (131.072 * (sclk / 1000.0)) if sclk > 0 else 0.0
                    util_str = (
                        f" util={util_val:.1f}%"
                        if (ns >= 5 and elapsed_s >= 2.0 and 0.0 < util_val <= 100.0)
                        else " util=N/A"
                    )
                    smi_str = f" | smi(g{smi_gpu},n={ns}): {pwr:.0f}W {sclk:.0f}MHz {temp:.0f}C{util_str}"

            print(
                f"  {name} | slots={num_slots:2d} | mean {mean_ms:7.3f} ms ({flops/(mean_ms*1e-3)/1e12:6.2f} TFLOPS) | "
                f"{med_str}{smi_str}",
                flush=True,
            )

        del slots
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
