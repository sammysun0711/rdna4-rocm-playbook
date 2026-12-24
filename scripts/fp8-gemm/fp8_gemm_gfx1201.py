"""Wave32 E4M3FN GEMM on RDNA4. Use preshuffle_b once, then fp8_gemm per call."""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch


@dataclass(frozen=True)
class Config:
    """One 64x64 output per wave. Positive groups traverse N first, negative M."""

    bm: int = 128
    bn: int = 256
    bk: int = 128
    group: int = 4
    ahead: int = 2  # number of packed K32 blocks of B carried between iterations
    fence: bool = True  # separate K32 steps in the compiler scheduler
    ping_pong: bool = False  # stage the next A tile halfway through the current one
    vectorized: bool = False  # requires the four-column B layout
    pad: int = 2  # extra 8-byte entries per LDS row

    def __str__(self):
        axis = "n" if self.group > 0 else "m"
        suffix = ("_pp" if self.ping_pong else "") + ("_v4" if self.vectorized else "")
        if self.pad != 2:
            suffix += f"_pad{self.pad}"
        return f"{self.bm}x{self.bn}x{self.bk}_g{axis}{abs(self.group)}_p{self.ahead}_f{int(self.fence)}{suffix}"


def best_config(m, n, k, *, vectorized=False):
    """Select the sustained winner for each shape and packing format."""
    shape = (m, n, k)
    if shape == (16384, 16384, 32768):
        return Config(bn=512, group=2, ping_pong=True, vectorized=vectorized, pad=2 if vectorized else 7)
    if shape == (16384, 16384, 8192) and vectorized:
        return Config(bn=512, ping_pong=True, vectorized=True, pad=7)
    if shape in ((4096, 4096, 4096), (16384, 16384, 8192)):
        return Config(bn=512, ping_pong=vectorized, vectorized=vectorized)
    if shape == (8192, 8192, 8192):
        return Config(bn=512, ping_pong=True, vectorized=vectorized)
    if shape == (16384, 16384, 16384):
        return Config(bn=512, vectorized=vectorized, pad=7 if vectorized else 2)
    return Config(vectorized=vectorized)


def preshuffle_b(b, *, vectorized=False):
    """Pack B[N,K] once. The default layout stays byte-compatible with HIP.

    vectorized=True puts logical column 4*lane16+j in fragment j. Expose
    the half-wave and lane16 as separate dimensions so callers can distinguish
    the two layouts without extra GPU-side metadata or a copy.
    """
    if b.ndim != 2 or b.dtype != torch.float8_e4m3fn:
        raise ValueError("B must be a 2-D float8_e4m3fn tensor")
    n, k = b.shape
    if n % 64 or k % 32:
        raise ValueError("B requires N divisible by 64 and K divisible by 32")
    if vectorized:
        return (
            b.reshape(n // 64, 16, 4, k // 32, 2, 2, 8)
            .permute(0, 3, 2, 5, 1, 4, 6)
            .contiguous()
            .view(n // 64, k // 32, 4, 2, 16, 16)
        )
    # Lane 16..31 reads the high 8 bytes of each of the two successive K16s.
    return (
        b.reshape(n // 64, 4, 16, k // 32, 2, 2, 8)
        .permute(0, 3, 1, 5, 2, 4, 6)
        .contiguous()
        .view(n // 64, k // 32, 4, 32, 16)
    )


@functools.lru_cache(maxsize=128)
def compile_gemm(m, n, k, config):
    """Specialize the FlyDSL launcher. A and packed B are passed as int32 views."""
    if get_rocm_arch() != "gfx1201":
        raise RuntimeError("This kernel targets gfx1201 (RDNA4 wave32)")
    bm, bn, bk = config.bm, config.bn, config.bk
    ahead, fence = config.ahead, config.fence
    if bm not in (64, 128) or bn not in (128, 256, 512) or bk not in (64, 128):
        raise ValueError(f"Unsupported tile {config}")
    if min(m, n, k) <= 0 or m % bm or n % bn or k % (2 * bk):
        raise ValueError(f"Expected positive M,N,K divisible by {bm},{bn},{2 * bk}")
    if max(m * k, n * k, m * n * 2) >= 2**31:
        raise ValueError("Matrix offsets must fit in signed 32-bit byte offsets")
    if not 1 <= ahead <= bk // 32 or not config.group:
        raise ValueError("Expected 1 <= ahead <= BK/32 and a nonzero group size")

    wm, wn = bm // 64, bn // 64
    threads = wm * wn * 32
    gm, gn = m // bm, n // bn
    group = min(config.group, gn) if config.group > 0 else -min(-config.group, gm)
    if (gn if group > 0 else gm) % abs(group):
        raise ValueError("The grouped grid dimension must contain whole groups")
    if not 1 <= config.pad <= 24:
        raise ValueError("Expected LDS padding between 1 and 24")
    stride = bm + config.pad  # in 8-byte units
    lds_size = 2 * bk * stride
    loads = bm * bk // (16 * threads)
    row_step = threads * 16 // bk
    pairs = bk // 32
    ping_pong, vectorized = config.ping_pong, config.vectorized
    queue_end = 16 + 4 * ahead  # 16 accumulators, B queue, optional A registers

    @flyc.kernel
    def gemm(c: fx.Tensor, a: fx.Tensor, b: fx.Tensor, sa: fx.Tensor, sb: fx.Tensor):
        tid = fx.Uint32(gpu.thread_id("x"))
        pid = fx.Uint32(gpu.block_id("x"))
        if const_expr(group > 0):
            by = pid // (group * gm) * group + pid % group
            bx = pid // group % gm
        else:
            bx = pid // (-group * gn) * (-group) + pid % (-group)
            by = pid // (-group) % gn

        lane = tid % 32
        lo, hi = lane % 16, lane // 16
        wave_m, wave_n = tid // (32 * wn), tid // 32 % wn
        row = tid // (bk // 16)
        kv = tid % (bk // 16)
        a_off = (bx * bm + row) * k + kv * 16
        b_off = (by * bn + wave_n * 64) * k + lane * 16
        a_buf = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(a)))
        b_buf = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(b)))
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_size // 4, 16]).peek().ptr
        write = row + kv * 2 * stride
        read = wave_m * 64 + lo + hi * stride

        # Both offsets are in bytes. Keep the advancing K offset scalar.
        def load128(buf, off, step):
            return fx.Vector(
                rocdl.raw_ptr_buffer_load(
                    fx.T.i32x4, buf, fx.Int32(off).ir_value(), fx.Int32(step).ir_value(), aux=0
                )
            )

        def load_a(base):
            return [load128(a_buf, a_off + i * row_step * k, base) for i in range_constexpr(loads)]

        def load_b(base):
            return [load128(b_buf, b_off + j * 512, base * 64) for j in range_constexpr(4)]

        def split(vec, part):
            return fx.Vector(vec).shuffle(vec, [part * 2, part * 2 + 1])

        # A[stage][k/8][m] in LDS. Rows 16 apart can be read
        # with ds_load_2addr_b64. Each stage occupies BK * stride bytes.
        def stage_a(regs, stage):
            for i in range_constexpr(loads):
                for part in range_constexpr(2):
                    dest = write + i * row_step + (stage * (bk // 8) + part) * stride
                    fx.generic_store(lds + dest * 2, split(regs[i], part))

        def handoff():
            # All waves must finish their reads and writes before exchanging
            # buffers. Outstanding global prefetches can cross this boundary.
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier()

        # Each wave owns 4x4 WMMA fragments, each lane holds 8 FP32 values
        # per fragment. Each packed B vector supplies operands for two K16 WMMAs.
        # remaining is the number of following K tiles, capped at two.
        def compute(state, base, stage, remaining):
            acc = list(state[:16])
            queue = list(state[16:queue_end])
            if const_expr(remaining > 0):
                if const_expr(ping_pong):
                    next_a = list(state[queue_end:])
                else:
                    next_a = load_a(base + bk)
            for p in range_constexpr(pairs):
                if const_expr(ping_pong and remaining > 0 and p == pairs // 2):
                    # While WMMA still consumes A[t], write A[t+1] into the
                    # opposite LDS tile. Carry A[t+2] in registers until the
                    # next stage reaches its own midpoint.
                    stage_a(next_a, 1 - stage)
                    if const_expr(remaining == 2):
                        future_a = load_a(base + 2 * bk)
                if const_expr(remaining > 0 or p + ahead < pairs):
                    queue.extend(load_b(base + (p + ahead) * 32))
                for part in range_constexpr(2):
                    src = read + (stage * (bk // 8) + p * 4 + part * 2) * stride
                    aa = [fx.generic_load(lds + (src + i * 16) * 2, count=2) for i in range_constexpr(4)]
                    bb = [split(queue[j], part) for j in range_constexpr(4)]
                    for i in range_constexpr(4):
                        for j in range_constexpr(4):
                            idx = i * 4 + j
                            acc[idx] = rocdl.wmma_f32_16x16x16_fp8_fp8(
                                acc[idx].type, aa[i], bb[j], acc[idx]
                            ).result
                if const_expr(fence):
                    rocdl.sched_barrier(0)
                queue = queue[4:]
            if const_expr(remaining > 0):
                if const_expr(not ping_pong):
                    stage_a(next_a, 1 - stage)
                handoff()
                if const_expr(ping_pong and remaining == 2):
                    queue.extend(future_a)
            return acc + queue

        # Prime stage 0 and the B queue. Peel the last pair of stages so
        # the hot loop has no bounds checks and never prefetches past K.
        first = load_a(0)
        init = [fx.full(8, 0.0, fx.Float32) for _ in range_constexpr(16)]
        for p in range_constexpr(ahead):
            init.extend(load_b(p * 32))
        if const_expr(ping_pong):
            init.extend(load_a(bk))
        stage_a(first, 0)
        handoff()
        result = init
        for iv, state in range(0, k - 2 * bk, 2 * bk, init=init):
            mid = compute(state, fx.Int32(iv), 0, 2)
            result = yield compute(mid, fx.Int32(iv) + bk, 1, 2)
        mid = compute(result, k - 2 * bk, 0, 1)
        acc = compute(mid, k - bk, 1, 0)

        # scale_a first, then scale_b, then the same round-to-nearest-even
        # BF16 conversion as the HIP reference for finite inputs.
        def to_bf16(val):
            bits = val.bitcast(fx.Uint32)
            rounded = bits + 32767 + ((bits >> 16) & 1)
            return (rounded >> 16).to(fx.Uint16).bitcast(fx.BFloat16)

        row0 = bx * bm + wave_m * 64 + hi * 8
        col0 = by * bn + wave_n * 64 + lo * (4 if vectorized else 1)
        col_step = 1 if vectorized else 16
        cols = [fx.get_iter(sb)[col0 + col_step * j] for j in range_constexpr(4)]
        for i in range_constexpr(4):
            rows = [fx.get_iter(sa)[row0 + 16 * i + r] for r in range_constexpr(8)]
            if const_expr(vectorized):
                for r in range_constexpr(8):
                    offset = (row0 + i * 16 + r) * n + col0
                    out = [
                        to_bf16(fx.Vector(acc[i * 4 + j])[r] * rows[r] * cols[j])
                        for j in range_constexpr(4)
                    ]
                    fx.generic_store(fx.get_iter(c) + offset, fx.Vector.from_elements(out, fx.BFloat16))
            else:
                for j in range_constexpr(4):
                    for r in range_constexpr(8):
                        offset = (row0 + i * 16 + r) * n + col0 + j * 16
                        val = fx.Vector(acc[i * 4 + j])[r] * rows[r] * cols[j]
                        fx.get_iter(c)[offset] = to_bf16(val)

    @flyc.jit
    def launch(c: fx.Tensor, a: fx.Tensor, b: fx.Tensor, sa: fx.Tensor, sb: fx.Tensor, stream: fx.Stream):
        gemm(c, a, b, sa, sb).launch(grid=(gm * gn, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def fp8_gemm(a, packed_b, scale_a, scale_b, *, config=None):
    """Compute BF16((A @ B.T) * scale_a[:,None] * scale_b[None,:]) on gfx1201."""
    if a.ndim != 2 or packed_b.ndim not in (5, 6):
        raise ValueError("Expected A[M,K] and the result of preshuffle_b(B)")
    m, k = a.shape
    n = packed_b.size(0) * 64
    vectorized = packed_b.ndim == 6
    layout = (4, 2, 16, 16) if vectorized else (4, 32, 16)
    if packed_b.shape[1:] != (k // 32, *layout):
        raise ValueError("Invalid packed B shape")
    if a.dtype != torch.float8_e4m3fn or packed_b.dtype != a.dtype:
        raise ValueError("Expected float8_e4m3fn A and packed B")
    if (
        scale_a.shape != (m,)
        or scale_b.shape != (n,)
        or scale_a.dtype != torch.float32
        or scale_b.dtype != torch.float32
    ):
        raise ValueError("Expected FP32 scales of shape [M] and [N]")
    for t in (a, packed_b, scale_a, scale_b):
        if not t.is_cuda or t.device != a.device or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("Expected contiguous, 16-byte aligned tensors on the same GPU")
    with torch.cuda.device(a.device):
        config = config or best_config(m, n, k, vectorized=vectorized)
        if config.vectorized != vectorized:
            raise ValueError("Config.vectorized must match the preshuffle_b layout")
        fn = compile_gemm(m, n, k, config)
        c = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
        packed = packed_b.view(torch.int32).view(n, k // 4)
        fn(c, a.view(torch.int32), packed, scale_a, scale_b, torch.cuda.current_stream())
    return c
