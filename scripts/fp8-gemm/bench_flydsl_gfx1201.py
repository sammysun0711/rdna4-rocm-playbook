"""Time the original HIP kernel and the tuned FlyDSL kernel for each selected M, N, K."""

import argparse
import csv
import ctypes
import statistics
import sys
import threading
from dataclasses import replace
from pathlib import Path

import flydsl.compiler as flyc
import torch

from fp8_gemm_gfx1201 import Config, best_config, compile_gemm, fp8_gemm, preshuffle_b

SHAPES = (
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 8192),
    (16384, 16384, 16384),
    (16384, 16384, 32768),
)
ITERS = (1000, 200, 150, 60, 60)
HIP = ("hip_k128_gn8", "hip_k128_gm8", "hip_k64_gn8")
FIELDS = ["M", "N", "K", "kernel", "slots", "warmup", "iters", "round", "ms", "tflops"]
CLOCK_FIELDS = ["mean_MHz", "mean_W", "samples"]
# RX 9070 XT dense FP8. The hardware roof at 2.97 GHz boost is 389.28 TFLOPS.
TFLOPS_PER_MHZ = 64 * 2048 * 1e-6


def reference():
    path = Path(__file__).resolve().parent / "build/libfp8_ref.so"
    if not path.exists():
        raise SystemExit("Build libfp8_ref.so first (see Section 8.3 of the FP8 GEMM investigation)")
    lib = ctypes.CDLL(str(path))
    for func in [lib.init_slot, lib.run_hip]:
        func.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        func.restype = ctypes.c_int
    return lib


def check(status):
    if status:
        raise RuntimeError(f"HIP launch error {status}")


def make_slots(lib, shape, vectorized):
    m, n, k = shape
    stream = torch.cuda.current_stream()
    problem = (m + n) * k + 2 * m * n
    count = max(2, (512 * 1024**2 + problem - 1) // problem)
    slots, v4_slots = [], []
    b = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="cuda")
    for i in range(count):
        a = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda")
        packed = torch.empty_like(b)
        sa = torch.empty(m, device="cuda", dtype=torch.float32)
        sb = torch.empty(n, device="cuda", dtype=torch.float32)
        c = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        check(
            lib.init_slot(*(t.data_ptr() for t in (a, b, packed, sa, sb)), m, n, k, i, stream.cuda_stream)
        )
        slots.append((c, a.view(torch.int32), packed.view(torch.int32), sa, sb, stream))
        if vectorized:
            # Pack from the very same unshuffled weights before b is reused.
            v4 = preshuffle_b(b, vectorized=True).view(torch.int32).view(n, k // 4)
            v4_slots.append((c, a.view(torch.int32), v4, sa, sb, stream))
    return slots, v4_slots


def hip_launch(lib, shape, slots, variant):
    args = [(*(t.data_ptr() for t in slot[:5]), *shape, variant, slot[5].cuda_stream) for slot in slots]
    return lambda i: check(lib.run_hip(*args[i]))


def fly_launch(shape, slots, cfg):
    fn = flyc.compile(compile_gemm(*shape, cfg), *slots[0])
    return lambda i: fn(*slots[i])


def time_ms(fn, count, cold, iters):
    for i in range(cold):
        fn(i % count)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for i in range(iters):
        fn(i % count)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def check_accuracy(lib):
    """Check the Python packer and public launcher against HIP and an unpacked GEMM."""
    m = n = k = 512
    a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
    packed = torch.empty_like(b)
    sa = torch.empty(m, device="cuda", dtype=torch.float32)
    sb = torch.empty(n, device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream()
    check(lib.init_slot(*(t.data_ptr() for t in (a, b, packed, sa, sb)), m, n, k, 0, stream.cuda_stream))
    hip = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    hip_launch(lib, (m, n, k), [(hip, a, packed, sa, sb, stream)], 0)(0)
    for vectorized in (False, True):
        packed_b = preshuffle_b(b, vectorized=vectorized)
        if not vectorized and not torch.equal(
            packed_b.view(torch.uint8).view_as(packed), packed.view(torch.uint8)
        ):
            raise AssertionError("Packed B differs from HIP")
        for ping_pong in (False, True):
            cfg = Config(ping_pong=ping_pong, vectorized=vectorized)
            out = fp8_gemm(a, packed_b, sa, sb, config=cfg)
            if not torch.equal(out.view(torch.int16), hip.view(torch.int16)):
                raise AssertionError(f"BF16 result differs from HIP ({cfg})")
    ref = (a.float() @ b.float().T) * sa[:, None] * sb[None, :]
    torch.testing.assert_close(out.float(), ref, rtol=0.004, atol=1e-4)
    err = (ref - out).abs()
    rel = (err / ref.abs().clamp_min(1.0)).max().item()
    print(
        f"512^3 PASS, packed B and BF16 bits match HIP, "
        f"max_abs={err.max().item():.7f}, max_scaled_error={rel:.7f}",
        file=sys.stderr,
    )


def check_pipeline():
    # K = 2, 4 and 6 tiles exercise the drain alone and one or two loop iterations.
    for bk, tiles in ((64, 2), (128, 2), (128, 4), (128, 6)):
        m, n, k = 256, 1024, bk * tiles
        torch.manual_seed(k)
        a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn((n, k), device="cuda").to(torch.float8_e4m3fn)
        sa = torch.rand(m, device="cuda")
        sb = torch.rand(n, device="cuda")
        ref = (a.float() @ b.float().T) * sa[:, None] * sb[None, :]
        for vectorized in (False, True):
            weights = preshuffle_b(b, vectorized=vectorized)
            cfg = Config(bn=512, bk=bk, ping_pong=True, vectorized=vectorized)
            out = fp8_gemm(a, weights, sa, sb, config=cfg)
            torch.testing.assert_close(out.float(), ref, rtol=0.004, atol=1e-4)
            try:
                fp8_gemm(a, weights, sa, sb, config=replace(cfg, vectorized=not vectorized))
            except ValueError as error:
                if "Config.vectorized" not in str(error):
                    raise
            else:
                raise AssertionError("Accepted mismatched B packing")
    print("Ping-pong loop boundaries and packing checks PASS", file=sys.stderr)


def pipeline_candidates(shape, sweep, gn2=False):
    k = shape[2]
    # Keep the first experiment's winning block fixed across the four cases.
    base = Config(bn=512, group=2) if gn2 else Config(bn=256 if k == 32768 else 512)
    yield base
    yield replace(base, vectorized=True)
    yield replace(base, ping_pong=True)
    both = replace(base, vectorized=True, ping_pong=True)
    yield both
    if gn2:
        return
    if sweep:
        yield replace(both, group=2)
        other = replace(both, bn=512 if base.bn == 256 else 256)
        yield other
        yield replace(other, group=2)
    # Also retest sweep winners that used a different tile or grouping.
    elif shape == (8192, 8192, 8192):
        yield replace(both, bn=256)
    elif k == 32768:
        yield replace(both, bn=512, group=2)


def tuned_config(shape):
    # Only the long-K winner uses HIP-compatible weight packing.
    return best_config(*shape, vectorized=shape != (16384, 16384, 32768))


def padding_candidates(shape, sweep=False):
    cfg = tuned_config(shape)
    for pad in ((2, 1, 17, 3, 5, 7, 15) if sweep else (2, 7)):
        yield replace(cfg, pad=pad)


def candidates():
    # Screen the tile, K32 prefetch distance, grid order and compiler fence.
    yield Config(bm=64)
    yield Config(bn=128)
    yield Config(bn=512)
    yield Config(bk=64)
    yield Config(fence=False)
    yield Config(ahead=1)
    for ahead in (2, 3):
        for group in (4, 8, 16, -8):
            yield Config(group=group, ahead=ahead)


def validate(slots, functions, all_slots):
    # Poison C before each candidate. Otherwise missing stores could appear
    # correct when sharing an output allocation with the previous launch.
    for i, (c, *_) in enumerate(slots):
        if i and not all_slots:
            break
        c.fill_(float("nan"))
        functions[HIP[0]](i)
        ref = c.clone()
        if not torch.isfinite(ref).all():
            raise AssertionError("Non-finite HIP reference")
        for name, fn in functions.items():
            if name == HIP[0]:
                continue
            c.fill_(float("nan"))
            fn(i)
            if not torch.equal(c.view(torch.int16), ref.view(torch.int16)):
                raise AssertionError(f"{name} differs from HIP in slot {i}")


def benchmark(lib, idx, sweep, rounds, writer, pipeline, gn2, hwmon, padding=False, lookahead=None):
    shape = SHAPES[idx]
    m, n, k = shape
    flops = 2 * m * n * k
    hip_variants = (0,)
    if pipeline:
        if lookahead:
            base = tuned_config(shape)
            configs = (replace(base, ahead=depth) for depth in lookahead)
        elif padding:
            configs = padding_candidates(shape, sweep)
        else:
            configs = pipeline_candidates(shape, sweep, gn2)
    elif sweep:
        hip_variants = (1, 2, 0)
        configs = candidates()
    else:
        configs = (tuned_config(shape),)
    configs = tuple(configs)
    slots, v4_slots = make_slots(lib, shape, any(cfg.vectorized for cfg in configs))
    functions = {HIP[i]: hip_launch(lib, shape, slots, i) for i in hip_variants}
    for cfg in configs:
        functions[f"fly_{cfg}"] = fly_launch(shape, v4_slots if cfg.vectorized else slots, cfg)
    validate(slots, functions, all_slots=not sweep)
    if pipeline:
        del functions[HIP[0]]  # HIP is only a correctness oracle for this experiment.
    print(f"{shape} PASS, checked {1 if sweep else len(slots)} slot(s)", file=sys.stderr)
    if sweep:
        iters = max(3, int(35e12 / flops))
        cold = max(2, iters // 2)
    else:
        cold, iters = 80, ITERS[idx]
    samples = {name: [] for name in functions}
    for r in range(rounds):
        for name in functions if r % 2 == 0 else reversed(functions):
            ms, clocks = measure_block(functions[name], len(slots), cold, iters, hwmon)
            samples[name].append(ms)
            writer.writerow(
                [
                    m,
                    n,
                    k,
                    name,
                    len(slots),
                    cold,
                    iters,
                    r + 1,
                    f"{ms:.7f}",
                    f"{flops / (ms * 1e9):.3f}",
                    *clocks,
                ]
            )
            sys.stdout.flush()
    for backend in ("hip", "fly"):
        times = {
            name: statistics.median(vals) for name, vals in samples.items() if name.startswith(backend)
        }
        if not times:
            continue
        best = min(times, key=times.get)
        print(f"{best} {flops / (times[best] * 1e9):.2f} TFLOPS", file=sys.stderr)


def benchmark_peak(lib, indices, rounds, hwmon):
    """Confirm the selected paths, sampling clocks only inside timed blocks."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([*FIELDS, "spec_percent", *CLOCK_FIELDS, "clock_percent"])
    for r in range(rounds):
        for idx in indices if r % 2 == 0 else reversed(indices):
            shape = SHAPES[idx]
            m, n, k = shape
            cfg = tuned_config(shape)
            slots, v4_slots = make_slots(lib, shape, cfg.vectorized)
            fn = fly_launch(shape, v4_slots if cfg.vectorized else slots, cfg)
            validate(slots, {HIP[0]: hip_launch(lib, shape, slots, 0), str(cfg): fn}, all_slots=True)
            ms, clocks = measure_block(fn, len(slots), 80, ITERS[idx], hwmon)
            rate = 2 * m * n * k / (ms * 1e9)
            spec = 100 * rate / (TFLOPS_PER_MHZ * 2970)
            if clocks:
                clocks.append(round(100 * rate / (TFLOPS_PER_MHZ * clocks[0]), 2))
            else:
                clocks = ["", "", 0, ""]
            writer.writerow(
                [
                    m,
                    n,
                    k,
                    f"fly_{cfg}",
                    len(slots),
                    80,
                    ITERS[idx],
                    r + 1,
                    f"{ms:.7f}",
                    f"{rate:.3f}",
                    f"{spec:.2f}",
                    *clocks,
                ]
            )
            sys.stdout.flush()
            del fn, slots, v4_slots


def measure_block(fn, count, cold, iters, hwmon):
    samples = []
    if hwmon is None:
        return time_ms(fn, count, cold, iters), samples
    for i in range(cold):
        fn(i % count)
    torch.cuda.synchronize()
    done = threading.Event()

    def sample():
        while not done.wait(0.1):
            try:
                mhz = int((hwmon / "freq1_input").read_text()) / 1e6
                watts = int((hwmon / "power1_average").read_text()) / 1e6
            except OSError:
                continue
            samples.append((mhz, watts))

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        ms = time_ms(fn, count, 0, iters)
    finally:
        done.set()
        sampler.join()
    if not samples or not any(mhz > 0 for mhz, _ in samples):
        raise RuntimeError(f"Could not sample freq1_input and power1_average under {hwmon}")
    freq, power = map(statistics.mean, zip(*samples))
    return ms, [round(freq, 1), round(power, 1), len(samples)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="only check accuracy, loop boundaries and packing"
    )
    parser.add_argument(
        "--pipeline", action="store_true", help="compare FlyDSL ping-pong and vector stores"
    )
    parser.add_argument(
        "--peak", action="store_true", help="time recommended RX 9070 XT kernels vs spec peak"
    )
    parser.add_argument(
        "--hwmon", type=Path, help="GPU hwmon directory for --peak, --padding, --lookahead or --gn2"
    )
    parser.add_argument("--gn2", action="store_true", help="isolate BN 512, N group 2 on the K=32768 shape")
    parser.add_argument("--sweep", action="store_true", help="short configuration search")
    parser.add_argument("--rounds", type=int, help="alternate forward and reverse runs")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--mnk", nargs=3, type=int, metavar=("M", "N", "K"), help="select a tuned matrix shape"
    )
    selection.add_argument("--shape", choices=range(len(SHAPES)), type=int, help="zero-based shape index")
    parser.add_argument("--padding", action="store_true", help="compare LDS row padding on FlyDSL only")
    parser.add_argument(
        "--lookahead",
        type=int,
        nargs="+",
        choices=range(1, 5),
        metavar="K32_BLOCKS",
        help="compare B-prefetch distances (1 to 4) on each shape's selected schedule and packing",
    )
    args = parser.parse_args()
    if args.mnk is not None:
        shape = tuple(args.mnk)
        if shape not in SHAPES:
            supported = ", ".join("×".join(map(str, dims)) for dims in SHAPES)
            parser.error(f"No tuned configuration for {shape}. Tuned M×N×K shapes are {supported}")
        args.shape = SHAPES.index(shape)
    if args.padding or args.lookahead:
        if args.pipeline or args.gn2 or args.check or (args.padding and args.lookahead):
            parser.error("Select one of --padding, --lookahead, --pipeline, --gn2 or --check")
        args.pipeline = True
    if args.hwmon and not (args.peak or args.gn2 or args.padding or args.lookahead):
        parser.error("--hwmon requires --peak, --gn2, --padding or --lookahead")
    if args.peak and (args.sweep or args.pipeline or args.gn2 or args.check):
        parser.error("--peak is a separate measurement mode")
    if args.gn2:
        if args.shape not in (None, 4):
            parser.error("--gn2 is specific to shape 4")
        args.pipeline = True
        args.shape = 4
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        parser.error("Set HIP_VISIBLE_DEVICES to the RX 9070 XT")
    lib = reference()
    if args.check or args.peak or args.sweep or args.pipeline:
        check_accuracy(lib)
    if args.check:
        check_pipeline()
        return
    indices = range(len(SHAPES)) if args.shape is None else [args.shape]
    if args.peak:
        benchmark_peak(lib, indices, args.rounds or 2, args.hwmon)
        return
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS + (CLOCK_FIELDS if args.hwmon else []))
    for idx in indices:
        benchmark(
            lib,
            idx,
            args.sweep,
            args.rounds or (3 if args.sweep else 2),
            writer,
            args.pipeline,
            args.gn2,
            args.hwmon,
            args.padding,
            args.lookahead,
        )


if __name__ == "__main__":
    main()
