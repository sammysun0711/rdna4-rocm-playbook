#!/usr/bin/env bash
set -euo pipefail

# Synchronized FP8 GEMM Benchmark + amd-smi Power/Clock/Thermal Analyzer for gfx1201 (RX 9070 XT)
# Generates a complete Markdown report: fp8-gemm-power-clock-analysis.md

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID="${GPU_ID:-0}"
ROTATING_MIB="${ROTATING_MIB:-512}"
COLD_ITERS="${COLD_ITERS:-80}"
MIN_SLOTS="${MIN_SLOTS:-2}"
ITERS_OVERRIDE="${ITERS_OVERRIDE:-0}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.5}"
SRC_HIP="${SRC_HIP:-${SCRIPT_DIR}/fp8_gemm_gfx1201.hip}"
BENCH_BIN="${BENCH_BIN:-${SCRIPT_DIR}/build/fp8_gemm_gfx1201}"
OUT_MD="${OUT_MD:-${SCRIPT_DIR}/../../logs/9070xt-1216-fp8-gemm/fp8-gemm-power-clock-analysis.md}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]
  --gpu <id>             GPU index for amd-smi (default: ${GPU_ID})
  --rotating <MiB>       Rotating buffer size in MiB (default: ${ROTATING_MIB})
  --cold_iters <N>       Warmup iterations per config (default: ${COLD_ITERS})
  --min_slots <N>        Minimum rotating buffer slots (default: ${MIN_SLOTS})
  --iters <N>            Override timed iterations for all shapes (0 = auto, default: ${ITERS_OVERRIDE})
  --interval <sec>       amd-smi polling interval in seconds (default: ${SAMPLE_INTERVAL})
  --bench_bin <path>     Path to benchmark binary (default: ${BENCH_BIN})
  --output <path>        Output markdown report path (default: ${OUT_MD})
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)         GPU_ID="$2"; shift 2 ;;
        --rotating)    ROTATING_MIB="$2"; shift 2 ;;
        --cold_iters)  COLD_ITERS="$2"; shift 2 ;;
        --min_slots)   MIN_SLOTS="$2"; shift 2 ;;
        --iters)       ITERS_OVERRIDE="$2"; shift 2 ;;
        --interval)    SAMPLE_INTERVAL="$2"; shift 2 ;;
        --bench_bin)   BENCH_BIN="$2"; shift 2 ;;
        --output)      OUT_MD="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Auto-build benchmark binary if missing or stale
if [[ ! -x "$BENCH_BIN" || ( -f "$SRC_HIP" && "$SRC_HIP" -nt "$BENCH_BIN" ) ]]; then
    mkdir -p "$(dirname "$BENCH_BIN")"
    echo "[*] Compiling ${SRC_HIP} -> ${BENCH_BIN} ..."
    hipcc -O3 --offload-arch=gfx1201 "$SRC_HIP" -o "$BENCH_BIN"
fi

BENCH_ARGS=(--rotating "$ROTATING_MIB" --cold_iters "$COLD_ITERS" --min_slots "$MIN_SLOTS" --back_to_back)
if [[ "$ITERS_OVERRIDE" -gt 0 ]]; then
    BENCH_ARGS+=(--iters "$ITERS_OVERRIDE")
fi

echo "[*] Running benchmark: ${BENCH_BIN} ${BENCH_ARGS[*]}"
echo "[*] Monitoring GPU ${GPU_ID} via amd-smi every ${SAMPLE_INTERVAL}s -> ${OUT_MD}"

GPU_ID="$GPU_ID" \
SAMPLE_INTERVAL="$SAMPLE_INTERVAL" \
BENCH_BIN="$BENCH_BIN" \
BENCH_ARGS_STR="${BENCH_ARGS[*]}" \
OUT_MD="$OUT_MD" \
ROTATING_MIB="$ROTATING_MIB" \
COLD_ITERS="$COLD_ITERS" \
MIN_SLOTS="$MIN_SLOTS" \
python3 - <<'PYEOF'
import datetime
import os
import re
import statistics
import subprocess
import threading
import time

gpu_id = os.environ["GPU_ID"]
interval = float(os.environ["SAMPLE_INTERVAL"])
bench_bin = os.environ["BENCH_BIN"]
bench_args = os.environ["BENCH_ARGS_STR"].split()
out_md = os.environ["OUT_MD"]
rotating_mib = os.environ["ROTATING_MIB"]
cold_iters = os.environ["COLD_ITERS"]
min_slots = os.environ["MIN_SLOTS"]

def parse_num(s):
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None

def query_smi():
    out = subprocess.check_output(["amd-smi", "metric", "-g", gpu_id, "-c", "-p", "-t"], text=True)
    data = {
        "sclk": None, "mclk": None, "power": None, "volt": None,
        "edge": None, "hotspot": None, "mem_t": None, "throttle": "N/A",
    }
    section = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("GFX_0:"): section = "GFX"
        elif s.startswith("MEM_0:"): section = "MEM"
        elif s.startswith("POWER:"): section = "PWR"
        elif s.startswith("TEMPERATURE:"): section = "TEMP"
        elif s.startswith(("VCLK_", "DCLK_", "FCLK_", "SOCCLK_")): section = "OTHER"

        if section == "GFX" and s.startswith("CLK:"):
            data["sclk"] = parse_num(s.split(":", 1)[1])
        elif section == "MEM" and s.startswith("CLK:"):
            data["mclk"] = parse_num(s.split(":", 1)[1])
        elif section == "PWR" and s.startswith("SOCKET_POWER:"):
            data["power"] = parse_num(s.split(":", 1)[1])
        elif section == "PWR" and s.startswith("GFX_VOLTAGE:"):
            data["volt"] = parse_num(s.split(":", 1)[1])
        elif section == "PWR" and s.startswith("THROTTLE_STATUS:"):
            data["throttle"] = s.split(":", 1)[1].strip()
        elif section == "TEMP" and s.startswith("EDGE:"):
            data["edge"] = parse_num(s.split(":", 1)[1])
        elif section == "TEMP" and s.startswith("HOTSPOT:"):
            data["hotspot"] = parse_num(s.split(":", 1)[1])
        elif section == "TEMP" and s.startswith("MEM:"):
            data["mem_t"] = parse_num(s.split(":", 1)[1])
    return data

def get_gpu_name():
    try:
        out = subprocess.check_output(["amd-smi", "static", "-g", gpu_id, "-a"], text=True)
        for line in out.splitlines():
            if "MARKET_NAME:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "AMD Radeon RX 9070 XT (gfx1201)"

gpu_name = get_gpu_name()
t0 = time.time()
cur_phase = ["IDLE (pre)"]
cur_kernel = [None]
records = []
smi_errors = []
stop_flag = False

def monitor_loop():
    while not stop_flag:
        dt = time.time() - t0
        phase_before = cur_phase[0]
        kernel_before = cur_kernel[0]
        try:
            m = query_smi()
            # Discard kernel label if phase/kernel transitioned while query_smi() was executing
            phase_after = cur_phase[0]
            kernel_after = cur_kernel[0]
            m["t"] = dt
            m["phase"] = phase_before
            m["kernel"] = kernel_before if (phase_before == phase_after and kernel_before == kernel_after) else None
            records.append(m)
        except Exception as exc:
            smi_errors.append(str(exc))
        time.sleep(interval)

th = threading.Thread(target=monitor_loop, daemon=True)
th.start()
time.sleep(max(1.0, interval))

raw_lines = []
accuracy_line = ""
bench_rows = []  # (shape, problem_mib, slots, kernel, mean_ms, mean_tflops, med_ms, med_tflops, p10, p90)
cur_shape = None
cur_prob = ""

env = os.environ.copy()
env["HIP_VISIBLE_DEVICES"] = gpu_id

proc = subprocess.Popen(
    [bench_bin] + bench_args,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
)
for line in proc.stdout:
    line = line.rstrip()
    if line.startswith("[BEGIN_KERNEL] "):
        cur_kernel[0] = line[len("[BEGIN_KERNEL] "):].strip()
        continue
    elif line.startswith("[END_KERNEL] "):
        cur_kernel[0] = None
        continue
    print(line, flush=True)
    raw_lines.append(line)
    if line.startswith("Accuracy check"):
        accuracy_line = line
    elif line.startswith("=== Shape"):
        m = re.search(r"Shape (\S+) \| problem=([^|]+)\|", line)
        if m:
            cur_shape = m.group(1)
            cur_prob = m.group(2).strip()
            cur_phase[0] = cur_shape
            cur_kernel[0] = None
    elif cur_shape and "TFLOPS" in line and "slots=" in line:
        m = re.match(
            r"\s*(\S+\s+\S+)\s*\|\s*slots=\s*(\d+)\s*\|\s*mean\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+TFLOPS\)\s*\|\s*med\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+TFLOPS\)\s*\|\s*p10=([\d.]+)\s+p90=([\d.]+)",
            line
        )
        if m:
            bench_rows.append({
                "shape": cur_shape,
                "prob": cur_prob,
                "kernel": m.group(1).strip(),
                "slots": int(m.group(2)),
                "mean_ms": float(m.group(3)),
                "mean_tflops": float(m.group(4)),
                "med_ms": float(m.group(5)),
                "med_tflops": float(m.group(6)),
                "p10_ms": float(m.group(7)),
                "p90_ms": float(m.group(8)),
            })

rc = proc.wait()
cur_phase[0] = "IDLE (post)"
time.sleep(max(1.5, interval * 1.5))
stop_flag = True
th.join()

if rc != 0:
    raise SystemExit(f"Benchmark exited with code {rc}")
if not records:
    err_detail = f" (last error: {smi_errors[-1]})" if smi_errors else ""
    raise SystemExit(f"Telemetry capture failed: 0 amd-smi samples collected{err_detail}")

# Aggregate telemetry per (shape, kernel) timed interval, with fallback to per-shape
by_shape = {}
by_shape_kernel = {}
for r in records:
    sh = r["phase"]
    if sh.startswith("IDLE"):
        continue
    by_shape.setdefault(sh, []).append(r)
    if r.get("kernel"):
        by_shape_kernel.setdefault((sh, r["kernel"]), []).append(r)

# Pick best kernel per shape
best_by_shape = {}
for row in bench_rows:
    sh = row["shape"]
    if sh not in best_by_shape or row["mean_tflops"] > best_by_shape[sh]["mean_tflops"]:
        best_by_shape[sh] = row

def fmt(v, unit="", dec=0):
    if v is None:
        return "N/A"
    return f"{v:.{dec}f}{unit}"

now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
total_dur = records[-1]["t"] if records else 0.0

md = []
md.append(f"# FP8 GEMM Power, Clock & Thermal Analysis (`gfx1201`)")
md.append("")
md.append(f"- **Generated:** {now_str}")
md.append(f"- **GPU:** {gpu_name} (index `{gpu_id}`, 64 CUs, 2048 FP8 FLOPs/cycle/CU, 389.3 TFLOPS @ 2.97 GHz spec)")
md.append(f"- **Command:** `{bench_bin} {' '.join(bench_args)}`")
md.append(f"- **Run Duration:** {total_dur:.1f}s (`amd-smi` interval: {interval}s, {len(records)} samples)")
if accuracy_line:
    md.append(f"- **Numerical Accuracy:** `{accuracy_line}`")
md.append("")

md.append("## 1. Per-Shape Peak Throughput vs. Power & Clock Summary")
md.append("")
md.append("| Shape | Best Kernel | Slots | Mean TFLOPS | Med TFLOPS | p10–p90 (ms) | Mean SCLK | Roof @ SCLK | WMMA Eff. | Mean Power | TFLOPS/W | Peak Hotspot / Mem |")
md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

for sh, best in best_by_shape.items():
    # Use only samples collected strictly during the winning kernel's timed interval (no cross-config fallback)
    srecs = by_shape_kernel.get((sh, best["kernel"]), [])
    # Filter to active compute samples (>=150 W) so hipMalloc/init pauses don't skew SCLK/Power
    active_srecs = [r for r in srecs if r["power"] is not None and r["power"] >= 150.0] or srecs
    sclks = [r["sclk"] for r in active_srecs if r["sclk"] is not None]
    pwrs  = [r["power"] for r in active_srecs if r["power"] is not None]
    hots  = [r["hotspot"] for r in active_srecs if r["hotspot"] is not None]
    mems  = [r["mem_t"] for r in active_srecs if r["mem_t"] is not None]
    mean_sclk = statistics.mean(sclks) if sclks else None
    mean_pwr  = statistics.mean(pwrs) if pwrs else None
    roof = (64.0 * 2048.0 * (mean_sclk * 1e6) / 1e12) if mean_sclk else None
    eff = (100.0 * best["mean_tflops"] / roof) if roof else None
    tpw = (best["mean_tflops"] / mean_pwr) if (mean_pwr and mean_pwr > 0) else None
    peak_hot = max(hots) if hots else None
    peak_mem = max(mems) if mems else None
    md.append(
        f"| `{sh}` | `{best['kernel']}` | {best['slots']} | **{best['mean_tflops']:.2f}** | "
        f"{best['med_tflops']:.2f} | `{best['p10_ms']:.3f}–{best['p90_ms']:.3f}` | "
        f"{fmt(mean_sclk, ' MHz')} | {fmt(roof, ' T', 1)} | **{fmt(eff, '%', 1)}** | "
        f"{fmt(mean_pwr, ' W')} | **{fmt(tpw, '', 2)}** | {fmt(peak_hot, '°C')} / {fmt(peak_mem, '°C')} |"
    )

md.append("")
md.append("## 2. All Kernel Benchmark Results")
md.append("")
md.append("| Shape | Problem Size | Kernel | Slots | Mean (ms) | Mean TFLOPS | Median (ms) | Median TFLOPS | p10–p90 (ms) |")
md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
for r in bench_rows:
    md.append(
        f"| `{r['shape']}` | {r['prob']} | `{r['kernel']}` | {r['slots']} | "
        f"{r['mean_ms']:.3f} | **{r['mean_tflops']:.2f}** | {r['med_ms']:.3f} | "
        f"{r['med_tflops']:.2f} | `{r['p10_ms']:.3f}–{r['p90_ms']:.3f}` |"
    )

md.append("")
md.append("## 3. Synchronized Power, Frequency & Thermal Timeline")
md.append("")
md.append("| t (s) | Phase / Shape | SCLK | MCLK | Socket Power | `V_gfx` | Edge | Hotspot | Mem Temp | Throttle |")
md.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
prev_phase = None
step = max(1, len(records) // 45)
for i, r in enumerate(records):
    if r["phase"] != prev_phase or i % step == 0 or i == len(records) - 1:
        md.append(
            f"| {r['t']:.1f} | `{r['phase']}` | {fmt(r['sclk'], ' MHz')} | {fmt(r['mclk'], ' MHz')} | "
            f"{fmt(r['power'], ' W')} | {fmt(r['volt'], ' mV')} | {fmt(r['edge'], ' °C')} | "
            f"{fmt(r['hotspot'], ' °C')} | {fmt(r['mem_t'], ' °C')} | `{r['throttle']}` |"
        )
        prev_phase = r["phase"]

active_recs = [r for r in records if not r["phase"].startswith("IDLE")]
if active_recs:
    all_pwr = [r["power"] for r in active_recs if r["power"] is not None]
    all_sclk = [r["sclk"] for r in active_recs if r["sclk"] is not None]
    all_volt = [r["volt"] for r in active_recs if r["volt"] is not None]
    all_hot = [r["hotspot"] for r in active_recs if r["hotspot"] is not None]
    all_mem = [r["mem_t"] for r in active_recs if r["mem_t"] is not None]
    all_thr = sorted({r["throttle"] for r in active_recs if r.get("throttle")})
    md.append("")
    md.append("## 4. Key Telemetry Takeaways")
    md.append("")
    if all_pwr:
        thr_str = f"; `amd-smi` throttle status reported `{', '.join(all_thr)}`" if all_thr else ""
        md.append(f"- **Observed Socket Power:** Active samples ranged **{min(all_pwr):.0f}–{max(all_pwr):.0f} W** (median **{statistics.median(all_pwr):.0f} W**){thr_str}.")
    if all_sclk:
        volt_str = f" at `V_gfx` **{min(all_volt):.0f}–{max(all_volt):.0f} mV**" if all_volt else ""
        md.append(f"- **Sustained Clocks & Voltage:** Active SCLK ranged **{min(all_sclk):.0f}–{max(all_sclk):.0f} MHz** (median **{statistics.median(all_sclk):.0f} MHz**){volt_str}.")
    if all_hot or all_mem:
        hot_str = f"**{max(all_hot):.0f} °C**" if all_hot else "`N/A`"
        mem_str = f"**{max(all_mem):.0f} °C**" if all_mem else "`N/A`"
        md.append(f"- **Thermal Envelope:** Peak Hotspot reached {hot_str} and Peak Memory reached {mem_str}.")

os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
with open(out_md, "w") as f:
    f.write("\n".join(md) + "\n")

print(f"\n[*] Report successfully written to: {out_md}")
PYEOF
