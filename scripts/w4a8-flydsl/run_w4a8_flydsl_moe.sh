#!/usr/bin/env bash
# Run bench_w4a8_flydsl_moe.py in a container of the MXFP4 report's environment and print it next
# to the report's arms (summary.jsonl of run_pr74379_pr72625_mxfp4_moe.sh).
# Usage: scripts/w4a8-flydsl/run_w4a8_flydsl_moe.sh [extra bench args, e.g. --M 1 --M 8192]
set -euo pipefail
LAB=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CONTAINER=${CONTAINER:-w4a8-pr72625}   # any container of the report image (FlyDSL 0.5.5 + vLLM)
OUT=${OUT:-$LAB/logs/w4a8-flydsl-r9700}
REPORT=${REPORT:-$LAB/logs/pr74379-pr72625-mxfp4-moe-r9700/summary.jsonl}
mkdir -p "$OUT"
docker exec "$CONTAINER" rm -rf /tmp/w4a8 && docker exec "$CONTAINER" mkdir -p /tmp/w4a8
docker cp -q "$LAB/scripts/w4a8-flydsl/w4a8_moe_rdna4.py" "$CONTAINER:/tmp/w4a8/"
docker cp -q "$LAB/scripts/w4a8-flydsl/bench_w4a8_flydsl_moe.py" "$CONTAINER:/tmp/w4a8/"
rm -f "$OUT/flydsl-w4a8.jsonl"
docker exec -w /tmp "$CONTAINER" python3 /tmp/w4a8/bench_w4a8_flydsl_moe.py --out /tmp/w4a8/r.jsonl "$@" \
    2>&1 | grep -v queue-intercept | tee "$OUT/console.log"
docker cp -q "$CONTAINER:/tmp/w4a8/r.jsonl" "$OUT/flydsl-w4a8.jsonl"
docker exec "$CONTAINER" rm -rf /tmp/w4a8
python3 - "$OUT/flydsl-w4a8.jsonl" "$REPORT" <<'PY'
import json, os, sys


def workload(rows):
    """E, N, K, top-k, routings and weight sets of a log's rows, which must agree (rows without
    the shape fields ran the default problem)."""
    w = {tuple(r.get(k, d) for k, d in (("E", 256), ("N", 256), ("K", 2048), ("topk", 8)))
         + (r["routings"], r["weight_sets"]) for r in rows}
    if len(w) != 1:
        raise SystemExit(f"mixed workloads: {w}")
    return w.pop()


fly = [json.loads(l) for l in open(sys.argv[1])]
# the report arms' logs are next to their summary: compare only runs of the same workload
rep_wl = workload(json.loads(l) for l in open(os.path.join(os.path.dirname(sys.argv[2]), "74379.jsonl")))
rep = {}
if rep_wl != workload(fly):
    print(f"no comparison: {sys.argv[2]} is for {rep_wl}, this run for {workload(fly)} (E, N, K, "
          "top-k, routings, weight sets); set REPORT to a summary of the same setup, e.g. "
          "logs/pr74379-pr72625-mxfp4-moe-r9700/ws16/summary.jsonl for 16 weight sets", file=sys.stderr)
else:
    rep = {json.loads(l)["M"]: json.loads(l) for l in open(sys.argv[2])}
print(f"{'M':>5} {'roof':>8} {'mem+cmp':>8} {'flydsl':>9} {'%roof':>6} {'/sum':>5} | {'W4A8':>8} {'W4A4':>8} {'FP8best':>8} | {'vsW4A8':>6} {'vsW4A4':>6} {'vsFP8':>6}")
for r in fly:
    q = rep.get(r["M"], {})
    w8, w4, f8 = q.get("74379_median_us"), q.get("72625_median_us"), q.get("fp8_best_us")
    us = r["median_us"]
    fmt = lambda v: f"{v:8.1f}" if v else "       -"  # noqa: E731
    sp = lambda v: f"{v / us:5.2f}x" if v else "     -"  # noqa: E731
    print(f"{r['M']:5d} {r['roofline_us']:8.1f} {r['mem_us'] + r['compute_us']:8.1f} {us:9.2f} "
          f"{100 * r['roofline_frac']:5.1f}% {r['vs_mem_plus_compute']:5.2f} | {fmt(w8)} {fmt(w4)} {fmt(f8)} | "
          f"{sp(w8)} {sp(w4)} {sp(f8)}")
PY
