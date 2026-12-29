#!/usr/bin/env bash
# W4A8-W4A4-W4A4-W4A8 run of bench_pr74379_pr72625_mxfp4_moe.py, one fresh process per arm run.
# See docs/mxfp4-moe-r9700-pr74379-pr72625-repro.md. The containers must already exist with the
# vLLM builds from section 3 of that doc; this script checks the builds and never creates or
# removes containers.
set -euo pipefail

LAB=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PR74379_CONTAINER=${PR74379_CONTAINER:-w4a8-pr74379}
PR72625_CONTAINER=${PR72625_CONTAINER:-w4a8-pr72625}
# git hash each container's vLLM version must carry (0.xx+<hash>.rocm101)
PR74379_BUILD=${PR74379_BUILD:-ge75320613}
PR72625_BUILD=${PR72625_BUILD:-g74269ba74}
OUT=${OUT:-$LAB/logs/pr74379-pr72625-mxfp4-moe-r9700}
# FP8 results to compare with: summary.jsonl of run_pr74902_pr75022_fp8_moe.sh
FP8_SUMMARY=${FP8_SUMMARY:-$LAB/logs/pr74902-pr75022-fp8-moe-r9700/summary.jsonl}
MS=${MS:-1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192}
ROUTINGS=${ROUTINGS:-32}
WEIGHT_SETS=${WEIGHT_SETS:-2}
TRIALS=${TRIALS:-10}

SCRIPT="$LAB/scripts/vllm/bench_pr74379_pr72625_mxfp4_moe.py"
BENCH=/tmp/bench_pr74379_pr72625_mxfp4_moe.py
CONSOLE="$OUT/console.log"
mkdir -p "$OUT"

check_container() {
    local name=$1 build=$2 running version
    if ! running=$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null); then
        echo "container $name not found; create it as in section 3 of the report" >&2
        exit 1
    fi
    [[ $running == true ]] || docker start "$name" >/dev/null
    version=$(docker exec -w /tmp "$name" python3 -c 'from importlib.metadata import version; print(version("vllm"))')
    if [[ $version != *"+$build."* ]]; then
        echo "$name has vLLM $version, expected a +$build build" >&2
        exit 1
    fi
    echo "$name: vLLM $version"
}

check_container "$PR74379_CONTAINER" "$PR74379_BUILD"
check_container "$PR72625_CONTAINER" "$PR72625_BUILD"
[[ -f $FP8_SUMMARY ]] || { echo "FP8 summary $FP8_SUMMARY not found" >&2; exit 1; }

# The benchmark appends to --out, so start from empty logs on both sides.
rm -f "$CONSOLE" "$OUT"/{74379,72625,summary}.jsonl
for c in "$PR74379_CONTAINER" "$PR72625_CONTAINER"; do
    docker cp -q "$SCRIPT" "$c:$BENCH"
    docker exec "$c" rm -f /tmp/mxfp4-{74379,72625}.jsonl
done

ARGS=()
IFS=',' read -ra ms <<< "$MS"
for m in "${ms[@]}"; do ARGS+=(--M "$m"); done

bench() {  # bench <container> <arm>
    docker exec -w /tmp "$1" python3 "$BENCH" --arm "$2" --out "/tmp/mxfp4-$2.jsonl" \
        --routings "$ROUTINGS" --weight-sets "$WEIGHT_SETS" --trials "$TRIALS" "${ARGS[@]}" | tee -a "$CONSOLE"
}

bench "$PR74379_CONTAINER" 74379
bench "$PR72625_CONTAINER" 72625
bench "$PR72625_CONTAINER" 72625
bench "$PR74379_CONTAINER" 74379

docker cp -q "$PR74379_CONTAINER:/tmp/mxfp4-74379.jsonl" "$OUT/74379.jsonl"
docker cp -q "$PR72625_CONTAINER:/tmp/mxfp4-72625.jsonl" "$OUT/72625.jsonl"
for c in "$PR74379_CONTAINER" "$PR72625_CONTAINER"; do
    docker exec "$c" rm -f "$BENCH" /tmp/mxfp4-{74379,72625}.jsonl
done

# Per arm and M: median of the two process runs, both runs, and the speedup over the fastest FP8 arm.
python3 - "$OUT/summary.jsonl" "$FP8_SUMMARY" "$OUT/74379.jsonl" "$OUT/72625.jsonl" <<'PY'
import json, os, statistics, sys


def workload(rows):
    """E, N, K, top-k, routings and weight sets of a log's rows, which must agree (rows without
    the shape fields ran the default problem)."""
    w = {tuple(r.get(k, d) for k, d in (("E", 256), ("N", 256), ("K", 2048), ("topk", 8)))
         + (r["routings"], r["weight_sets"]) for r in rows}
    if len(w) != 1:
        raise SystemExit(f"mixed workloads: {w}")
    return w.pop()


runs, rows = {}, []
for arm, path in zip(("74379", "72625"), sys.argv[3:]):
    for line in open(path):
        r = json.loads(line)
        if r["mode"] != "graph":
            raise SystemExit(f"{arm} M={r['M']} did not run as a CUDA graph: {r['mode']}")
        rows.append(r)
        runs.setdefault(arm, {}).setdefault(r["M"], []).append(r["median_us"])

# the FP8 arms' logs are next to their summary: compare only runs of the same workload
fp8 = {}
fp8_wl = workload(json.loads(l) for l in open(os.path.join(os.path.dirname(sys.argv[2]), "base.jsonl")))
if fp8_wl != workload(rows):
    print(f"no FP8 comparison: {sys.argv[2]} is for {fp8_wl}, this run for {workload(rows)} "
          "(E, N, K, top-k, routings, weight sets)", file=sys.stderr)
else:
    for line in open(sys.argv[2]):
        r = json.loads(line)
        arms = {k[: -len("_median_us")]: v for k, v in r.items() if k.endswith("_median_us")}
        best = min(arms, key=arms.get)
        fp8[r["M"]] = (best, arms[best])

with open(sys.argv[1], "w") as f:
    for M in sorted(set(runs["74379"]) & set(runs["72625"])):
        row = {"M": M}
        if M in fp8:
            row["fp8_best_arm"], row["fp8_best_us"] = fp8[M]
        for arm, by_m in runs.items():
            us = statistics.median(by_m[M])
            row[f"{arm}_median_us"] = us
            row[f"{arm}_runs_us"] = by_m[M]
            if M in fp8:
                row[f"{arm}_speedup_vs_fp8_best"] = fp8[M][1] / us
        f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
PY
