#!/usr/bin/env bash
# A-B-C-D-D-C-B-A run of bench_pr74902_pr75022_fp8_moe.py, one fresh process per arm run.
# See docs/fp8-moe-r9700-pr74902-pr75022-pr72047-repro.md. The containers must already exist
# with the vLLM builds from section 3 of that doc; this script checks the builds and never
# creates or removes containers.
set -euo pipefail

LAB=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BASE_CONTAINER=${BASE_CONTAINER:-w4a8-base}
PR75022_CONTAINER=${PR75022_CONTAINER:-w4a8-pr75022}
PR72047_CONTAINER=${PR72047_CONTAINER:-w4a8-pr72047}
# git hash each container's vLLM version must carry (0.xx+<hash>.rocm101)
BASE_BUILD=${BASE_BUILD:-g5a571ad7f}
PR75022_BUILD=${PR75022_BUILD:-g0003dc1e5}
PR72047_BUILD=${PR72047_BUILD:-g146b67ac9}
OUT=${OUT:-$LAB/logs/pr74902-pr75022-fp8-moe-r9700}
CONFIG_SRC=${CONFIG_SRC:-$LAB/scripts/vllm/pr74902-config}
MS=${MS:-1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192}  # arms A/B/C
# Arm D: its HIP kernel covers M<=8, M=16 checks the Triton fallback. D_MS= (empty) skips D.
D_MS=${D_MS-1,2,4,8,16}
ROUTINGS=${ROUTINGS:-32}
WEIGHT_SETS=${WEIGHT_SETS:-2}
TRIALS=${TRIALS:-10}

SCRIPT="$LAB/scripts/vllm/bench_pr74902_pr75022_fp8_moe.py"
BENCH=/tmp/bench_pr74902_pr75022_fp8_moe.py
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

CONTAINERS=("$BASE_CONTAINER" "$PR75022_CONTAINER")
check_container "$BASE_CONTAINER" "$BASE_BUILD"
check_container "$PR75022_CONTAINER" "$PR75022_BUILD"
if [[ -n $D_MS ]]; then
    check_container "$PR72047_CONTAINER" "$PR72047_BUILD"
    CONTAINERS+=("$PR72047_CONTAINER")
fi

# The benchmark appends to --out, so start from empty logs on both sides.
rm -f "$CONSOLE" "$OUT"/{base,74902,75022,72047,summary}.jsonl
for c in "${CONTAINERS[@]}"; do
    docker cp -q "$SCRIPT" "$c:$BENCH"
    docker exec "$c" rm -f /tmp/abcd-{base,74902,75022,72047}.jsonl
done
docker exec "$BASE_CONTAINER" rm -rf /tmp/pr74902-config
docker exec "$BASE_CONTAINER" mkdir -p /tmp/pr74902-config
docker cp -q "$CONFIG_SRC/." "$BASE_CONTAINER:/tmp/pr74902-config/"

ABC_ARGS=()
IFS=',' read -ra ms <<< "$MS"
for m in "${ms[@]}"; do ABC_ARGS+=(--M "$m"); done
D_ARGS=()
IFS=',' read -ra ms <<< "$D_MS"
for m in "${ms[@]}"; do D_ARGS+=(--M "$m"); done

bench() {  # bench <container> <arm> [extra args...]
    local container=$1 arm=$2
    shift 2
    docker exec -w /tmp "$container" python3 "$BENCH" --arm "$arm" --out "/tmp/abcd-$arm.jsonl" \
        --routings "$ROUTINGS" --weight-sets "$WEIGHT_SETS" --trials "$TRIALS" "$@" | tee -a "$CONSOLE"
}

bench "$BASE_CONTAINER" base "${ABC_ARGS[@]}"
bench "$BASE_CONTAINER" 74902 --config-dir /tmp/pr74902-config "${ABC_ARGS[@]}"
bench "$PR75022_CONTAINER" 75022 "${ABC_ARGS[@]}"
if [[ -n $D_MS ]]; then
    bench "$PR72047_CONTAINER" 72047 "${D_ARGS[@]}"
    bench "$PR72047_CONTAINER" 72047 "${D_ARGS[@]}"
fi
bench "$PR75022_CONTAINER" 75022 "${ABC_ARGS[@]}"
bench "$BASE_CONTAINER" 74902 --config-dir /tmp/pr74902-config "${ABC_ARGS[@]}"
bench "$BASE_CONTAINER" base "${ABC_ARGS[@]}"

docker cp -q "$BASE_CONTAINER:/tmp/abcd-base.jsonl" "$OUT/base.jsonl"
docker cp -q "$BASE_CONTAINER:/tmp/abcd-74902.jsonl" "$OUT/74902.jsonl"
docker cp -q "$PR75022_CONTAINER:/tmp/abcd-75022.jsonl" "$OUT/75022.jsonl"
D_LOG=()
if [[ -n $D_MS ]]; then
    docker cp -q "$PR72047_CONTAINER:/tmp/abcd-72047.jsonl" "$OUT/72047.jsonl"
    D_LOG=("$OUT/72047.jsonl")
fi

# Per arm and M: median of the two process runs, both runs, and the gain vs. base.
python3 - "$OUT/summary.jsonl" "$OUT/base.jsonl" "$OUT/74902.jsonl" "$OUT/75022.jsonl" "${D_LOG[@]}" <<'PY'
import json, statistics, sys

runs = {}
for arm, path in zip(("base", "74902", "75022", "72047"), sys.argv[2:]):
    for line in open(path):
        r = json.loads(line)
        if r["mode"] != "graph":
            raise SystemExit(f"{arm} M={r['M']} did not run as a CUDA graph: {r['mode']}")
        runs.setdefault(arm, {}).setdefault(r["M"], []).append(r["median_us"])

with open(sys.argv[1], "w") as f:
    for M in sorted(set(runs["base"]) & set(runs["74902"]) & set(runs["75022"])):
        base = statistics.median(runs["base"][M])
        row = {"M": M}
        for arm, by_m in runs.items():
            if M not in by_m:
                continue
            us = statistics.median(by_m[M])
            row[f"{arm}_median_us"] = us
            row[f"{arm}_runs_us"] = by_m[M]
            if arm != "base":
                row[f"{arm}_gain_vs_base_percent"] = (base - us) / base * 100
        f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
PY
