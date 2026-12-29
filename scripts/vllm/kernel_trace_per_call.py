#!/usr/bin/env python3
"""Per-call kernel breakdown of one MoE-layer benchmark process from a rocprofv3 kernel trace.

Trace one --M value of a benchmark, for example:

  rocprofv3 --kernel-trace -d /tmp/rp -o run --output-format csv -- \
      python3 /tmp/bench_pr74379_pr72625_mxfp4_moe.py --arm 72625 --M 8192 --trials 3 --out /tmp/rp.jsonl
  python3 kernel_trace_per_call.py /tmp/rp/run_kernel_trace.csv moe_align_block_size

The second argument is a regex for one kernel that runs once per layer call. The trace is split into
calls at that kernel; the calls with the most common kernel sequence (the timed graph replays) are
kept, and for each kernel of the call the script prints the median duration and the median idle time
before the next kernel starts, then the kernel time and the median call span (one marker to the next).
"""
import collections
import csv
import re
import statistics
import sys

rows = sorted(csv.DictReader(open(sys.argv[1])), key=lambda r: int(r["Start_Timestamp"]))
marks = [i for i, r in enumerate(rows) if re.search(sys.argv[2], r["Kernel_Name"])]
calls = []
for a, b in zip(marks, marks[1:]):
    seq = rows[a:b]
    names = tuple(re.sub(r"\(.*", "", r["Kernel_Name"].replace("void ", "").replace("(anonymous namespace)::", ""))[:60]
                  for r in seq)
    calls.append((names, seq, int(rows[b]["Start_Timestamp"])))
common, n = collections.Counter(c[0] for c in calls).most_common(1)[0]
kept = [c for c in calls if c[0] == common]
print(f"{len(calls)} calls, {n} with the most common sequence of {len(common)} kernels")
busy = 0.0
for pos, name in enumerate(common):
    durations, idle = [], []
    for _, seq, next_start in kept:
        start, end = int(seq[pos]["Start_Timestamp"]), int(seq[pos]["End_Timestamp"])
        following = int(seq[pos + 1]["Start_Timestamp"]) if pos + 1 < len(seq) else next_start
        durations.append((end - start) / 1e3)
        idle.append((following - end) / 1e3)
    d = statistics.median(durations)
    busy += d
    grid = kept[0][1][pos]
    print(f"  {d:9.1f} us  idle after {statistics.median(idle):7.1f} us  "
          f"grid {grid['Grid_Size_X']}x{grid['Grid_Size_Y']}  {name}")
span = statistics.median((next_start - int(seq[0]["Start_Timestamp"])) / 1e3 for _, seq, next_start in kept)
print(f"  kernel time {busy:.1f} us, call span {span:.1f} us")
