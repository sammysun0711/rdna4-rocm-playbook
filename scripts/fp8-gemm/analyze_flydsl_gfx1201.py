"""Count gfx1201 instructions in the two-stage FlyDSL GEMM loop, per wave."""

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path


def count_loop(asm):
    # This kernel has one back edge. Refuse to include the prologue or
    # epilogue by accident if a later compiler changes the control flow.
    branches = re.findall(r"^\s*s_cbranch_\w+\s+(\.LBB\w+)", asm, re.MULTILINE)
    if len(branches) != 1:
        raise ValueError(f"Expected one GEMM loop, got {branches}")
    label = branches[0]
    start = re.search(rf"^{re.escape(label)}:", asm, re.MULTILINE)
    if not start or label not in asm[start.end() :]:
        raise ValueError(f"Missing loop header or back edge for {label}")
    loop = asm[start.end() :].split(label, 1)[0]
    counts = Counter(
        dict.fromkeys(
            ("wmma", "buffer_load", "lds_load", "lds_store", "barrier", "wait", "clause", "other"), 0
        )
    )
    writes, barriers = set(), []
    for line in loop.splitlines():
        # Count one ISA instruction per line, including wait, clause and
        # loop control instructions. Ignore directives, labels and comments.
        line = line.partition(";")[0].strip()
        if not line or line.startswith(".") or line.endswith(":"):
            continue
        op = line.split()[0]
        if op.startswith("v_wmma_"):
            counts["wmma"] += 1
        elif op.startswith("buffer_load_"):
            counts["buffer_load"] += 1
        elif op.startswith("ds_load_"):
            counts["lds_load"] += 1
        elif op.startswith("ds_store_"):
            writes.add(counts["wmma"])
            counts["lds_store"] += 1
        elif op.startswith("s_barrier_"):
            if op == "s_barrier_wait":
                barriers.append(counts["wmma"])
            counts["barrier"] += 1
        elif op.startswith("s_wait_"):
            counts["wait"] += 1
        elif op == "s_clause":
            counts["clause"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    memory = counts["buffer_load"] + counts["lds_load"] + counts["lds_store"]
    if not counts["wmma"]:
        raise ValueError("Missing WMMA in the hot loop")
    return {
        **counts,
        "wmma_ratio": f"{counts['wmma'] / total:.6f}",
        "total_instructions": total,
        "wmma_percent": f"{100 * counts['wmma'] / total:.4f}",
        "memory_percent": f"{100 * memory / total:.4f}",
        "lds_store_after_wmma": "/".join(map(str, sorted(writes))),
        "barrier_wait_after_wmma": "/".join(map(str, barriers)),
    }


def analyze(asm, shape, cfg):
    loop = count_loop(asm)
    # Each trip unrolls two BK stages, each containing BK/16 K16 steps.
    expected = 2 * (cfg.bk // 16) * (64 // 16) ** 2
    if loop["wmma"] != expected or "v_mfma" in asm:
        raise ValueError("Unexpected matrix instructions")

    def field(key):
        return int(re.search(rf"\.{key}:\s+(\d+)", asm)[1])

    stores = re.findall(r"^\s*((?:global|buffer)_store_\w+)", asm, re.MULTILINE)
    m, n, k = shape
    return {
        "M": m,
        "N": n,
        "K": k,
        "kernel": f"fly_{cfg}",
        "k_per_loop": 2 * cfg.bk,
        **loop,
        "vgprs": field("vgpr_count"),
        "spills": field("vgpr_spill_count"),
        "lds_bytes": field("group_segment_fixed_size"),
        "private_bytes": field("private_segment_fixed_size"),
        "wave_size": field("wavefront_size"),
        "output_instruction": "/".join(sorted(set(stores))),
        "output_count": len(stores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, choices=range(5), help="zero-based shape index")
    parser.add_argument("--save-isa", type=Path, help="also keep the assembly files in this directory")
    parser.add_argument("--padding", action="store_true", help="inspect the two LDS padding variants")
    args = parser.parse_args()
    if args.save_isa:
        args.save_isa.mkdir(parents=True, exist_ok=True)
    # FlyDSL reads its debug settings at import time. Isolate compiler dumps
    # from earlier runs, which may also have generated a kernel named gemm_0.
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=tmp, FLYDSL_COMPILE_ONLY="1")
        import torch

        from bench_flydsl_gfx1201 import SHAPES, padding_candidates, pipeline_candidates
        from fp8_gemm_gfx1201 import compile_gemm

        writer = None
        for idx, shape in enumerate(SHAPES):
            if args.shape is not None and args.shape != idx:
                continue
            m, n, k = shape
            tensors = [
                torch.empty(dims, device="cuda", dtype=dtype)
                for dims, dtype in (
                    ((m, n), torch.bfloat16),
                    ((m, k // 4), torch.int32),
                    ((n, k // 4), torch.int32),
                    ((m,), torch.float32),
                    ((n,), torch.float32),
                )
            ]
            configs = list(pipeline_candidates(shape, sweep=False))
            if args.padding:
                configs = list(padding_candidates(shape))
            elif k == 32768:
                configs.extend(pipeline_candidates(shape, sweep=False, gn2=True))
            for cfg in dict.fromkeys(configs):
                with redirect_stdout(sys.stderr):
                    compile_gemm(*shape, cfg)(*tensors, torch.cuda.current_stream())
                (isa,) = Path(tmp).glob("*/*final_isa.s")
                row = analyze(isa.read_text(), shape, cfg)
                if args.save_isa:
                    shutil.copyfile(isa, args.save_isa / f"{m}x{n}x{k}_{cfg}.s")
                isa.unlink()
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
