"""Dump the ISA of the w4a8 kernels (compile with FLYDSL_DEBUG_DUMP_ASM) and count the hot loop."""
import collections
import glob
import os
import re
import shutil
import sys

os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
os.environ["FLYDSL_DUMP_DIR"] = "/tmp/w4a8asm"
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w4a8_moe_rdna4 as m  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
OUT = "/tmp/w4a8isa"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
orig = m.run
n = [0]


def run(launcher, *a):
    orig(launcher, *a)
    torch.cuda.synchronize()
    for f in glob.glob("/tmp/w4a8asm/*/17_final_isa.s"):
        shutil.copy(f, f"{OUT}/{n[0]}_{f.split('/')[-2]}.s")
    shutil.rmtree("/tmp/w4a8asm", ignore_errors=True)
    n[0] += 1


m.run = run
E, H, I = 256, 2048, 256
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
s13 = torch.randint(119, 123, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda")
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
s2 = torch.randint(119, 123, (E, H, I // 32), dtype=torch.uint8, device="cuda")
moe = m.W4A8MoE(w13, s13, w2, s2, 8)
x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
ids = torch.rand(M, E, device="cuda").topk(8, -1).indices.to(torch.int32)
tw = torch.softmax(torch.randn(M, 8, device="cuda"), -1)
moe(x, tw, ids)
torch.cuda.synchronize()


def cat(op):
    if "wmma" in op:
        return "wmma"
    if op.startswith("v_dual"):
        return "valu"
    if op.startswith("v_"):
        return "valu"
    if op.startswith("ds_"):
        return "lds"
    if op.startswith(("buffer_", "global_")):
        return "vmem"
    if op.startswith(("s_wait", "s_barrier", "s_nop", "s_delay")):
        return "wait"
    return "salu" if op.startswith("s_") else "other"


for f in sorted(glob.glob(f"{OUT}/*.s")):
    text = open(f).read()
    meta = re.findall(r"\.(vgpr_count|sgpr_count|vgpr_spill_count|group_segment_fixed_size|private_segment_fixed_size):\s+(\d+)", text)
    print("==", os.path.basename(f), dict(meta))
    seg, start = [], 0
    lines = text.split("\n")
    for ln, l in enumerate(lines, 1):
        s = l.strip()
        if re.match(r"^\.?LBB\d+_\d+:", s) or s.startswith(("s_cbranch", "s_branch")):
            if seg:
                c = collections.Counter(cat(i.split()[0]) for i in seg)
                if c.get("wmma"):
                    print(f"   L{start}-{ln} n={len(seg)} {dict(sorted(c.items()))}")
            seg, start = [], ln
            continue
        if s and not s.startswith((";", ".", "//")) and not s.endswith(":"):
            seg.append(s)
