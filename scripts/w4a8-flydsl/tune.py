"""Try kernel configs at given M values: python3 tune.py M [M...] -- each config is timed with the
benchmark's method (32 routings x 2 weight sets, CUDA graph).  CFGS=name,name selects configs.
The first entry of each group is what W4A8MoE.config picks."""
import json
import os
import subprocess
import sys

CONFIGS = {
    # M <= 16: one fused launch (split-K gate_up + token-major down)
    "fused-ks16-cwt16": dict(small=True, KS=16, CWT=16, fused=True),
    "fused-ks4-cwt32": dict(small=True, KS=4, CWT=32, fused=True),
    "fused-ks8-cwt32": dict(small=True, KS=8, CWT=32, fused=True),
    "small-ks8-cwt32": dict(small=True, KS=8, CWT=32),
    # sorted row blocks, X from global, single-launch down
    "gu16/d16": dict(direct=False, BM=16, CW=64, per_launch=False, lds=False),
    "gu32/d32": dict(direct=False, BM=32, CW=64, per_launch=False, lds=False),
    "gu16/d16pl": dict(direct=False, BM=16, CW=64, per_launch=True, lds=False),
    # down with hq rows in LDS, one launch per column group
    "gu32/d32ldscw64": dict(direct=False, BM=32, CW=64, per_launch=True, lds=False, ldsd=True, CWD=64),
    "gu32lds/d32ldscw64": dict(direct=False, BM=32, CW=64, per_launch=True, lds=True, CWD=64),
    # large M: gate_up with X in LDS (W4A8MoE.config picks -dbuf up to 32768 slot rows)
    "gu64lds/d64lds": dict(direct=False, BM=64, CW=64, per_launch=True, lds=True, BMD=64, CWD=32),
    "gu64lds/d64lds-dbuf": dict(direct=False, BM=64, CW=64, per_launch=True, lds=True, BMD=64, CWD=32,
                                dbuf=True),
    "gu64lds/d64ldscw64": dict(direct=False, BM=64, CW=64, per_launch=True, lds=True, BMD=64, CWD=64),
    "gu64lds/d32ldscw64": dict(direct=False, BM=64, CW=64, per_launch=True, lds=True, BMD=32, CWD=64),
}
here = os.path.dirname(os.path.abspath(__file__))
Ms = [int(a) for a in sys.argv[1:]] or [4096, 8192]
sel = os.environ.get("CFGS")
for name, cfg in CONFIGS.items():
    if sel and name not in sel.split(","):
        continue
    code = f"""
import sys; sys.path.insert(0, {here!r})
import w4a8_moe_rdna4 as m
m.W4A8MoE.config = staticmethod(lambda M, k, slot_fp8=False: {cfg!r})
sys.argv = ['bench'] + {sum((['--M', str(M)] for M in Ms), [])!r} + ['--no-check', '--trials', '5', '--out', '/tmp/tune.jsonl']
exec(open({os.path.join(here, 'bench_w4a8_flydsl_moe.py')!r}).read(), {{'__file__': {os.path.join(here, 'bench_w4a8_flydsl_moe.py')!r}, '__name__': '__main__'}})
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    res = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{") and "median_us" in l]
    if not res:
        print(name, "FAILED", r.stderr[-2000:])
        continue
    print(f"{name:24s} " + "  ".join(f"M={x['M']}: {x['median_us']:8.1f}" for x in res), flush=True)
