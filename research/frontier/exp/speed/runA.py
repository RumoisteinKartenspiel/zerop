"""Part A driver: run the stock engine (or the instrumented copy) on the 2,000-query subset with the
benchmark flags + extra options, record --timing-json, wall time, accuracy. Appends to runs/partA.jsonl.

usage: runA.py TAG BIN(stock|prof) THREADS RESCORE3D(0|1) [extra engine args...]
"""
import json, os, resource, subprocess, sys, time
from pathlib import Path
BASE = Path("$TESTBED")
sys.path.insert(0, str(BASE / "harness"))
os.environ["TMPDIR"] = str(BASE / "tmp" / "speed")
import frontier as F

EXP = BASE / "exp" / "speed"
BINS = {"stock": F.BIN / "sw_fast_0p_mmap", "prof": EXP / "engine" / "sw_prof"}


def run(tag, binname, threads, r3d, extra, keep_tsv=False, evaluate=True):
    out = EXP / "runs" / (tag + ".tsv"); tj = EXP / "runs" / (tag + ".timing.json")
    topk = F.TOPK
    ex = list(extra)
    if "--topk" in ex:
        i = ex.index("--topk"); topk = int(ex[i + 1]); del ex[i:i + 2]
    cmd = ["nice", "-n", "19", str(BINS[binname]), "search", str(F.PREP / "queries_sub.txt"), str(F.STOCK_DB), str(out),
           "--topk", str(topk), "--max-out", str(topk), "--threads", str(threads)] + [f for f in F.FLAGS if not (os.environ.get("NOBIAS") == "1" and f == "--comp-bias")] + (["--rescore3d"] if r3d else []) \
        + ex + ["--timing-json", str(tj)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=env); wall = time.time() - t
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr[-2000:])
    rec = {"tag": tag, "bin": binname, "threads": threads, "rescore3d": r3d, "extra": list(extra) + (["(no --comp-bias)"] if os.environ.get("NOBIAS") == "1" else []), "wall_s": wall, "cpu_s": cpu,
           "load1": os.getloadavg()[0], "timing": json.loads(tj.read_text())}
    if evaluate:
        m = F.evaluate_tsv(str(out), "sub"); rec["metrics"] = m; rec["short"] = F.short(m)
    with open(EXP / "runs" / "partA.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if not keep_tsv:
        out.unlink()
    tj.unlink()
    T = rec["timing"]
    print(f"{tag}: wall {wall:.1f}s cpu {cpu:.1f}s stage1 {T['stage1_s']:.2f} stage2 {T['stage2_s']:.2f} load {rec['load1']:.1f}  {rec.get('short','')}", flush=True)
    return rec


if __name__ == "__main__":
    tag, b, th, r3 = sys.argv[1:5]
    run(tag, b, int(th), int(r3), sys.argv[5:], keep_tsv=os.environ.get("KEEP") == "1")
