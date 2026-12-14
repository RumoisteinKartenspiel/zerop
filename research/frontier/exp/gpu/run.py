"""Run one engine search, record wall/CPU/timing-json/peak VRAM (GPU via nvidia-smi poll), evaluate.
usage: run.py TAG ENGINE(cpu|gpu|gpuprof) QUERIES(sub|all) [--r3d 0|1] [--topk K|--dense] [--eval 0|1] [--cands FILE --db DB] [extra...]"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
BASE = Path("$TESTBED")
sys.path.insert(0, str(BASE / "harness"))
import frontier as F
os.environ["TMPDIR"] = str(BASE / "tmp" / "gpu")
ENG = {"cpu": str(BASE / "zerop/bin/sw_fast_0p_mmap"), "gpu": str(BASE / "exp/gpu/bin/sw_fast_0p_gpu"),
       "gpuprof": str(BASE / "exp/gpu/bin/sw_fast_0p_gpu_prof")}
RUNS = BASE / "exp/gpu/runs"

def main(a):
    tag, eng, qs = a[0], a[1], a[2]; a = a[3:]
    r3d, topk, dense, ev, db, extra = 1, 1000, False, 1, str(F.STOCK_DB), []
    i = 0
    while i < len(a):
        if a[i] == "--r3d": r3d = int(a[i + 1]); i += 2
        elif a[i] == "--topk": topk = int(a[i + 1]); i += 2
        elif a[i] == "--dense": dense = True; i += 1
        elif a[i] == "--eval": ev = int(a[i + 1]); i += 2
        elif a[i] == "--db": db = a[i + 1]; i += 2
        else: extra.append(a[i]); i += 1
    qarg = str(F.PREP / ("domains.txt" if qs == "all" else "queries_sub.txt"))
    out = RUNS / f"{tag}.tsv"; tj = RUNS / f"{tag}.timing.json"
    cmd = [ENG[eng], "search", qarg, db, str(out)]
    cmd += (["--dense", "--max-out", str(1000)] if dense else ["--topk", str(topk), "--max-out", str(min(topk, 1000))])
    if eng == "cpu": cmd += ["--threads", "6"]
    cmd += F.FLAGS + (["--rescore3d"] if r3d else []) + ["--timing-json", str(tj)] + extra
    env = dict(os.environ, OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="6", LD_LIBRARY_PATH="/usr/local/cuda-12.3/lib64")
    peak = [0]; stop = [False]
    def poll():
        while not stop[0]:
            try:
                o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                for l in o.splitlines():
                    pid, mem = [x.strip() for x in l.split(",")]
                    if pid == str(p.pid): peak[0] = max(peak[0], int(mem))
            except Exception: pass
            time.sleep(0.5)
    t = time.time(); p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    th = None
    if eng != "cpu": th = threading.Thread(target=poll); th.start()
    so, se = p.communicate(); _, st, ru = os.wait4(p.pid, 0) if False else (None, p.returncode, None)
    wall = time.time() - t; stop[0] = True
    if th: th.join()
    if p.returncode: print(" ".join(cmd)); print(se[-3000:]); sys.exit(1)
    rec = {"tag": tag, "engine": eng, "queries": qs, "cmd": " ".join(cmd), "wall_s": wall, "smi_peak_mib": peak[0], "stderr_tail": se[-1500:]}
    try: rec["timing"] = json.loads(tj.read_text())
    except Exception as e: rec["timing_err"] = str(e)
    if ev:
        m = F.evaluate_tsv(str(out), qs); rec["metrics"] = m; rec["short"] = F.short(m)
    (RUNS / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    tm = rec.get("timing", {})
    print(tag, "wall %.2f" % wall, "peakMiB", peak[0], rec.get("short", ""), {k: tm.get(k) for k in ("stage1_s", "stage2_s", "stage3_s", "tsv_write_s", "db_load_s", "gcups", "total_pairs", "pairs3d", "peak_device_bytes")})

if __name__ == "__main__":
    main(sys.argv[1:])
