"""Run one engine search on GPU 6 (or CPU), record wall, timing json, peak VRAM, evaluate.
usage: run.py RECDIR TAG ENGINE_PATH QUERIES(sub|all|FILE) [--r3d 0|1] [--topk K|--dense] [--maxout M] [--eval 0|1]
              [--db DB] [--cpu-threads N] [--noflags] [--keep] [extra engine args...]
Timed GPU runs take the lock /dev/shm/zerop_master/gpu6.lock (flock) so only one runs at a time on GPU 6."""
import fcntl, json, os, subprocess, sys, threading, time
from pathlib import Path
BASE = Path("/home/noahh/frontier_testbed")
sys.path.insert(0, str(BASE / "harness"))
import frontier as F
os.environ["TMPDIR"] = "/dev/shm/zerop_master/tmp"
OUTD = Path("/dev/shm/zerop_master/runs")

def gpu6_idle():
    o = subprocess.run(["nvidia-smi", "-i", "6", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return o == ""

def main(a):
    recdir, tag, eng, qs = Path(a[0]), a[1], a[2], a[3]; a = a[4:]
    r3d, topk, dense, ev, db, extra, maxout, cth, flags, keep = 1, 1000, False, 1, str(F.STOCK_DB), [], None, 0, True, True
    i = 0
    while i < len(a):
        if a[i] == "--r3d": r3d = int(a[i + 1]); i += 2
        elif a[i] == "--topk": topk = int(a[i + 1]); i += 2
        elif a[i] == "--dense": dense = True; i += 1
        elif a[i] == "--eval": ev = int(a[i + 1]); i += 2
        elif a[i] == "--db": db = a[i + 1]; i += 2
        elif a[i] == "--maxout": maxout = int(a[i + 1]); i += 2
        elif a[i] == "--cpu-threads": cth = int(a[i + 1]); i += 2
        elif a[i] == "--noflags": flags = False; i += 1
        elif a[i] == "--nokeep": keep = False; i += 1
        else: extra.append(a[i]); i += 1
    recdir.mkdir(parents=True, exist_ok=True)
    qarg = str(F.PREP / "domains.txt") if qs == "all" else str(F.PREP / "queries_sub.txt") if qs == "sub" else qs
    out = OUTD / f"{tag}.tsv"; tj = recdir / f"{tag}.timing.json"
    cmd = [eng, "search", qarg, db, str(out)]
    cmd += (["--dense", "--max-out", str(maxout or 1000)] if dense else ["--topk", str(topk), "--max-out", str(maxout if maxout is not None else min(topk, 1000))])
    if cth: cmd += ["--threads", str(cth)]
    cmd += (F.FLAGS if flags else []) + (["--rescore3d"] if r3d else []) + ["--timing-json", str(tj)] + extra
    env = dict(os.environ, OMP_NUM_THREADS=str(cth or 8), OPENBLAS_NUM_THREADS=str(cth or 8), CUDA_VISIBLE_DEVICES="6")
    lockf = open("/dev/shm/zerop_master/gpu6.lock", "w")
    if not cth: fcntl.flock(lockf, fcntl.LOCK_EX)
    idle = gpu6_idle()
    peak = [0]; stop = [False]
    def poll():
        while not stop[0]:
            try:
                o = subprocess.run(["nvidia-smi", "-i", "6", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                for l in o.splitlines():
                    pid, mem = [x.strip() for x in l.split(",")]
                    if pid == str(p.pid): peak[0] = max(peak[0], int(mem))
            except Exception: pass
            time.sleep(0.3)
    t = time.time(); p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    th = None
    if not cth: th = threading.Thread(target=poll); th.start()
    so, se = p.communicate()
    wall = time.time() - t; stop[0] = True
    if th: th.join()
    fcntl.flock(lockf, fcntl.LOCK_UN)
    if p.returncode: print(" ".join(cmd)); print(se[-3000:]); sys.exit(1)
    rec = {"tag": tag, "engine": eng, "queries": qs, "cmd": " ".join(cmd), "wall_s": wall, "smi_peak_mib": peak[0],
           "gpu6_idle_at_start": idle, "date": time.strftime("%F %T"), "stderr_tail": se[-1500:]}
    try: rec["timing"] = json.loads(tj.read_text())
    except Exception as e: rec["timing_err"] = str(e)
    if ev:
        qe = "all" if qs == "all" else "sub" if qs == "sub" else qs
        m = F.evaluate_tsv(str(out), qe); rec["metrics"] = m; rec["short"] = F.short(m)
    (recdir / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    tm = rec.get("timing", {})
    print(tag, "wall %.2f" % wall, "idle", idle, "peakMiB", peak[0], rec.get("short", ""), {k: tm.get(k) for k in ("stage1_s", "stage2_s", "stage3_s", "tsv_write_s", "gcups", "total_pairs", "pairs3d")}, flush=True)
    if not keep and ev: out.unlink()

if __name__ == "__main__":
    main(sys.argv[1:])
