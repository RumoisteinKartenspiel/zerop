"""Run the stock engine (benchmark flags + overrides) on an arbitrary query-name list; evaluate with common.evaluate."""
import sys, subprocess, time, numpy as np, common as C
sys.path.insert(0, C.BASE + "/harness"); import frontier as F
def run(qlist, out, extra=(), threads=4, rescore3d=True, cands=None, topk=1000):
    cmd = ["nice", "-n", "19", str(F.BIN / "sw_fast_0p_mmap"), "search", qlist, str(F.STOCK_DB), out, "--topk", str(topk),
           "--max-out", str(topk), "--threads", str(threads)] + F.FLAGS + (["--rescore3d"] if rescore3d else []) + list(map(str, extra))
    if cands: cmd += ["--cands-tsv", cands]
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(" ".join(cmd) + "\n" + r.stderr[-2000:])
    return time.time() - t0
def read(out, K=None):
    rows = [l.split("\t") for l in open(out)]
    qs = [C.idx[r[0]] for r in rows]; ts = [C.idx[r[1]] for r in rows]; ss = [float(r[2]) for r in rows]
    # ragged -> pad
    from collections import defaultdict
    by = defaultdict(list)
    for a, b, c in zip(qs, ts, ss): by[a].append((b, c))
    K = K or max(len(v) for v in by.values()); qa = np.array(list(by)); T = np.zeros((len(qa), K), int); S = np.full((len(qa), K), -1e9)
    for i, a in enumerate(qa):
        v = by[a]; T[i, :len(v)] = [x[0] for x in v]; S[i, :len(v)] = [x[1] for x in v]
        assert len(v) == K, (a, len(v))
    return qa, T, S
if __name__ == "__main__":
    h, name = sys.argv[1], sys.argv[2]; extra = sys.argv[3].split() if len(sys.argv) > 3 else []
    out = f"runs/p_{h}_{name}.tsv"; import os; sec = run(C.HERE + f"q_sub_{h}.txt", out, extra, threads=int(os.environ.get("THREADS", 4)))
    q, T, S = read(out); m = C.evaluate(q, T, S)
    print("%-6s %-28s %s  %.0fs" % (h, name, C.short(m), sec), flush=True)
