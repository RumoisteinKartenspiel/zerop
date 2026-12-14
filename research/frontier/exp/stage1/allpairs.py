"""Exact end-to-end evaluation of ANY candidate list without re-running the engine.

Stage 2/3 scores of a (query, target) pair do not depend on the other candidates (csls = 0, per-sequence
comp-bias), so we run the stock engine once on ALL 11,210 targets per subset query (--cands-tsv with every
pair, rescore3d on, --max-out 11211) and store the final score matrix. e2e(cand) then restricts each query's
hits to its candidates, keeps the top 1000 by final score (= the engine's --max-out) and evaluates.
Validated against a real engine run on the stock top-1000 list (see s1 log)."""
import os, sys, json
import numpy as np
from common import *

FULL = CACHE / "allpairs_r3d1.npy"


def build():
    nm = names(); qn = H.query_names("sub"); N = len(nm)
    cf = Path(os.environ["TMPDIR"]) / "allpairs.cands.tsv"
    with open(cf, "w") as f:
        for q in qn:
            f.write("".join(f"{q}\t{t}\n" for t in nm if t != q))
    tsv, sec = H.search(H.STOCK_DB, Path(os.environ["TMPDIR"]) / "allpairs.hits.tsv", queries="sub",
                        cands_tsv=cf, rescore3d=True, threads=4, topk=N)
    print("all-pairs engine run %.0fs" % sec, flush=True)
    pos = {n: i for i, n in enumerate(nm)}; qpos = {q: i for i, q in enumerate(qn)}
    M = np.full((len(qn), N), -np.inf, np.float32)
    with open(tsv) as f:
        for line in f:
            p = line.split("\t"); M[qpos[p[0]], pos[p[1]]] = float(p[2])
    np.save(FULL, M); os.unlink(cf); os.unlink(tsv)
    (EXP / "runs" / "allpairs_time.json").write_text(json.dumps({"sec": sec}))
    return M


_M = None
def table():
    global _M
    if _M is None:
        _M = np.load(FULL) if FULL.exists() else build()
    return _M


def e2e_table(cand, max_out=1000):
    M = table(); nm = names(); qn = H.query_names("sub"); hits = {}
    for i, (q, c) in enumerate(zip(qn, cand)):
        c = np.asarray(c); s = M[i, c]; ok = np.isfinite(s); c, s = c[ok], s[ok]
        if len(c) > max_out:
            k = np.argpartition(-s, max_out)[:max_out]; c, s = c[k], s[k]
        hits[q] = [(nm[t], float(v)) for t, v in zip(c, s)]
    return H.evaluate_hits(hits, "sub")


if __name__ == "__main__":
    table()
    top = stock_top(1000)
    m = e2e_table(top); print("table e2e stock top1000:", H.short(m))
    ref = json.loads((EXP / "runs" / "stock_cands1000.json").read_text()); print("engine run          :", H.short(ref))
