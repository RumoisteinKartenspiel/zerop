"""Phase 4b: target-length normalisation of the final score, offline on a hit TSV: rescored pairs (score > 0) get
score / min(Lq, Lt)^p; evaluated on DEV and TEST (exclusive ROC5; sens@FDR pooled). usage: norm_sweep.py TSV OUT_JSON"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin"); sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import zeval, vecs as V
tsv, out = sys.argv[1:3]
names = open("/home/noahh/frontier_testbed/data/prep/set.names.txt").read().split()
L = dict(zip(names, [len(s) for s in V.scope_3di(names)]))
df = pd.read_csv(tsv, sep="\t", header=None, names=["q", "t", "s", "lddt", "tm"], usecols=[0, 1, 2])
mn = np.minimum(df.q.map(L).values, df.t.map(L).values).astype(np.float64)
res = {}
E = {s: zeval.scope_evaluator(s) for s in ("dev", "test")}
for p in (0.0, 0.15, 0.25, 0.35, 0.5):
    sc = np.where(df.s.values > 0, df.s.values / mn ** p, df.s.values)
    hits = {}
    for q, t, s in zip(df.q.values, df.t.values, sc): hits.setdefault(q, []).append((t, s))
    for sp, Ev in E.items():
        e = Ev.eval_hits(hits); res[f"p{p}_{sp}"] = {"summary": e["summary"]["excl"], **{k: e[k] for k in e if k.startswith("sens")}}
        print(p, sp, zeval.fmt(e), flush=True)
json.dump(res, open(out, "w"), indent=1)
