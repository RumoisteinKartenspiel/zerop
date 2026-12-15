"""Phase 4a: fitted final score. Features of rescored pairs (score > 0) from a hit TSV (score, lDDT, TM) plus Stage-1
cosines (t0, z3) and lengths; logistic model fitted on DEV-fold queries only (positive = same fold as the query,
negative = other fold; positives weighted 1/n_pos(level, query) so every level counts like in ROC5); evaluated on
TEST queries. Gated pairs (score <= 0) keep their order below all rescored pairs.
usage: fuse.py TSV [OUT_JSON]"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin"); sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import zeval, vecs as V
from sklearn.linear_model import LogisticRegression

tsv = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
P = "/home/noahh/frontier_testbed/data/prep/"
names = open(P + "set.names.txt").read().split(); idx = {n: i for i, n in enumerate(names)}
t0 = V.l2(np.fromfile(P + "set.tier0.bin", np.float32).reshape(-1, 512))
z3 = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz").transform(V.scope_3di(names))
L = np.array([len(s) for s in V.scope_3di(names)], np.float32)
lab = dict(l.split() for l in open(P + "lookup.tsv"))
fold = np.array([".".join(lab[n].split(".")[:2]) for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names])
fam = np.array([lab[n] for n in names])

df = pd.read_csv(tsv, sep="\t", header=None, names=["q", "t", "s", "lddt", "tm"])
qi = df.q.map(idx).values; ti = df.t.map(idx).values
ok = (~np.isnan(qi.astype(float))) & (~np.isnan(ti.astype(float)))
df = df[ok]; qi = qi[ok].astype(int); ti = ti[ok].astype(int)
r = df.s.values > 0
c0 = np.einsum("ij,ij->i", t0[qi], t0[ti]); cz = np.einsum("ij,ij->i", z3[qi], z3[ti])
X = np.column_stack([np.log(np.maximum(df.s.values, 1e-3)), df.lddt.values, df.tm.values, c0, cz,
                     np.log(L[qi]), np.log(L[ti]), np.log(np.minimum(L[qi], L[ti]))])
same_fold = fold[qi] == fold[ti]
lvl = np.where(fam[qi] == fam[ti], 0, np.where(sf[qi] == sf[ti], 1, 2))
dev = set(open("/home/noahh/frontier_testbed/zerop_master/phase0/split/scope11202_dev.txt").read().split())
isdev = df.q.isin(dev).values
# weights: positives 1/(count of that level for the query among rescored rows); negatives 1/(#negatives of the query)
g = pd.DataFrame({"q": qi, "lvl": np.where(same_fold, lvl, 3), "r": r})
cnt = g[g.r].groupby(["q", "lvl"]).size()
w = 1.0 / cnt.reindex(pd.MultiIndex.from_arrays([g.q, g.lvl])).values
tr = isdev & r & ~np.isnan(w) & (qi != ti)
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
m = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, same_fold[tr], sample_weight=w[tr])
z = m.decision_function((X - mu) / sd)
new = np.where(r, 100.0 + z, df.s.values)   # rescored pairs (z >> -100) above all gated pairs (score <= 0)
res = {"coef": dict(zip(["log_s", "lddt", "tm", "cos_t0", "cos_z3", "logLq", "logLt", "logLmin"], m.coef_[0].round(3).tolist()))}
print(res)
for split in ("dev", "test"):
    E = zeval.scope_evaluator(split)
    for name, sc in (("base", df.s.values), ("fused", new)):
        hits = {}
        for q, t, s in zip(df.q.values, df.t.values, sc):
            hits.setdefault(q, []).append((t, s))
        e = E.eval_hits(hits); res[f"{split}_{name}"] = e["summary"]["excl"]
        print(split, name, zeval.fmt(e), flush=True)
if out: json.dump(res, open(out, "w"), indent=1)
