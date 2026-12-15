"""Phase 6: score calibration. Fit P(true positive | score) by isotonic regression on DEV-fold queries (pooled hits;
TP = same superfamily, FP = different fold, same fold / other superfamily ignored, as in sens@FDR), then on TEST
queries compare the FDR the calibrated model reports at the thresholds where it predicts 1 / 5 / 10 % with the
observed FDR. Variants of the pooled score: raw score, score / sqrt(min(Lq, Lt)), score / Lq^0.25.
usage: calib.py TSV [OUT_JSON]"""
import sys, json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
tsv = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
P = "/home/noahh/frontier_testbed/data/prep/"
names = open(P + "set.names.txt").read().split(); idx = {n: i for i, n in enumerate(names)}
L = np.array([len(s) for s in V.scope_3di(names)], np.float32)
lab = dict(l.split() for l in open(P + "lookup.tsv"))
fold = np.array([".".join(lab[n].split(".")[:2]) for n in names]); sf = np.array([".".join(lab[n].split(".")[:3]) for n in names])
S = "/home/noahh/frontier_testbed/zerop_master/phase0/split/"
dev = set(open(S + "scope11202_dev.txt").read().split()); test = set(open(S + "scope11202_test.txt").read().split())
uni = dev | test
df = pd.read_csv(tsv, sep="\t", header=None, names=["q", "t", "s", "lddt", "tm"], usecols=[0, 1, 2])
df = df[df.q.isin(uni) & df.t.isin(uni) & (df.q != df.t)]
qi = df.q.map(idx).values; ti = df.t.map(idx).values; s = df.s.values
tp = sf[qi] == sf[ti]; fp = fold[qi] != fold[ti]; keep = tp | fp
variants = {"raw": s, "sqrt_minl": s / np.sqrt(np.minimum(L[qi], L[ti])), "lq025": s / L[qi] ** 0.25}
isdev = df.q.isin(dev).values
res = {}
for vname, x in variants.items():
    m = keep & isdev
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x[m], tp[m].astype(float))
    mt = keep & ~isdev
    xt, yt = x[mt], tp[mt]
    o = np.argsort(-xt); xs, ys = xt[o], yt[o]
    p = iso.predict(xs)
    rep_fdr = np.cumsum(1 - p) / np.arange(1, len(p) + 1)        # reported FDR above each threshold
    obs_fdr = np.cumsum(~ys) / np.arange(1, len(ys) + 1)
    r = {}
    total_pos = None
    for a in (0.01, 0.05, 0.10):
        okk = np.where(rep_fdr <= a)[0]
        if len(okk) == 0: r[str(a)] = None; continue
        n = okk.max() + 1
        r[str(a)] = {"threshold": float(xs[n - 1]), "n_hits": int(n), "reported_fdr": float(rep_fdr[n - 1]),
                     "observed_fdr": float(obs_fdr[n - 1]), "ratio": float(obs_fdr[n - 1] / max(rep_fdr[n - 1], 1e-9)),
                     "tp": int(ys[:n].sum())}
    res[vname] = r
    print(vname, {k: (None if v is None else (round(v["reported_fdr"], 4), round(v["observed_fdr"], 4), v["tp"])) for k, v in r.items()}, flush=True)
if out: json.dump(res, open(out, "w"), indent=1)
