"""Phase 6: calibrated probability P(TP | z), z = score / sqrt(min(Lq, Lt)) (rescored pairs only), isotonic fit on
SCOPe40 DEV-fold queries (pooled; TP = same superfamily, FP = different fold). Checked on SCOPe40 TEST and on CATH
S40 (TP = same homologous superfamily, FP = different topology), never used for fitting. Reports, at the thresholds
where the calibrated model claims 1 / 5 / 10 % FDR, the observed FDR and the TP count, and writes the model table.
usage: calib2.py SCOPE_TSV CATH_TSV OUT_PREFIX"""
import sys, json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
sc_tsv, ca_tsv, out = sys.argv[1:4]


def load(tsv, names, L, lab_fn, keep_q):
    idx = {n: i for i, n in enumerate(names)}
    df = pd.read_csv(tsv, sep="\t", header=None, usecols=[0, 1, 2], names=["q", "t", "s"])
    df = df[df.q.isin(keep_q) & df.t.isin(idx) & (df.q != df.t) & (df.s > 0)]
    qi = df.q.map(idx).values; ti = df.t.map(idx).values
    tp, fp = lab_fn(qi, ti)
    z = df.s.values / np.sqrt(np.minimum(L[qi], L[ti]))
    k = tp | fp
    return z[k], tp[k]


def report(iso, z, y):
    o = np.argsort(-z); z, y = z[o], y[o]; p = iso.predict(z)
    rep = np.cumsum(1 - p) / np.arange(1, len(p) + 1); obs = np.cumsum(~y) / np.arange(1, len(y) + 1)
    r = {}
    for a in (0.01, 0.05, 0.10):
        ok = np.where(rep <= a)[0]
        if not len(ok): r[str(a)] = None; continue
        n = ok.max() + 1
        r[str(a)] = dict(threshold_z=float(z[n - 1]), reported=float(rep[n - 1]), observed=float(obs[n - 1]),
                         ratio=float(obs[n - 1] / max(rep[n - 1], 1e-12)), tp=int(y[:n].sum()))
    return r


# SCOPe
P = "/home/noahh/frontier_testbed/data/prep/"; S = "/home/noahh/frontier_testbed/zerop_master/phase0/split/"
names = open(P + "set.names.txt").read().split(); L = np.array([len(s) for s in V.scope_3di(names)], float)
lab = dict(l.split() for l in open(P + "lookup.tsv"))
sf = np.array([".".join(lab[n].split(".")[:3]) for n in names]); fo = np.array([".".join(lab[n].split(".")[:2]) for n in names])
f_sc = lambda qi, ti: (sf[qi] == sf[ti], fo[qi] != fo[ti])
dev = set(open(S + "scope11202_dev.txt").read().split()); test = set(open(S + "scope11202_test.txt").read().split())
zd, yd = load(sc_tsv, names, L, f_sc, dev)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True).fit(zd, yd.astype(float))
res = {"fit": "SCOPe40 DEV, n=%d pairs" % len(zd), "dev": report(iso, zd, yd)}
zt, yt = load(sc_tsv, names, L, f_sc, test); res["scope_test"] = report(iso, zt, yt)
# CATH
H = "/home/noahh/frontier_testbed/zerop_master/h_cath/"
cn = open(H + "data/set.names.txt").read().split()
look = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(H + "data/fsdb/cath40.lookup")}
ss = V.read_fsdb(H + "data/fsdb/cath40_ss"); CL = np.array([len(ss[look[n]]) for n in cn], float)
clab = dict(l.split() for l in open(H + "data/lookup.tsv"))
hh = np.array([".".join(clab[n].split(".")[:4]) for n in cn]); tt = np.array([".".join(clab[n].split(".")[:3]) for n in cn])
f_ca = lambda qi, ti: (hh[qi] == hh[ti], tt[qi] != tt[ti])
qs = set(open(H + "queries_q1000.txt").read().split())
zc, yc = load(ca_tsv, cn, CL, f_ca, qs); res["cath_q1000"] = report(iso, zc, yc)
json.dump(res, open(out + ".json", "w"), indent=1)
np.savez(out + "_model.npz", x=iso.X_thresholds_, y=iso.y_thresholds_)
for k in ("dev", "scope_test", "cath_q1000"):
    print(k, {a: (None if v is None else (round(v["reported"], 4), round(v["observed"], 4), v["tp"])) for a, v in res[k].items()})
