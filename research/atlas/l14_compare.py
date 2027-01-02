"""Paired comparison on the 7.5 M development benchmark (487 queries of unseen folds), one joint database for every tool: recall in the first K of the final list, difference to each baseline, 95 % interval from resampling folds.
usage: l14_compare.py OURS BASELINE ...     names: NAME:L.5,.5,.5,0,.5 (laln scores) | NAME:min | NAME:query (l13 ranking by the smaller TM-score / by the query's), v2:dev_10000"""
import sys, numpy as np
D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; QN = [l.strip() for l in open(D + "val.names")]; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); N = {int(i): n for i, n in np.load(B + "rows.npy", allow_pickle=True)}; rows = {n: i for i, n in N.items()}; al = {n: lab[n] for n in N.values()}; lev = lambda c, i: c.rsplit(".", i)[0]; CUT = (100, 1000, 10000)
def sets(q): c = lab[q]; return [{m for m, d in al.items() if d == c and m != q}, {m for m, d in al.items() if lev(d, 1) == lev(c, 1) and d != c}, {m for m, d in al.items() if lev(d, 2) == lev(c, 2) and lev(d, 1) != lev(c, 1)}]
TS = {q: sets(q) for q in QN}
def lists(nm):
    f, o = nm.split(":")
    if f == "v2":
        H = {q: [] for q in QN}
        for l in open(D + f"v2/joint_{o}.tsv"): p = l.split("\t", 3); H[p[0].replace(".pdb", "")].append((-float(p[2]), p[1].replace(".pdb", "")))
        return {q: [n if n in al else "" for _, n in sorted(H[q], key=lambda x: x[0]) if n != q] for q in QN}
    if o[0] == "L":   # NAME:L<sw>,<mean>,<query>,<min>,<lddt> = product of powers of the laln scores
        e = [float(x) for x in o[1:].split(",")]; a = np.fromfile(B + f + ".laln", np.dtype([("q", "<u4"), ("t", "<u4"), ("s", "<f4"), ("a", "<f4"), ("b", "<f4"), ("l1", "<f4"), ("l2", "<f4"), ("n1", "<u2"), ("n2", "<u2")])); a = a[np.argsort(a["q"], kind="stable")]; R = {}
        v = np.maximum(a["s"], 0) ** e[0] * ((a["a"] + a["b"]) / 2) ** e[1] * a["a"] ** e[2] * np.minimum(a["a"], a["b"]) ** e[3] * np.maximum(a["l2"], 0) ** e[4]
        for q in QN: lo, hi = np.searchsorted(a["q"], [rows[q], rows[q] + 1]); R[q] = [N.get(t, "") for t in a["t"][lo:hi][np.argsort(-v[lo:hi], kind="stable")].tolist()]
        return R
    a = np.fromfile(B + f + ".out", dtype=[("i", "<u4"), ("s", "<f4")]).reshape(len(QN), -1); b = np.fromfile(B + f + ".bin", np.dtype([("q", "<u4"), ("t", "<u4"), ("a", "<f4"), ("b", "<f4"), ("n", "<u2"), ("c", "<u2")])); b = b[np.argsort(b["q"], kind="stable")]; R = {}
    for z, q in enumerate(QN):
        lo, hi = np.searchsorted(b["q"], [rows[q], rows[q] + 1]); w = b[lo:hi]; ia = a["i"][z]; so = np.argsort(ia); v = np.zeros(len(ia)); v[so[np.searchsorted(ia[so], w["t"])]] = np.minimum(w["a"], w["b"]) if o == "min" else w["a"]; x = ia[np.argsort(-v, kind="stable")]; R[q] = [N.get(t, "") for t in x[x != rows[q]].tolist()]
    return R
rec = lambda L: np.array([[len(set(L[q][:k]) & s) / len(s) if s else np.nan for k in CUT for s in TS[q]] for q in QN]); A = {n: rec(lists(n)) for n in sys.argv[1:]}; f = np.array([lev(lab[q], 2) for q in QN]); F = np.unique(f); r = np.random.default_rng(0); W = np.array([np.bincount(r.integers(len(F), size=len(F)), minlength=len(F)) for _ in range(2000)])[:, np.searchsorted(F, f)].astype(float)
np.seterr(invalid="ignore"); print("queries", len(QN), "folds", len(F)); o = A[sys.argv[1]]
import os
if os.environ.get('SHORT'):
    for n, x in A.items(): print(f'{n:34s}', ' '.join('%.3f' % m for m in np.nanmean(x, 0)[:6]))
    sys.exit()
for n, x in A.items():
    for j in range(9):
        ok = ~np.isnan(x[:, j]); d = (o - x)[ok, j]; w = W[:, ok]; b = (w @ d) / w.sum(1); print(f"{n:22s} first {CUT[j // 3]:5d} {('family', 'superfamily', 'fold')[j % 3]:12s} {x[ok, j].mean():.3f}" + ("" if n == sys.argv[1] else "  ours minus this %+.3f [%+.3f, %+.3f]" % (d.mean(), *np.nanquantile(b, [.025, .975]))))
