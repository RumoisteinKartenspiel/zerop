"""Shared loader + vectorized evaluator (matches harness frontier._evaluate; checked in check_eval.py)."""
import numpy as np, os, sys
from collections import Counter
BASE = "$TESTBED"
P = BASE + "/data/prep/"
HERE = BASE + "/exp/accuracy/"
names = open(P + "domains.txt").read().split()
idx = {n: i for i, n in enumerate(names)}
lab = dict(l.split() for l in open(P + "lookup.tsv"))
N = len(names)
fam_s = [lab[n] for n in names]; sf_s = [".".join(x.split(".")[:3]) for x in fam_s]; fold_s = [".".join(x.split(".")[:2]) for x in fam_s]
def _codes(v):
    u = {s: i for i, s in enumerate(sorted(set(v)))}; return np.array([u[s] for s in v])
FAM, SF, FOLD = _codes(fam_s), _codes(sf_s), _codes(fold_s)
cF, cS, cO = np.bincount(FAM), np.bincount(SF), np.bincount(FOLD)
half = dict(l.split() for l in open(HERE + "split_sf.tsv"))
HALF = np.array([half[s] for s in sf_s])
SUB = np.array([idx[n] for n in open(P + "queries_sub.txt").read().split()])

def load_run(prefix, K=1000):
    """prefix e.g. runs/sub. Returns dict of (nq,K) arrays aligned to the r3d1 tsv order (sorted by final score)."""
    cache = HERE + prefix + "_cache.npz"
    if os.path.exists(cache):
        return dict(np.load(cache))
    def rd(fn):
        out = []
        with open(fn) as f:
            for l in f:
                out.append(l.rstrip("\n").split("\t"))
        return out
    h = rd(HERE + prefix + "_r3d1.tsv"); pmap = {}
    for r in rd(HERE + prefix + "_pre3d.tsv"):
        pmap[(r[0], r[1])] = r[2:]
    nq = len(h) // K; assert nq * K == len(h)
    d = {"q": np.array([idx[h[i * K][0]] for i in range(nq)]), "t": np.array([idx[r[1]] for r in h]).reshape(nq, K)}
    for j, c in enumerate(["s", "lddt", "tm"]):
        d[c] = np.array([float(r[2 + j]) for r in h]).reshape(nq, K)
    pre = np.array([[float(x) for x in pmap[(r[0], r[1])]] for r in h])
    for j, c in enumerate(["lq", "lt", "fwd", "s1d", "elig", "cos"]):
        d[c] = pre[:, j].reshape(nq, K)
    np.savez(cache, **d)
    return d

def evaluate(q, t, score, qmask=None):
    """q (nq,), t (nq,K) target idx, score (nq,K). Returns dict like harness."""
    if qmask is not None:
        q, t, score = q[qmask], t[qmask], score[qmask]
    o = np.argsort(-score, axis=1, kind="stable")
    t = np.take_along_axis(t, o, 1); sc = np.take_along_axis(score, o, 1)
    qq = q[:, None]
    samefold = FOLD[t] == FOLD[qq]; samesf = SF[t] == SF[qq]; samefam = FAM[t] == FAM[qq]
    fp = ~samefold
    fpc = np.cumsum(fp, 1)
    out = {}
    npos = {"family": cF[FAM[q]] - 1, "superfamily": cS[SF[q]] - cF[FAM[q]], "fold": cO[FOLD[q]] - cS[SF[q]]}
    tpm = {"family": samefam, "superfamily": samesf & ~samefam, "fold": samefold & ~samesf}
    for lv in ("family", "superfamily", "fold"):
        tpc = np.cumsum(tpm[lv], 1)
        acc = np.zeros(len(q)); acc1 = np.zeros(len(q))
        for k in range(1, 6):
            # tp count at the k-th FP; if fewer than k FPs, tp at end
            pos = np.argmax((fpc == k) & fp, axis=1); has = ((fpc == k) & fp).any(1)
            v = np.where(has, tpc[np.arange(len(q)), pos], tpc[:, -1])
            acc += v
            if k == 1: acc1 = v
        ok = npos[lv] > 0
        out[lv] = {"n_queries": int(ok.sum()), "roc5": float((acc[ok] / 5 / npos[lv][ok]).mean()), "roc1": float((acc1[ok] / npos[lv][ok]).mean())}
    lab_ = np.where(samesf, 1, np.where(fp, 0, -1)).ravel(); s = sc.ravel()
    keep = lab_ >= 0; s = s[keep]; lab_ = lab_[keep]
    oo = np.argsort(-s, kind="stable"); s = s[oo]; lab_ = lab_[oo]
    tp = np.cumsum(lab_); fpn = np.cumsum(1 - lab_); last = np.r_[s[1:] != s[:-1], True]
    tp, fpn = tp[last], fpn[last]; fdr = fpn / np.maximum(tp + fpn, 1)
    total = (cS[SF[q]] - 1).sum()
    for a in (1, 5, 10):
        ok = fdr <= a / 100; out[f"sens_at_fdr{a}"] = float(tp[ok].max() / total) if ok.any() else 0.0
    return out

def short(m):
    return "%.3f/%.3f/%.3f  %.3f/%.3f/%.3f" % (m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"], m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"])

def vec(m):
    return np.array([m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"], m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]])
