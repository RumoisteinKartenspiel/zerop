"""choose WCCN lam on DEV only: 2-fold CV over DEV folds (fit on one half, query the other half; DB = all SCOPe)"""
import sys, numpy as np
sys.argv = ["x"]; sys.path.insert(0, ".")
import wccn as W
folds = np.unique(W.fold[W.isdev]); rng = np.random.default_rng(11); rng.shuffle(folds); half = set(folds[: len(folds) // 2])
inA = np.array([f in half for f in W.fold]) & W.isdev; inB = W.isdev & ~inA
res = {}
for lam in (1.0, 0.3, 0.1, 0.03, 0.01):
    acc = []
    for fit_m, q_m in ((inA, inB), (inB, inA)):
        mu, M = W.fit(W.X[fit_m], W.sf[fit_m], lam); E = W.V.l2(((W.X - mu) @ M).astype(np.float32))
        W.q = np.where(q_m & W.inu)[0]; r = W.recall(E, 0.5)[1000]; acc.append([float(x) for x in r.split("/")])
    res[lam] = np.mean(acc, 0); print(lam, np.round(res[lam], 3), flush=True)
W.q = np.where(W.isdev & W.inu)[0]
E0 = W.V.l2(W.X.astype(np.float32)); print("no wccn (CSLS), DEV queries", W.recall(E0, 0.5)[1000])
