"""Supervised re-scoring of the stock hit list from per-hit components (no extra storage).
Train on hits of half-A queries (superfamily split), evaluate on half-B queries of the subset."""
import sys, numpy as np, common as C
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
trainrun = sys.argv[1] if len(sys.argv) > 1 else "runs/sub"
def feats(d):
    s = np.clip(d["s"], 0, None); s1d = d["s1d"]; L = np.clip(d["lddt"], 0, None); T = np.clip(d["tm"], 0, None)
    top1 = s.max(1, keepdims=True) + 1e-6
    rank = np.argsort(np.argsort(-d["s"], 1, kind="stable"), 1)
    X = [np.log1p(s), np.log1p(np.clip(s1d, 0, None)), L, T, np.log(d["lq"]), np.log(d["lt"]), d["cos"],
         np.log1p(np.clip(d["fwd"], 0, None)), np.log1p(rank), s / top1, np.broadcast_to(np.log1p(top1), s.shape),
         (d["fwd"] - s1d) / (d["fwd"] + 1)]
    return np.stack([x.astype(np.float32) for x in X], -1)
names = "logs logs1d lddt tm loglq loglt cos logfwd logrank s/top1 logtop1 revfrac".split()
dtr = C.load_run(trainrun); dte = C.load_run("runs/sub")
qtr = dtr["q"]; trA = C.HALF[qtr] == "A"
Xtr = feats(dtr)[trA]; ttr = dtr["t"][trA]; qq = qtr[trA][:, None]
pos_sf = C.SF[ttr] == C.SF[qq]; neg = C.FOLD[ttr] != C.FOLD[qq]
qte = dte["q"]; A = C.HALF[qte] == "A"; B = ~A; Xte = feats(dte)
def row(name, sc):
    a, b = C.evaluate(qte, dte["t"], sc, A), C.evaluate(qte, dte["t"], sc, B)
    print("%-44s A %s | B %s" % (name, C.short(a), C.short(b)), flush=True)
row("stock", dte["s"])
for lbl, sel in (("sf", pos_sf | neg), ):
    y = pos_sf[sel].astype(int); X = Xtr[sel]
    print("train n", len(y), "pos", y.sum())
    for cols, cname in ((slice(0, 8), "per-hit only"), (slice(None), "+query context")):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[:, cols], y)
        row(f"logreg {cname}", lr.decision_function(Xte[..., cols].reshape(-1, Xte[..., cols].shape[-1])).reshape(dte["s"].shape))
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=0).fit(X[:, cols], y)
        p = gb.predict_proba(Xte[..., cols].reshape(-1, Xte[..., cols].shape[-1]))[:, 1].reshape(dte["s"].shape)
        row(f"HGB {cname}", np.log(p + 1e-12) - np.log1p(-p + 1e-12))
