"""Step 5: is the 512-D cosine the best prefilter? Unsupervised (PCA whitening, fit on half the domains)
and supervised (within-superfamily whitening / LDA, fit on half the superfamilies, evaluated on queries
from the other half) linear re-weightings of tier0. Metric: recall of same-superfamily (non-self) targets
within the top-N, and recall of the stock relevant-final set."""
import json
import numpy as np
from common import *

T = tier0(); N = len(T); qi = qidx(); fam, sf, fold = labels(); rel = rel_all_list()
usf = np.unique(sf); rng = np.random.default_rng(5); A = set(rng.permutation(usf)[: len(usf) // 2])
inA = np.array([s in A for s in sf])
qB = qi[~inA[qi]]; qB_mask = ~inA[qi]                 # evaluation queries: superfamily in half B
print("queries in half B: %d" % len(qB))
res = {}


def sf_recall(top, qs):
    r = []
    for q, t in zip(qs, top):
        pos = np.flatnonzero(sf == sf[q]); pos = pos[pos != q]
        if len(pos):
            r.append(np.isin(pos, t).mean())
    return float(np.mean(r))


def evaluate(name, W, extra=None):
    """W: 512 x d projection, score = cos(q W, t W)."""
    Z = T @ W; Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    sc = Z[qB] @ Z.T
    top = topn_from_scores(sc, qB, 1000)
    relB = [r for r, m in zip(rel, qB_mask) if m]
    r = {n: sf_recall(top[:, :n], qB) for n in (50, 100, 300, 1000)}
    r.update({f"rel@{n}": recall(top[:, :n], relB) for n in (100, 300, 1000)})
    res[name] = r
    print("%-30s sf-recall@50/100/300/1000 %.3f %.3f %.3f %.3f   rel@100/300/1000 %.3f %.3f %.3f" % (
        name, r[50], r[100], r[300], r[1000], r["rel@100"], r["rel@300"], r["rel@1000"]), flush=True)
    np.save(CACHE / f"s5_{name}.npy", top.astype(np.int32))


evaluate("stock_cos", np.eye(512, dtype=np.float32))
# unsupervised: PCA whitening, fit on random half of domains
half = np.random.default_rng(0).permutation(N)[: N // 2]
mu = T[half].mean(0); U, s, Vt = np.linalg.svd(T[half] - mu, full_matrices=False)
for d in (512, 256, 128):
    for a in (0.0, 0.25, 0.5, 1.0):
        if d == 512 and a == 0.0:
            continue
        W = Vt[:d].T * (s[:d] / s[0]) ** (-a)
        evaluate(f"pcaw_d{d}_a{a}", W.astype(np.float32))
# supervised: within-superfamily scatter on half A -> whitening (shrinkage)
XA = T[inA]; sA = sf[inA]
cls, inv = np.unique(sA, return_inverse=True)
cm = np.zeros((len(cls), 512)); np.add.at(cm, inv, XA); cnt = np.bincount(inv); cm /= cnt[:, None]
multi = cnt[inv] > 1
Xw = (XA - cm[inv])[multi]
Sw = Xw.T @ Xw / len(Xw)
Sb = np.cov((cm[cnt > 1] - XA.mean(0)).T)
ew, Ew = np.linalg.eigh(Sw)
for lam in (1.0, 0.3, 0.1, 0.03):
    reg = lam * ew.mean()
    W = Ew @ np.diag((ew + reg) ** -0.5)
    evaluate(f"wsf_whiten_lam{lam}", W.astype(np.float32))
    # LDA: whiten then keep the top between-class directions
    Bm = W.T @ Sb @ W; eb, Eb = np.linalg.eigh(Bm); Eb = Eb[:, ::-1]
    for d in (256, 128):
        evaluate(f"lda_lam{lam}_d{d}", (W @ Eb[:, :d]).astype(np.float32))
(EXP / "results_s5.json").write_text(json.dumps(res, indent=1))
