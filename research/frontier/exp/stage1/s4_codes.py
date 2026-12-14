"""Step 4: zero-storage Stage-1 from a per-residue code string (spherical k-means K=256 alphabet over
the 55-D descriptors, fitted on the residues of a random half of the domains)."""
import json, sys, time
import numpy as np
import scipy.sparse as sp
from common import *
import vq as C
from zerop import pool

K = int(sys.argv[1]) if len(sys.argv) > 1 else 256
St = S(); N = len(St.names); off = St.off; Lr = St.L
qi = qidx(); gt = stock_top(1000); rel = rel_all_list()
res_path = EXP / f"results_s4_K{K}.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}

cf = CACHE / f"codes_K{K}.npy"; cc = CACHE / f"cent_K{K}.npy"
F = np.asarray(St.feat)
nz = np.linalg.norm(F, axis=1) > 0.5
print("zero descriptor rows: %d of %d" % ((~nz).sum(), len(F)), flush=True)
if not cf.exists():
    rng = np.random.default_rng(1); half = rng.permutation(N)[: N // 2]
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in half]); rows = rows[nz[rows]]
    t = time.time()
    sub = rows[np.random.default_rng(2).choice(len(rows), min(len(rows), 400000), replace=False)]
    Cent = C.kmeans(F[sub], K, iters=20, seed=3, spherical=True)
    Cent = C.kmeans(F[rows], K, iters=5, spherical=True, init=Cent)
    codes = np.empty(len(F), np.uint8 if K <= 256 else np.uint16)
    for s in range(0, len(F), 200000):
        codes[s:s + 200000] = np.argmax(F[s:s + 200000] @ Cent.T, 1)
    np.save(cf, codes); np.save(cc, Cent); print("kmeans %.0fs" % (time.time() - t), flush=True)
codes = np.load(cf); Cent = np.load(cc)
cosq = (F[nz] * Cent[codes[nz]]).sum(1)
print("mean cos(desc, centroid) %.3f  (median %.3f)" % (cosq.mean(), np.median(cosq)), flush=True)
dom = np.repeat(np.arange(N), Lr)


def report(name, X, Xq=None, note=""):
    X = np.asarray(X, np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xq = X[qi] if Xq is None else Xq
    top = topn_from_scores(Xq @ X.T, qi, 5000)
    np.save(CACHE / f"zs_K{K}_{name}.npy", top.astype(np.int32))
    r = {"dim": X.shape[1], "note": note}
    for n in (1000, 2000, 5000):
        r[f"rec_top1000@{n}"] = recall(top[:, :n], gt)
    for n in (100, 300, 1000):
        r[f"rel@{n}"] = recall(top[:, :n], rel)
    res[name] = r
    print("%-26s dim %6d top1000@1000/2000/5000 %.3f %.3f %.3f  rel@100/300/1000 %.3f %.3f %.3f" % (
        name, X.shape[1], r["rec_top1000@1000"], r["rec_top1000@2000"], r["rec_top1000@5000"],
        r["rel@100"], r["rel@300"], r["rel@1000"]), flush=True)
    res_path.write_text(json.dumps(res, indent=1))
    return X


# --- (a) bag of codes -------------------------------------------------------------------------
H1 = sp.csr_matrix((np.ones(len(codes), np.float32), (dom, codes.astype(np.int64))), shape=(N, K)).toarray()
df = (H1 > 0).sum(0); idf = np.log((N + 1) / (df + 1)) + 1
report("hist_raw", H1)
report("hist_sqrt", np.sqrt(H1))
report("hist_sqrt_idf", np.sqrt(H1) * idf)
Hc = np.sqrt(H1 / Lr[:, None]); Hc = Hc - Hc.mean(0)
report("hist_sqrt_centered", Hc)


# --- (b) code k-mers (lag-k pairs within a segment) ---------------------------------------
def pair_hist(lag):
    a = np.arange(len(codes) - lag)
    ok = (dom[a] == dom[a + lag]) & (St.seg[a] == St.seg[a + lag])
    a = a[ok]
    col = codes[a].astype(np.int64) * K + codes[a + lag]
    return sp.csr_matrix((np.ones(len(a), np.float32), (dom[a], col)), shape=(N, K * K))


def sparse_cos_top(name, M, note=""):
    M = M.tocsr().astype(np.float32)
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); M = sp.diags(1 / np.maximum(nrm, 1e-8)) @ M
    sc = (M[qi] @ M.T).toarray()
    top = topn_from_scores(sc, qi, 5000); np.save(CACHE / f"zs_K{K}_{name}.npy", top.astype(np.int32))
    r = {"dim": M.shape[1], "note": note}
    for n in (1000, 2000, 5000):
        r[f"rec_top1000@{n}"] = recall(top[:, :n], gt)
    for n in (100, 300, 1000):
        r[f"rel@{n}"] = recall(top[:, :n], rel)
    res[name] = r
    print("%-26s dim %6d top1000@1000/2000/5000 %.3f %.3f %.3f  rel@100/300/1000 %.3f %.3f %.3f" % (
        name, M.shape[1], r["rec_top1000@1000"], r["rec_top1000@2000"], r["rec_top1000@5000"],
        r["rel@100"], r["rel@300"], r["rel@1000"]), flush=True)
    res_path.write_text(json.dumps(res, indent=1))


P1, P2 = pair_hist(1), pair_hist(2)
sparse_cos_top("bigram1_sqrt", P1.sqrt())
U = sp.csr_matrix(np.sqrt(H1)); U = sp.diags(1 / np.linalg.norm(np.sqrt(H1), axis=1)) @ U
def nrm(M):
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); return sp.diags(1 / np.maximum(n, 1e-8)) @ M
sparse_cos_top("uni+bi1+bi2_sqrt", sp.hstack([nrm(sp.csr_matrix(np.sqrt(H1))), nrm(P1.sqrt()), nrm(P2.sqrt())]))

# --- (c) pooled centroid statistics (pool-lite, all linear in the uni/pair histograms) --------
Hn = H1 / Lr[:, None]
mu = Hn @ Cent                                            # mean of reconstructed descriptors
CC = np.einsum("ki,kj->kij", Cent, Cent).reshape(K, -1)
cov0 = (Hn @ CC).reshape(N, 55, 55) - mu[:, :, None] * mu[:, None, :]
iu = np.triu_indices(55, 1)
def l2n(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
def ssqrt(x): return np.sign(x) * np.sqrt(np.abs(x))
feat_lite = np.hstack([0.65 * l2n(mu), l2n(ssqrt(cov0[:, iu[0], iu[1]]))])
report("poolite_mu_cov0", feat_lite)
lagf = []
for lag, P in ((1, P1), (2, P2)):
    Pn = P.multiply(1 / np.maximum(np.asarray(P.sum(1)), 1)).tocsr()
    lc = (Pn @ CC.reshape(K, 55, 55).reshape(K, -1) if False else None)
    # lag cross-moment: sum_ab p_ab C_a C_b^T  = Cent^T Pab Cent ; computed per entry
    M = np.zeros((N, 55, 55), np.float32)
    for i in range(N):
        row = Pn.getrow(i); a, b = np.divmod(row.indices, K)
        M[i] = (Cent[a] * row.data[:, None]).T @ Cent[b]
    M -= mu[:, :, None] * mu[:, None, :]
    lagf.append(0.55 * l2n(ssqrt(M.reshape(N, -1))))
report("poolite_mu_cov0_lag12", np.hstack([feat_lite] + lagf))

# --- (d) the full pool.py on reconstructed descriptors --------------------------------------
fr = CACHE / f"tier0rec_K{K}.npy"
if not fr.exists():
    t = time.time(); R = np.zeros((N, 512), np.float32)
    for i in range(N):
        X = Cent[codes[off[i]:off[i + 1]]].copy(); X[~nz[off[i]:off[i + 1]]] = 0
        R[i] = pool.domain_vector(X, St.seg[off[i]:off[i + 1]])
    np.save(fr, R); print("pool on reconstructed: %.0fs" % (time.time() - t), flush=True)
R = np.load(fr)
report("tier0_from_codes", R, note="pool.py on centroid-reconstructed descriptors; query also from codes")
report("tier0_from_codes_qfloat", R, Xq=tier0()[qi], note="query uses its true float tier0")
