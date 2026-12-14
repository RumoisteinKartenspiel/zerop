"""Step 4b: refine the code-histogram prefilter (centred sqrt-frequency uni/bi/skip-gram blocks), fuse it
with tier0, and compress it (projection -> PCA -> ITQ) to a small RAM code computed at DB load time.
Everything unsupervised; means/PCA/ITQ fitted on a random half of the domains."""
import json, sys
import numpy as np
import scipy.sparse as sp
from common import *
import vq as C

K = 256
St = S(); N = len(St.names); Lr = St.L
qi = qidx(); gt = stock_top(1000); rel = rel_all_list()
codes = np.load(CACHE / f"codes_K{K}.npy"); dom = np.repeat(np.arange(N), Lr)
half = np.random.default_rng(0).permutation(N)[: N // 2]
res_path = EXP / "results_s4b.json"; res = {}


def rec(name, top, extra=None):
    np.save(CACHE / f"zs_K{K}_{name}.npy", top[:, :1000].astype(np.int32))
    r = {f"rel@{n}": recall(top[:, :n], rel) for n in (100, 300, 1000)}
    r["rec_top1000@1000"] = recall(top[:, :1000], gt)
    if extra: r.update(extra)
    res[name] = r; res_path.write_text(json.dumps(res, indent=1))
    print("%-34s top1000@1000 %.3f  rel@100/300/1000 %.3f %.3f %.3f" % (name, r["rec_top1000@1000"], r["rel@100"], r["rel@300"], r["rel@1000"]), flush=True)


def block(lag):
    """sqrt of the normalized k-mer frequency vector (unit L2 per row). lag 0 = unigram."""
    if lag == 0:
        M = sp.csr_matrix((np.ones(len(codes), np.float32), (dom, codes.astype(np.int64))), shape=(N, K))
    else:
        a = np.arange(len(codes) - lag); ok = (dom[a] == dom[a + lag]) & (St.seg[a] == St.seg[a + lag]); a = a[ok]
        M = sp.csr_matrix((np.ones(len(a), np.float32), (dom[a], codes[a].astype(np.int64) * K + codes[a + lag])), shape=(N, K * K))
    M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
    return M.sqrt().tocsr()


def centred_cos(M, m):
    """Q x N centred cosine for sparse unit rows M and dense mean m (fit on half)."""
    G = (M[qi] @ M.T).toarray(); xm = M @ m; mm = m @ m
    S_ = G - xm[qi][:, None] - xm[None] + mm
    nrm = np.sqrt(np.maximum(np.asarray(M.multiply(M).sum(1)).ravel() - 2 * xm + mm, 1e-12))
    return S_ / nrm[qi][:, None] / nrm[None]


blocks = {lag: block(lag) for lag in (0, 1, 2, 3)}
means = {lag: np.asarray(blocks[lag][half].mean(0)).ravel() for lag in blocks}
cs = {lag: centred_cos(blocks[lag], means[lag]) for lag in blocks}
for lag in blocks:
    rec(f"c_lag{lag}", topn_from_scores(cs[lag], qi, 1000))
for w in ((1, 1, 0, 0), (1, 1, 1, 0), (1, 1, 1, 1), (0.5, 1, 1, 0), (1, 0.5, 0.5, 0), (2, 1, 1, 0)):
    sc = sum(wi * cs[l] for wi, l in zip(w, (0, 1, 2, 3)))
    rec("c_mix_" + "_".join(map(str, w)), topn_from_scores(sc, qi, 1000))
T = tier0(); ct = T[qi] @ T.T
mix = cs[0] + cs[1] + cs[2]
for a in (0.5, 1.0, 2.0):
    rec(f"fuse_tier0+{a}xmix", topn_from_scores(ct + a * mix / 3, qi, 1000))

# --- compression: random projection of each block -> concat -> PCA (half) -> float / ITQ bits ---------
rng = np.random.default_rng(7); Z = []
for lag in (0, 1, 2):
    B = blocks[lag]; m = means[lag]
    if B.shape[1] <= 1024:
        Zb = B.toarray() - m
    else:
        G = (rng.standard_normal((B.shape[1], 1024)) / 32).astype(np.float32)
        Zb = B @ G - m @ G
    Zb /= np.maximum(np.linalg.norm(Zb, axis=1, keepdims=True), 1e-8)
    Z.append(Zb)
Z = np.hstack(Z).astype(np.float32)
rec("proj_mix_f32", topn_from_scores(Z[qi] @ Z.T, qi, 1000), {"dim": Z.shape[1]})
mu, Vt, s = C.pca_fit(Z[half])
for d in (512, 256, 128):
    P = Vt[:d].T; Zp = (Z - mu) @ P; Zn = Zp / np.linalg.norm(Zp, axis=1, keepdims=True)
    rec(f"proj_mix_pca{d}_cos", topn_from_scores(Zn[qi] @ Zn.T, qi, 1000))
np.save(CACHE / "histmix_Z.npy", Z)
for nb in (64, 128, 256, 511):
    m2, W = C.itq_fit(Z[half], nb); Bb = np.sign((Z - m2) @ W)
    rec(f"histmix_itq{nb}b", topn_from_scores(((Z[qi] - m2) @ W) @ Bb.T, qi, 1000), {"bytes": W.shape[1] / 8})
    # query from codes too (symmetric) is not needed: the query side always has its codes + floats
# fusion of compressed hist code with compressed tier0 code (both ITQ)
for nb in (128, 256):
    m2, W = C.itq_fit(Z[half], nb // 2); Bh = np.sign((Z - m2) @ W); sh = ((Z[qi] - m2) @ W) @ Bh.T / W.shape[1]
    m3, W3 = C.itq_fit(T[half], nb // 2); Bt = np.sign((T - m3) @ W3); st = ((T[qi] - m3) @ W3) @ Bt.T / W3.shape[1]
    sh /= sh.std(); st /= st.std()
    rec(f"itq_tier0{nb//2}b+hist{nb//2}b", topn_from_scores(sh + st, qi, 1000), {"bytes": nb / 8})
