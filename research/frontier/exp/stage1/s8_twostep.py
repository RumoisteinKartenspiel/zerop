"""(copied setup from s7_csls.py) CSLS on top of the best Stage-1 candidates: rank by sim - 0.5*r_t, r_t = mean similarity of target t to its
200 nearest DB entries in the SAME representation (t's own vector/float used as the query side for asymmetric
codes). e2e from the all-pairs table at shortlists 300/1000/2000, on the whole subset and on the accuracy
agent's held-out half B (exp/accuracy/q_sub_B.txt, superfamily split split_sf.tsv)."""
import json
import numpy as np
import scipy.sparse as sp
from common import *
import vq as C
from allpairs import table

St = S(); N = len(St.names); Lr = St.L; nm = names(); qi = qidx(); qn = H.query_names("sub")
T = tier0(); T16 = tier0_fp16()
half = np.random.default_rng(0).permutation(N)[: N // 2]
qB = set((BASE / "exp" / "accuracy" / "q_sub_B.txt").read_text().split())
lab = St.lab; allnames = (H.PREP / "domains.txt").read_text().split()
M_all = table()


def e2e(cand, qset):
    hits = {}
    for i, (q, c) in enumerate(zip(qn, cand)):
        if q not in qset:
            continue
        c = np.asarray(c); s = M_all[i, c]; ok = np.isfinite(s); c, s = c[ok], s[ok]
        if len(c) > 1000:
            k = np.argpartition(-s, 1000)[:1000]; c, s = c[k], s[k]
        hits[q] = [(nm[t], float(v)) for t, v in zip(c, s)]
    return H.evaluate_subset(hits, lab, allnames, qset)


# ---- representations: each is f(rows) -> (len(rows), N) similarity ----------------------------------
K = 256; codes = np.load(CACHE / "codes_K256.npy"); dom = np.repeat(np.arange(N), Lr)


def block(lag):
    if lag == 0:
        M = sp.csr_matrix((np.ones(len(codes), np.float32), (dom, codes.astype(np.int64))), shape=(N, K))
    else:
        a = np.arange(len(codes) - lag); ok = (dom[a] == dom[a + lag]) & (St.seg[a] == St.seg[a + lag]); a = a[ok]
        M = sp.csr_matrix((np.ones(len(a), np.float32), (dom[a], codes[a].astype(np.int64) * K + codes[a + lag])), shape=(N, K * K))
    M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
    return M.sqrt().tocsr()


blk = {}
for lag in (0, 1, 2):
    B = block(lag); m = np.asarray(B[half].mean(0)).ravel(); xm = B @ m; mm = m @ m
    nr = np.sqrt(np.maximum(np.asarray(B.multiply(B).sum(1)).ravel() - 2 * xm + mm, 1e-12))
    blk[lag] = (B, xm, mm, nr)


def ccos(lag, rows):
    B, xm, mm, nr = blk[lag]
    G = (B[rows] @ B.T).toarray()
    return (G - xm[rows][:, None] - xm[None] + mm) / nr[rows][:, None] / nr[None]


def mix_w(w):
    return lambda rows: sum(wi * ccos(l, rows) for wi, l in zip(w, (0, 1, 2)) if wi)


mu5, W5 = C.itq_fit(T[half], 511); B5 = np.sign((T - mu5) @ W5); P5 = (T - mu5) @ W5
mu2, W2 = C.itq_fit(T[half], 256); B2 = np.sign((T - mu2) @ W2); P2 = (T - mu2) @ W2
reps = {
    "fp16": lambda rows: T16[rows] @ T16.T,
    "itq511": lambda rows: P5[rows] @ B5.T / 511,
    "itq256": lambda rows: P2[rows] @ B2.T / 256,
}
mixA = mix_w((1, 1, 1)); mixB = mix_w((0.5, 1, 1))
# scale constants for fusion: std of each similarity over the subset queries (fit-free normalisation)
sd = {k: float(np.std(f(qi))) for k, f in reps.items()}
sdA = float(np.std(mixA(qi))); sdB = float(np.std(mixB(qi)))
# reps["fp16+mix(1,1,1)/3"] = lambda rows: T16[rows] @ T16.T + mixA(rows) / 3          # = earlier fuse_tier0+1.0xmix
reps["itq511+mix(.5,1,1) z1"] = lambda rows: P5[rows] @ B5.T / 511 / sd["itq511"] + mixB(rows) / sdB
# z2 = lambda rows: P5[rows] @ B5.T / 511 / sd["itq511"] + 2 * mixB(rows) / sdB



def r_t(f, k=200):
    r = np.empty(N, np.float32)
    for b in range(0, N, 1500):
        rows = np.arange(b, min(N, b + 1500)); Sm = f(rows); Sm[np.arange(len(rows)), rows] = -np.inf
        r[rows] = -np.partition(-Sm, k, 1)[:, :k].mean(1)
    return r



# ---------------- two-step: ITQ-511+CSLS keeps M, fusion(ITQ-511+mix)+CSLS re-ranks to K ----------------
f1 = reps["itq511"]; f2 = reps["itq511+mix(.5,1,1) z1"]
s1 = f1(qi) - 0.5 * r_t(f1)[None]
s2 = f2(qi) - 0.5 * r_t(f2)[None]
s1[np.arange(len(qi)), qi] = -np.inf; s2[np.arange(len(qi)), qi] = -np.inf
o1 = np.argsort(-s1, 1)
res = {}; out = EXP / "results_s8_twostep.json"
for M in (1000, 2000, 3000, 5000, N - 1):
    pool = o1[:, :M]
    ps = np.take_along_axis(s2, pool, 1); o = np.argsort(-ps, 1); ranked = np.take_along_axis(pool, o, 1)
    for Kk in (300, 1000):
        if Kk > M: continue
        for qs_name, qs in (("sub", set(qn)), ("B", qB)):
            m = e2e(ranked[:, :Kk], qs)
            key = f"M{M}|K{Kk}|{qs_name}"
            res[key] = {"roc5": [m[l]["roc5"] for l in ("family", "superfamily", "fold")],
                        "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]]}
            print("M=%-6d K=%-5d %-3s ROC5 %.3f/%.3f/%.3f  sens %.3f/%.3f/%.3f" % (M, Kk, qs_name, *res[key]["roc5"], *res[key]["sens"]), flush=True)
    out.write_text(json.dumps(res, indent=1))
