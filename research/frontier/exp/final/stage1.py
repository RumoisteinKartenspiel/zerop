"""stage1.py sph0.3|sph0.45 [sub|all]  -> db/<db>/cands_*.tsv  (query names prefixed QQ_)
Everything on the target side comes from the DECODED lossy coordinates of that DB (cache/<db>_F.npy, _T0.npy):
512-D vectors, ITQ rotation + sign bits, r_t, k-means residue alphabet, residue codes, k-mer histograms.
Query side: the query's ORIGINAL structure (set.tier0 rows, set.feat rows) through the same fitted maps.
Unsupervised fits (no labels):
  ITQ-511 / ITQ-256 (vq.itq_fit, 50 iters): decoded 512-D vectors of a random half of the 11,211 DB entries
    (np.random.default_rng(0).permutation(N)[:N//2], same half as exp/stage1).
  k-means K=256 spherical: decoded 55-D descriptors of the residues of another random half (rng(1)),
    20 iters on a 400k-residue sample (rng(2)), then 5 iters on all of that half's residues (as exp/stage1 s4_codes.py).
  histogram centring means: decoded DB histograms of half rng(0).
  fusion scales sd_itq, sd_mix: std of the query x DB similarities over the 2,000 subset queries (label-free).
Scores (exactly exp/stage1 s7/s8): ITQ sim = P_q . b_t / nbits (asymmetric: float query projection vs target bits);
CSLS: sim - 0.5 r_t, r_t = mean sim of target t to its 200 nearest DB entries (self excluded, t's float projection as
query side). Two-step: pool M by ITQ-511+CSLS, re-rank by (ITQ511/sd + mix(.5,1,1)/sd_mix) - 0.5 r_t(fusion), keep K."""
import os, sys, json, time
os.environ["TMPDIR"] = "$TESTBED/tmp/final"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
from pathlib import Path
HERE = Path(__file__).resolve().parent; BASE = HERE.parent.parent
sys.path.insert(0, str(BASE / "harness")); sys.path.insert(0, str(BASE / "exp" / "stage1"))
import frontier as H
import numpy as np
import scipy.sparse as sp
import vq as C   # read-only import of exp/stage1/vq.py (kmeans, itq_fit)

which = sys.argv[1]; QSET = sys.argv[2] if len(sys.argv) > 2 else "sub"
out = HERE / "db" / (which + ("" if QSET == "sub" else "_" + QSET)); info = {}
St = H.load(); N = len(St.names); off = St.off; Lr = St.L
idx = {n: i for i, n in enumerate(St.names)}; qn = H.query_names(QSET); qi = np.array([idx[n] for n in qn])
Fd = np.load(HERE / "cache" / f"{which}_F.npy"); Td = np.load(HERE / "cache" / f"{which}_T0.npy")
Tq = np.asarray(St.tier0, np.float32)[qi]
qrows = np.concatenate([np.arange(off[i], off[i + 1]) for i in qi]); Fq = np.asarray(St.feat[qrows], np.float32)
segq = St.seg[qrows]; Lq = Lr[qi]
half0 = np.random.default_rng(0).permutation(N)[: N // 2]
half1 = np.random.default_rng(1).permutation(N)[: N // 2]
t0 = time.time()


def r_t(f, k=200):
    r = np.empty(N, np.float32)
    for b in range(0, N, 1500):
        rows = np.arange(b, min(N, b + 1500)); Sm = f(rows); Sm[np.arange(len(rows)), rows] = -np.inf
        r[rows] = -np.partition(-Sm, k, 1)[:, :k].mean(1)
    return r


def excl_self(s):
    s = s.copy(); s[np.arange(len(qi)), qi] = -np.inf; return s


def write(name, top):
    with open(out / name, "w") as f:
        for q, row in zip(qn, top):
            f.write("".join(f"QQ_{q}\t{St.names[t]}\n" for t in row))
    np.save(out / (name[:-4] + ".npy"), top.astype(np.int32))


def topk(s, K):
    p = np.argpartition(-s, K, 1)[:, :K]; ps = np.take_along_axis(s, p, 1); o = np.argsort(-ps, 1, kind="stable")
    return np.take_along_axis(p, o, 1)


# ---- ITQ ----
itq = {}
for nb in (511, 256):
    mu, W = C.itq_fit(Td[half0], nb); Pd = (Td - mu) @ W; Bd = np.sign(Pd); Bd[Bd == 0] = 1; Pq = (Tq - mu) @ W
    f = lambda rows, Pd=Pd, Bd=Bd, nb=nb: Pd[rows] @ Bd.T / nb
    r = r_t(f); sq = Pq @ Bd.T / nb
    itq[nb] = dict(Pd=Pd, Bd=Bd, Pq=Pq, r=r, sq=sq)
    s1 = excl_self(sq - 0.5 * r[None]); top = topk(s1, 3000); itq[nb]["top"] = top
    write(f"cands_itq{nb}_csls_K1000.tsv", top[:, :1000])
    print("itq", nb, "done %.0fs" % (time.time() - t0), flush=True)
np.save(out / "rt_itq511.npy", itq[511]["r"].astype(np.float16)); np.save(out / "rt_itq256.npy", itq[256]["r"].astype(np.float16))

# ---- residue alphabet (k-means on decoded descriptors, no labels) ----
K = 256
nz = np.linalg.norm(Fd, axis=1) > 0.5
rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in half1]); rows = rows[nz[rows]]
sub = rows[np.random.default_rng(2).choice(len(rows), min(len(rows), 400000), replace=False)]
Cent = C.kmeans(Fd[sub], K, iters=20, seed=3, spherical=True)
Cent = C.kmeans(Fd[rows], K, iters=5, spherical=True, init=Cent)
assign = lambda F: np.concatenate([np.argmax(F[s:s + 200000] @ Cent.T, 1) for s in range(0, len(F), 200000)]).astype(np.int64)
cd, cq = assign(Fd), assign(Fq)
cosd = (Fd[nz] * Cent[cd[nz]]).sum(1).mean(); nzq = np.linalg.norm(Fq, axis=1) > 0.5; cosq = (Fq[nzq] * Cent[cq[nzq]]).sum(1).mean()
info["kmeans_mean_cos_db_decoded"] = float(cosd); info["kmeans_mean_cos_query_original"] = float(cosq)
print("kmeans done %.0fs, mean cos db %.3f query %.3f" % (time.time() - t0, cosd, cosq), flush=True)
np.save(out / "cent_K256.npy", Cent)


def blocks(codes, Lv, seg, n):
    dom = np.repeat(np.arange(n), Lv); res = {}
    for lag in (0, 1, 2):
        if lag == 0:
            M = sp.csr_matrix((np.ones(len(codes), np.float32), (dom, codes)), shape=(n, K))
        else:
            a = np.arange(len(codes) - lag); ok = (dom[a] == dom[a + lag]) & (seg[a] == seg[a + lag]); a = a[ok]
            M = sp.csr_matrix((np.ones(len(a), np.float32), (dom[a], codes[a] * K + codes[a + lag])), shape=(n, K * K))
        M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
        res[lag] = M.sqrt().tocsr()
    return res


Bdb = blocks(cd, Lr, St.seg, N); Bqq = blocks(cq, Lq, segq, len(qi))
cen = {}
for lag in (0, 1, 2):
    B = Bdb[lag]; m = np.asarray(B[half0].mean(0)).ravel(); mm = m @ m
    xm = B @ m; nr = np.sqrt(np.maximum(np.asarray(B.multiply(B).sum(1)).ravel() - 2 * xm + mm, 1e-12))
    Bq = Bqq[lag]; xq = Bq @ m; nq = np.sqrt(np.maximum(np.asarray(Bq.multiply(Bq).sum(1)).ravel() - 2 * xq + mm, 1e-12))
    cen[lag] = (B, xm, nr, Bq, xq, nq, mm)


def mix_db(rows, w=(0.5, 1, 1)):
    s = 0
    for wi, lag in zip(w, (0, 1, 2)):
        B, xm, nr, _, _, _, mm = cen[lag]
        G = (B[rows] @ B.T).toarray(); s = s + wi * (G - xm[rows][:, None] - xm[None] + mm) / nr[rows][:, None] / nr[None]
    return s


def mix_q(w=(0.5, 1, 1)):
    s = 0
    for wi, lag in zip(w, (0, 1, 2)):
        B, xm, nr, Bq, xq, nq, mm = cen[lag]
        G = (Bq @ B.T).toarray(); s = s + wi * (G - xq[:, None] - xm[None] + mm) / nq[:, None] / nr[None]
    return s


mq = mix_q(); I5 = itq[511]
sd_itq = float(np.std(I5["sq"])); sd_mix = float(np.std(mq)); info.update(sd_itq511=sd_itq, sd_mix=sd_mix)
f2 = lambda rows: I5["Pd"][rows] @ I5["Bd"].T / 511 / sd_itq + mix_db(rows) / sd_mix
r2 = r_t(f2); np.save(out / "rt_fusion.npy", r2.astype(np.float16))
s2 = excl_self(I5["sq"] / sd_itq + mq / sd_mix - 0.5 * r2[None])
print("fusion r_t done %.0fs" % (time.time() - t0), flush=True)
M = 3000; pool = I5["top"][:, :M]
ps = np.take_along_axis(s2, pool, 1); o = np.argsort(-ps, 1, kind="stable"); ranked = np.take_along_axis(pool, o, 1)
for Kk in (300, 1000):
    write(f"cands_two_M3000_K{Kk}.tsv", ranked[:, :Kk])
# one-step fusion for reference (not run in the engine unless time permits)
write("cands_fusion_onestep_K1000.tsv", topk(s2, 1000))

if QSET != "sub":
    (out / "stage1_info.json").write_text(json.dumps(info, indent=1)); print("all done %.0fs" % (time.time() - t0)); sys.exit(0)
# ---- the same lists scored on exp/stage1's stock all-pairs table (stock DB Stage 2/3, symmetric stock queries) ----
Mall = np.load(BASE / "exp" / "stage1" / "cache" / "allpairs_r3d1.npy", mmap_mode="r")
qB = set((BASE / "exp" / "accuracy" / "q_sub_B.txt").read_text().split())
allnames = (H.PREP / "domains.txt").read_text().split()
def e2e(cand, qset):
    hits = {}
    for i, (q, c) in enumerate(zip(qn, cand)):
        if q not in qset: continue
        c = np.asarray(c); s = np.asarray(Mall[i, c]); ok = np.isfinite(s); c, s = c[ok], s[ok]
        hits[q] = [(St.names[t], float(v)) for t, v in zip(c, s)]
    return H.evaluate_subset(hits, St.lab, allnames, qset)
tab = {}
for nm_, cand in (("itq256_csls_K1000", itq[256]["top"][:, :1000]), ("itq511_csls_K1000", I5["top"][:, :1000]),
                  ("two_M3000_K300", ranked[:, :300]), ("two_M3000_K1000", ranked[:, :1000])):
    for qs_name, qs in (("sub", set(qn)), ("B", qB)):
        m = e2e(cand, qs); tab[f"{nm_}|{qs_name}"] = H.short(m); print("table-e2e", nm_, qs_name, H.short(m), flush=True)
info["allpairs_table_e2e"] = tab
(out / "stage1_info.json").write_text(json.dumps(info, indent=1))
print("all done %.0fs" % (time.time() - t0), flush=True)
