"""Spherical k-means codebook for per-residue 55-D descriptors (Part B).

Fit on residues of a random HALF of the domains (split by domain, seed 0), K_real = 255 clusters, code 255 =
all-zero (invalid) residue. Writes into data/:
  codes_K256.u8            uint8 per residue (Nres, same order as set.feat.bin / scope40 DB)
  cent_K256_mean.f32       256 x 55 float32: cluster MEAN of the unit vectors (E[t | code], unnormalised;
                           the MMSE estimate of q.t given the code), row 255 = 0
  cent_K256_unit.f32       same, normalised to unit length (spherical centroid), row 255 = 0
  fit_half.txt             names of the domains whose residues were used for fitting
and prints quantisation quality (mean cos(t, unit centroid), dot-product RMSE) on the fit half vs held-out half.
usage: kmeans_codes.py [K_real=255] [sample=300000]
"""
import sys, time
from pathlib import Path
import numpy as np
BASE = Path("$TESTBED")
sys.path.insert(0, str(BASE / "harness"))
import frontier as F
from sklearn.cluster import KMeans

K = int(sys.argv[1]) if len(sys.argv) > 1 else 255
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 300000
OUT = BASE / "exp" / "speed" / "data"
S = F.load()
N = len(S.names)
rng = np.random.default_rng(0)
half = np.zeros(N, bool); half[rng.permutation(N)[: N // 2]] = True
res_dom = np.repeat(np.arange(N), S.L)
feat = np.asarray(S.feat)
valid = np.linalg.norm(feat, axis=1) > 0
fit_idx = np.where(half[res_dom] & valid)[0]
samp = rng.choice(fit_idx, min(NS, len(fit_idx)), replace=False)
X = feat[samp]
t = time.time()
km = KMeans(n_clusters=K, n_init=1, max_iter=60, random_state=0, algorithm="lloyd").fit(X)
C = km.cluster_centers_.astype(np.float64)
C /= np.linalg.norm(C, axis=1, keepdims=True)
for it in range(15):   # spherical refinement: assign by max dot, centroid = normalised mean
    a = np.argmax(X @ C.T, axis=1)
    M = np.zeros_like(C); np.add.at(M, a, X)
    cnt = np.bincount(a, minlength=K)
    empty = cnt == 0
    M[empty] = X[rng.choice(len(X), empty.sum())]
    C = M / np.linalg.norm(M, axis=1, keepdims=True)
print(f"kmeans K={K} sample={len(X)} {time.time()-t:.0f}s", flush=True)


def assign(Cu):
    codes = np.full(len(feat), K if K < 256 else 255, np.int64)
    for s in range(0, len(feat), 200000):
        b = feat[s:s + 200000]; codes[s:s + len(b)] = np.argmax(b @ Cu.T, axis=1)
    codes[~valid] = K
    return codes


codes = assign(C)
Cmean = np.zeros((K + 1, 55)); np.add.at(Cmean, codes[valid & half[res_dom]], feat[valid & half[res_dom]])
cnt = np.bincount(codes[valid & half[res_dom]], minlength=K + 1)
Cmean[:K] /= np.maximum(cnt[:K, None], 1)
Cmean[K] = 0
Cunit = np.zeros((K + 1, 55)); Cunit[:K] = C
tag = f"K{K+1}"
dt = np.uint8 if K + 1 <= 256 else np.uint16
codes.astype(dt).tofile(OUT / f"codes_{tag}.{'u8' if dt == np.uint8 else 'u16'}")
Cmean.astype(np.float32).tofile(OUT / f"cent_{tag}_mean.f32")
Cunit.astype(np.float32).tofile(OUT / f"cent_{tag}_unit.f32")
(OUT / "fit_half.txt").write_text("".join(n + "\n" for n, h in zip(S.names, half) if h))

# quality: cos to unit centroid and dot-product error vs random query residues, per half
qs = feat[rng.choice(np.where(valid)[0], 2000, replace=False)]
for nm, msk in (("fit-half", half[res_dom] & valid), ("held-out", ~half[res_dom] & valid)):
    idx = rng.choice(np.where(msk)[0], 20000, replace=False)
    T = feat[idx]; c = codes[idx]
    cosu = np.sum(T * Cunit[c], 1).mean()
    true = qs @ T.T
    e_mean = qs @ Cmean[c].T - true; e_unit = qs @ Cunit[c].T - true
    print(f"{nm}: mean cos(t,unit centroid) {cosu:.4f}  dot RMSE mean-centroid {np.sqrt((e_mean**2).mean()):.4f} "
          f"bias {e_mean.mean():+.4f} | unit-centroid {np.sqrt((e_unit**2).mean()):.4f} bias {e_unit.mean():+.4f}  (sd of true dot {true.std():.4f})")
print("code usage: min/max cluster size", np.bincount(codes[valid], minlength=K).min(), np.bincount(codes[valid], minlength=K).max())
