"""Joint (descriptor + amino acid) codebook, K = 256 incl. the zero code: one byte per residue carries both.

k-means on [desc (55, unit), w * onehot20(aa)] over residues of the same fit half as kmeans_codes.py.
Writes data/codes_joint_w{w}.u8 and data/cent_joint_w{w}_mean.f32 (256 x 55 mean descriptor per code, row 255 = 0).
The kernel (CPK_AAEXP=1) replaces aa_weight*B62[aq][at] by its expectation over the code's aa histogram.
usage: kmeans_joint.py W [sample=300000]
"""
import sys, time
from pathlib import Path
import numpy as np
BASE = Path("$TESTBED")
sys.path.insert(0, str(BASE / "harness"))
import frontier as F
from sklearn.cluster import KMeans

W = float(sys.argv[1]); NS = int(sys.argv[2]) if len(sys.argv) > 2 else 300000
K = 255
OUT = BASE / "exp" / "speed" / "data"
S = F.load(); N = len(S.names)
rng = np.random.default_rng(0)
half = np.zeros(N, bool); half[rng.permutation(N)[: N // 2]] = True   # same split as kmeans_codes.py
res_dom = np.repeat(np.arange(N), S.L)
feat = np.asarray(S.feat); valid = np.linalg.norm(feat, axis=1) > 0
aa = np.frombuffer((F.PREP / "db" / "scope40.aa").read_bytes(), np.uint8).astype(np.int64)
assert len(aa) == len(feat) and aa.max() < 20
fit_idx = np.where(half[res_dom] & valid)[0]
samp = rng.choice(fit_idx, min(NS, len(fit_idx)), replace=False)
X = np.hstack([feat[samp], W * np.eye(20)[aa[samp]]]).astype(np.float32)
t = time.time()
km = KMeans(n_clusters=K, n_init=1, max_iter=60, random_state=0).fit(X)
print(f"joint kmeans w={W} {time.time()-t:.0f}s", flush=True)
C = km.cluster_centers_
codes = np.full(len(feat), K, np.int64)
cn = (C ** 2).sum(1)
for s in range(0, len(feat), 200000):
    b = np.hstack([feat[s:s + 200000], W * np.eye(20, dtype=np.float32)[aa[s:s + 200000]]])
    codes[s:s + len(b)] = np.argmin(cn[None, :] - 2 * b @ C.T, axis=1)
codes[~valid] = K
msk = valid & half[res_dom]
Cm = np.zeros((K + 1, 55)); np.add.at(Cm, codes[msk], feat[msk]); cnt = np.bincount(codes[msk], minlength=K + 1)
Cm[:K] /= np.maximum(cnt[:K, None], 1); Cm[K] = 0
codes.astype(np.uint8).tofile(OUT / f"codes_joint_w{W:g}.u8")
Cm.astype(np.float32).tofile(OUT / f"cent_joint_w{W:g}_mean.f32")
# purity of aa per code
H = np.zeros((K + 1, 20)); np.add.at(H, (codes[valid], aa[valid]), 1)
p = H[:K] / H[:K].sum(1, keepdims=True)
print("mean max p(aa|code) %.3f ; aa entropy given code %.2f bits (marginal %.2f)" % (
    (p.max(1) * H[:K].sum(1)).sum() / H[:K].sum(),
    -(H[:K] * np.log2(np.where(p > 0, p, 1))).sum() / H[:K].sum(),
    -(np.bincount(aa[valid], minlength=20) / valid.sum() * np.log2(np.bincount(aa[valid], minlength=20) / valid.sum())).sum()))
qs = feat[rng.choice(np.where(valid)[0], 2000, replace=False)]
for nm, m2 in (("fit-half", half[res_dom] & valid), ("held-out", ~half[res_dom] & valid)):
    idx = rng.choice(np.where(m2)[0], 20000, replace=False)
    e = qs @ Cm[codes[idx]].T - qs @ feat[idx].T
    print(f"{nm}: dot RMSE {np.sqrt((e**2).mean()):.4f}")
