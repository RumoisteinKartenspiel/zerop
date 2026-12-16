"""Own residue alphabet for an in-house k-mer prefilter (no Foldseek component): spherical k-means on the 0p per-residue
feature directions (int8 x rscale; only the direction matters for 0p's 55*cos-20 score) of 2 M random residues of the 0.5 M
AFDB sample (unlabelled; no SCOPe data). Writes centroids K x 55 (unit, float32) and the state substitution matrix
S[a][b] = 55*cos(c_a, c_b) - 20 (0p's own scale). usage: kmeans_states.py K OUT_PREFIX"""
import sys, numpy as np
K, out = int(sys.argv[1]), sys.argv[2]; DB = "/dev/shm/zerop_master/p8s_500000/afdb"
f = np.memmap(DB + ".feat_u8", dtype=np.int8, mode="r"); n = f.size // 55
rng = np.random.default_rng(0); idx = np.sort(rng.choice(n, 2_000_000, replace=False))
X = np.asarray(f.reshape(n, 55)[idx], dtype=np.float32); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
import os
CENT = os.environ.get("CENTER") == "1"; mu_x = X.mean(0) if CENT else np.zeros(55, np.float32)
if CENT: X = X - mu_x; X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6); print("mean |direction|", float(np.linalg.norm(mu_x)))
C = X[rng.choice(len(X), K, replace=False)].copy()
for it in range(40):
    a = np.argmax(X @ C.T, axis=1)
    for k in range(K):
        m = X[a == k]
        C[k] = m.sum(0) if len(m) else X[rng.integers(len(X))]
    C /= np.linalg.norm(C, axis=1, keepdims=True)
cnt = np.bincount(np.argmax(X @ C.T, axis=1), minlength=K)
S = 55.0 * (C @ C.T) - 20.0
C.astype(np.float32).tofile(out + ".centroids.f32"); S.astype(np.float32).tofile(out + ".submat.f32")
if CENT: (C @ mu_x).astype(np.float32).tofile(out + ".bias.f32")   # assign: argmax_k c_k.x/|x| - c_k.mu
print("K", K, "occupancy min/max %", round(100 * cnt.min() / cnt.sum(), 2), round(100 * cnt.max() / cnt.sum(), 2))
print("diag mean", round(float(np.diag(S).mean()), 1), "offdiag mean", round(float((S.sum() - np.trace(S)) / (K * K - K)), 1))
