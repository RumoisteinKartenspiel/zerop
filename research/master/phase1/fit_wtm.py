"""Phase 1 follow-up (coordinator item a): the WCCN metric fitted WITHOUT SCOPe labels. Classes come from structure
only: AFDB training pairs (traindata_afdb40k.npz: 40k AFDB queries x their Stage-1 top 600 + 400 random entries, all
0p-aligned, outside the nested 5 M evaluation subset) with TM >= 0.5 (shorter chain). Within-class covariance from
pair differences, Sw = E[d d^T] / 2 with d = x_q - x_t over positive pairs; mu = mean over all training entries.
M = (Sw + lam max_eig I)^(-1/2), lam = 0.1 (the value used for the DEV-fitted WCCN; not re-tuned).
x = [t0, sqrt(.5) z3] as in scale_recall.py. usage: fit_wtm.py OUT.npz [LAM] [MAXPAIRS]"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
out = sys.argv[1]; lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 3_000_000
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "traindata_afdb40k.npz"))
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); NA = len(keys)
t0a = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512); z3a = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
def vec(r):
    o = np.argsort(r); rs = r[o]; X = np.hstack([V.l2(np.asarray(t0a[rs], np.float32)), np.sqrt(0.5) * V.l2(np.asarray(z3a[rs], np.float32))])
    Y = np.empty_like(X); Y[o] = X; return Y.astype(np.float32)
Xq, Xt = vec(z["q_rows"]), vec(z["t_rows"])
pos = np.where(z["tm"] >= 0.5)[0]; npos = len(pos)
if len(pos) > mx: pos = np.sort(np.random.default_rng(0).choice(pos, mx, replace=False))
qi, ti = z["qi"][pos], z["ti"][pos]
mu = np.vstack([Xq, Xt]).astype(np.float64).mean(0)
C = np.zeros((768, 768))
for i in range(0, len(pos), 200000):
    d = (Xq[qi[i:i + 200000]] - Xt[ti[i:i + 200000]]).astype(np.float64); C += d.T @ d
C /= 2 * len(pos); ev, U = np.linalg.eigh(C)
M = (U @ np.diag(1 / np.sqrt(ev + lam * ev.max())) @ U.T).astype(np.float32)
np.savez(out, mu=mu.astype(np.float32), M=M, lam=lam)
json.dump(dict(n_pos_pairs=int(npos), used_pairs=int(len(pos)), n_q=int(len(Xq)), n_t=int(len(Xt)), lam=lam,
               n_q_with_pos=int(len(np.unique(qi)))), open(out[:-4] + ".json", "w"), indent=1)
print("wrote", out, npos, len(pos))
