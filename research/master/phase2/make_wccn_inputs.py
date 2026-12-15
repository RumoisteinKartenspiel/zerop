"""Engine inputs for the WCCN Stage 1 (phase 1 follow-up) on SCOPe40: u = L2((Sw + 0.1 max_eig I)^(-1/2) ([t0, sqrt(.5) z3] - mu)),
fitted on DEV domains. The engine computes t0_q.t0_t + x_q.x_t: a DB copy (symlinks) whose tier0 holds u[:512] and an
--s1-extra pair holding u[512:] reproduce u_q.u_t exactly. Also r_t (k=50) in u space. usage: make_wccn_inputs.py OUTDIR"""
import sys, os, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import wccn as W
P = "/home/noahh/frontier_testbed/data/prep/db/scope40"
names = open("/home/noahh/frontier_testbed/data/prep/set.names.txt").read().split()
t0 = W.V.l2(np.fromfile(P + ".tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32))
z3 = W.V.Z3Model.load("/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz").transform(W.V.scope_3di(names)).astype(np.float32)
pos = {n: i for i, n in enumerate(names)}; ii = np.array([pos[n] for n in W.names])
assert np.abs(t0[ii] - W.t0).max() < 2e-3 and np.abs(z3[ii] - W.z3).max() < 2e-2, (np.abs(t0[ii] - W.t0).max(), np.abs(z3[ii] - W.z3).max())
X = np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float64)
mu, M = W.fit(W.X[W.isdev], W.sf[W.isdev], 0.1)
U = W.V.l2(((X - mu) @ M).astype(np.float32))
for e in (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca"):
    if os.path.exists(P + e) and not os.path.exists(out + "/scope40" + e): os.symlink(P + e, out + "/scope40" + e)
U[:, :512].astype(np.float16).tofile(out + "/scope40.tier0_fp16")
x = U[:, 512:].astype(np.float16); x.tofile(out + "/x.t.f16"); x.tofile(out + "/x.q.f16")
S = U @ U.T; np.fill_diagonal(S, -np.inf); rt = np.partition(S, -50, axis=1)[:, -50:].mean(1).astype(np.float32); rt.tofile(out + "/rt_k50.f32")
print("wrote", out, U.shape, float(rt.mean()))
