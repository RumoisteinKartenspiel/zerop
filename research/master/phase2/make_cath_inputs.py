"""Stage-1 input files for zerop_fe_gpu on CATH S40 (h_cath/data/db/cath40, order of h_cath/data/set.names.txt):
extra block w*z3 / z3 (fp16; 3Di model fitted on SCOPe40 DEV folds, never on CATH) and CSLS r_t (float32, k=50,
space t0 + w z3). usage: make_cath_inputs.py OUTDIR W"""
import sys, os, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
out, w = sys.argv[1], float(sys.argv[2]); os.makedirs(out, exist_ok=True)
H = "/home/noahh/frontier_testbed/zerop_master/h_cath/data/"
names = open(H + "set.names.txt").read().split()
t0 = V.l2(np.fromfile(H + "db/cath40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32))
T = V.l2(np.fromfile(H + "set.tier0.bin", np.float32).reshape(-1, 512))
assert len(t0) == len(names) and np.abs(T - t0).max() < 2e-3
look = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(H + "fsdb/cath40.lookup")}
ss = V.read_fsdb(H + "fsdb/cath40_ss")
z3 = V.Z3Model.load("/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz").transform([ss[look[n]] for n in names])
(w * z3).astype(np.float16).tofile(f"{out}/cath_s1x_w{w}.t.f16"); z3.astype(np.float16).tofile(f"{out}/cath_s1x_w{w}.q.f16")
X = np.hstack([t0, np.sqrt(w) * z3]).astype(np.float32); rt = np.zeros(len(X), np.float32)
for i in range(0, len(X), 4096):
    S = X[i:i + 4096] @ X.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf
    rt[i:i + 4096] = np.partition(S, -50, axis=1)[:, -50:].mean(1)
rt.tofile(f"{out}/cath_rt_w{w}_k50.f32"); print("wrote", out, len(names))
