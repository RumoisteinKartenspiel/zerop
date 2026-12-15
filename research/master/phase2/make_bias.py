"""CSLS hubness term r_t (float32, stock SCOPe40 DB order) for zerop_fe_gpu --s1-bias: r_t = mean of the k largest
similarities of target t to the other DB entries in the Stage-1 space cos(t0) + w cos(z3) (w=0: t0 only).
usage: make_bias.py OUT W K"""
import sys, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
out, w, k = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
P = "/home/noahh/frontier_testbed/data/prep/"
names = open(P + "set.names.txt").read().split()
t0 = V.l2(np.fromfile(P + "db/scope40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32))
X = t0
if w > 0:
    z3 = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz").transform(V.scope_3di(names)); X = np.hstack([t0, np.sqrt(w) * z3])
S = X @ X.T; np.fill_diagonal(S, -np.inf)
rt = np.partition(S, -k, axis=1)[:, -k:].mean(1).astype(np.float32); rt.tofile(out); print("wrote", out, rt.mean())
