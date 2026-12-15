"""Stage-1 candidate lists (query<TAB>target, best first) for all 11,211 SCOPe40 domains from the summed vector
cos(t0) + w cos(z3) (3Di model fitted on DEV folds), optional CSLS hubness correction a * r_t (k nearest).
usage: make_cands.py OUT_TSV K W [CSLS_A] [CSLS_K]"""
import sys, os, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
out, K, w = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ca = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; ck = int(sys.argv[5]) if len(sys.argv) > 5 else 50
names = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]
t0 = V.scope_tier0(names)
zm = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz")
z3 = zm.transform(V.scope_3di(names))
X = np.hstack([t0, np.sqrt(w) * z3]).astype(np.float32) if w > 0 else t0.astype(np.float32)
S = X @ X.T; np.fill_diagonal(S, -np.inf)
if ca:
    rt = np.sort(np.partition(S, -ck, axis=1)[:, -ck:], axis=1).mean(1); S = S - ca * rt[None, :]
top = np.argsort(-S, axis=1)[:, :K]
with open(out + ".tmp", "w") as f:
    for i, n in enumerate(names):
        f.write("".join(f"{n}\t{names[j]}\n" for j in top[i]))
os.replace(out + ".tmp", out); print("wrote", out)
