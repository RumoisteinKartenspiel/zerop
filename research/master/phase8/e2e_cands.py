"""Write per-DB candidate files (query \\t target) for the engine's --cands-tsv from a dump/union npz (phase1/contam/TAG.npz),
first K per query, SCOPe and AFDB parts separately. usage: e2e_cands.py TAG K OUT_PREFIX  -> OUT_PREFIX_scope.cands, _afdb.cands"""
import sys, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
tag, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
z = np.load(f"{W}/phase1/contam/{tag}.npz"); top = z["top"][:, :K]; names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n
with open(out + "_scope.cands", "w") as fs, open(out + "_afdb.cands", "w") as fa:
    for qi, q in enumerate(names[i] for i in z["qsel"]):
        for r in top[qi]:
            if r == -(1 << 40): continue
            if r < 0: fs.write(f"{q}\t{names[-1 - r]}\n")
            else: fa.write(f"{q}\t{k2n[int(keys[r])]}\n")
