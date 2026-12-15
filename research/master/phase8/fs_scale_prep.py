"""Foldseek at scale: id lists for (a) the same nested AFDB subsets as phase1/scale_recall.py and (b) the 300 TEST
queries of the phase-1c dumps. usage: fs_scale_prep.py OUTDIR SIZE [SIZE ...]"""
import sys, numpy as np
out = sys.argv[1]; sizes = sys.argv[2:]
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    rank = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
for s in sizes:
    sel = np.arange(len(keys)) if s == "all" else np.sort(rank[:int(s)])
    np.savetxt(f"{out}/afdb_{s}.keys", np.sort(keys[sel]), fmt="%d")
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
names = V.scope_names(); qsel = np.load("/home/noahh/frontier_testbed/zerop_master/phase1/contam/dump.t0@500000.npz")["qsel"]
look = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")}
np.savetxt(f"{out}/queries.keys", sorted(look[names[q]] for q in qsel), fmt="%d")
open(f"{out}/queries.names", "w").write("".join(names[q] + "\n" for q in qsel))
print("ok", sizes, len(qsel))
