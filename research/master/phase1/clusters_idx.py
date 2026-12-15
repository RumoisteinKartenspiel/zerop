"""Row indices (Foldseek key order of the sample) of AFDB-Clusters v3 representatives present in the sample."""
import numpy as np, sys
D = "/home/noahh/frontier_testbed/data/afdb50_sample"
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); pos = {int(k): i for i, k in enumerate(keys)}
reps = set(open(D + "/clusters/reps_v3.acc").read().split())
idx = []
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t"); acc = n.split("-")[1]
    if acc in reps and int(k) in pos: idx.append(pos[int(k)])
idx = np.array(sorted(set(idx)), np.int64); np.save(D + "/vec/clusters_v3.idx.npy", idx)
print("v3 reps in file", len(reps), "present", len(idx))
