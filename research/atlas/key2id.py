"""key of the padded node database -> store << 28 | entry of the compact store (1.56 B/residue). usage: key2id.py LOOKUP OUT.u32"""
import sys, numpy as np
D = "/home/noahh/frontier_testbed/data/afdb50_sample"; keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); k2r = {int(k): i for i, k in enumerate(keys)}; n2id = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t"); r = k2r.get(int(k))
    if r is not None: n2id[n] = (r % 8) << 28 | (r // 8)
L = [l.split("\t", 2)[:2] for l in open(sys.argv[1])]; o = np.full(max(int(k) for k, _ in L) + 1, 0xffffffff, np.uint32)
for k, n in L: o[int(k)] = n2id[n]
assert (o != 0xffffffff).all(); o.tofile(sys.argv[2]); print(len(o))
