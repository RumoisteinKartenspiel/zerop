"""target key of the padded Foldseek database -> store << 28 | entry (SCOPe domains = store 8). usage: key2id.py LOOKUP OUT.u32"""
import sys, struct, numpy as np
D = "/home/noahh/frontier_testbed/data/afdb50_sample"; keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); k2r = {int(k): i for i, k in enumerate(keys)}; n2id = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t"); r = k2r.get(int(k))
    if r is not None: n2id[n] = (r % 8) << 28 | (r // 8)
b = open("/dev/shm/zerop_master/h_codec/db/exact/raw.names.txt").read().split()
for i, n in enumerate(b): n2id[n] = 8 << 28 | i
L = [l.split("\t", 2)[:2] for l in open(sys.argv[1])]; o = np.full(max(int(k) for k, _ in L) + 1, 0xffffffff, np.uint32); miss = 0
for k, n in L:
    v = n2id.get(n)
    if v is None: miss += 1
    else: o[int(k)] = v
o.tofile(sys.argv[2]); print(len(o), "missing", miss)
