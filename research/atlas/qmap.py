"""key of the source Foldseek database -> key of the padded node database. usage: qmap.py PAD.lookup NODES.keys OUT.u32"""
import sys, numpy as np
n2p = {n: int(k) for k, n, _ in (l.split("\t") for l in open(sys.argv[1]))}; want = set(open(sys.argv[2]).read().split()); K = []; V = []
for l in open("/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if k in want: K.append(int(k)); V.append(n2p[n])
m = np.full(max(K) + 1, 0xffffffff, np.uint32); m[K] = V; assert len(K) == len(n2p); m.tofile(sys.argv[3]); print(len(m), len(K))
