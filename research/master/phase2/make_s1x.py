"""Extra Stage-1 block files for zerop_fe_gpu --s1-extra: target = w * z3 (fp16), query = z3 (fp16), in the stock
SCOPe40 DB order (data/prep/set.names.txt; checked against scope40.tier0_fp16). z3 = DEV-fitted 3Di vector.
usage: make_s1x.py OUTPREFIX W   -> OUTPREFIX.t.f16, OUTPREFIX.q.f16"""
import sys, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1")
import vecs as V
out, w = sys.argv[1], float(sys.argv[2])
P = "/home/noahh/frontier_testbed/data/prep/"
names = open(P + "set.names.txt").read().split()
T = np.fromfile(P + "set.tier0.bin", np.float32).reshape(-1, 512)
H = np.fromfile(P + "db/scope40.tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32)
assert len(H) == len(names) and np.abs(V.l2(T) - V.l2(H)).max() < 2e-3, "DB order differs from set.names.txt"
zm = V.Z3Model.load("/dev/shm/zerop_master/p1/z3model.npz")
z3 = zm.transform(V.scope_3di(names))
(w * z3).astype(np.float16).tofile(out + ".t.f16"); z3.astype(np.float16).tofile(out + ".q.f16")
print("wrote", out, len(names))
