import sys, numpy as np
sys.path.insert(0, "$TESTBED/harness")
import frontier as F, common as C
f = C.BASE + "/baseline/sub_r3d1.tsv"
h = [l.split("\t") for l in open(f)]
q = np.array([C.idx[r[0]] for r in h]).reshape(-1, 1000); t = np.array([C.idx[r[1]] for r in h]).reshape(-1, 1000); s = np.array([float(r[2]) for r in h]).reshape(-1, 1000)
print("mine   ", C.short(C.evaluate(q[:, 0], t, s)))
print("harness", F.short(F.evaluate_tsv(f, "sub")))
