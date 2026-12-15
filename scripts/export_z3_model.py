"""Export a Z3Model npz (research/master/phase1/vecs.py) to the binary model read by cpp/zerop_z3.cpp."""
import sys, numpy as np
z = np.load(sys.argv[1]); V = z["V"].astype(np.float32)
with open(sys.argv[2], "wb") as f:
    f.write(b"ZZ3M0001"); np.array([V.shape[1]], np.int32).tofile(f); np.array([float(z["clip"])], np.float32).tofile(f)
    z["F"].astype(np.float32).tofile(f); z["mu"].astype(np.float32).tofile(f); V.tofile(f)
