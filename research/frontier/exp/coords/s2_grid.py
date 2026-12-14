"""Step 2: Cartesian rounding of CA coordinates to a grid, separately for descriptors and 3D rescoring.

tag grid_<q>      : rounded coords for descriptors AND rescoring
tag gridF_<q>     : rounded for descriptors, exact for rescoring
tag gridR_<q>     : exact for descriptors, rounded for rescoring
Lossless-entropy rate of the rounded trace is not computed here (no predictor); see s3_codec.py.
"""
import evallib as E  # first: sets 1-thread BLAS env before numpy loads
import sys
import numpy as np

s = E.S()
grids = [float(x) for x in sys.argv[1:]] or [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0]
modes = ["both", "F", "R"]
for q in grids:
    rnd = [np.round(c / q) * q for c in s.ca]
    E.run_point(f"grid_{q}", rnd)
for q in grids:
    rnd = [np.round(c / q) * q for c in s.ca]
    if q >= 0.5:
        E.run_point(f"gridF_{q}", rnd, s.ca, do_r3d0=False)   # r3d0 does not use CA: same as grid_q
        E.run_point(f"gridR_{q}", s.ca, rnd, do_r3d0=False)
