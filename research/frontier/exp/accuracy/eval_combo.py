"""Evaluate an engine hits TSV with stock score and with the per-query Lq^-0.25 calibration, halves A/B."""
import sys, numpy as np, common as C, engine
Lr = np.load(C.HERE + "lengths.npy")
q, T, S = engine.read(sys.argv[1]); A = C.HALF[q] == "A"
for nm, sc in (("stock score", S), ("score/Lq^0.25", np.clip(S, 0, None) / Lr[q][:, None] ** 0.25)):
    print("%-16s A %s | B %s" % (nm, C.short(C.evaluate(q, T, sc, A)), C.short(C.evaluate(q, T, sc, ~A))))
