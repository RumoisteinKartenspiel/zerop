"""Recompute the 512-D Stage-1 vector from reconstructed descriptors (zerop.pool.domain_vector) and evaluate.
Usage: stage1_recompute.py WHICH RECON MODES name...   (results/<name>.<which>.<recon>.t0re.json)"""
import os, sys
import numpy as np
from alpha import S, evaluate, EXP
from fit_codebooks import reconstruct
from run_curve import qsets
from zerop.pool import domain_vector


def tier0_from(V):
    s = S(); T = np.zeros((len(s.names), 512), np.float32)
    for i in range(len(s.names)):
        a, b = s.off[i], s.off[i + 1]
        T[i] = domain_vector(V[a:b], s.seg[a:b])
    return T


if __name__ == "__main__":
    which, recon, modes = sys.argv[1], sys.argv[2], tuple(sys.argv[3].split(","))
    for name in sys.argv[4:]:
        V = reconstruct(name, which, unit=(recon == "unit"))
        tp = EXP / "cb" / f"tier0.{name}.{which}.{recon}.npy"
        if tp.exists():
            T = np.load(tp)
        else:
            T = tier0_from(V); np.save(tp, T)
        evaluate(f"{name}.{which}.{recon}.t0re", V, tier0=T, modes=modes, qsets=qsets(),
                 meta={"codebook": name, "fit": which, "recon": recon, "tier0": "recomputed"})
