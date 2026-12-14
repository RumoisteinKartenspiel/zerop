"""Evaluate codebooks with the stock engine. run_curve.py WHICH RECON MODES name...
RECON: unit (renormalized centroid, engine-native, = make_db(feat=recon)) | mean (cell mean, norm kept via rscale)
MODES: comma list of asym_r0,sym_r0,asym_r1,sym_r1
For WHICH=halfA, also evaluates on the subset queries from half B (qset 'B') and half A ('A')."""
import os, sys
import numpy as np
from alpha import S, evaluate, H
from fit_codebooks import reconstruct, split_halves


def qsets():
    s = S(); A = split_halves(); qs = set(H.query_names("sub"))
    nm = np.array(s.names)
    return {"A": [n for n in nm[A] if n in qs], "B": [n for n in nm[~A] if n in qs]}


if __name__ == "__main__":
    which, recon, modes = sys.argv[1], sys.argv[2], tuple(sys.argv[3].split(","))
    for name in sys.argv[4:]:
        V = reconstruct(name, which, unit=(recon == "unit"))
        lut = None
        if any(m.startswith("lut") for m in modes):
            from fit_codebooks import lut_tables
            from alpha import write_lut, EXP
            T, C = lut_tables(name, which, unit=(recon == "unit"))
            (EXP / "db").mkdir(exist_ok=True)
            lut = write_lut(EXP / "db" / f"{name}.{which}.{recon}", T, C)
        try:
            evaluate(f"{name}.{which}.{recon}", V, modes=modes, qsets=qsets(), lut=lut,
                     meta={"codebook": name, "fit": which, "recon": recon})
        finally:
            for f in (lut or ()):
                os.unlink(f)
