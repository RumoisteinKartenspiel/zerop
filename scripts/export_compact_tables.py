"""Export the fixed tables that cpp/zerop_compact.cpp needs to reproduce the Python featurizer and pooling.

usage: python scripts/export_compact_tables.py OUT_DIR [--lmax 16384]

Writes OUT_DIR/tier0_proj.f32 (P48, P_q512, P_lag512, P_f1; each an int32 rows, cols header followed by
float32 row-major data) and OUT_DIR/null_moments.f64 (int32 LMAX, then float64 [L][10][mu, sd] for
L = 0..LMAX from features.polymer_null_moments). Pass the first as PROJ and the second as $ZC_NULL_TABLE.
Lengths above LMAX fall back to a C++ port of polymer_null_moments.
"""
import argparse
from pathlib import Path

import numpy as np

from zerop.features import polymer_null_moments
from zerop.pool import projectors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--lmax", type=int, default=16384)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    P = projectors()
    with open(a.out_dir / "tier0_proj.f32", "wb") as f:
        for k in ("P48", "P_q512", "P_lag512", "P_f1"):
            m = np.ascontiguousarray(P[k], dtype=np.float32)
            np.array(m.shape, np.int32).tofile(f)
            m.tofile(f)
    tab = np.zeros((a.lmax + 1, 10, 2), np.float64)
    for L in range(a.lmax + 1):
        mu, sd = polymer_null_moments(L)
        tab[L, :, 0] = mu
        tab[L, :, 1] = sd
    with open(a.out_dir / "null_moments.f64", "wb") as f:
        np.array([a.lmax], np.int32).tofile(f)
        tab.tofile(f)
    print(f"wrote {a.out_dir / 'tier0_proj.f32'} and {a.out_dir / 'null_moments.f64'}")


if __name__ == "__main__":
    main()
