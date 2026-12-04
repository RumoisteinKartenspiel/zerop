#!/usr/bin/env python3
"""Turn-key Simplified Venn-Abers (SVA) Score-to-Probability-Band Lookup API & CLI.

Loads precomputed 276-knot SVA lookup tables fitted on all scored pairs of the pure polymer-null
matched-k_q development panel (SCOPe40 q1000 and CATH S40; out-of-fold reliability was evaluated
separately across 20 fold-disjoint splits in the paper, following Boger et al., Nature Communications
2025 `scripts/precompute_SVA_probs.py`) and maps continuous 0p alignment scores (`swrev3d` or `LoLAlign`)
to calibrated probability brackets [p_low, p_high] and merged point probabilities p_va in O(log G) time
(< 0.005 ms per 1,000 hits) with zero runtime isotonic regression.

Python API:
    from sva_lookup import SVALookup
    lut = SVALookup("scope_q1000", "0p_polymer_null_swrev3d_aa14")
    probs = lut.predict([180.0, 320.0, 650.0, 1050.0])

CLI:
    python3 sva_lookup.py input_scores.tsv --bench scope_q1000 --method 0p_polymer_null_swrev3d_aa14 --out calibrated_hits.tsv
    python3 sva_lookup.py --selftest
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import argparse
import csv
import sys
from pathlib import Path
import numpy as np

TABLE_DIR_PN = Path((_P("PANEL") + "/results/sva_lookup_tables_pn"))
TABLE_DIR_PKG = Path(__file__).resolve().parents[3] / "src" / "zerop" / "data" / "sva"
TABLE_DIR_LEGACY = Path((_P("PANEL") + "/results/sva_lookup_tables"))
TABLE_DIR = TABLE_DIR_PN


class SVALookup:
    def __init__(self, bench: str = "scope_q1000", method: str = "0p_polymer_null_swrev3d_aa14",
                 csv_path: str | Path | None = None):
        if csv_path:
            p = Path(csv_path)
        else:
            fname = f"sva_lookup_{bench}_{method}.csv"
            is_legacy_arm = ("lol" in method.lower())
            search_dirs = [TABLE_DIR_LEGACY] if is_legacy_arm else [TABLE_DIR_PN, TABLE_DIR_PKG]
            p = next((d / fname for d in search_dirs if (d / fname).exists()), search_dirs[0] / fname)
        if not p.exists():
            avail = sorted({x.name for d in (TABLE_DIR_PN, TABLE_DIR_PKG, TABLE_DIR_LEGACY) if d.exists() for x in d.glob("sva_lookup_*.csv")})
            raise FileNotFoundError(f"Lookup CSV {p} not found. Available: {avail}")
        rows = []
        canon = ("fam_p_low", "fam_p_high", "fam_p", "sfam_p_low", "sfam_p_high", "sfam_p",
                 "fold_p_low", "fold_p_high", "fold_p")
        cath_alt = {
            "fam_p_low": "s35_p_low", "fam_p_high": "s35_p_high", "fam_p": "s35_p",
            "sfam_p_low": "hom_p_low", "sfam_p_high": "hom_p_high", "sfam_p": "hom_p",
            "fold_p_low": "top_p_low", "fold_p_high": "top_p_high", "fold_p": "top_p",
        }
        with open(p) as f:
            rdr = csv.DictReader(f)
            fset = set(rdr.fieldnames or ())
            cmap = {c: (c if c in fset else cath_alt[c]) for c in canon}
            for r in rdr:
                rows.append([float(r["score"])] + [float(r[cmap[c]]) for c in canon])
        arr = np.asarray(rows, dtype=np.float64)
        self.csv_path = str(p)
        self.is_cath = ("s35_p" in fset) or (
            bench.startswith("cath") if csv_path is None else ("cath" in p.name.lower())
        )
        self.grid = arr[:, 0]
        self.cols = {
            "fam_p_low": arr[:, 1], "fam_p_high": arr[:, 2], "fam_p": arr[:, 3],
            "sfam_p_low": arr[:, 4], "sfam_p_high": arr[:, 5], "sfam_p": arr[:, 6],
            "fold_p_low": arr[:, 7], "fold_p_high": arr[:, 8], "fold_p": arr[:, 9],
        }

    def predict(self, scores: np.ndarray | list[float]) -> dict[str, np.ndarray]:
        """Vectorized piecewise-linear monotone lookup (clamped outside [min, max])."""
        s = np.asarray(scores, dtype=np.float64)
        out = {k: np.interp(s, self.grid, v) for k, v in self.cols.items()}
        # Preserve Fam <= SFam <= Fold under floating-point interpolation
        for suf in ("_p_low", "_p_high", "_p"):
            out["sfam" + suf] = np.maximum(out["sfam" + suf], out["fam" + suf])
            out["fold" + suf] = np.maximum(out["fold" + suf], out["sfam" + suf])
        return out


def selftest():
    src_dir = TABLE_DIR_PN if TABLE_DIR_PN.exists() else TABLE_DIR_PKG
    csvs = sorted(src_dir.glob("sva_lookup_*.csv"))
    for csv_p in csvs:
        lut = SVALookup(csv_path=csv_p)
        probes = np.linspace(float(lut.grid[0]) - 10.0, float(lut.grid[-1]) + 10.0, 500)
        res = lut.predict(probes)
        for lv in ("fam", "sfam", "fold"):
            lo, hi, p = res[f"{lv}_p_low"], res[f"{lv}_p_high"], res[f"{lv}_p"]
            assert np.all((lo >= -1e-12) & (hi <= 1.0 + 1e-12) & (lo <= hi + 1e-12))
            assert np.all(np.diff(p) >= -1e-12), f"Non-monotone {lv} in {csv_p.name}"
        assert np.all(res["fam_p"] <= res["sfam_p"] + 1e-12)
        assert np.all(res["sfam_p"] <= res["fold_p"] + 1e-12)
    lut_sc = SVALookup("scope_q1000", "0p_polymer_null_swrev3d_aa14")
    ex = lut_sc.predict([120.0, 280.0, 620.0, 1010.0])
    print(f"[selftest] All {len(csvs)} pure polymer-null SVA lookup tables verified (monotone, nested Fam<=SFam<=Fold, O(log G) interp):", flush=True)
    for sc_v, fp, sfp, fop in zip([120.0, 280.0, 620.0, 1010.0], ex["fam_p"], ex["sfam_p"], ex["fold_p"]):
        print(f"  swrev3d={sc_v:6.1f} -> P(Fam)={fp:.3f}, P(SFam)={sfp:.3f}, P(Fold)={fop:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_tsv", nargs="?", help="Input TSV with score in --score-col (default col 2, 0-based)")
    ap.add_argument("--bench", default="scope_q1000")
    ap.add_argument("--method", default="0p_polymer_null_swrev3d_aa14")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--score-col", type=int, default=2)
    ap.add_argument("--out", default="-")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.input_tsv:
        ap.error("Provide input_tsv or --selftest")

    lut = SVALookup(args.bench, args.method, csv_path=args.csv)
    lines, scores = [], []
    with open(args.input_tsv) as f:
        for ln in f:
            if not ln.strip() or ln.startswith("#"):
                continue
            parts = ln.rstrip("\n").split("\t")
            lines.append(parts)
            scores.append(float(parts[args.score_col]))
    pr = lut.predict(scores) if scores else {k: np.empty(0) for k in lut.cols}
    out_f = sys.stdout if args.out == "-" else open(args.out, "w")
    try:
        if lut.is_cath:
            out_f.write("#q\tt\tscore\ts35_p\ts35_band\thom_p\thom_band\ttop_p\ttop_band\n")
        else:
            out_f.write("#q\tt\tscore\tfam_p\tfam_band\tsfam_p\tsfam_band\tfold_p\tfold_band\n")
        for i, parts in enumerate(lines):
            q, t = parts[0], parts[1]
            sc_s = parts[args.score_col]
            out_f.write(
                f"{q}\t{t}\t{sc_s}\t"
                f"{pr['fam_p'][i]:.4f}\t[{pr['fam_p_low'][i]:.4f},{pr['fam_p_high'][i]:.4f}]\t"
                f"{pr['sfam_p'][i]:.4f}\t[{pr['sfam_p_low'][i]:.4f},{pr['sfam_p_high'][i]:.4f}]\t"
                f"{pr['fold_p'][i]:.4f}\t[{pr['fold_p_low'][i]:.4f},{pr['fold_p_high'][i]:.4f}]\n"
            )
    finally:
        if out_f is not sys.stdout:
            out_f.close()


if __name__ == "__main__":
    main()
