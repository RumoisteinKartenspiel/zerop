#!/usr/bin/env python3
"""Per-cell summary of results/conformal_fold_sfam_c1c2.json that keeps CERTIFICATION visible.

CRC returns lambda = -inf when no lambda satisfies the bound ("uncertified"); the set is then the full finite
gallery (or the whole C1 set for C2). summary20 in the main JSON averages those fallback seeds with certified ones,
so any K / FNR taken from it is misleading for a mixed cell. This script reads `per_seed` and reports, per cell:
  frac_certified (C1 and C2; FDR: 1 - empty_set_fallback), query-weighted and cluster-weighted test FNR / FDR,
  mean K over certified seeds vs over fallback seeds.
Writes results/conformal_fold_sfam_c1c2_summary.{json,md}.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(_P("PANEL"))
SRC = ROOT / "results" / "conformal_fold_sfam_c1c2.json"
OUT_JSON = ROOT / "results" / "conformal_fold_sfam_c1c2_summary.json"
OUT_MD = ROOT / "results" / "conformal_fold_sfam_c1c2_summary.md"


def num(x):
    if isinstance(x, str):
        return float(x)          # "inf" / "-inf" / "nan" sentinels written by _jfinite
    return float("nan") if x is None else float(x)


def mean(v):
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else None


def f(x, p=3):
    return "n/a" if x is None else f"{x:.{p}f}"


def ok(crc):
    """CRC bound met at a FINITE lambda. The library's `certified` flag is also True when lambda = -inf
    (masked positives have score -inf and -inf >= -inf counts as retrieved), which returns the whole gallery
    / whole C1 set, so it is NOT a real certification."""
    return bool(crc.get("certified", True)) and math.isfinite(num(crc["lambda_"]))


def stage1_rows(rows):
    out = {}
    for arm in rows[0]["stage1"]:
        for key in rows[0]["stage1"][arm]:
            lv = key.split("@")[0]
            cells = [r["stage1"][arm][key] for r in rows]
            out[f"{arm}/{key}"] = dict(
                frac_certified=mean([1.0 if ok(c["crc"]) else 0.0 for c in cells]),
                test_fnr_qw=mean([num(c["test"]["fnr"][lv]) for c in cells]),
                test_fnr_cw=mean([num(c["test"]["fnr_cw"][lv]) for c in cells]),
                mean_k=mean([num(c["test"]["mean_k"]) for c in cells]),
                n_seeds=len(cells))
    return out


def stage2_rows(rows):
    out = {}
    combos = rows[0]["stage2"]
    for combo in combos:
        for c1key in combos[combo]:
            cells = [r["stage2"][combo][c1key] for r in rows]
            c1_cert = mean([1.0 if ok(c["c1"]["crc"]) else 0.0 for c in cells])
            for key in cells[0]:
                if key == "c1":
                    continue
                cs = [c[key] for c in cells]
                if key.startswith("fnr_"):
                    lv = key.split("_")[1].split("@")[0]
                    cert = [ok(c["crc"]) for c in cs]
                    ks = [num(c["test"]["mean_k"]) for c in cs]
                    out[f"{combo}/{c1key}/{key}"] = dict(
                        c1_frac_certified=c1_cert, c2_frac_certified=mean([float(x) for x in cert]),
                        test_fnr_qw=mean([num(c["test"]["fnr"][lv]) for c in cs]),
                        test_fnr_cw=mean([num(c["test"]["fnr_cw"][lv]) for c in cs]),
                        mean_k_certified_seeds=mean([k for k, ok in zip(ks, cert) if ok]),
                        mean_k_fallback_seeds=mean([k for k, ok in zip(ks, cert) if not ok]),
                        n_seeds=len(cs))
                elif key.startswith("fdr_"):
                    cert = [not c["crc"].get("empty_set_fallback", False) for c in cs]
                    out[f"{combo}/{c1key}/{key}"] = dict(
                        c1_frac_certified=c1_cert, c2_frac_certified=mean([float(x) for x in cert]),
                        test_fdr_qw=mean([num(c["test"]["mean_fdr"]) for c in cs]),
                        test_fdr_cw=mean([num(c["test"]["mean_fdr_cw"]) for c in cs]),
                        frac_empty_sets=mean([num(c["test"]["frac_empty"]) for c in cs]),
                        mean_k=mean([num(c["test"]["mean_k"]) for c in cs]), n_seeds=len(cs))
                elif key.startswith("ltt_fdr_"):
                    out[f"{combo}/{c1key}/{key}"] = dict(
                        c1_frac_certified=c1_cert, c2_frac_certified=None,
                        test_fdr_qw=mean([num(c["test"]["mean_fdr"]) for c in cs]),
                        test_fdr_cw=mean([num(c["test"]["mean_fdr_cw"]) for c in cs]),
                        frac_empty_sets=mean([num(c["test"]["frac_empty"]) for c in cs]),
                        mean_k=mean([num(c["test"]["mean_k"]) for c in cs]), n_seeds=len(cs))
    return out


def main():
    d = json.loads(SRC.read_text())
    rep = dict(source=str(SRC), source_complete=bool(d.get("_complete")), benches={})
    L = ["# Conformal C1 -> C2 summary with certification status", "",
         f"Source `{SRC.name}` (`_complete` = {d.get('_complete')}). Values are means over the seeds listed per bench.",
         "`cert` = fraction of seeds where the CRC bound was met at a FINITE lambda (otherwise lambda = -inf -> full-set fallback: "
         "FNR = 0 and K = whole gallery / whole C1 set, NO guarantee; the library's own `certified` flag is also True there, so it is not used). "
         "`qw` = query-weighted, `cw` = fold-cluster-weighted (the estimand the guarantee covers).", ""]
    for bench, r in d.items():
        if bench.startswith("_") or not isinstance(r, dict) or "per_seed" not in r:
            continue
        rows = r["per_seed"]
        rep["benches"][bench] = dict(n_seeds=len(rows), seeds=r["design"]["seeds"], c2_stage1_arms=r["design"].get("c2_stage1_arms"),
                                     stage1=stage1_rows(rows), stage2=stage2_rows(rows),
                                     quant_parity=r.get("quant_parity"))
        b = rep["benches"][bench]
        L += [f"## {bench}  ({len(rows)} seeds: {r['design']['seeds']}; C2 built for: {b['c2_stage1_arms']})", "",
              "### Stage 1 (standalone, all calibration folds)", "",
              "| arm / cell | cert | test FNR qw | test FNR cw | mean K |", "|---|---|---|---|---|"]
        for k, v in b["stage1"].items():
            if k.startswith(("tier0/", "tier0_int", "fspref_native_order/")):
                L.append(f"| {k} | {f(v['frac_certified'], 2)} | {f(v['test_fnr_qw'])} | {f(v['test_fnr_cw'])} | {f(v['mean_k'], 0)} |")
        L += ["", "### Stage 2 (C1 calibrated on C1 folds, C2 on disjoint C2 folds)", "",
              "| cell | C1 cert | C2 cert | test qw | test cw | K (certified seeds) | K (fallback seeds) |", "|---|---|---|---|---|---|---|"]
        for k, v in b["stage2"].items():
            if "fnr_" in k and not k.split("/")[2].startswith("ltt") and ":clip" not in k.split("/")[1] \
                    and k.split("/")[0].split("|")[0] in ("tier0", "tier0_int8", "tier0_int4", "fspref_native_order") \
                    and k.split("/")[0].split("|")[1] in ("swrev3d_aa00", "swrev3d_aa14", "fs_type0_sb0", "fs_type2_sb0"):
                L.append(f"| {k} | {f(v['c1_frac_certified'], 2)} | {f(v['c2_frac_certified'], 2)} | {f(v['test_fnr_qw'])} | "
                         f"{f(v['test_fnr_cw'])} | {f(v['mean_k_certified_seeds'], 0)} | {f(v['mean_k_fallback_seeds'], 0)} |")
        L += ["", "| FDR cell | C1 cert | C2 cert | test qw | test cw | frac empty sets | mean K |", "|---|---|---|---|---|---|---|"]
        for k, v in b["stage2"].items():
            tail = k.split("/")[2]
            if tail.endswith(("fdr_Fold@0.05", "fdr_Fold@0.1", "fdr_Fold@0.2")) and ":clip" not in k.split("/")[1] \
                    and k.split("/")[0].split("|")[0] in ("tier0", "tier0_int8", "tier0_int4", "fspref_native_order") \
                    and k.split("/")[0].split("|")[1] in ("swrev3d_aa00", "swrev3d_aa14", "fs_type0_sb0", "fs_type2_sb0"):
                L.append(f"| {k} | {f(v['c1_frac_certified'], 2)} | {f(v['c2_frac_certified'], 2)} | {f(v['test_fdr_qw'])} | "
                         f"{f(v['test_fdr_cw'])} | {f(v['frac_empty_sets'])} | {f(v['mean_k'], 0)} |")
        if b["quant_parity"]:
            L += ["", "### Tier-0 quantization parity (Jaccard of held-out C1 sets vs fp32 Tier-0)", "", "| comparison | mean | min | seeds |", "|---|---|---|---|"]
            for k, v in b["quant_parity"].items():
                L.append(f"| {k} | {v['mean']:.4f} | {v['min']:.4f} | {v['n']} |")
        L.append("")
    OUT_JSON.write_text(json.dumps(rep, indent=1))
    OUT_MD.write_text("\n".join(L))
    print(f"wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
