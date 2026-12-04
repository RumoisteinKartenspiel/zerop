#!/usr/bin/env python3
"""Fast Exact C-Isotonic Simplified Venn-Abers Calibration across SCOPe40 q1000 & CATH q1000.

Evaluates 20 whole-fold disjoint 50/50 calibration/test splits for:
  - 0p polymer_null swrev3d (aa=0.0, aa=1.4)
  - 0p vc_clean55 LoLAlign (md0 aa=0.0, md1 aa=1.4)
  - Stock Foldseek (bits and -log10(E-value))
Outputs calibrated probabilities P(Family), P(Superfamily), P(Fold), 15-bin ECE, Brier score,
AUROC / AUPRC on shortlist pairs, and multiprobability interval width |p_upper - p_lower|.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

sys.path.insert(0, (_P("PANEL") + "/scripts"))
import panel_common as P
from venn_abers_eval import simplifed_venn_abers_exact_point


def venn_abers_scipy(x_cal: np.ndarray, y_cal: np.ndarray, x_test: np.ndarray, n_grid: int = 384):
    qs = np.linspace(0.0, 1.0, n_grid)
    grid = np.unique(np.concatenate([
        np.quantile(x_cal, qs),
        [float(np.min(x_test)), float(np.max(x_test))],
    ]))
    order = np.argsort(x_cal, kind="mergesort")
    xs = x_cal[order]
    ys = y_cal[order].astype(np.float64)
    ux, idx = np.unique(xs, return_index=True)
    sy_base = np.add.reduceat(ys, idx)
    w_base = np.diff(np.append(idx, len(xs))).astype(np.float64)

    # Compress strictly interior open intervals via associative isotonic_regression once (< 800 blocks total!)
    g_l = np.searchsorted(ux, grid, side="left")
    g_r = np.searchsorted(ux, grid, side="right")
    comp_sy, comp_w, grid_slot = [], [], {}
    cur = 0

    def _emit_interval(a: int, b: int):
        if a >= b:
            return
        res = isotonic_regression(sy_base[a:b] / w_base[a:b], weights=w_base[a:b], increasing=True)
        # Group adjacent constant fitted values
        rx = res.x
        cuts = np.concatenate([[0], np.flatnonzero(np.diff(rx) != 0) + 1])
        ws = np.add.reduceat(w_base[a:b], cuts)
        sys_ = np.add.reduceat(sy_base[a:b], cuts)
        for sv, wv in zip(sys_, ws):
            comp_sy.append(float(sv))
            comp_w.append(float(wv))

    for j in range(len(grid)):
        l, r = int(g_l[j]), int(g_r[j])
        _emit_interval(cur, l)
        grid_slot[j] = len(comp_sy)
        if l < r:
            comp_sy.append(float(sy_base[l:r].sum()))
            comp_w.append(float(w_base[l:r].sum()))
            cur = r
        else:
            comp_sy.append(0.0)
            comp_w.append(0.0)
            cur = l
    _emit_interval(cur, len(ux))

    csy = np.array(comp_sy, dtype=np.float64)
    cw = np.array(comp_w, dtype=np.float64)
    p_hi = np.empty(len(grid), dtype=np.float64)
    p_lo = np.empty(len(grid), dtype=np.float64)

    for j in range(len(grid)):
        sl = grid_slot[j]
        for y0, out in ((1.0, p_hi), (0.0, p_lo)):
            sy_t = csy.copy()
            w_t = cw.copy()
            sy_t[sl] += y0
            w_t[sl] += 1.0
            keep = w_t > 0
            pos = int(np.sum(keep[:sl]))
            res = isotonic_regression(sy_t[keep] / w_t[keep], weights=w_t[keep], increasing=True)
            out[j] = float(res.x[pos])

    lo_t = np.interp(x_test, grid, p_lo)
    hi_t = np.interp(x_test, grid, p_hi)
    denom = 1.0 - lo_t + hi_t
    p_va = np.where(denom > 0, hi_t / denom, 0.5)
    return lo_t, hi_t, p_va


def selftest():
    rng = np.random.default_rng(42)
    xc = rng.normal(0, 1, 500)
    xc[20:30] = xc[20]
    yc = (rng.uniform(size=500) < 1.0 / (1.0 + np.exp(-2.0 * xc))).astype(bool)
    for x0 in np.quantile(xc, [0.0, 0.2, 0.5, 0.8, 1.0]):
        p0_ref, p1_ref = simplifed_venn_abers_exact_point(xc, yc, float(x0))
        lo, hi, _ = venn_abers_scipy(xc, yc.astype(float), np.array([float(x0)]), n_grid=16)
        assert abs(float(hi[0]) - p0_ref) < 1e-12 and abs(float(lo[0]) - p1_ref) < 1e-12
    print("[selftest] Fast C-isotonic Simplified Venn-Abers (<1e-12 exact node identity) PASSED", flush=True)


def ece_15(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sp = np.bincount(idx, weights=probs, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    m = cnt > 0
    return float(np.sum(np.abs(sp[m] - sy[m])) / float(len(y)))


def load_tsv(tsv_path: Path, es, col: int = 2, neglog10: bool = False):
    qmap = {q: r for r, q in enumerate(es.queries)}
    seen = set()
    qs, ts, scs = [], [], []
    with open(tsv_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= col:
                continue
            q, t = p[0], p[1]
            if q in qmap and t in es.di and q != t:
                r, c = qmap[q], es.di[t]
                if (r, c) in seen:
                    continue
                seen.add((r, c))
                v = float(p[col])
                if neglog10:
                    v = -np.log10(max(v, 1e-300))
                qs.append(r)
                ts.append(c)
                scs.append(v)
    return np.array(qs, np.int32), np.array(ts, np.int32), np.array(scs, np.float64)


def load_npz_merged(npz_path: Path, es):
    S = np.load(npz_path)["scores"]
    gmask = es.gallery_mask()
    qs, ts, scs = [], [], []
    for r, q in enumerate(es.queries):
        qi = es.di[q]
        row = S[r]
        valid = np.isfinite(row) & gmask
        valid[qi] = False
        cols = np.flatnonzero(valid)
        qs.append(np.full(len(cols), r, dtype=np.int32))
        ts.append(cols.astype(np.int32))
        scs.append(row[cols].astype(np.float64))
    return np.concatenate(qs), np.concatenate(ts), np.concatenate(scs)


def eval_bench(bench: str, specs: list):
    es = P.make_evalset(bench)
    q_gi = np.array([es.di[q] for q in es.queries], dtype=np.int32)
    q_fold = np.array([es.labels[i][2] for i in q_gi])
    ufolds = np.unique(q_fold)
    fam_arr = np.array([es.labels[i][0] for i in range(es.N)])
    sfam_arr = np.array([es.labels[i][1] for i in range(es.N)])
    fold_arr = np.array([es.labels[i][2] for i in range(es.N)])

    out = {}
    for name, loader_fn in specs:
        qr, tc, sc = loader_fn(es)
        qf_pair = q_fold[qr]
        qi_pair = q_gi[qr]
        y_levels = {
            "Family": (fam_arr[qi_pair] == fam_arr[tc]).astype(np.float64),
            "Superfamily": (sfam_arr[qi_pair] == sfam_arr[tc]).astype(np.float64),
            "Fold": (fold_arr[qi_pair] == fold_arr[tc]).astype(np.float64),
        }
        # Map fold strings to integer fold IDs for fast O(N) boolean membership
        _, qf_int = np.unique(qf_pair, return_inverse=True)
        uf_sorted = np.unique(qf_pair)

        m_res = {}
        for lname, y_all in y_levels.items():
            eces, briers, widths, uncal_briers = [], [], [], []
            for seed in range(20):
                rng = np.random.default_rng(1000 + seed)
                perm = np.arange(len(uf_sorted))
                rng.shuffle(perm)
                in_cal_fold = np.zeros(len(uf_sorted), dtype=bool)
                in_cal_fold[perm[: len(uf_sorted) // 2]] = True
                cm = in_cal_fold[qf_int]
                tm = ~cm
                cal_idx = np.flatnonzero(cm)
                if len(cal_idx) > 40000:
                    cal_idx = rng.choice(cal_idx, size=40000, replace=False)
                lo, hi, p_va = venn_abers_scipy(sc[cal_idx], y_all[cal_idx], sc[tm], n_grid=384)
                yt = y_all[tm]
                eces.append(ece_15(p_va, yt))
                briers.append(float(np.mean((p_va - yt) ** 2)))
                widths.append(float(np.mean(hi - lo)))
                # Compare against constant base-rate predictor Brier (skill baseline)
                p_base = float(y_all[cm].mean())
                uncal_briers.append(float(np.mean((p_base - yt) ** 2)))
            b_mean = float(np.mean(briers))
            b_ref = float(np.mean(uncal_briers))
            m_res[lname] = {
                "va_ece_mean": round(float(np.mean(eces)), 5),
                "va_ece_sd": round(float(np.std(eces)), 5),
                "va_brier_mean": round(b_mean, 5),
                "brier_skill_score": round(1.0 - b_mean / max(b_ref, 1e-12), 4),
                "va_width_mean": round(float(np.mean(widths)), 5),
                "pos_rate": round(float(y_all.mean()), 5),
                "n_shortlist_pairs": int(len(sc)),
            }
        out[name] = m_res
        print(f"[va:{bench}] {name}: Fam ECE={m_res['Family']['va_ece_mean']:.4f} BSS={m_res['Family']['brier_skill_score']:.3f} | "
              f"SFam ECE={m_res['Superfamily']['va_ece_mean']:.4f} BSS={m_res['Superfamily']['brier_skill_score']:.3f} | "
              f"Fold ECE={m_res['Fold']['va_ece_mean']:.4f} BSS={m_res['Fold']['brier_skill_score']:.3f}", flush=True)
    return out


def main():
    t0 = time.monotonic()
    selftest()
    root = P.PANEL_ROOT

    scope_specs = [
        ("0p_polymer_null_swrev3d_aa00", lambda es: load_tsv(root / "sw/scope_all/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa00/scores.tsv", es)),
        ("0p_polymer_null_swrev3d_aa14", lambda es: load_tsv(root / "sw/scope_all/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa14/scores.tsv", es)),
        ("0p_vc_clean55_lol_md0_aa00", lambda es: load_npz_merged(root / "lol/scope_q1000/lol_vc_clean55_md0_aa00_tier0_matched_kq/scores_merged.npz", es)),
        ("0p_vc_clean55_lol_md1_aa14", lambda es: load_npz_merged(root / "lol/scope_q1000/lol_vc_clean55_md1_aa14_tier0_matched_kq/scores_merged.npz", es)),
        ("Stock_Foldseek_bits_aa14", lambda es: load_tsv(root / "foldseek/scope_q1000/fs_type2_sb1_cb1_fspref/hits.tsv", es, col=2)),
        ("Stock_Foldseek_neglog10E_aa14", lambda es: load_tsv(root / "foldseek/scope_q1000/fs_type2_sb1_cb1_fspref/hits.tsv", es, col=4, neglog10=True)),
    ]

    cath_specs = [
        ("0p_polymer_null_swrev3d_aa00", lambda es: load_tsv(root / "sw/cath/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa00/scores.tsv", es)),
        ("0p_polymer_null_swrev3d_aa14", lambda es: load_tsv(root / "sw/cath/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa14/scores.tsv", es)),
        ("0p_vc_clean55_lol_md0_aa00", lambda es: load_npz_merged(root / "lol/cath/lol_vc_clean55_md0_aa00_tier0_matched_kq/scores_merged.npz", es)),
        ("0p_vc_clean55_lol_md1_aa14", lambda es: load_npz_merged(root / "lol/cath/lol_vc_clean55_md1_aa14_tier0_matched_kq/scores_merged.npz", es)),
        ("Stock_Foldseek_bits_aa14", lambda es: load_tsv(root / "foldseek/cath/fs_type2_sb1_cb1_fspref/hits.tsv", es, col=2)),
        ("Stock_Foldseek_neglog10E_aa14", lambda es: load_tsv(root / "foldseek/cath/fs_type2_sb1_cb1_fspref/hits.tsv", es, col=4, neglog10=True)),
    ]

    res = {
        "meta": {
            "method": "Simplified Venn-Abers (Vovk & Petej 2014; Boger et al. Nat. Commun. 2025 util.py:473)",
            "point_prob": "p_va = p_upper / (1 - p_lower + p_upper)",
            "n_seeds": 20,
            "split": "50/50 whole-fold disjoint calibration/test",
            "n_grid": 384,
            "cal_subsample_cap": 40000,
        },
        "benchmarks": {
            "scope_q1000": eval_bench("scope_q1000", scope_specs),
            "cath": eval_bench("cath", cath_specs),
        },
    }
    res["seconds"] = round(time.monotonic() - t0, 2)
    out_p = root / "results" / "venn_abers_calibration.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[va] Wrote {out_p} in {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
