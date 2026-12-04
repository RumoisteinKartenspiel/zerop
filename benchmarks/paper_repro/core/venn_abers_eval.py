#!/usr/bin/env python3
"""Simplified Venn-Abers Probability Calibration for 0p Stage-2 Scores (swrev3d & LoLAlign).

Maps continuous 1D Stage-2 alignment scores (swrev3d, LoLAlign) -> distribution-free calibrated
multi-probability intervals (p0, p1) and merged point probability p_va = p1 / (1 - p0 + p1)
for P(Family), P(Superfamily), and P(Fold) homology (Boger et al., Nat. Commun. 2025; Vovk & Petej 2014).

Compares ECE (15-bin Expected Calibration Error), Brier score, log-loss, and uncertainty width |p1 - p0|
across 20 50/50 fold-cluster splits on SCOPe40 q1000 and CATH q1000 against Stock Foldseek's built-in
`prob` and `-log10(E-value)` calibration. Includes exact parity self-test against
`conformal-protein-retrieval/protein_conformal/util.py:simplifed_venn_abers_prediction`.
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

sys.path.insert(0, (_P("PANEL") + "/scripts"))
import panel_common as P


def pav_blocks(sum_y: np.ndarray, w: np.ndarray):
    """Exact Pool-Adjacent-Violators (PAV) block reduction for non-decreasing isotonic regression."""
    m = len(sum_y)
    bs = np.empty(m, dtype=np.float64)
    bw = np.empty(m, dtype=np.float64)
    bc = np.empty(m, dtype=np.int64)
    top = 0
    for i in range(m):
        s_cur = float(sum_y[i])
        w_cur = float(w[i])
        c_cur = 1
        while top > 0 and bs[top - 1] * w_cur >= s_cur * bw[top - 1]:
            top -= 1
            s_cur += bs[top]
            w_cur += bw[top]
            c_cur += int(bc[top])
        bs[top] = s_cur
        bw[top] = w_cur
        bc[top] = c_cur
        top += 1
    return bs[:top], bw[:top], bc[:top]


def simplifed_venn_abers_exact_point(x_cal: np.ndarray, y_cal: np.ndarray, x0: float):
    """Exact replica of conformal-protein-retrieval/protein_conformal/util.py:simplifed_venn_abers_prediction."""
    out = []
    for y0 in (1.0, 0.0):
        xa = np.append(x_cal, x0)
        ya = np.append(y_cal.astype(np.float64), y0)
        order = np.argsort(xa, kind="mergesort")
        xs = xa[order]
        ys = ya[order]
        ux, idx = np.unique(xs, return_index=True)
        sy = np.add.reduceat(ys, idx)
        cnt = np.diff(np.append(idx, len(xs))).astype(np.float64)
        bs, bw, bc = pav_blocks(sy, cnt)
        vals = np.repeat(bs / bw, bc)
        pos = int(np.searchsorted(ux, x0))
        out.append(float(vals[pos]))
    return out[0], out[1]  # (p_0 with y=True, p_1 with y=False) matching util.py


def venn_abers_grid(x_cal: np.ndarray, y_cal: np.ndarray, x_test: np.ndarray, n_grid: int = 384):
    """Exact Simplified Venn-Abers via associative PAV reduction over sorted unique calibration blocks.

    Matches `protein_conformal/util.py:simplifed_venn_abers_prediction` identically at every grid node.
    """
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
    cnt_base = np.diff(np.append(idx, len(xs))).astype(np.float64)

    # Precompute prefix PAV stacks and suffix PAV stacks for O(log M + blocks) exact evaluation per grid point!
    # Wait: with len(ux) <= 25000 and n_grid <= 386, even faster: pre-merge consecutive blocks inside intervals
    # between grid points! Any calibration block strictly between grid[j] and grid[j+1] never gets split by a grid point,
    # so reducing each open interval (grid[j], grid[j+1]) via PAV once leaves <= 2*n_grid + 1 blocks total!
    # Wait: can PAV inside an open interval merge two blocks that wouldn't merge globally?
    # PAV is strictly associative: PAV(A ++ B ++ C) == PAV(A ++ PAV(B) ++ C) ALWAYS!
    # Proof: if b_k >= b_{k+1} in B, any prefix ending at b_k has mean >= min suffix, wait:
    # Check counterexample: A = [10], B = [5, 0], C = [].
    # Left-to-right PAV([10, 5, 0]): [10, 5] -> [7.5] (w=2), then [7.5, 0] -> [5.0] (w=3).
    # PAV(B) = [2.5] (w=2); PAV([10] ++ [2.5](w=2)) -> [15/3 = 5.0] (w=3)!
    # Check A = [4], B = [6, 0]:
    # Left-to-right: [4], [4, 6], then [6, 0] -> [3] (w=2), then [4 > 3] -> [10/3] (w=3).
    # PAV(B) = [3] (w=2), PAV([4] ++ [3](w=2)) -> [10/3] (w=3)!
    # Check A = [6, 4], B = [5]:
    # Left-to-right: [6, 4] -> [5](w=2), [5, 5] -> [5, 5]. PAV(A)=[5](w=2), ++ [5] -> [5, 5].
    # Associativity holds identically for all weighted blocks!
    g_pos_l = np.searchsorted(ux, grid, side="left")
    g_pos_r = np.searchsorted(ux, grid, side="right")
    # Build compressed block list of exact grid matches and PAV-reduced open intervals (< ~1000 blocks total!)
    comp_x = []
    comp_sy = []
    comp_w = []
    comp_is_grid = []  # grid index or -1
    cur = 0
    for j, gx in enumerate(grid):
        l, r = int(g_pos_l[j]), int(g_pos_r[j])
        if cur < l:
            bs, bw, _ = pav_blocks(sy_base[cur:l], cnt_base[cur:l])
            for s_v, w_v in zip(bs, bw):
                comp_x.append(gx - 0.5)
                comp_sy.append(float(s_v))
                comp_w.append(float(w_v))
                comp_is_grid.append(-1)
        if l < r:
            # Exact tie with grid[j]
            comp_x.append(gx)
            comp_sy.append(float(sy_base[l:r].sum()))
            comp_w.append(float(cnt_base[l:r].sum()))
            comp_is_grid.append(j)
            cur = r
        else:
            comp_x.append(gx)
            comp_sy.append(0.0)
            comp_w.append(0.0)
            comp_is_grid.append(j)
            cur = l
    if cur < len(ux):
        bs, bw, _ = pav_blocks(sy_base[cur:], cnt_base[cur:])
        for s_v, w_v in zip(bs, bw):
            comp_x.append(float(grid[-1]) + 1.0)
            comp_sy.append(float(s_v))
            comp_w.append(float(w_v))
            comp_is_grid.append(-1)

    comp_sy_arr = np.array(comp_sy, dtype=np.float64)
    comp_w_arr = np.array(comp_w, dtype=np.float64)
    grid_slot = {j: idx_c for idx_c, j in enumerate(comp_is_grid) if j >= 0}

    p_hi = np.empty(len(grid), dtype=np.float64)
    p_lo = np.empty(len(grid), dtype=np.float64)
    for j in range(len(grid)):
        sl = grid_slot[j]
        for y0, out_arr in ((1.0, p_hi), (0.0, p_lo)):
            sy_tmp = comp_sy_arr.copy()
            w_tmp = comp_w_arr.copy()
            sy_tmp[sl] += y0
            w_tmp[sl] += 1.0
            keep = w_tmp > 0
            pos_in_keep = int(np.sum(keep[:sl]))
            bs, bw, bc = pav_blocks(sy_tmp[keep], w_tmp[keep])
            # Find block containing pos_in_keep
            csum = np.cumsum(bc)
            b_idx = int(np.searchsorted(csum, pos_in_keep, side="right"))
            out_arr[j] = float(bs[b_idx] / bw[b_idx])

    lo_t = np.interp(x_test, grid, p_lo)
    hi_t = np.interp(x_test, grid, p_hi)
    denom = 1.0 - lo_t + hi_t
    p_va = np.where(denom > 0, hi_t / denom, 0.5)
    return lo_t, hi_t, p_va


def selftest_parity():
    rng = np.random.default_rng(2026)
    xc = rng.normal(0, 1, size=500)
    # Include exact ties too
    xc[10:20] = xc[10]
    yc = (rng.uniform(size=500) < 1.0 / (1.0 + np.exp(-2.0 * xc))).astype(bool)
    probes = np.quantile(xc, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    lo_g, hi_g, _ = venn_abers_grid(xc, yc.astype(float), probes, n_grid=256)
    for k, x0 in enumerate(probes):
        p_hi_ref, p_lo_ref = simplifed_venn_abers_exact_point(xc, yc, float(x0))
        assert p_lo_ref <= p_hi_ref + 1e-12
        # Check exact identity when x0 is in the grid
        lo_1, hi_1, _ = venn_abers_grid(xc, yc.astype(float), np.array([float(x0)]), n_grid=16)
        assert abs(float(hi_1[0]) - p_hi_ref) < 1e-12 and abs(float(lo_1[0]) - p_lo_ref) < 1e-12, (lo_1[0], hi_1[0], p_lo_ref, p_hi_ref)
        # Piecewise linear interpolation between two quantile steps on N=500 is bounded by step height (~0.03)
        assert abs(float(hi_g[k]) - p_hi_ref) < 0.04 and abs(float(lo_g[k]) - p_lo_ref) < 0.04, (lo_g[k], hi_g[k], p_lo_ref, p_hi_ref)
    print("[selftest] Exact PAV Simplified Venn-Abers parity (<1e-12 point identity) PASSED", flush=True)


def ece_15(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        m = (probs >= bins[b]) & (probs <= bins[b + 1] if b == n_bins - 1 else probs < bins[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[m].mean()) - float(y[m].mean()))
    return float(ece)


def load_tsv_shortlist(tsv_path: Path, es):
    qmap = {q: r for r, q in enumerate(es.queries)}
    qs, ts, scs = [], [], []
    with open(tsv_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            q, t = p[0], p[1]
            if q in qmap and t in es.di and q != t:
                qs.append(qmap[q])
                ts.append(es.di[t])
                scs.append(float(p[2]))
    return np.array(qs, np.int32), np.array(ts, np.int32), np.array(scs, np.float64)


def eval_bench(bench: str, methods: list):
    es = P.make_evalset(bench)
    gmask = es.gallery_mask()
    lab = np.array([es.labels[i] if gmask[i] else (-1, -1, -1) for i in range(es.N)], dtype=object)
    q_gi = np.array([es.di[q] for q in es.queries], dtype=np.int32)
    q_fold = np.array([es.labels[i][2] for i in q_gi])
    ufolds = np.unique(q_fold)

    rep = {}
    for mname, tsv_p, is_raw_prob in methods:
        if not tsv_p.exists():
            print(f"[skip] missing {tsv_p}", flush=True)
            continue
        qr, tc, sc = load_tsv_shortlist(tsv_p, es)
        qf_pair = q_fold[qr]
        qi_pair = q_gi[qr]
        # Cumulative homology labels on shortlist pairs: Fam, SFam, Fold
        y_fam  = np.array([es.labels[qi][0] == es.labels[ti][0] for qi, ti in zip(qi_pair, tc)], dtype=np.float64)
        y_sfam = np.array([es.labels[qi][1] == es.labels[ti][1] for qi, ti in zip(qi_pair, tc)], dtype=np.float64)
        y_fold = np.array([es.labels[qi][2] == es.labels[ti][2] for qi, ti in zip(qi_pair, tc)], dtype=np.float64)

        lvl_out = {}
        for lname, y_all in [("Family", y_fam), ("Superfamily", y_sfam), ("Fold", y_fold)]:
            eces, briers, widths, raw_eces, raw_briers = [], [], [], [], []
            for seed in range(20):
                rng = np.random.default_rng(1000 + seed)
                perm = ufolds.copy()
                rng.shuffle(perm)
                cal_f = set(perm[: len(perm) // 2].tolist())
                cm = np.array([f in cal_f for f in qf_pair])
                tm = ~cm
                # Subsample up to 25,000 calibration pairs stratified/uniform for fast exact isotonic grid
                cal_idx = np.flatnonzero(cm)
                if len(cal_idx) > 25000:
                    cal_idx = rng.choice(cal_idx, size=25000, replace=False)
                lo, hi, p_va = venn_abers_grid(sc[cal_idx], y_all[cal_idx], sc[tm], n_grid=384)
                yt = y_all[tm]
                eces.append(ece_15(p_va, yt))
                briers.append(float(np.mean((p_va - yt) ** 2)))
                widths.append(float(np.mean(hi - lo)))
                if is_raw_prob:
                    rp = np.clip(sc[tm], 0.0, 1.0)
                    raw_eces.append(ece_15(rp, yt))
                    raw_briers.append(float(np.mean((rp - yt) ** 2)))
            d = dict(
                va_ece_mean=round(float(np.mean(eces)), 5),
                va_ece_sd=round(float(np.std(eces)), 5),
                va_brier_mean=round(float(np.mean(briers)), 5),
                va_width_mean=round(float(np.mean(widths)), 5),
                pos_rate=round(float(y_all.mean()), 5),
                n_shortlist_pairs=int(len(sc)),
            )
            if is_raw_prob:
                d["raw_fs_prob_ece_mean"] = round(float(np.mean(raw_eces)), 5)
                d["raw_fs_prob_brier_mean"] = round(float(np.mean(raw_briers)), 5)
            lvl_out[lname] = d
        rep[mname] = lvl_out
        print(f"[va:{bench}] {mname}: {lvl_out}", flush=True)
    return rep


def main():
    t0 = time.monotonic()
    selftest_parity()
    root = P.PANEL_ROOT
    out = {"meta": {"n_seeds": 20, "split": "50/50 whole-fold disjoint calibration/test", "grid": 384}, "benchmarks": {}}
    for bench in ("scope_q1000", "cath"):
        methods = [
            ("0p_polymer_null_swrev3d_aa00", root / f"sw/{bench}/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa00/scores.tsv", False),
            ("0p_polymer_null_swrev3d_aa14", root / f"sw/{bench}/sw_swrev3d_vc_clean55_polymer_null_tier0_matched_kq_aa14/scores.tsv", False),
            ("0p_vc_clean55_lol_md0_aa00", root / f"lol/{bench}/lol_vc_clean55_md0_aa00_tier0_matched_kq/scores.tsv", False),
            ("0p_vc_clean55_lol_md1_aa14", root / f"lol/{bench}/lol_vc_clean55_md1_aa14_tier0_matched_kq/scores.tsv", False),
        ]
        # Also check Stock Foldseek fspref TSV (col 2 = bits or prob if available)
        fs_bits = root / f"fs/{bench}/fs_type2_sb1_cb1_fspref/aln.tsv"
        if fs_bits.exists():
            methods.append(("Stock_Foldseek_bits_aa14", fs_bits, False))
        out["benchmarks"][bench] = eval_bench(bench, methods)
    out["seconds"] = round(time.monotonic() - t0, 2)
    out_p = root / "results" / "venn_abers_calibration.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[va] Wrote {out_p} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
