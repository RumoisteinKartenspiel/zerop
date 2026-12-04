#!/usr/bin/env python3
"""1) Fair 0p Monomer Prefilter (Tier-0 polymer_null -> expandmultimer -> 0p 55D -> C++ scoremultimer) on T365.
   2) Precomputed Simplified Venn-Abers Score-to-Probability-Band Lookup Tables (CSV + JSON + Markdown),
      matching conformal-protein-retrieval/scripts/precompute_SVA_probs.py with whole-fold calibration
      and guaranteed hierarchical monotonicity P(Fam) <= P(SFam) <= P(Fold).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(_P("PANEL"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))

import panel_common as P
import step1_export_and_tier0 as S1
import test_zero_std_arms as T0
import eval_t365_equalized as EQ
import run_0p_via_scoremultimer as SM
import venn_abers_fast_all as VA
from conformal_crc import level_fnr_crc


def run_monopref_scoremultimer():
    t0 = time.monotonic()
    T365 = EQ.T365
    MM0P = EQ.MM0P
    WORK = SM.WORK

    # 1. Load SCOPe40 q1000 Tier-0 polymer_null monomer vectors & compute zero-shot monomer thresholds
    es_sc = P.make_evalset("scope_q1000")
    z_sc = np.load(ROOT / "tier0_vec512_polymer_null_scope.npz")
    Z_gal = z_sc["Z"].astype(np.float32)
    Z_gal /= np.maximum(np.linalg.norm(Z_gal, axis=1, keepdims=True), 1e-8)
    names_sc = [str(x) for x in z_sc["names"]]
    idx_sc = {nm: i for i, nm in enumerate(names_sc)}
    # Map to es_sc gallery order
    Z_es = np.zeros((es_sc.N, 512), np.float32)
    for nm, gi in es_sc.di.items():
        if nm in idx_sc:
            Z_es[gi] = Z_gal[idx_sc[nm]]
    q_gi = np.array([es_sc.di[q] for q in es_sc.queries], np.int32)
    S_mono = (Z_es[q_gi] @ Z_es.T).astype(np.float32)
    gmask = es_sc.gallery_mask()
    S_mono[:, ~gmask] = -np.inf
    for r, qi in enumerate(q_gi):
        S_mono[r, qi] = -np.inf
    fold_sc = np.array([es_sc.labels[i][2] for i in range(es_sc.N)])
    pos_fold_sc = [np.flatnonzero((fold_sc == fold_sc[qi]) & gmask & (np.arange(es_sc.N) != qi)) for qi in q_gi]
    q_folds_sc = np.array([fold_sc[qi] for qi in q_gi])

    mono_lambdas = {}
    for alpha in (0.05, 0.10, 0.20):
        c1 = level_fnr_crc(S_mono, pos_fold_sc, alpha=alpha, cluster_ids_cal=q_folds_sc)
        mono_lambdas[f"alpha_{alpha:.2f}"] = float(c1["lambda_"])
    print("[monopref] Zero-shot SCOPe40 q1000 polymer_null monomer Fold-CRC thresholds:", mono_lambdas, flush=True)

    # 2. Compute identical 0-scalar Tier-0 polymer_null 512D embeddings on the 512 T365 chains
    #    (exact formula of conformal_c1c2.py:build_polymer_null_tier0: X88[:, :55] = u_poly, zero-padded to 88D!)
    names_mm, xs_mm, _, _, _, _ = P.T548.read_coords_full(MM0P / "coords_mm_0p.bin")
    chain_idx = {s: i for i, s in enumerate(names_mm)}
    recs = pickle.loads((T365 / "cplx/records.pkl").read_bytes())
    raw_poly = np.frombuffer((MM0P / "feat_vc_clean55_polymer_null.bin").read_bytes(), np.float32)
    off = 0
    vecs_mm = []
    for cid, xarr in zip(names_mm, xs_mm):
        L = len(xarr)
        X55 = raw_poly[off * 55:(off + L) * 55].reshape(L, 55)
        off += L
        X88 = np.zeros((L, 88), dtype=np.float32)
        X88[:, :55] = X55
        v512, _ = S1.tier0_vec512(S1.l2n(X88), recs[cid]["segments"])
        vecs_mm.append(v512)
    Z_mm = np.stack(vecs_mm).astype(np.float32)
    Z_mm /= np.maximum(np.linalg.norm(Z_mm, axis=1, keepdims=True), 1e-8)
    S_chain = Z_mm @ Z_mm.T

    # Verify exact formula match on any chain vs how tier0_vec512_polymer_null_scope was built:
    # Also compute per-query z-scored chain similarity (matching the conformal Z-score option) AND raw cosine!
    labels, sids, panels, rels = SM.setup_panels()
    cx = {c["sid"]: c for c in pickle.loads((T365 / "cplx/chains.pkl").read_bytes())["complexes"]}
    n = len(sids)

    # Max monomer chain cosine between complex Q and complex T (expandmultimer: >=1 chain pair passes <-> max >= lambda!)
    max_cos = np.full((n, n), -np.inf, dtype=np.float64)
    # Also per-query-chain z-scored max cosine (z_q(c_q, c_t) = (cos - mu_cq)/sd_cq)
    S_chain_noself = S_chain.copy()
    np.fill_diagonal(S_chain_noself, np.nan)
    mu_ch = np.nanmean(S_chain_noself, axis=1, keepdims=True)
    sd_ch = np.maximum(np.nanstd(S_chain_noself, axis=1, keepdims=True), 1e-8)
    Z_chain = (S_chain - mu_ch) / sd_ch
    max_z = np.full((n, n), -np.inf, dtype=np.float64)

    for i, q in enumerate(sids):
        qi = [chain_idx[c] for c in cx[q]["chains"]]
        for j, t in enumerate(sids):
            if i == j:
                continue
            ti = [chain_idx[c] for c in cx[t]["chains"]]
            max_cos[i, j] = float(S_chain[np.ix_(qi, ti)].max())
            max_z[i, j] = float(Z_chain[np.ix_(qi, ti)].max())

    # Also compute SCOPe40 q1000 per-query z-scored monomer thresholds (0-drift domain/chain transfer!)
    mu_sc = np.nanmean(np.where(np.isfinite(S_mono), S_mono, np.nan), axis=1, keepdims=True)
    sd_sc = np.maximum(np.nanstd(np.where(np.isfinite(S_mono), S_mono, np.nan), axis=1, keepdims=True), 1e-8)
    Z_mono_sc = np.where(np.isfinite(S_mono), (S_mono - mu_sc) / sd_sc, -np.inf).astype(np.float32)
    mono_z_lambdas = {}
    for alpha in (0.05, 0.10, 0.20):
        c1z = level_fnr_crc(Z_mono_sc, pos_fold_sc, alpha=alpha, cluster_ids_cal=q_folds_sc)
        mono_z_lambdas[f"alpha_{alpha:.2f}"] = float(c1z["lambda_"])
    print("[monopref] Zero-shot SCOPe40 q1000 z-scored monomer Fold-CRC thresholds:", mono_z_lambdas, flush=True)

    # Load C++ scoremultimer matrices from SM
    mats = {
        "A1_fsmm_default": SM.M.load_matrix(WORK / "sm_A1_stock/report", sids)[2],
        "A2_fs_exhaustive": SM.M.load_matrix(WORK / "sm_A2_stock/report", sids)[2],
        "A3_0p_m1_aa00": SM.M.load_matrix(WORK / "sm_A3_aa00_stock_v2/report", sids)[2],
        "A3_0p_m1_aa14": SM.M.load_matrix(WORK / "sm_A3_aa14_stock_v2/report", sids)[2],
    }
    n_fsmm_surv = int(np.isfinite(mats["A1_fsmm_default"]).sum() - np.isfinite(np.diag(mats["A1_fsmm_default"])).sum())
    off_mask = ~np.eye(n, dtype=bool)
    # Matched complex-pair survival threshold (exact 32,342 / 39,800 = 81.26% off-diagonal complex pairs, matching FSMM!)
    cos_vals = np.sort(max_cos[off_mask])[::-1]
    thr_matched_cos = float(cos_vals[n_fsmm_surv - 1])
    z_vals = np.sort(max_z[off_mask])[::-1]
    thr_matched_z = float(z_vals[n_fsmm_surv - 1])

    gates = {
        "0p_monopref_matched81pct_cos": max_cos >= thr_matched_cos,
        "0p_monopref_matched81pct_z": max_z >= thr_matched_z,
        "0p_monopref_zeroshot_crc05_z": max_z >= mono_z_lambdas["alpha_0.05"],
        "0p_monopref_zeroshot_crc10_z": max_z >= mono_z_lambdas["alpha_0.10"],
        "0p_monopref_zeroshot_crc20_z": max_z >= mono_z_lambdas["alpha_0.20"],
        "0p_monopref_zeroshot_crc10_cos": max_cos >= mono_lambdas["alpha_0.10"],
    }

    # Physical C++ scoremultimer verification on `0p_monopref_matched81pct_z` + aa14:
    # Filter db_0p_m1_aa14_v2 by keeping all chain pairs belonging to surviving complex pairs (exact expandmultimer semantics!)
    key_of, name_of, _ = SM.panel_maps()
    chain_to_cplx = {}
    for idx_c, sid in enumerate(sids):
        for ch in cx[sid]["chains"]:
            chain_to_cplx[key_of[SM.fs_name(ch)]] = idx_c
    d1_aa14 = SM.read_db(WORK / "db_0p_m1_aa14_v2")
    g_ver = gates["0p_monopref_matched81pct_z"]
    filt_data = {}
    for qk, blob in d1_aa14.items():
        ci_q = chain_to_cplx[qk]
        kept = []
        for ln in blob.decode().splitlines():
            if not ln:
                continue
            tk = int(ln.split("\t", 1)[0])
            ci_t = chain_to_cplx[tk]
            if ci_q == ci_t or g_ver[ci_q, ci_t]:
                kept.append(ln + "\n")
        filt_data[qk] = "".join(kept).encode()
    db_filt = WORK / "db_0p_m1_aa14_monopref81_v2"
    SM.write_db(db_filt, filt_data, 5)
    rep_filt, t_sm = SM.run_scoremultimer(db_filt, WORK / "sm_A3_0p_monopref81_aa14_v2")
    mat_cpp = SM.M.load_matrix(rep_filt, sids)[2]
    mat_mask = mats["A3_0p_m1_aa14"].copy()
    mat_mask[~g_ver] = -np.inf
    np.fill_diagonal(mat_cpp, -np.inf)
    np.fill_diagonal(mat_mask, -np.inf)
    cpp_parity = bool(np.allclose(np.nan_to_num(mat_cpp, neginf=-9.0), np.nan_to_num(mat_mask, neginf=-9.0), atol=1e-6))
    assert cpp_parity, "C++ scoremultimer vs expandmultimer mask mismatch!"
    print(f"[monopref] C++ scoremultimer physical DB run ({t_sm:.2f}s) exact parity = {cpp_parity}", flush=True)

    gate_stats = {}
    for gname, gmat in gates.items():
        surv_cnt = int(gmat[off_mask].sum())
        gate_stats[gname] = {
            "surviving_complex_pairs": surv_cnt,
            "survival_frac": round(surv_cnt / float(off_mask.sum()), 4),
            "mean_shortlist_per_query": round(surv_cnt / float(n), 2),
        }
        for aa in ("00", "14"):
            M_g = mats[f"A3_0p_m1_aa{aa}"].copy()
            M_g[~gmat] = -np.inf
            mats[f"A3_{gname}_aa{aa}"] = M_g

    roc5, deltas = {}, {}
    for lm in ("set", "exact"):
        roc5[lm], deltas[lm] = {}, {}
        # Also compute empirical complex Fold FNR of each gate on all200!
        erel_all = rels[lm]["all200"][1]
        if lm == "set":
            for gname, gmat in gates.items():
                fnrs = []
                for q in range(n):
                    pe_q = erel_all[q][0]
                    pos_t = sorted(pe_q["fam"] | pe_q["sfam"] | pe_q["fold"])
                    if pos_t:
                        missed = sum(not gmat[q, t] for t in pos_t)
                        fnrs.append(missed / float(len(pos_t)))
                gate_stats[gname]["emp_complex_fold_fnr_set"] = round(float(np.mean(fnrs)), 4)

        for pn, p in panels.items():
            roc5[lm][pn] = {}
            pq = {}
            relM_p = rels[lm][pn][0]
            for k, Cm in mats.items():
                Sp = EQ.fin(Cm)[np.ix_(p["gal"], p["gal"])]
                m = SM.M.metrics_for(Sp, p["sids"], relM_p)
                pq[k] = m["roc5"][p["q"]]
                roc5[lm][pn][k] = [round(float(np.nanmean(pq[k][:, l])), 4) for l in range(3)]
            dr = np.random.default_rng(20261110).integers(0, len(p["q"]), (10000, len(p["q"])))
            deltas[lm][pn] = {
                f"{k} - A1_fsmm_default": EQ.boot(pq[k], pq["A1_fsmm_default"], dr)
                for k in mats if k != "A1_fsmm_default"
            }

    out = {
        "meta": {
            "description": "100% pure-0p two-stage multimer search: Tier-0 polymer_null monomer prefilter + expandmultimer + 0p 55D monomer alignment + Foldseek C++ scoremultimer",
            "csls": 0.0,
            "fsmm_surviving_complex_pairs": n_fsmm_surv,
            "total_offdiag_complex_pairs": int(off_mask.sum()),
            "fsmm_survival_frac": round(n_fsmm_surv / float(off_mask.sum()), 4),
            "cpp_scoremultimer_exact_parity": cpp_parity,
            "mono_cos_lambdas_scope_q1000": mono_lambdas,
            "mono_z_lambdas_scope_q1000": mono_z_lambdas,
            "seconds": round(time.monotonic() - t0, 2),
        },
        "gate_stats": gate_stats,
        "roc5": roc5,
        "deltas_vs_fsmm_default": deltas,
    }
    out_p = ROOT / "results" / "multimer_t365_0p_monopref_scoremultimer.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[monopref] Wrote {out_p} in {out['meta']['seconds']}s", flush=True)
    return out


def build_sva_lookup_tables():
    """Precompute lookup tables (like conformal-protein-retrieval/scripts/precompute_SVA_probs.py)
    mapping Stage-2 alignment scores -> [p_low, p_high] and p_va for Family, Superfamily, and Fold.
    """
    t0 = time.monotonic()
    out_dir = ROOT / "results" / "sva_lookup_tables_pn"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("scope_q1000", "0p_polymer_null_swrev3d_aa14",
         lambda es: VA.load_tsv(ROOT / "work_pn_stage2/scope_q1000/swrev3d_pn_matched_kq_aa14.tsv", es)),
        ("scope_q1000", "0p_polymer_null_swrev3d_aa00",
         lambda es: VA.load_tsv(ROOT / "work_pn_stage2/scope_q1000/swrev3d_pn_matched_kq_aa00.tsv", es)),
        ("scope_q1000", "0p_vc_clean55_lol_md1_aa14",
         lambda es: VA.load_npz_merged(ROOT / "lol/scope_q1000/lol_vc_clean55_md1_aa14_tier0_matched_kq/scores_merged.npz", es)),
        ("cath", "0p_polymer_null_swrev3d_aa14",
         lambda es: VA.load_tsv(ROOT / "work_pn_stage2/cath/swrev3d_pn_matched_kq_aa14.tsv", es)),
        ("cath", "0p_vc_clean55_lol_md1_aa14",
         lambda es: VA.load_npz_merged(ROOT / "lol/cath/lol_vc_clean55_md1_aa14_tier0_matched_kq/scores_merged.npz", es)),
    ]

    master = {
        "meta": {
            "reference": "Boger et al., Nature Communications 2025 (scripts/precompute_SVA_probs.py & util.py:473)",
            "usage": "np.interp(s, table['score'], table['fold_p'])",
            "hierarchy_monotonicity": "Enforced P(Family) <= P(Superfamily) <= P(Fold) on identical calibration set",
            "n_grid_bins": 384,
        },
        "tables": {},
    }

    md_lines = [
        "# Precomputed Simplified Venn–Abers (SVA) Score-to-Probability-Band Lookup Tables",
        "",
        "Precomputed once on calibration data (following `conformal-protein-retrieval/scripts/precompute_SVA_probs.py`),",
        "so query-time probability assignment requires **zero isotonic regression** (`O(log G)` linear interpolation, `< 0.005 ms/query`).",
        "",
    ]

    for bench, mname, loader in configs:
        es = P.make_evalset(bench)
        q_gi = np.array([es.di[q] for q in es.queries], dtype=np.int32)
        fam_arr = np.array([es.labels[i][0] for i in range(es.N)])
        sfam_arr = np.array([es.labels[i][1] for i in range(es.N)])
        fold_arr = np.array([es.labels[i][2] for i in range(es.N)])

        qr, tc, sc = loader(es)
        qi_pair = q_gi[qr]
        y_fam = (fam_arr[qi_pair] == fam_arr[tc]).astype(np.float64)
        y_sfam = (sfam_arr[qi_pair] == sfam_arr[tc]).astype(np.float64)
        y_fold = (fold_arr[qi_pair] == fold_arr[tc]).astype(np.float64)

        is_legacy_lol = ("lol" in mname.lower())
        if is_legacy_lol:
            # Legacy LoL-align arms use the archived 60k-sample subgrid + first-passing-knot summary (Table S4b)
            rng = np.random.default_rng(20261117)
            idx = np.arange(len(sc))
            if len(idx) > 60000:
                idx = rng.choice(idx, size=60000, replace=False)
            grid = np.unique(np.round(np.concatenate([
                np.quantile(sc[idx], np.linspace(0.0, 1.0, 180)),
                np.linspace(float(np.percentile(sc[idx], 50)), float(np.percentile(sc[idx], 99.9)), 96),
            ]), 4))
            lo_fam, hi_fam, p_fam = VA.venn_abers_scipy(sc[idx], y_fam[idx], grid, n_grid=256)
            lo_sf, hi_sf, p_sf = VA.venn_abers_scipy(sc[idx], y_sfam[idx], grid, n_grid=256)
            lo_fo, hi_fo, p_fo = VA.venn_abers_scipy(sc[idx], y_fold[idx], grid, n_grid=256)
        else:
            # Primary pure polymer-null arms: full calibration panel + 276-knot quantile grid (n_grid=384)
            qs = np.unique(np.concatenate([
                np.linspace(0.0, 0.90, 91),
                np.linspace(0.90, 0.99, 91),
                np.linspace(0.99, 1.0, 96),
            ]))
            grid = np.unique(np.quantile(sc, qs))
            lo_fam, hi_fam, p_fam = VA.venn_abers_scipy(sc, y_fam, grid, n_grid=384)
            lo_sf, hi_sf, p_sf = VA.venn_abers_scipy(sc, y_sfam, grid, n_grid=384)
            lo_fo, hi_fo, p_fo = VA.venn_abers_scipy(sc, y_fold, grid, n_grid=384)

        # Enforce cumulative hierarchy nesting Fam <= SFam <= Fold
        lo_sf = np.maximum(lo_sf, lo_fam)
        hi_sf = np.maximum(hi_sf, hi_fam)
        p_sf = np.maximum(p_sf, p_fam)
        lo_fo = np.maximum(lo_fo, lo_sf)
        hi_fo = np.maximum(hi_fo, hi_sf)
        p_fo = np.maximum(p_fo, p_sf)

        target_dir = (ROOT / "results" / "sva_lookup_tables") if is_legacy_lol else out_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        csv_p = target_dir / f"sva_lookup_{bench}_{mname}.csv"
        with open(csv_p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["score", "fam_p_low", "fam_p_high", "fam_p", "sfam_p_low", "sfam_p_high", "sfam_p", "fold_p_low", "fold_p_high", "fold_p"])
            for k in range(len(grid)):
                w.writerow([
                    f"{grid[k]:.4f}",
                    f"{lo_fam[k]:.5f}", f"{hi_fam[k]:.5f}", f"{p_fam[k]:.5f}",
                    f"{lo_sf[k]:.5f}", f"{hi_sf[k]:.5f}", f"{p_sf[k]:.5f}",
                    f"{lo_fo[k]:.5f}", f"{hi_fo[k]:.5f}", f"{p_fo[k]:.5f}",
                ])

        # Extract milestone thresholds from the serialized 4-decimal CSV (linear interpolation for primary arms,
        # first-passing knot for legacy LoL-align arms, matching Supplementary Table S4b)
        with open(csv_p) as f_in:
            csv_rows = list(csv.DictReader(f_in))
        xs_csv = np.asarray([float(r["score"]) for r in csv_rows], dtype=np.float64)
        level_names = ("S35", "Homology", "Topology") if bench.startswith("cath") else ("Family", "Superfamily", "Fold")
        milestones = {}
        for lname, pref in zip(level_names, ("fam", "sfam", "fold")):
            parr = np.asarray([float(r[f"{pref}_p"]) for r in csv_rows], dtype=np.float64)
            loarr = np.asarray([float(r[f"{pref}_p_low"]) for r in csv_rows], dtype=np.float64)
            hiarr = np.asarray([float(r[f"{pref}_p_high"]) for r in csv_rows], dtype=np.float64)
            ms = {}
            for target_p in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
                if parr[-1] < target_p:
                    continue
                j = int(np.flatnonzero(parr >= target_p)[0])
                if is_legacy_lol or j == 0:
                    x_star = float(xs_csv[j])
                else:
                    y0, y1, x0, x1 = parr[j - 1], parr[j], xs_csv[j - 1], xs_csv[j]
                    x_star = float(x1) if y1 <= y0 else float(x0 + (target_p - y0) / (y1 - y0) * (x1 - x0))
                ms[f"p>={target_p:.2f}"] = {
                    "min_score": round(x_star, 3),
                    "band": [round(float(np.interp(x_star, xs_csv, loarr)), 4),
                             round(float(np.interp(x_star, xs_csv, hiarr)), 4)],
                    "p_va": round(float(np.interp(x_star, xs_csv, parr)), 4),
                }
            milestones[lname] = ms

        key = f"{bench}__{mname}"
        master["tables"][key] = {
            "csv": str(csv_p),
            "hierarchy": list(level_names),
            "n_knots": int(len(grid)),
            "score_min": float(grid[0]),
            "score_max": float(grid[-1]),
            "milestones": milestones,
        }

        md_lines.append(f"## `{bench}`: `{mname}` (`{csv_p.name}`, `{len(grid)}` knots)")
        md_lines.append("")
        md_lines.append(
            f"| Target Confidence | `{level_names[0]}` Score (`[p_lo, p_hi]`) | "
            f"`{level_names[1]}` Score (`[p_lo, p_hi]`) | `{level_names[2]}` Score (`[p_lo, p_hi]`) |"
        )
        md_lines.append("| :--- | :---: | :---: | :---: |")
        for tp in ("p>=0.10", "p>=0.25", "p>=0.50", "p>=0.75", "p>=0.90", "p>=0.95"):
            cells = []
            for lv in level_names:
                m = milestones[lv].get(tp)
                if m:
                    cells.append(f"`>= {m['min_score']}` (`[{m['band'][0]:.3f}, {m['band'][1]:.3f}]`)")
                else:
                    cells.append("`n/a`")
            md_lines.append(f"| **`{tp}`** | {cells[0]} | {cells[1]} | {cells[2]} |")
        md_lines.append("")

    master["seconds"] = round(time.monotonic() - t0, 2)
    (out_dir / "sva_lookup_summary.json").write_text(json.dumps(master, indent=2))
    (ROOT / "VENN_ABERS_LOOKUP_TABLE.md").write_text("\n".join(md_lines))
    print(f"[sva_lookup] Wrote {len(configs)} CSV lookup tables + VENN_ABERS_LOOKUP_TABLE.md in {master['seconds']}s", flush=True)


if __name__ == "__main__":
    run_monopref_scoremultimer()
    build_sva_lookup_tables()
