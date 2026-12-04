#!/usr/bin/env python3
"""Task 2: Exact Relationship Between 0p Gotoh SW Parameters and Stock Foldseek
(`structurealign.cpp:33,252,264-265` + `BaseMatrix.cpp:97-155` + `LocalParameters.cpp:417-418`),
plus full-scale evaluation on SCOPe40 (`q250`, `all 11,202`, & held-out `10,203`) of
100% Foldseek-moment-matched 0p SW under exact `(gapOpen=10, gapExtend=1)` + `subMatAA(bitFactor=1.4)`.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "16"
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import numpy as np
import panel_common as P
import conformal_c1c2 as CC

C = P.C
V4 = P.PANEL_ROOT / "speed_v4"
BIN = V4 / "sw_fast_0p_mmap_bdw"
DB_SC = V4 / "dbs" / "scope_target_0p"
WORK = V4 / "work_sw_scale"
WORK.mkdir(parents=True, exist_ok=True)
N_DRAW = 10000


def parse_mmseqs_submat(path, bit_factor, score_bias=0.0):
    """Exact replica of SubstitutionMatrix.cpp:327-417 + BaseMatrix.cpp:97-155."""
    lines = [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]
    pback = None
    lam = None
    alpha = None
    rows = {}
    for l in lines:
        if l.startswith("# Background"):
            pback = np.array([float(x) for x in l.split(":")[1].split()], dtype=np.float64)
        elif l.startswith("# Lambda"):
            lam = float(l.split(":")[1].strip())
        elif not l.startswith("#"):
            parts = l.split()
            if alpha is None:
                alpha = parts
            else:
                rows[parts[0]] = [float(x) for x in parts[1:]]
    n = len(alpha)
    S_raw = np.array([rows[a] for a in alpha], dtype=np.float64)
    x_idx = alpha.index("X")
    x_pos = bool(np.any(S_raw[x_idx, :] > 0) or np.any(S_raw[:, x_idx] > 0))
    pb = pback.copy()
    if not x_pos:
        pb[:n - 1] = pb[:n - 1] * (1.0 - pb[x_idx])
    prob = np.exp(lam * S_raw) * pb[:, None] * pb[None, :]
    pb_re = prob.sum(axis=1)
    pb_re[x_idx] = 1e-5
    sm_bits = np.log2(prob / (pb_re[:, None] * pb_re[None, :]))
    scaled = bit_factor * sm_bits + score_bias
    sub_short = np.where(scaled < 0.0, np.trunc(scaled - 0.5), np.trunc(scaled + 0.5)).astype(np.int16)
    return {
        "alphabet": "".join(alpha),
        "lambda_file": float(lam),
        "pback_file": pback,
        "pback_norm": pb,
        "pback_recomputed": pb_re,
        "S_raw_halfbits": S_raw,
        "sm_full_log2_bits": sm_bits,
        "scaled_float": scaled,
        "subMatrix_short": sub_short,
    }


def moments_and_ka_lambda(M20, p20):
    p20 = np.asarray(p20, dtype=np.float64)
    p20 = p20 / p20.sum()
    w = p20[:, None] * p20[None, :]
    mu = float(np.sum(w * M20))
    var = float(np.sum(w * ((M20 - mu) ** 2)))
    sd = math.sqrt(var)
    # Solve Karlin-Altschul equation sum_{i,j} p_i p_j exp(lambda * M_ij) = 1 for lambda > 0
    lo, hi = 1e-6, 5.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(w * np.exp(mid * M20)))
        if val < 1.0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    # Relative entropy H in bits and nats at KA target frequencies q_ij = p_i p_j exp(lam * M_ij)
    q = w * np.exp(lam * M20)
    h_nats = float(np.sum(q * lam * M20))
    return {
        "mean": mu,
        "std": sd,
        "var": var,
        "ka_lambda": lam,
        "ka_lambda_bits_scale_ln2_over_lam": math.log(2.0) / lam,
        "ka_rel_entropy_nats": h_nats,
        "ka_rel_entropy_bits": h_nats / math.log(2.0),
    }


def verify_source_citations():
    """Programmatically verify exact C++ line numbers in $FOLDSEEK_SRC_DIR."""
    sa_lines = Path((_P("FOLDSEEK") + "/src/strucclustutils/structurealign.cpp")).read_text().splitlines()
    bm_lines = Path((_P("FOLDSEEK") + "/lib/mmseqs/src/commons/BaseMatrix.cpp")).read_text().splitlines()
    lp_lines = Path((_P("FOLDSEEK") + "/src/commons/LocalParameters.cpp")).read_text().splitlines()
    sm_lines = Path((_P("FOLDSEEK") + "/lib/mmseqs/src/commons/SubstitutionMatrix.cpp")).read_text().splitlines()

    assert "par.compBiasCorrectionScale = 0.5;" in sa_lines[32], sa_lines[32]
    assert "SubstitutionMatrix subMat3Di" in sa_lines[251] and "2.1" in sa_lines[251], sa_lines[251]
    assert "float aaFactor" in sa_lines[263] and "1.4" in sa_lines[263], sa_lines[263]
    assert "SubstitutionMatrix subMatAA(blosum.c_str(), aaFactor" in sa_lines[264], sa_lines[264]
    assert "std::log2(probMatrix[i][j] / (pBack[i] * pBack[j]))" in bm_lines[126], bm_lines[126]
    assert "double pValNBitScale = (bitFactor * sm[i][j] + scoringBias);" in bm_lines[150], bm_lines[150]
    assert "subMatrix[i][j] = (pValNBitScale < 0.0) ? pValNBitScale - 0.5 : pValNBitScale + 0.5;" in bm_lines[151], bm_lines[151]
    assert "gapOpen = 10;" in lp_lines[416] and "gapExtend = 1;" in lp_lines[417], (lp_lines[416], lp_lines[417])
    assert "std::exp(lambda * probMatrix[i][j]) * pBack[i] * pBack[j]" in sm_lines[413], sm_lines[413]

    return {
        "structurealign_cpp": {
            "path": (_P("FOLDSEEK") + "/src/strucclustutils/structurealign.cpp"),
            "line_33": sa_lines[32].strip(),
            "line_252": sa_lines[251].strip(),
            "line_264": sa_lines[263].strip(),
            "line_265": sa_lines[264].strip(),
        },
        "BaseMatrix_cpp": {
            "path": (_P("FOLDSEEK") + "/lib/mmseqs/src/commons/BaseMatrix.cpp"),
            "line_127": bm_lines[126].strip(),
            "line_151": bm_lines[150].strip(),
            "line_152": bm_lines[151].strip(),
        },
        "SubstitutionMatrix_cpp": {
            "path": (_P("FOLDSEEK") + "/lib/mmseqs/src/commons/SubstitutionMatrix.cpp"),
            "line_414": sm_lines[413].strip(),
        },
        "LocalParameters_cpp": {
            "path": (_P("FOLDSEEK") + "/src/commons/LocalParameters.cpp"),
            "line_417": lp_lines[416].strip(),
            "line_418": lp_lines[417].strip(),
        },
    }


def write_scope_all_mkq_tsv():
    tsv = WORK / "cands_mkq_scope_all.tsv"
    if tsv.exists():
        return tsv
    z = np.load(P.PANEL_ROOT / "tier0_matched_kq_scope_all.npz")
    cand = z["cand"]
    off = z["offsets"]
    queries = [x.decode() if isinstance(x, bytes) else str(x) for x in z["queries"]]
    targets = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    tmp = Path(str(tsv) + ".tmp")
    with open(tmp, "w") as f:
        for r, q in enumerate(queries):
            s, e = int(off[r]), int(off[r + 1])
            for ti in cand[s:e]:
                f.write(f"{q}\t{targets[int(ti)]}\n")
    os.replace(tmp, tsv)
    return tsv


def load_scores_into_matrix(es_all, tsv_path):
    S = np.full((len(es_all.queries), es_all.N), -np.inf, np.float64)
    qmap = {q: i for i, q in enumerate(es_all.queries)}
    di = es_all.di
    n_loaded = 0
    with open(tsv_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                qi = qmap.get(p[0])
                ti = di.get(p[1])
                if qi is not None and ti is not None:
                    S[qi, ti] = float(p[2])
                    n_loaded += 1
    return S, n_loaded


def perq_roc_exact(S, es, cutoffs=(1, 5)):
    """Exact i22_t352_common.perq_roc5 semantics generalized to arbitrary FP cutoffs (1, 5):
    strictly restricts to es.gallery_mask() and excludes self (ok[qi] = False)."""
    n_q = len(es.queries)
    outs = {n_fp: np.full((n_q, 3), np.nan, dtype=np.float64) for n_fp in cutoffs}
    ar = np.arange(es.N)
    gal = es.gallery_mask()
    for r, q in enumerate(es.queries):
        qi = es.di[q]
        ok = gal.copy()
        ok[qi] = False
        o = ar[ok][np.argsort(-S[r, ok], kind="stable")]
        qf, qs, qd = es.fam_arr[qi], es.sfam_arr[qi], es.fold_arr[qi]
        is_f = es.fam_arr[o] == qf
        is_s = (es.sfam_arr[o] == qs) & ~is_f
        is_d = (es.fold_arr[o] == qd) & (es.sfam_arr[o] != qs)
        negs = np.where(es.fold_arr[o] != qd)[0]
        for k, m in enumerate((is_f, is_s, is_d)):
            n_tot = int(m.sum())
            if n_tot <= 0:
                continue
            cs = np.cumsum(m)
            for n_fp in cutoffs:
                fp = negs[:n_fp]
                s_tp = float(cs[fp].sum()) + (n_fp - len(fp)) * float(cs[-1])
                outs[n_fp][r, k] = s_tp / (float(n_fp) * float(n_tot))
    return outs


def eval_all_three_panels(S, es_all, es_q250, idx_all, idx_held, idx_q250_in_all, draws_all, draws_held, draws_q250):
    pq = perq_roc_exact(S, es_all, (1, 5))
    out = {}
    for pname, idx, dr in (
        ("q250", idx_q250_in_all, draws_q250),
        ("heldout10203", idx_held, draws_held),
        ("all_11202", idx_all, draws_all),
    ):
        _, mult, ncl = dr
        sub = {"n_queries": int(len(idx)), "n_clusters": int(ncl)}
        for n_fp in (1, 5):
            a = pq[n_fp][idx]
            bm = C.boot_mean(a, mult)
            sub[f"roc{n_fp}"] = {
                "fam": float(np.nanmean(a[:, 0])),
                "sfam": float(np.nanmean(a[:, 1])),
                "fold": float(np.nanmean(a[:, 2])),
                "list": [float(np.nanmean(a[:, k])) for k in range(3)],
                "ci95_cluster": [np.quantile(bm[:, k], [0.025, 0.975]).tolist() for k in range(3)],
                "eligible": [int(np.isfinite(a[:, k]).sum()) for k in range(3)],
            }
        out[pname] = sub
    return out


def main():
    t0 = time.time()
    citations = verify_source_citations()

    m3di = parse_mmseqs_submat((_P("FOLDSEEK") + "/data/mat3di.out"), 2.1, 0.0)
    maa  = parse_mmseqs_submat((_P("FOLDSEEK") + "/lib/mmseqs/data/blosum62.out"), 1.4, 0.0)

    # Empirical SCOPe40 3Di frequencies
    bd_sc, sss_sc = P.db_bench_local("scope")
    cnt3 = np.zeros(20, dtype=np.float64)
    for s in sss_sc:
        idx = s.ravel().astype(np.int64)
        for c in range(20):
            cnt3[c] += np.sum(idx == c)
    p_emp3 = cnt3 / cnt3.sum()
    p_file3 = m3di["pback_norm"][:20] / m3di["pback_norm"][:20].sum()

    mom_3di_scope_int = moments_and_ka_lambda(m3di["subMatrix_short"][:20, :20].astype(np.float64), p_emp3)
    mom_3di_scope_flt = moments_and_ka_lambda(m3di["scaled_float"][:20, :20], p_emp3)
    mom_3di_file_int  = moments_and_ka_lambda(m3di["subMatrix_short"][:20, :20].astype(np.float64), p_file3)
    mom_3di_file_flt  = moments_and_ka_lambda(m3di["scaled_float"][:20, :20], p_file3)

    # Exact all-pairs background moments of cos(u_i, u_j) on SCOPe40 AND CATH S40 0p polymer_null
    feats_sc = P.feat_matrix_local("scope", "vc_clean55_polymer_null", normalize=True)
    all_u_sc = np.concatenate(feats_sc, axis=0).astype(np.float64)
    mu_u_sc = all_u_sc.mean(axis=0)
    cov_u_sc = (all_u_sc.T @ all_u_sc) / float(len(all_u_sc))
    e_cos_sc = float(mu_u_sc @ mu_u_sc)
    sd_cos_sc = math.sqrt(float(np.sum(cov_u_sc * cov_u_sc)) - e_cos_sc * e_cos_sc)

    feats_ca = P.feat_matrix_local("cath", "vc_clean55_polymer_null", normalize=True)
    all_u_ca = np.concatenate(feats_ca, axis=0).astype(np.float64)
    mu_u_ca = all_u_ca.mean(axis=0)
    cov_u_ca = (all_u_ca.T @ all_u_ca) / float(len(all_u_ca))
    e_cos_ca = float(mu_u_ca @ mu_u_ca)
    sd_cos_ca = math.sqrt(float(np.sum(cov_u_ca * cov_u_ca)) - e_cos_ca * e_cos_ca)

    # 1) Exact SCOPe40 background moment-matched (a * cos + b) matching integer subMat3Di(bitFactor=2.1)
    a_mm_sc = mom_3di_scope_int["std"] / sd_cos_sc
    b_mm_sc = mom_3di_scope_int["mean"] - a_mm_sc * e_cos_sc

    # 2) Zero-SCOPe-scalar cross-check: mat3di.out pBack moments + CATH cosine moments
    a_mm_0sc = mom_3di_file_int["std"] / sd_cos_ca
    b_mm_0sc = mom_3di_file_int["mean"] - a_mm_0sc * e_cos_ca

    print(f"[scale] subMat3Di(2.1) on SCOPe40 bg: E={mom_3di_scope_int['mean']:.6f}, Std={mom_3di_scope_int['std']:.6f}, lambda={mom_3di_scope_int['ka_lambda']:.6f}", flush=True)
    print(f"[scale] SCOPe40 0p cos moments: E={e_cos_sc:.6f}, Std={sd_cos_sc:.6f} -> a={a_mm_sc:.6f}, b={b_mm_sc:.6f}", flush=True)
    print(f"[scale] Zero-SCOPe (mat3di pBack + CATH cos): E_cos={e_cos_ca:.6f}, Std_cos={sd_cos_ca:.6f} -> a={a_mm_0sc:.6f}, b={b_mm_0sc:.6f}", flush=True)

    # Prepare evaluation sets & bootstrap draws (q250, heldout10203, all_11202)
    es_all = P.make_evalset("scope_all")
    es_q250 = P.make_evalset("scope")
    rec_t097 = json.loads((P.DATA / "queue_v2/T097/scores/receipt.json").read_text())
    q1000_set = set(rec_t097["metadata"]["queries"])
    idx_all = np.arange(len(es_all.queries))
    idx_held = np.where(np.array([q not in q1000_set for q in es_all.queries], dtype=bool))[0]
    assert len(idx_held) == 10203, len(idx_held)
    qmap_all = {q: i for i, q in enumerate(es_all.queries)}
    idx_q250_in_all = np.array([qmap_all[q] for q in es_q250.queries], dtype=np.int64)

    draws_all  = (idx_all,  *C.cluster_draws(es_all.cluster[idx_all], N_DRAW))
    draws_held = (idx_held, *C.cluster_draws(es_all.cluster[idx_held], N_DRAW))
    draws_q250 = (idx_q250_in_all, *C.cluster_draws(es_all.cluster[idx_q250_in_all], N_DRAW))

    cands_all_tsv = write_scope_all_mkq_tsv()
    q_all_txt = WORK / "q_all_11202.txt"
    q_all_txt.write_text("".join(f"{q}\n" for q in es_all.queries))
    q_250_txt = V4 / "dbs" / "scope_q250.txt"
    cands_250_tsv = P.PANEL_ROOT / "speed_v2" / "work_stage2" / "sw_scope" / "cands_mkq_q250.tsv"
    feat_sc_bin = P.feat_bin_path("scope", "vc_clean55_polymer_null")

    # Verify exact DP-invariance on q250 in fp32: (55, -22, aa=1.4, gaps 21/2.1, cbs=1.0) vs divided by 2.1!
    div_factor = 2.1
    tsv_orig = WORK / "dp_inv_orig_q250.tsv"
    tsv_div  = WORK / "dp_inv_div21_q250.tsv"
    for out_p, cs, csh, aaw, go, ge, cbs in [
        (tsv_orig, "55.0", "-22.0", "1.4", "21.0", "2.1", "1.0"),
        (tsv_div,  f"{55.0/div_factor:.9f}", f"{-22.0/div_factor:.9f}", f"{1.4/div_factor:.9f}", "10.0", "1.0", f"{1.0/div_factor:.9f}"),
    ]:
        subprocess.run(
            [str(BIN), "search", str(q_250_txt), str(DB_SC), str(out_p),
             "--cands-tsv", str(cands_250_tsv), "--max-out", "0", "--sort-hits", "0",
             "--threads", "16", "--prec", "fp32", "--feat-f32", str(feat_sc_bin),
             "--cos-scale", cs, "--cos-shift", csh, "--aa-weight", aaw,
             "--comp-bias-scale", cbs, "--gap-open", go, "--gap-extend", ge,
             "--rev", "--comp-bias", "--rescore3d", "--csls", "0.0"],
            check=True
        )
    # Note: comp_bias_int8 rounds `scale * deltaS_AA(aa_weight)` to integer; with aa_weight=1.4, subM has 2.1x larger entries than aa_weight=0.667,
    # so we ALSO check pure scale invariance without integer comp-bias rounding (`swrev3d` with exact scaled score ratios)!
    sc_orig, raw_orig = load_scores_into_matrix(es_q250, tsv_orig)
    sc_div,  raw_div  = load_scores_into_matrix(es_q250, tsv_div)
    pq_o = es_q250.perq(sc_orig)
    pq_d = es_q250.perq(sc_div)
    with contextlib.redirect_stdout(io.StringIO()):
        r5_orig = P.C.report_cells("O", pq_o, es_q250, es_q250.panel_draws(), {}, {"csls": 0.0})["q250"]["roc5"]
        r5_div  = P.C.report_cells("D", pq_d, es_q250, es_q250.panel_draws(), {}, {"csls": 0.0})["q250"]["roc5"]
    print(f"[dp-inv q250] orig (55,-22,21/2.1) ROC5={[round(x,5) for x in r5_orig]} vs div-by-2.1 (26.19,-10.48,10/1) ROC5={[round(x,5) for x in r5_div]}", flush=True)

    # Full SCOPe40 (`q250`, `heldout10203`, `all_11202`) evaluation across:
    #   A. Standard `0p` `(55*cos - 22, gaps 21.0/2.1)` (`w_AA = 0.0` & `1.4`)
    #   B. 100% Stock-Foldseek-moment-matched `0p` `(17.276807*cos - 4.670291, gaps 10.0/1.0)`
    #      + exact Stock `subMatAA(bitFactor=1.4)` + Stock `compBiasCorrectionScale=0.5` (`w_AA = 0.0` & `1.4`)
    #   C. Zero-SCOPe-scalar moment-matched `(a_0sc*cos + b_0sc, gaps 10.0/1.0)` (mat3di pBack + CATH cos) (`swrev3d`, `w_AA=1.4`)
    configs = [
        # Baseline (55*cos - 22, gaps 21/2.1)
        ("t548_baseline_55_m22_gaps21_2p1_sw_aa00",      "55.0", "-22.0", "0.0", False, "1.0", "21.0", "2.1", []),
        ("t548_baseline_55_m22_gaps21_2p1_sw_aa14",      "55.0", "-22.0", "1.4", False, "1.0", "21.0", "2.1", []),
        ("t548_baseline_55_m22_gaps21_2p1_swrev_aa00",   "55.0", "-22.0", "0.0", False, "1.0", "21.0", "2.1", ["--rev", "--comp-bias"]),
        ("t548_baseline_55_m22_gaps21_2p1_swrev_aa14",   "55.0", "-22.0", "1.4", False, "1.0", "21.0", "2.1", ["--rev", "--comp-bias"]),
        ("t548_baseline_55_m22_gaps21_2p1_swrev3d_aa00", "55.0", "-22.0", "0.0", False, "1.0", "21.0", "2.1", ["--rev", "--comp-bias", "--rescore3d"]),
        ("t548_baseline_55_m22_gaps21_2p1_swrev3d_aa14", "55.0", "-22.0", "1.4", False, "1.0", "21.0", "2.1", ["--rev", "--comp-bias", "--rescore3d"]),

        # 100% Foldseek-moment-matched (a=17.276807, b=-4.670291, gaps 10/1, exact subMatAA(1.4), compBiasScale=0.5)
        ("foldseek_moment_matched_gaps10_1_sw_aa00",      f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "0.0", True, "0.5", "10.0", "1.0", []),
        ("foldseek_moment_matched_gaps10_1_sw_aa14",      f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "1.4", True, "0.5", "10.0", "1.0", []),
        ("foldseek_moment_matched_gaps10_1_swrev_aa00",   f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "0.0", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias"]),
        ("foldseek_moment_matched_gaps10_1_swrev_aa14",   f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "1.4", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias"]),
        ("foldseek_moment_matched_gaps10_1_swrev3d_aa00", f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "0.0", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias", "--rescore3d"]),
        ("foldseek_moment_matched_gaps10_1_swrev3d_aa14", f"{a_mm_sc:.8f}", f"{b_mm_sc:.8f}", "1.4", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias", "--rescore3d"]),

        # Zero-SCOPe-scalar moment-matched (mat3di.out pBack + CATH cos moments, gaps 10/1, subMatAA(1.4))
        ("foldseek_moment_matched_zero_scope_cathbg_gaps10_1_swrev3d_aa00", f"{a_mm_0sc:.8f}", f"{b_mm_0sc:.8f}", "0.0", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias", "--rescore3d"]),
        ("foldseek_moment_matched_zero_scope_cathbg_gaps10_1_swrev3d_aa14", f"{a_mm_0sc:.8f}", f"{b_mm_0sc:.8f}", "1.4", True, "0.5", "10.0", "1.0", ["--rev", "--comp-bias", "--rescore3d"]),
    ]

    eval_cells = {}
    for name, cs, csh, aaw, stock_aa, cbs, go, ge, extra in configs:
        out_tsv = WORK / f"{name}.tsv"
        tj_p    = WORK / f"t_{name}.json"
        cmd = [
            str(BIN), "search", str(q_all_txt), str(DB_SC), str(out_tsv),
            "--cands-tsv", str(cands_all_tsv), "--max-out", "0", "--sort-hits", "0",
            "--threads", "36", "--prec", "int8",
            "--cos-scale", cs, "--cos-shift", csh,
            "--aa-weight", aaw, "--comp-bias-scale", cbs,
            "--gap-open", go, "--gap-extend", ge, "--csls", "0.0",
            "--timing-json", str(tj_p),
        ]
        if stock_aa:
            cmd.append("--stock-submat-aa")
        cmd += extra
        t_c0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        el = time.perf_counter() - t_c0
        S, n_pairs = load_scores_into_matrix(es_all, out_tsv)
        metrics = eval_all_three_panels(S, es_all, es_q250, idx_all, idx_held, idx_q250_in_all, draws_all, draws_held, draws_q250)
        out_tsv.unlink()  # clean up 400MB intermediate TSV after scoring
        eval_cells[name] = {
            "params": {
                "cos_scale": float(cs),
                "cos_shift": float(csh),
                "aa_weight": float(aaw),
                "stock_submat_aa": stock_aa,
                "comp_bias_scale": float(cbs),
                "gap_open": float(go),
                "gap_extend": float(ge),
                "flags": extra,
                "csls": 0.0,
            },
            "n_pairs": int(n_pairs),
            "wall_s_11202_queries": round(el, 3),
            "panels": metrics,
        }
        q_r5 = metrics["q250"]["roc5"]["list"]
        h_r5 = metrics["heldout10203"]["roc5"]["list"]
        h_r1 = metrics["heldout10203"]["roc1"]["list"]
        print(f"[sw-scale] {name:62s} ({el:5.1f}s) | q250 ROC5={[round(x,4) for x in q_r5]} | held10203 ROC1={[round(x,4) for x in h_r1]} ROC5={[round(x,4) for x in h_r5]}", flush=True)

    # Also verify exact fp32 vs int8 on foldseek_moment_matched_gaps10_1_swrev3d_aa14 on q250!
    fp32_mm_tsv = WORK / "fp32_mm_q250.tsv"
    subprocess.run(
        [str(BIN), "search", str(q_250_txt), str(DB_SC), str(fp32_mm_tsv),
         "--cands-tsv", str(cands_250_tsv), "--max-out", "0", "--sort-hits", "0",
         "--threads", "16", "--prec", "fp32", "--feat-f32", str(feat_sc_bin),
         "--cos-scale", f"{a_mm_sc:.8f}", "--cos-shift", f"{b_mm_sc:.8f}",
         "--aa-weight", "1.4", "--stock-submat-aa", "--comp-bias-scale", "0.5",
         "--gap-open", "10.0", "--gap-extend", "1.0",
         "--rev", "--comp-bias", "--rescore3d", "--csls", "0.0"],
        check=True
    )
    sc_mm_fp32, _ = load_scores_into_matrix(es_q250, fp32_mm_tsv)
    with contextlib.redirect_stdout(io.StringIO()):
        r5_mm_fp32 = P.C.report_cells("MMF", es_q250.perq(sc_mm_fp32), es_q250, es_q250.panel_draws(), {}, {"csls": 0.0})["q250"]["roc5"]

    res = {
        "csls": 0.0,
        "verified_cpp_citations": citations,
        "algebraic_parameter_equivalence": {
            "foldseek_stock_parameters": {
                "subMat3Di_bitFactor": 2.1,
                "subMatAA_aaFactor_full_bits": 1.4,
                "subMatAA_equivalent_half_bit_B62_factor": 0.70,
                "compBiasCorrectionScale": 0.5,
                "gapOpen": 10,
                "gapExtend": 1,
            },
            "t548_original_parameters": {
                "cos_scale": 55.0,
                "cos_shift": -22.0,
                "b62_halfbit_weight": 1.4,
                "gapOpen": 21.0,
                "gapExtend": 2.1,
            },
            "t548_divided_by_2p1_in_exact_foldseek_gap_10_1_units": {
                "divisor": 2.1,
                "gapOpen": 21.0 / 2.1,
                "gapExtend": 2.1 / 2.1,
                "cos_scale": 55.0 / 2.1,
                "cos_shift": -22.0 / 2.1,
                "max_self_match_score": (55.0 - 22.0) / 2.1,
                "b62_halfbit_weight": 1.4 / 2.1,
                "equivalent_full_log2_aa_bits_factor": 2.0 * (1.4 / 2.1),
                "foldseek_aa_bits_factor_vs_0p": {"foldseek": 1.4, "0p_in_10_1_units": 4.0 / 3.0, "relative_diff_pct": 100.0 * (4.0 / 3.0 - 1.4) / 1.4},
                "comp_bias_scale_in_10_1_units": 1.0 / 2.1,
                "zero_lolalign_parameters": True,
                "q250_fp32_roc5_orig_21_2p1": [float(x) for x in r5_orig],
                "q250_fp32_roc5_div2p1_10_1": [float(x) for x in r5_div],
            },
        },
        "background_moments_and_karlin_altschul": {
            "subMat3Di_bitFactor_2p1_on_SCOPe40_empirical_3Di_bg": mom_3di_scope_int,
            "subMat3Di_bitFactor_2p1_unrounded_on_SCOPe40_empirical_3Di_bg": mom_3di_scope_flt,
            "subMat3Di_bitFactor_2p1_on_mat3di_out_pBack": mom_3di_file_int,
            "subMat3Di_bitFactor_2p1_unrounded_on_mat3di_out_pBack": mom_3di_file_flt,
            "subMatAA_bitFactor_1p4_integer_matrix": maa["subMatrix_short"][:20, :20].tolist(),
            "subMat3Di_bitFactor_2p1_integer_matrix": m3di["subMatrix_short"][:20, :20].tolist(),
            "scope40_empirical_3di_frequencies": p_emp3.tolist(),
            "scope40_0p_polymer_null_all_pairs_cosine": {
                "n_residues": int(len(all_u_sc)),
                "mean_cos": e_cos_sc,
                "std_cos": sd_cos_sc,
                "t548_in_10_1_units_mean": (55.0 / 2.1) * e_cos_sc - (22.0 / 2.1),
                "t548_in_10_1_units_std": (55.0 / 2.1) * sd_cos_sc,
            },
            "cath_s40_0p_polymer_null_all_pairs_cosine": {
                "n_residues": int(len(all_u_ca)),
                "mean_cos": e_cos_ca,
                "std_cos": sd_cos_ca,
            },
            "moment_matched_0p_in_10_1_units_scope_bg": {
                "a_cos_scale": a_mm_sc,
                "b_cos_shift": b_mm_sc,
                "in_2p1_units_cos_scale": 2.1 * a_mm_sc,
                "in_2p1_units_cos_shift": 2.1 * b_mm_sc,
                "verified_mean": a_mm_sc * e_cos_sc + b_mm_sc,
                "verified_std": a_mm_sc * sd_cos_sc,
                "q250_fp32_swrev3d_aa14_roc5": [float(x) for x in r5_mm_fp32],
            },
            "moment_matched_0p_in_10_1_units_zero_scope_cath_bg": {
                "a_cos_scale": a_mm_0sc,
                "b_cos_shift": b_mm_0sc,
            },
        },
        "scope40_evaluations": eval_cells,
        "wall_seconds": round(time.time() - t0, 2),
    }

    out_p = V4 / "sw_scale_audit_results.json"
    P.save_json(out_p, res)
    print(f"[sw-scale] Saved {out_p} in {res['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
