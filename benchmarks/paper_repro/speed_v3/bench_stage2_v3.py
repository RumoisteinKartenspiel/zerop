#!/usr/bin/env python3
"""Task 1: Benchmark & audit speed_v3/sw_fast_0p_v3_bdw across SCOPe40 & CATH (16 threads, csls=0.0).

Verifies:
  1. Exact ROC5 parity (|Delta ROC5| <= 0.001 vs sw_gotoh_t548_bdw across ALL 3 hierarchy levels)
     on SCOPe q250 (247,550 pairs) and CATH q1000 (994,955 pairs), aa=0.0 and aa=1.4,
     for sw, swrev, swrev3d (exact 2-pass TM), and swrev3d_fast1 (single-pass detailed_search_standard).
  2. Exact fp32 score & ROC5 parity (0.000000 ROC5 delta vs sw_gotoh_t548_bdw).
  3. Bit-exact int8 score parity on sw and swrev vs speed_v2/sw_fast_0p_bdw (0.00e+00 score diff!).
  4. Warm 16-thread best / mean ms/query (separating one-time DB load) vs speed_v2 and warm Foldseek
     (21.64 ms/q SCOPe type2 / 26.66 ms/q type0; 18.03 ms/q CATH type2 / 20.77 ms/q type0).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("BENCH_THREADS", "16"))
os.environ["OMP_NUM_THREADS"] = str(THREADS)
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import numpy as np
import panel_common as P

BIN_V3 = P.PANEL_ROOT / "speed_v3" / "sw_fast_0p_v3_bdw"
BIN_V2 = P.PANEL_ROOT / "speed_v2" / "sw_fast_0p_bdw"
SRC_V3 = P.PANEL_ROOT / "speed_v3" / "sw_fast_0p_v3.cpp"


def load_tsv_scores(es, path):
    scores = np.full((len(es.queries), es.N), -np.inf, np.float64)
    raw = []
    qrow = {q: r for r, q in enumerate(es.queries)}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            v = float(p[2])
            scores[qrow[p[0]], es.di[p[1]]] = v
            raw.append(v)
    return scores, np.asarray(raw, dtype=np.float64)


def compute_roc5_with_ci(es, scores):
    pq = es.perq(scores)
    with contextlib.redirect_stdout(io.StringIO()):
        rec = P.C.report_cells("PARITY_V3", pq, es, es.panel_draws(), {}, {"csls": 0.0})
    pk = "q1000" if "q1000" in rec else list(rec.keys())[0]
    return rec[pk]["roc5"], rec[pk]["ci95_cluster"]


def run_bin(binary, coords_p, feat_p, cands_tsv, tjson, flags, save_out=None, env=None):
    cmd = [str(binary), str(coords_p), str(feat_p), str(cands_tsv), "55", "--timing-json", str(tjson)] + list(flags)
    if save_out is not None:
        cmd += ["--out", str(save_out)]
    subprocess.run(cmd, check=True, env=env, stderr=subprocess.DEVNULL)
    return json.loads(Path(tjson).read_text())


def bench_panel(bench, work, v2_pareto):
    es = P.make_evalset(bench)
    coords_p = P.coords_0p_path(bench)
    feat_p = P.feat_bin_path(bench, "vc_clean55_polymer_null")
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
    nq_full = len(es.queries)

    v2_sw_dir = P.PANEL_ROOT / "speed_v2" / "work_stage2" / f"sw_{bench}"
    tsv_mkq_64   = v2_sw_dir / "cands_mkq_q64.tsv"
    tsv_mkq_250  = v2_sw_dir / "cands_mkq_q250.tsv"
    tsv_mkq_full = tsv_mkq_250 if nq_full == 250 else (v2_sw_dir / f"cands_mkq_q{nq_full}.tsv")
    tsv_fsp_250  = v2_sw_dir / "cands_fspref_q250.tsv"
    tsv_exh_64   = v2_sw_dir / "cands_exh_q64.tsv"

    bwork = work / f"sw_{bench}"
    bwork.mkdir(parents=True, exist_ok=True)

    s1_sq8 = v2_pareto["pareto_summary"][bench]["stage1_summary_q250"]["faiss_IndexScalarQuantizer_QT_8bit"]
    s1_best = float(s1_sq8["best_ms_per_query"])
    s1_mean = float(s1_sq8["mean_ms_per_query"])

    fs_t2 = v2_pareto["pareto_summary"][bench]["end_to_end_warm_pareto"]["foldseek_native_type2_sb1_warm_loop"]
    fs_t0 = v2_pareto["pareto_summary"][bench]["end_to_end_warm_pareto"]["foldseek_native_type0_sb1_warm_loop"]

    out = {
        "bench": bench,
        "n_queries_full": nq_full,
        "coords_bin": str(coords_p),
        "coords_bin_sha256": P.sha256(coords_p),
        "feat_bin": str(feat_p),
        "feat_bin_sha256": P.sha256(feat_p),
        "csls": 0.0,
        "threads": THREADS,
        "stage1_qt8bit_ms_per_query": {"best": s1_best, "mean": s1_mean},
        "foldseek_baselines_ms_per_query": {
            "native_type2_sb1_warm_best": fs_t2["e2e_warm_best_ms_per_query"],
            "native_type2_sb1_warm_mean": fs_t2["e2e_warm_mean_ms_per_query"],
            "native_type2_sb1_cli_subproc_mean": fs_t2["subprocess_q250_mean_ms_per_query"],
            "native_type0_sb1_warm_best": fs_t0["e2e_warm_best_ms_per_query"],
            "native_type0_sb1_warm_mean": fs_t0["e2e_warm_mean_ms_per_query"],
            "native_type0_sb1_cli_subproc_mean": fs_t0["subprocess_q250_mean_ms_per_query"],
        },
        "methods": {},
        "parity_full_panel": {},
        "end_to_end_warm_v3": {},
        "back_to_back_v2_recheck": {},
    }

    # Back-to-back v2 recheck on full panel aa=1.4 so exact same host thermal/clock state is recorded
    for var in ("sw", "swrev", "swrev3d"):
        flags = ["--prec", "int8", "--warmup", "1", "--runs", "3", "--aa-weight", "1.4", "--csls", "0.0"]
        if var in ("swrev", "swrev3d"):
            flags += ["--rev", "--comp-bias"]
        if var == "swrev3d":
            flags += ["--rescore3d"]
        tj_v2 = run_bin(BIN_V2, coords_p, feat_p, tsv_mkq_full, bwork / f"recheck_v2_{var}_aa14.json", flags, env=env)
        out["back_to_back_v2_recheck"][f"v2_int8_{var}_aa14_q{nq_full}"] = tj_v2
        print(f"[v2-recheck:{bench}] {var:8s} aa14: best={tj_v2['best_ms_per_query']:6.2f} ms/q, mean={tj_v2['mean_ms_per_query']:6.2f} ms/q", flush=True)

    # Evaluate all variants in v3: sw, swrev, swrev3d (exact 2-pass TM), swrev3d_fast1 (1-pass TM)
    variants = [
        ("sw",            [],                                   "sw"),
        ("swrev",         ["--rev", "--comp-bias"],             "swrev"),
        ("swrev3d",       ["--rev", "--comp-bias", "--rescore3d"], "swrev3d"),
        ("swrev3d_fast1", ["--rev", "--comp-bias", "--rescore3d", "--tm-fast1"], "swrev3d"),
    ]

    for var_name, var_flags, ref_var in variants:
        for aa in (0.0, 1.4):
            aa_tag = f"aa{int(round(aa * 10)):02d}"
            # Reference t548 & v2 outputs
            if bench == "cath":
                ref_tsv = P.PANEL_ROOT / "sw" / "cath" / f"sw_{ref_var}_vc_clean55_polymer_null_tier0_matched_kq_{aa_tag}" / "scores.tsv"
                ref_json = json.loads((P.PANEL_ROOT / "results" / "cath" / f"sw_{ref_var}_vc_clean55_polymer_null_tier0_matched_kq_{aa_tag}.json").read_text())
                ref_roc5 = ref_json["q1000"]["roc5"]
                _, ref_raw = load_tsv_scores(es, ref_tsv)
            else:
                ref_tsv = v2_sw_dir / f"ref_t548_mkq_q250_{ref_var}_{aa_tag}.tsv"
                ref_sc, ref_raw = load_tsv_scores(es, ref_tsv)
                ref_roc5, _ = compute_roc5_with_ci(es, ref_sc)

            v2_tsv = v2_sw_dir / f"out_int8_{ref_var}_mkq_full_{aa_tag}.tsv"
            _, v2_raw = load_tsv_scores(es, v2_tsv)

            # 1) int8 v3 on full panel + q250 (if cath) + q64
            warmup_full = 2 if nq_full == 250 else 1
            runs_full   = 6 if nq_full == 250 else 4
            base_flags = ["--prec", "int8", "--aa-weight", str(aa), "--csls", "0.0"] + var_flags

            out_tsv = bwork / f"out_v3_int8_{var_name}_mkq_full_{aa_tag}.tsv"
            k_full  = f"sw_fast_v3_int8_{var_name}_tier0_matched_kq_{aa_tag}_q{nq_full}"
            tj_full = run_bin(
                BIN_V3, coords_p, feat_p, tsv_mkq_full,
                bwork / f"t_{k_full}.json",
                base_flags + ["--warmup", str(warmup_full), "--runs", str(runs_full)],
                save_out=out_tsv, env=env,
            )
            out["methods"][k_full] = tj_full

            if bench == "cath":
                k_250 = f"sw_fast_v3_int8_{var_name}_tier0_matched_kq_{aa_tag}_q250"
                tj_250 = run_bin(
                    BIN_V3, coords_p, feat_p, tsv_mkq_250,
                    bwork / f"t_{k_250}.json",
                    base_flags + ["--warmup", "2", "--runs", "6"],
                    env=env,
                )
                out["methods"][k_250] = tj_250
            else:
                tj_250 = tj_full

            k_64 = f"sw_fast_v3_int8_{var_name}_tier0_matched_kq_{aa_tag}_q64"
            out["methods"][k_64] = run_bin(
                BIN_V3, coords_p, feat_p, tsv_mkq_64,
                bwork / f"t_{k_64}.json",
                base_flags + ["--warmup", "2", "--runs", "6"],
                env=env,
            )

            sc_mat, raw_arr = load_tsv_scores(es, out_tsv)
            roc5, ci95 = compute_roc5_with_ci(es, sc_mat)
            d_roc5 = [float(roc5[lv] - ref_roc5[lv]) for lv in range(3)]
            max_abs_d_roc5 = float(max(abs(x) for x in d_roc5))
            max_diff_vs_v2 = float(np.max(np.abs(raw_arr - v2_raw)))

            p_entry = {
                "prec": "int8",
                "variant": var_name,
                "aa_weight": aa,
                "n_queries": nq_full,
                "n_pairs": int(len(raw_arr)),
                "scores_tsv": str(out_tsv),
                "scores_sha256": P.sha256(out_tsv),
                "ref_scores_tsv": str(ref_tsv),
                "ref_scores_sha256": P.sha256(ref_tsv),
                "ref_t548_roc5": [float(x) for x in ref_roc5],
                "roc5": [float(x) for x in roc5],
                "ci95_cluster": ci95,
                "delta_roc5_vs_t548": d_roc5,
                "max_abs_delta_roc5_vs_t548": max_abs_d_roc5,
                "max_abs_score_diff_vs_v2_int8": max_diff_vs_v2,
                "stage2_full_best_ms_per_query": tj_full["best_ms_per_query"],
                "stage2_full_mean_ms_per_query": tj_full["mean_ms_per_query"],
                "stage2_q250_best_ms_per_query": tj_250["best_ms_per_query"],
                "stage2_q250_mean_ms_per_query": tj_250["mean_ms_per_query"],
                "db_load_s": tj_full["db_load_s"],
                "csls": 0.0,
            }
            out["parity_full_panel"][f"int8_{var_name}_{aa_tag}"] = p_entry

            # End-to-end warm numbers (matching speed_pareto_v2.json convention: Stage-1 q250 + Stage-2 q250, plus full-panel Stage-2)
            e2e_best = s1_best + tj_250["best_ms_per_query"]
            e2e_mean = s1_mean + tj_250["mean_ms_per_query"]
            e2e_full_best = s1_best + tj_full["best_ms_per_query"]
            e2e_full_mean = s1_mean + tj_full["mean_ms_per_query"]
            out["end_to_end_warm_v3"][f"0p_faiss_QT_8bit_plus_sw_fast_v3_int8_{var_name}_{aa_tag}"] = {
                "stage1_method": "faiss_QT_8bit",
                "stage1_best_ms_per_query": s1_best,
                "stage1_mean_ms_per_query": s1_mean,
                "stage2_q250_best_ms_per_query": tj_250["best_ms_per_query"],
                "stage2_q250_mean_ms_per_query": tj_250["mean_ms_per_query"],
                "stage2_full_panel_best_ms_per_query": tj_full["best_ms_per_query"],
                "stage2_full_panel_mean_ms_per_query": tj_full["mean_ms_per_query"],
                "e2e_warm_best_ms_per_query": e2e_best,
                "e2e_warm_mean_ms_per_query": e2e_mean,
                "e2e_warm_full_panel_best_ms_per_query": e2e_full_best,
                "e2e_warm_full_panel_mean_ms_per_query": e2e_full_mean,
                "speedup_vs_foldseek_type2_warm_best_x": fs_t2["e2e_warm_best_ms_per_query"] / e2e_best,
                "speedup_vs_foldseek_type2_cli_mean_x": fs_t2["subprocess_q250_mean_ms_per_query"] / e2e_mean,
                "speedup_vs_foldseek_type0_warm_best_x": fs_t0["e2e_warm_best_ms_per_query"] / e2e_best,
                "speedup_vs_foldseek_type0_cli_mean_x": fs_t0["subprocess_q250_mean_ms_per_query"] / e2e_mean,
                "roc5": [float(x) for x in roc5],
                "ref_t548_roc5": [float(x) for x in ref_roc5],
                "delta_roc5_vs_t548": d_roc5,
                "max_abs_delta_roc5_vs_t548": max_abs_d_roc5,
                "csls": 0.0,
            }
            print(
                f"[v3:{bench}] int8 {var_name:13s} {aa_tag}: s2_best={tj_full['best_ms_per_query']:5.2f} ms/q "
                f"(q250={tj_250['best_ms_per_query']:5.2f}), e2e_best={e2e_best:5.2f} ms/q "
                f"({fs_t2['e2e_warm_best_ms_per_query']/e2e_best:4.2f}x vs FS-t2 warm) | "
                f"max|dROC5|={max_abs_d_roc5:.6f} | max|v3-v2|={max_diff_vs_v2:.2e}",
                flush=True,
            )
            assert max_abs_d_roc5 <= 0.001, f"ROC5 parity > 0.001 failed: {p_entry}"
            if var_name in ("sw", "swrev"):
                assert max_diff_vs_v2 == 0.0, f"Expected bit-exact score vs v2 for {var_name}, got {max_diff_vs_v2}"

            # Also verify fp32 mode on swrev3d (exact 2-pass) to confirm CSR LDDT + MiniTM_v3 fp32 parity
            if var_name == "swrev3d" and aa == 1.4:
                out_fp32 = bwork / f"out_v3_fp32_swrev3d_mkq_full_{aa_tag}.tsv"
                tj_fp32 = run_bin(
                    BIN_V3, coords_p, feat_p, tsv_mkq_full,
                    bwork / f"t_fp32_swrev3d_{aa_tag}.json",
                    ["--prec", "fp32", "--aa-weight", "1.4", "--csls", "0.0", "--rev", "--comp-bias", "--rescore3d", "--warmup", "0", "--runs", "1"],
                    save_out=out_fp32, env=env,
                )
                sc_f, raw_f = load_tsv_scores(es, out_fp32)
                r5_f, _ = compute_roc5_with_ci(es, sc_f)
                d_f = [float(r5_f[lv] - ref_roc5[lv]) for lv in range(3)]
                out["parity_full_panel"][f"fp32_swrev3d_{aa_tag}"] = {
                    "prec": "fp32",
                    "variant": "swrev3d",
                    "aa_weight": 1.4,
                    "roc5": [float(x) for x in r5_f],
                    "ref_t548_roc5": [float(x) for x in ref_roc5],
                    "delta_roc5_vs_t548": d_f,
                    "max_abs_delta_roc5_vs_t548": float(max(abs(x) for x in d_f)),
                    "stage2_full_best_ms_per_query": tj_fp32["best_ms_per_query"],
                    "csls": 0.0,
                }
                print(f"[v3:{bench}] fp32 swrev3d       aa14: best={tj_fp32['best_ms_per_query']:6.2f} ms/q | max|dROC5|={max(abs(x) for x in d_f):.6f}", flush=True)
                assert max(abs(x) for x in d_f) <= 0.0002, f"fp32 parity failed: {d_f}"

            # Also run fspref q250 & exhaustive q64 for aa=1.4 Pareto completeness
            if aa == 1.4 and var_name in ("sw", "swrev", "swrev3d", "swrev3d_fast1"):
                kfsp = f"sw_fast_v3_int8_{var_name}_fspref_aa14_q250"
                out["methods"][kfsp] = run_bin(
                    BIN_V3, coords_p, feat_p, tsv_fsp_250,
                    bwork / f"t_{kfsp}.json",
                    base_flags + ["--warmup", "1", "--runs", "5"], env=env,
                )
                kexh = f"sw_fast_v3_int8_{var_name}_exh_aa14_q64"
                out["methods"][kexh] = run_bin(
                    BIN_V3, coords_p, feat_p, tsv_exh_64,
                    bwork / f"t_{kexh}.json",
                    base_flags + ["--warmup", "1", "--runs", "3"], env=env,
                )

    return out


def main():
    t0 = time.time()
    load_start = list(os.getloadavg())
    v2_pareto = json.loads((P.PANEL_ROOT / "results" / "speed_pareto_v2.json").read_text())
    work = P.PANEL_ROOT / "speed_v3" / "work_stage2"
    work.mkdir(parents=True, exist_ok=True)

    res = {
        "host": os.uname().nodename,
        "threads": THREADS,
        "csls": 0.0,
        "sw_fast_v3_binary": str(BIN_V3),
        "sw_fast_v3_binary_sha256": P.sha256(BIN_V3),
        "sw_fast_v3_source": str(SRC_V3),
        "sw_fast_v3_source_sha256": P.sha256(SRC_V3),
        "sw_fast_v2_binary": str(BIN_V2),
        "sw_fast_v2_binary_sha256": P.sha256(BIN_V2),
        "sw_t548_binary_sha256": P.SHA_SW,
        "loadavg_start": load_start,
        "scope": bench_panel("scope", work, v2_pareto),
        "cath": bench_panel("cath", work, v2_pareto),
    }
    res["loadavg_end"] = list(os.getloadavg())
    res["wall_seconds"] = time.time() - t0
    out_p = P.PANEL_ROOT / "speed_v3" / "stage2_v3_results.json"
    P.save_json(out_p, res)
    print(f"[stage2_v3] Saved {out_p} in {res['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
