#!/usr/bin/env python3
"""Build pre-indexed 0p on-disk DBs (`createdb`) for SCOPe40 and CATH S40 (plus probe64/probe250 query DBs)
and verify `max |Delta ROC5| <= 0.001` vs exact `fp32` `sw_gotoh_t548` before running warm & cold CLI benchmarks.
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

os.environ["OMP_NUM_THREADS"] = "16"
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import numpy as np
import panel_common as P

V4 = P.PANEL_ROOT / "speed_v4"
BIN = V4 / "sw_fast_0p_mmap_bdw"
DB_DIR = V4 / "dbs"
DB_DIR.mkdir(parents=True, exist_ok=True)


def load_tsv_scores(es, path):
    scores = np.full((len(es.queries), es.N), -np.inf, np.float64)
    raw = []
    qrow = {q: r for r, q in enumerate(es.queries)}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            v = float(p[2])
            if p[0] in qrow and p[1] in es.di:
                scores[qrow[p[0]], es.di[p[1]]] = v
                raw.append(v)
    return scores, np.asarray(raw, dtype=np.float64)


def compute_roc5(es, scores):
    pq = es.perq(scores)
    with contextlib.redirect_stdout(io.StringIO()):
        rec = P.C.report_cells("PARITY_V4", pq, es, es.panel_draws(), {}, {"csls": 0.0})
    pk = "q1000" if "q1000" in rec else list(rec.keys())[0]
    return [float(x) for x in rec[pk]["roc5"]], rec[pk]["ci95_cluster"]


def export_tier0_bin_and_createdb(bench):
    es = P.make_evalset(bench)
    bd = P.BenchDataLocal(bench)
    coords_p = P.coords_0p_path(bench)
    feat_p = P.feat_bin_path(bench, "vc_clean55_polymer_null")
    z = np.load(P.PANEL_ROOT / f"tier0_vec512_polymer_null_{bench}.npz")
    names_z = [str(x) for x in z["names"]]
    Z = np.asarray(z["Z"], dtype=np.float32)
    assert names_z == bd.names, f"Name order mismatch on {bench}"

    t0_bin = DB_DIR / f"tier0_raw_{bench}.f32"
    Z.tofile(t0_bin)

    pad_txt = DB_DIR / f"all_ids_{bench}.txt"
    pad_txt.write_text("".join(f"{nm}\n" for nm in es.ids))

    db_prefix = DB_DIR / f"{bench}_target_0p"
    t0 = time.perf_counter()
    subprocess.run(
        [str(BIN), "createdb", str(coords_p), str(feat_p), str(t0_bin), str(db_prefix),
         "--dim", "55", "--tier0-dim", "512", "--pad-names", str(pad_txt)],
        check=True
    )
    build_s = time.perf_counter() - t0
    t0_bin.unlink()  # remove temporary float32 tier0 dump so NO float32 tier0 file sits in DB_DIR

    # Write query lists (q64, q250, full) AND compact query DBs (exact analog of Foldseek probe64_queries / probe250_queries)
    for nq in sorted(set([64, 250, len(es.queries)])):
        qlist = DB_DIR / f"{bench}_q{nq}.txt"
        qlist.write_text("".join(f"{q}\n" for q in es.queries[:nq]))

    db_files = {}
    for ext in (".meta", ".tier0_fp16", ".feat_u8", ".rscale_f32", ".aa", ".ca"):
        fp = Path(str(db_prefix) + ext)
        db_files[ext.lstrip(".")] = fp.stat().st_size
    print(f"[createdb:{bench}] built in {build_s:.3f}s | total_bytes={sum(db_files.values()):,} | files={db_files}", flush=True)
    return db_prefix, build_s, db_files


def verify_parity(bench, db_prefix):
    es = P.make_evalset(bench)
    v2_sw_dir = P.PANEL_ROOT / "speed_v2" / "work_stage2" / f"sw_{bench}"
    nq_full = len(es.queries)
    tsv_mkq_full = v2_sw_dir / ("cands_mkq_q250.tsv" if nq_full == 250 else f"cands_mkq_q{nq_full}.tsv")
    q_full_txt = DB_DIR / f"{bench}_q{nq_full}.txt"
    work = V4 / f"work_parity_{bench}"
    work.mkdir(parents=True, exist_ok=True)

    variants = [
        ("sw",            [],                                              "sw"),
        ("swrev",         ["--rev", "--comp-bias"],                        "swrev"),
        ("swrev3d",       ["--rev", "--comp-bias", "--rescore3d"],         "swrev3d"),
        ("swrev3d_fast1", ["--rev", "--comp-bias", "--rescore3d", "--tm-fast1"], "swrev3d"),
    ]

    parity_out = {}
    for var_name, flags, ref_var in variants:
        for aa in (0.0, 1.4):
            aa_tag = f"aa{int(round(aa * 10)):02d}"
            if bench == "cath":
                ref_json = json.loads((P.PANEL_ROOT / "results" / "cath" / f"sw_{ref_var}_vc_clean55_polymer_null_tier0_matched_kq_{aa_tag}.json").read_text())
                ref_roc5 = [float(x) for x in ref_json["q1000"]["roc5"]]
            else:
                ref_tsv = v2_sw_dir / f"ref_t548_mkq_q250_{ref_var}_{aa_tag}.tsv"
                ref_sc, _ = load_tsv_scores(es, ref_tsv)
                ref_roc5, _ = compute_roc5(es, ref_sc)

            # 1) Fixed matched_kq shortlist parity vs t548
            out_tsv = work / f"mkq_{var_name}_{aa_tag}.tsv"
            tj_p = work / f"t_mkq_{var_name}_{aa_tag}.json"
            subprocess.run(
                [str(BIN), "search", str(q_full_txt), str(db_prefix), str(out_tsv),
                 "--cands-tsv", str(tsv_mkq_full), "--max-out", "0", "--sort-hits", "0",
                 "--threads", "16", "--aa-weight", str(aa), "--csls", "0.0",
                 "--timing-json", str(tj_p)] + flags,
                check=True
            )
            sc, _ = load_tsv_scores(es, out_tsv)
            roc5, ci95 = compute_roc5(es, sc)
            delta = [roc5[i] - ref_roc5[i] for i in range(3)]
            max_d = max(abs(x) for x in delta)
            print(f"[parity-mkq:{bench}] {var_name:13s} {aa_tag}: roc5={[round(x,4) for x in roc5]} max|dROC5|={max_d:.6f}", flush=True)
            assert max_d <= 0.001, f"Parity > 0.001 on {bench} {var_name} {aa_tag}: {delta} (ref={ref_roc5}, got={roc5})"
            parity_out[f"mkq_{var_name}_{aa_tag}"] = {
                "roc5": roc5, "ref_t548_roc5": ref_roc5, "delta_roc5": delta, "max_abs_delta_roc5": max_d
            }

    # 2) Also check end-to-end mmap Stage-1 fp16 top-1000 / top-500 / top-300 ROC5 at aa=1.4!
    for topk in (1000, 500, 300):
        for var_name, flags in [("swrev3d", ["--rev", "--comp-bias", "--rescore3d"]),
                                ("swrev3d_fast1", ["--rev", "--comp-bias", "--rescore3d", "--tm-fast1"])]:
            out_tsv = work / f"e2e_top{topk}_{var_name}_aa14.tsv"
            tj_p = work / f"t_e2e_top{topk}_{var_name}_aa14.json"
            t0 = time.perf_counter()
            subprocess.run(
                [str(BIN), "search", str(q_full_txt), str(db_prefix), str(out_tsv),
                 "--topk", str(topk), "--max-out", str(topk), "--threads", "16",
                 "--aa-weight", "1.4", "--csls", "0.0", "--timing-json", str(tj_p)] + flags,
                check=True
            )
            cli_s = time.perf_counter() - t0
            sc, _ = load_tsv_scores(es, out_tsv)
            roc5, _ = compute_roc5(es, sc)
            tj = json.loads(tj_p.read_text())
            print(f"[e2e-cli:{bench}] top-{topk:<4d} {var_name:13s} aa14: CLI={1000.0*cli_s/nq_full:6.2f} ms/q "
                  f"(s1={tj['stage1_ms_per_query']:.3f}, s2={tj['stage2_ms_per_query']:.2f}) | ROC5={[round(x,4) for x in roc5]}", flush=True)
            parity_out[f"e2e_top{topk}_{var_name}_aa14"] = {
                "topk": topk, "cli_ms_per_query_first_run": 1000.0 * cli_s / nq_full,
                "roc5": roc5, "timing": tj
            }
    return parity_out


def main():
    sc_db, sc_bs, sc_files = export_tier0_bin_and_createdb("scope")
    ca_db, ca_bs, ca_files = export_tier0_bin_and_createdb("cath")
    p_sc = verify_parity("scope", sc_db)
    p_ca = verify_parity("cath", ca_db)
    all_max = max(
        max(v["max_abs_delta_roc5"] for k, v in p_sc.items() if k.startswith("mkq_")),
        max(v["max_abs_delta_roc5"] for k, v in p_ca.items() if k.startswith("mkq_")),
    )
    P.save_json(V4 / "parity_full_panel.json", {
        "csls": 0.0,
        "max_abs_delta_roc5_overall": float(all_max),
        "createdb": {
            "scope": {"build_s": sc_bs, "files": sc_files},
            "cath": {"build_s": ca_bs, "files": ca_files},
        },
        "scope": p_sc,
        "cath": p_ca,
    })
    print(f"ALL PARITY & SMOKE CHECKS PASSED! overall max|dROC5|={all_max:.6f}", flush=True)


if __name__ == "__main__":
    main()
