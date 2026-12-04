#!/usr/bin/env python3
"""Part 2: Stage-2 fast in-memory AVX2 int8 & fp32 Gotoh SW + apples-to-apples warm Foldseek.

Benchmarks on 16 threads (csls = 0.0 everywhere), separating one-time DB/index load
from warm query search (reporting both best and mean ms/query):
  1. Stock Foldseek prefilter & search (type 0 3Di-only, type 2 3Di+AA; native & exhaustive)
     at probe_q = 64 and probe_q = 250 on SCOPe40 and CATH, recording BOTH subprocess
     wall time AND Foldseek's internal query-loop time (excluding index table init & DB open),
     plus pre-built `foldseek createindex` + warm page cache timing.
  2. sw_fast_0p_bdw (--prec fp32 and --prec int8) on SCOPe40 (q=64 & q=250) and CATH
     (q=64, q=250, & q=1000) across tier0_matched_kq, fspref, and exhaustive shortlists,
     aa=0.0 and aa=1.4, variants sw, swrev, swrev3d.
  3. Full 12-cell ROC5 & score parity audit against sw_gotoh_t548_bdw on SCOPe q250 and
     CATH q1000 (tier0_matched_kq, aa=0.0 & 1.4, sw / swrev / swrev3d):
       - fp32 parity (< 1e-4 after 6-sigfig cout rounding & relative diff, |dROC5| == 0)
       - int8 AVX2 + Farrar int16 parity (|dROC5| <= 0.0015 across all 36 level comparisons)
  4. Warm Stock LoLAlign (liblol_var_lorentz_t548_bdw.so, md0) on probe_q = 64 (0p polymer_null
     and 3Di) for complete Pareto frontier coverage on identical host load.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
import re
import subprocess
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("BENCH_THREADS", "16"))
os.environ["OMP_NUM_THREADS"] = str(THREADS)
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import ctypes
try:
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(THREADS)
except Exception:
    pass

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import json
import numpy as np
import panel_common as P
import t548_common as T548

BIN_FAST = P.PANEL_ROOT / "speed_v2" / "sw_fast_0p_bdw"


def parse_fs_time_token(s):
    """Parse '0h 0m 1s 259ms' or '0s 832ms' into float seconds."""
    tot = 0.0
    m_h = re.search(r"(\d+)h", s)
    m_m = re.search(r"(\d+)m(?!s)", s)
    m_s = re.search(r"(\d+)s", s)
    m_ms = re.search(r"(\d+)ms", s)
    if m_h:
        tot += 3600.0 * int(m_h.group(1))
    if m_m:
        tot += 60.0 * int(m_m.group(1))
    if m_s:
        tot += float(int(m_s.group(1)))
    if m_ms:
        tot += 0.001 * int(m_ms.group(1))
    return tot


def parse_fs_log(log_text, nq):
    """Extract internal Foldseek progress bar query-loop times & init times from -v 3 output."""
    idx_init_s = 0.0
    for m in re.finditer(r"Time for index table init:\s*([^\n]+)", log_text):
        idx_init_s += parse_fs_time_token(m.group(1))

    # Progress bars look like: [=====...] 64 0s 140ms  or  [=====...] 250 0s 512ms
    loop_bars = []
    for m in re.finditer(r"\[=+\]\s+(\d+)\s+([^\n]+)", log_text):
        cnt = int(m.group(1))
        sec = parse_fs_time_token(m.group(2))
        loop_bars.append((cnt, sec))

    q_bars = [sec for cnt, sec in loop_bars if cnt == nq]
    proc_times = [parse_fs_time_token(m.group(1)) for m in re.finditer(r"Time for processing:\s*([^\n]+)", log_text)]
    return {
        "index_table_init_s": idx_init_s,
        "query_loop_bars_s": q_bars,
        "processing_blocks_s": proc_times,
    }


def bench_db(bench):
    db_dir = P.PREP_DIR / "db"
    if not (db_dir / f"{P.data_bench(bench)}_target_h").exists():
        db_dir = P.T548.OUT / "prep" / "db"
    return db_dir / f"{P.data_bench(bench)}_target"


def ensure_probe_qdb(fs, es, tdb, probe_q, work):
    qdb = work / f"probe{probe_q}_queries"
    if Path(str(qdb) + ".index").exists():
        return qdb
    hdr = {k: v.rstrip(b"\x00").split()[0].decode()
           for k, v in P._db_entries(str(tdb) + "_h").items()}
    aa_keys = set(P._db_entries(str(tdb)))
    name2key = {v: k for k, v in hdr.items() if k in aa_keys}
    keys = [name2key[q] for q in es.queries[:probe_q]]
    keys_p = work / f"probe{probe_q}.keys"
    keys_p.write_text("".join(f"{k}\n" for k in keys))
    for comp in ("", "_ss", "_ca", "_h"):
        subprocess.run(
            P.fs_argv(fs, "createsubdb", keys_p, str(tdb) + comp, str(qdb) + comp, "--subdb-mode", "0", "-v", "1"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    return qdb


def ensure_fs_target_with_index(fs, bench, tdb_orig, work):
    """Symlink target DB into speed_v2/work_fs/{bench}_idx_db and run `foldseek createindex` once."""
    idx_dir = work / f"{bench}_idx_db"
    idx_dir.mkdir(parents=True, exist_ok=True)
    tdb_sym = idx_dir / f"{bench}_target"
    for ext in ("", ".index", ".dbtype", ".lookup", ".source",
                "_h", "_h.index", "_h.dbtype",
                "_ss", "_ss.index", "_ss.dbtype",
                "_ca", "_ca.index", "_ca.dbtype"):
        src = Path(str(tdb_orig) + ext)
        dst = Path(str(tdb_sym) + ext)
        if src.exists() and not dst.exists():
            os.symlink(src.resolve(), dst)
    idx_file = Path(str(tdb_sym) + ".idx.index")
    create_s = None
    if not idx_file.exists():
        tmp_w = idx_dir / "tmp_createindex"
        t0 = time.perf_counter()
        subprocess.run(
            P.fs_argv(fs, "createindex", tdb_sym, tmp_w, "--threads", THREADS, "-v", "1"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        create_s = time.perf_counter() - t0
    idx_bytes = sum(f.stat().st_size for f in idx_dir.glob(f"{bench}_target.idx*"))
    return tdb_sym, create_s, idx_bytes


def run_foldseek_benchmarks(fs, bench, work):
    cache_p = work / f"fs_bench_cache_{bench}.json"
    if cache_p.exists():
        print(f"[fs:{bench}] Loaded cached {cache_p}", flush=True)
        return json.loads(cache_p.read_text())
    es = P.make_evalset(bench)
    tdb = bench_db(bench)
    bwork = work / bench
    bwork.mkdir(parents=True, exist_ok=True)
    tdb_idx, createidx_s, idx_bytes = ensure_fs_target_with_index(fs, bench, tdb, bwork)

    out = {
        "target_db": str(tdb),
        "indexed_target_db": str(tdb_idx),
        "createindex_s": createidx_s,
        "idx_bytes": idx_bytes,
        "methods": {},
    }

    for nq in (64, 250):
        qdb = ensure_probe_qdb(fs, es, tdb, nq, bwork)
        sfx = f"q{nq}"

        # 1) Verbatim Foldseek prefilter (unindexed + pre-indexed --db-load-mode 2)
        for idx_mode, target_ss, db_load_mode in [
            ("unindexed", str(tdb) + "_ss", "0"),
            ("preindexed_ram", str(tdb_idx) + ".idx", "2"),
        ]:
            # Check if prefilter accepts .idx directly; if not, only run search with tdb_idx
            pref_dir = bwork / f"pref_{idx_mode}_{sfx}"
            pref_dir.mkdir(exist_ok=True)
            wall_s, loop_s, init_s = [], [], []
            ok_mode = True
            for r in range(4):  # r=0 warmup, r=1..3 timed
                res_p = pref_dir / f"res_r{r}"
                for f in pref_dir.glob(f"res_r{r}*"):
                    f.unlink()
                cmd = P.fs_argv(
                    fs, "prefilter", str(qdb) + "_ss", target_ss, res_p,
                    "--sub-mat", "aa:3di.out,nucl:3di.out",
                    "--seed-sub-mat", "aa:3di.out,nucl:3di.out",
                    "-s", "9.5", "-k", "0", "--target-search-mode", "0",
                    "--k-score", "seq:2147483647,prof:2147483647",
                    "--alph-size", "aa:21,nucl:5", "--max-seq-len", "65535",
                    "--max-seqs", "1000", "--split", "0", "--split-mode", "2",
                    "--split-memory-limit", "0", "-c", "0", "--cov-mode", "0",
                    "--comp-bias-corr", "1", "--comp-bias-corr-scale", "0.15",
                    "--diag-score", "1", "--exact-kmer-matching", "0",
                    "--mask", "0", "--mask-prob", "0.999995",
                    "--mask-lower-case", "1", "--mask-n-repeat", "6",
                    "--min-ungapped-score", "30", "--add-self-matches", "0",
                    "--spaced-kmer-mode", "1", "--db-load-mode", db_load_mode,
                    "--pca", "substitution:1.100,context:1.400",
                    "--pcb", "substitution:4.100,context:5.800",
                    "--compressed", "0", "-v", "3", "--threads", THREADS,
                )
                t0 = time.perf_counter()
                pr = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                el = time.perf_counter() - t0
                if pr.returncode != 0:
                    ok_mode = False
                    break
                if r >= 1:
                    parsed = parse_fs_log(pr.stdout, nq)
                    wall_s.append(el)
                    if parsed["query_loop_bars_s"]:
                        loop_s.append(parsed["query_loop_bars_s"][-1])
                    init_s.append(parsed["index_table_init_s"])
            if ok_mode and wall_s:
                mkey = f"fs_prefilter_{idx_mode}_{sfx}"
                out["methods"][mkey] = {
                    "n_queries": nq,
                    "subprocess_wall_runs_s": wall_s,
                    "subprocess_best_ms_per_query": 1000.0 * min(wall_s) / nq,
                    "subprocess_mean_ms_per_query": 1000.0 * float(np.mean(wall_s)) / nq,
                    "warm_query_loop_runs_s": loop_s,
                    "warm_best_ms_per_query": 1000.0 * min(loop_s) / nq if loop_s else None,
                    "warm_mean_ms_per_query": 1000.0 * float(np.mean(loop_s)) / nq if loop_s else None,
                    "mean_index_init_s": float(np.mean(init_s)) if init_s else None,
                    "mean_db_and_init_s": float(np.mean(wall_s) - np.mean(loop_s)) if loop_s else None,
                }

        # 2) Foldseek search (type 0 and type 2; native on q64 & q250, indexed native on q64 & q250, exh on q64)
        search_configs = [
            ("native_unindexed", tdb, "0", False),
            ("native_preindexed", tdb_idx, "2", False),
        ]
        if nq == 64:
            search_configs.append(("exh", tdb, "0", True))

        for sc_name, tgt_db, dbload, is_exh in search_configs:
            for at in (0, 2):
                wall_s, pref_loop_s, aln_loop_s = [], [], []
                n_total_runs = 3 if is_exh else 4  # r=0 warmup, r=1.. timed
                for r in range(n_total_runs):
                    res_p = bwork / f"fs_{sc_name}_t{at}_{sfx}_r{r}_res"
                    w_p   = bwork / f"fs_{sc_name}_t{at}_{sfx}_r{r}_w"
                    for f in bwork.glob(f"fs_{sc_name}_t{at}_{sfx}_r{r}_res*"):
                        if f.is_file():
                            f.unlink()
                    if w_p.exists():
                        import shutil
                        shutil.rmtree(w_p)
                    cmd = P.fs_argv(
                        fs, "search", qdb, tgt_db, res_p, w_p,
                        "--alignment-type", at,
                        "--sort-by-structure-bits", 1,
                        "--comp-bias-corr", 1, "-e", "inf",
                        "--db-load-mode", dbload,
                        "--threads", THREADS, "-v", "3",
                    )
                    if is_exh:
                        cmd += ["--exhaustive-search", "1", "--max-seqs", es.N]
                    t0 = time.perf_counter()
                    pr = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
                    el = time.perf_counter() - t0
                    if r >= 1:
                        parsed = parse_fs_log(pr.stdout, nq)
                        wall_s.append(el)
                        bars = parsed["query_loop_bars_s"]
                        if is_exh and len(bars) >= 1:
                            aln_loop_s.append(bars[-1])
                            pref_loop_s.append(0.0)
                        elif not is_exh and len(bars) >= 2:
                            pref_loop_s.append(bars[0])
                            aln_loop_s.append(bars[-1])
                e2e_loop = [p + a for p, a in zip(pref_loop_s, aln_loop_s)] if aln_loop_s else []
                mkey = f"fs_{sc_name}_type{at}_sb1_{sfx}"
                out["methods"][mkey] = {
                    "n_queries": nq,
                    "alignment_type": at,
                    "exhaustive": is_exh,
                    "db_load_mode": int(dbload),
                    "subprocess_wall_runs_s": wall_s,
                    "subprocess_best_ms_per_query": 1000.0 * min(wall_s) / nq,
                    "subprocess_mean_ms_per_query": 1000.0 * float(np.mean(wall_s)) / nq,
                    "warm_prefilter_loop_runs_s": pref_loop_s,
                    "warm_structurealign_loop_runs_s": aln_loop_s,
                    "warm_total_query_loop_runs_s": e2e_loop,
                    "warm_structurealign_best_ms_per_query": 1000.0 * min(aln_loop_s) / nq if aln_loop_s else None,
                    "warm_structurealign_mean_ms_per_query": 1000.0 * float(np.mean(aln_loop_s)) / nq if aln_loop_s else None,
                    "warm_e2e_query_loop_best_ms_per_query": 1000.0 * min(e2e_loop) / nq if e2e_loop else None,
                    "warm_e2e_query_loop_mean_ms_per_query": 1000.0 * float(np.mean(e2e_loop)) / nq if e2e_loop else None,
                    "mean_db_and_init_overhead_s": float(np.mean(wall_s) - np.mean(e2e_loop)) if e2e_loop else None,
                }
                print(
                    f"[fs:{bench}] {mkey}: subproc={out['methods'][mkey]['subprocess_mean_ms_per_query']:.2f} ms/q, "
                    f"warm_e2e_loop={out['methods'][mkey]['warm_e2e_query_loop_mean_ms_per_query']} ms/q, "
                    f"warm_aln_loop={out['methods'][mkey]['warm_structurealign_mean_ms_per_query']} ms/q",
                    flush=True,
                )

    # Compute differential slope (T(250) - T(64)) / (250 - 64) for native search as empirical cross-check!
    slopes = {}
    for prefix in ("fs_native_unindexed_type0_sb1", "fs_native_unindexed_type2_sb1",
                   "fs_native_preindexed_type0_sb1", "fs_native_preindexed_type2_sb1"):
        m64 = out["methods"].get(f"{prefix}_q64")
        m250 = out["methods"].get(f"{prefix}_q250")
        if m64 and m250:
            dt = float(np.mean(m250["subprocess_wall_runs_s"]) - np.mean(m64["subprocess_wall_runs_s"]))
            slopes[prefix] = {
                "marginal_ms_per_query_250_minus_64": 1000.0 * dt / (250.0 - 64.0),
                "implied_fixed_overhead_s": float(np.mean(m64["subprocess_wall_runs_s"]) - 64.0 * dt / 186.0),
            }
    out["marginal_slope_crosscheck"] = slopes
    P.save_json(cache_p, out)
    return out


def write_cands_tsv(path, queries, clists, bd):
    if path.exists():
        return path
    tmp = Path(str(path) + f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        for q, lst in zip(queries, clists):
            for t in lst:
                f.write(f"{q}\t{bd.names[int(t)]}\n")
    os.replace(tmp, path)
    return path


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


def compute_roc5_list(es, scores):
    pq = es.perq(scores)
    rec = P.C.report_cells("PARITY", pq, es, es.panel_draws(), {}, {"csls": 0.0})
    pk = "q1000" if "q1000" in rec else list(rec.keys())[0]
    return rec[pk]["roc5"], rec[pk]["ci95_cluster"]


def run_sw_fast_benchmarks(bench, work):
    es = P.make_evalset(bench)
    bd = P.BenchDataLocal(bench)
    coords_p = P.coords_0p_path(bench)
    feat_p = P.feat_bin_path(bench, "vc_clean55_polymer_null")
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))

    bwork = work / f"sw_{bench}"
    bwork.mkdir(parents=True, exist_ok=True)
    nq_full = len(es.queries)

    full_mkq = P.load_candset(bench, "tier0_matched_kq", bd, es)
    full_fsp = P.load_candset(bench, "fspref", bd, es)
    all_idx = np.arange(bd.N, dtype=np.int32)

    tsv_mkq_64   = write_cands_tsv(bwork / "cands_mkq_q64.tsv",   es.queries[:64],  full_mkq[:64],  bd)
    tsv_mkq_250  = write_cands_tsv(bwork / "cands_mkq_q250.tsv",  es.queries[:250], full_mkq[:250], bd)
    tsv_mkq_full = tsv_mkq_250 if nq_full == 250 else write_cands_tsv(bwork / f"cands_mkq_q{nq_full}.tsv", es.queries, full_mkq, bd)
    tsv_fsp_250  = write_cands_tsv(bwork / "cands_fspref_q250.tsv", es.queries[:250], full_fsp[:250], bd)
    tsv_exh_64   = write_cands_tsv(bwork / "cands_exh_q64.tsv", es.queries[:64], [np.delete(all_idx, bd.di[q]) for q in es.queries[:64]], bd)

    out = {
        "bench": bench,
        "arm": "vc_clean55_polymer_null",
        "coords_bin": str(coords_p),
        "coords_bin_sha256": P.sha256(coords_p),
        "feat_bin": str(feat_p),
        "feat_bin_sha256": P.sha256(feat_p),
        "binary": str(BIN_FAST),
        "binary_sha256": P.sha256(BIN_FAST),
        "csls": 0.0,
        "threads": THREADS,
        "methods": {},
        "parity_full_panel": {},
    }

    def run_cell(key, cands_tsv, prec, var, aa, warmup=1, runs=5, save_out=None, extra_flags=None):
        tjson = bwork / f"t_{key}.json"
        if tjson.exists() and (save_out is None or Path(save_out).exists()):
            return json.loads(tjson.read_text())
        flags = ["--prec", prec, "--warmup", str(warmup), "--runs", str(runs), "--aa-weight", str(aa), "--csls", "0.0"]
        if var in ("swrev", "swrev3d"):
            flags += ["--rev", "--comp-bias"]
        if var == "swrev3d":
            flags += ["--rescore3d"]
        if extra_flags:
            flags += list(extra_flags)
        cmd = [str(BIN_FAST), str(coords_p), str(feat_p), str(cands_tsv), "55", "--timing-json", str(tjson)] + flags
        if save_out is not None:
            cmd += ["--out", str(save_out)]
        subprocess.run(cmd, check=True, env=env, stderr=subprocess.DEVNULL)
        return json.loads(tjson.read_text())

    # 1. Full parity + full-panel speed on tier0_matched_kq (SCOPe q250 / CATH q1000), PLUS q64 & q250 probes!
    for var in ("sw", "swrev", "swrev3d"):
        for aa in (0.0, 1.4):
            aa_tag = f"aa{int(round(aa * 10)):02d}"
            # Locate or compute exact sw_gotoh_t548_bdw reference on full panel
            if bench == "cath":
                ref_dir = P.PANEL_ROOT / "sw" / "cath" / f"sw_{var}_vc_clean55_polymer_null_tier0_matched_kq_{aa_tag}"
                ref_tsv = ref_dir / "scores.tsv"
                ref_json = json.loads((P.PANEL_ROOT / "results" / "cath" / f"sw_{var}_vc_clean55_polymer_null_tier0_matched_kq_{aa_tag}.json").read_text())
                ref_roc5 = ref_json["q1000"]["roc5"]
                _, ref_raw = load_tsv_scores(es, ref_tsv)
            else:
                ref_tsv = bwork / f"ref_t548_mkq_q250_{var}_{aa_tag}.tsv"
                if not ref_tsv.exists():
                    flags_ref = ["--aa-weight", str(aa), "--csls", "0.0"]
                    if var in ("swrev", "swrev3d"):
                        flags_ref += ["--rev", "--comp-bias"]
                    if var == "swrev3d":
                        flags_ref += ["--rescore3d"]
                    with open(ref_tsv, "w") as fo:
                        subprocess.run(
                            [str(P.BIN_SW), str(coords_p), str(feat_p), str(tsv_mkq_full), "55"] + flags_ref,
                            check=True, env=env, stdout=fo, stderr=subprocess.DEVNULL
                        )
                ref_sc, ref_raw = load_tsv_scores(es, ref_tsv)
                ref_roc5, _ = compute_roc5_list(es, ref_sc)

            for prec in ("fp32", "int8"):
                probe_runs = 5 if prec == "int8" else 2
                # q64 probe
                k64 = f"sw_fast_{prec}_{var}_tier0_matched_kq_{aa_tag}_q64"
                out["methods"][k64] = run_cell(k64, tsv_mkq_64, prec, var, aa, warmup=1, runs=probe_runs)

                # q250 probe (if bench == cath, separate from q1000; if scope, q250 IS full panel!)
                out_full_tsv = bwork / f"out_{prec}_{var}_mkq_full_{aa_tag}.tsv"
                warmup_full = 1 if (prec == "int8" or nq_full == 250) else 0
                runs_full = probe_runs if nq_full == 250 else (3 if prec == "int8" else 1)
                kfull = f"sw_fast_{prec}_{var}_tier0_matched_kq_{aa_tag}_q{nq_full}"
                tj_full = run_cell(kfull, tsv_mkq_full, prec, var, aa, warmup=warmup_full, runs=runs_full, save_out=out_full_tsv)
                out["methods"][kfull] = tj_full

                if bench == "cath":
                    k250 = f"sw_fast_{prec}_{var}_tier0_matched_kq_{aa_tag}_q250"
                    out["methods"][k250] = run_cell(k250, tsv_mkq_250, prec, var, aa, warmup=1, runs=probe_runs)

                # Verify score & ROC5 parity on full panel!
                sc_mat, raw_arr = load_tsv_scores(es, out_full_tsv)
                roc5, ci95 = compute_roc5_list(es, sc_mat)
                d_roc5 = [float(roc5[lv] - ref_roc5[lv]) for lv in range(3)]
                max_abs_d_roc5 = float(max(abs(x) for x in d_roc5))

                pos_mask = ref_raw > 0
                # Account for sw_gotoh_t548_bdw default C++ cout 6-significant-digit formatting:
                raw_cout6 = np.array([float(f"{np.float32(x):.6g}") for x in raw_arr], dtype=np.float64)
                max_cout6_pos_diff = float(np.max(np.abs(raw_cout6[pos_mask] - ref_raw[pos_mask])))
                max_rel_pos_diff = float(np.max(np.abs(raw_arr[pos_mask] - ref_raw[pos_mask]) / np.maximum(1.0, np.abs(ref_raw[pos_mask]))))
                max_raw_pos_diff = float(np.max(np.abs(raw_arr[pos_mask] - ref_raw[pos_mask])))

                p_entry = {
                    "prec": prec,
                    "variant": var,
                    "aa_weight": aa,
                    "n_queries": nq_full,
                    "n_pairs": int(len(raw_arr)),
                    "scores_tsv": str(out_full_tsv),
                    "scores_sha256": P.sha256(out_full_tsv),
                    "ref_scores_tsv": str(ref_tsv),
                    "ref_scores_sha256": P.sha256(ref_tsv),
                    "ref_roc5": [float(x) for x in ref_roc5],
                    "roc5": [float(x) for x in roc5],
                    "ci95_cluster": ci95,
                    "delta_roc5": d_roc5,
                    "max_abs_delta_roc5": max_abs_d_roc5,
                    "max_cout6_matched_pos_diff": max_cout6_pos_diff,
                    "max_rel_pos_score_diff": max_rel_pos_diff,
                    "max_raw_pos_score_diff": max_raw_pos_diff,
                    "best_ms_per_query": tj_full["best_ms_per_query"],
                    "mean_ms_per_query": tj_full["mean_ms_per_query"],
                    "db_load_s": tj_full["db_load_s"],
                }
                out["parity_full_panel"][f"{prec}_{var}_{aa_tag}"] = p_entry
                print(
                    f"[sw:{bench}] {prec:4s} {var:7s} {aa_tag}: best={tj_full['best_ms_per_query']:6.2f} ms/q, "
                    f"mean={tj_full['mean_ms_per_query']:6.2f} ms/q, db={tj_full['db_load_s']:.2f}s, "
                    f"max|dROC5|={max_abs_d_roc5:.6f}, cout6_err={max_cout6_pos_diff:.2e}",
                    flush=True,
                )
                if prec == "fp32":
                    assert max_raw_pos_diff < 1e-4, f"fp32 raw pos parity failed: {p_entry}"
                    assert max_abs_d_roc5 < 1e-6, f"fp32 ROC5 parity failed: {p_entry}"
                else:
                    assert max_abs_d_roc5 <= 0.0015, f"int8 ROC5 parity exceeded 0.0015: {p_entry}"

        # Also benchmark int8 on fspref (q250) and exhaustive (q64) for Pareto curves
        for aa in (0.0, 1.4):
            aa_tag = f"aa{int(round(aa * 10)):02d}"
            kfsp = f"sw_fast_int8_{var}_fspref_{aa_tag}_q250"
            out["methods"][kfsp] = run_cell(kfsp, tsv_fsp_250, "int8", var, aa, warmup=1, runs=5)
            kexh = f"sw_fast_int8_{var}_exh_{aa_tag}_q64"
            out["methods"][kexh] = run_cell(kexh, tsv_exh_64, "int8", var, aa, warmup=1, runs=3)

    return out


def run_stock_lol_warm(bench, nq=64):
    es = P.make_evalset(bench)
    bd = P.BenchDataLocal(bench)
    q_idx = np.asarray([bd.di[q] for q in es.queries[:nq]], np.int32)
    b62 = P.b62_matrix_local()
    out = {}

    # 3Di on fspref (aa=0.0 and aa=1.4)
    t_load0 = time.perf_counter()
    bd3, feats3 = P.db_bench_local(bench, names=[es.ids[i] for i in es.gi])
    runner3 = T548.LolRunner(bd3, feats3, THREADS, lib=P.LIB_LOL)
    lol_b62_fs = P.stock_scaled_b62_local(with_x=True)
    load3_s = time.perf_counter() - t_load0
    fsp_lists = P.load_candset(bench, "fspref", bd, es)[:nq]
    # 1 warmup + 2 timed (aa=1.4 matched to Pareto panel)
    runner3.score(q_idx[:8], fsp_lists[:8], 1, 0, 1.4, lol_b62_fs,
                  cand_seeds=10, refine_seeds=3, multi_domain=0, mode=5)
    for aa, bmat in [(1.4, lol_b62_fs)]:
        aa_tag = f"aa{int(round(aa * 10)):02d}"
        secs3 = []
        for _ in range(2):
            t0 = time.perf_counter()
            runner3.score(q_idx, fsp_lists, 1, 0, aa, bmat,
                          cand_seeds=10, refine_seeds=3, multi_domain=0, mode=5)
            secs3.append(time.perf_counter() - t0)
        out[f"stock_lol_fspref_md0_3di_{aa_tag}_q{nq}"] = {
            "db_load_s": load3_s,
            "runs_seconds": secs3,
            "best_ms_per_query": 1000.0 * min(secs3) / nq,
            "mean_ms_per_query": 1000.0 * float(np.mean(secs3)) / nq,
        }

    # 0p vc_clean55_polymer_null on tier0_matched_kq (aa=1.4)
    t_load0 = time.perf_counter()
    feats55, p_pos, q_neg, _ = P.lol_feats_local(bench, "vc_clean55_polymer_null")
    runner0 = T548.LolRunner(bd, feats55, THREADS, lib=P.LIB_LOL)
    load0_s = time.perf_counter() - t_load0
    mkq_lists = P.load_candset(bench, "tier0_matched_kq", bd, es)[:nq]
    runner0.score(q_idx[:8], mkq_lists[:8], p_pos, q_neg, 1.4, b62,
                  cand_seeds=10, refine_seeds=3, multi_domain=0, mode=0)
    for aa in (1.4,):
        aa_tag = f"aa{int(round(aa * 10)):02d}"
        secs0 = []
        for _ in range(2):
            t0 = time.perf_counter()
            runner0.score(q_idx, mkq_lists, p_pos, q_neg, aa, b62,
                          cand_seeds=10, refine_seeds=3, multi_domain=0, mode=0)
            secs0.append(time.perf_counter() - t0)
        out[f"stock_lol_tier0_matched_kq_md0_polymer_null_{aa_tag}_q{nq}"] = {
            "db_load_s": load0_s,
            "runs_seconds": secs0,
            "best_ms_per_query": 1000.0 * min(secs0) / nq,
            "mean_ms_per_query": 1000.0 * float(np.mean(secs0)) / nq,
        }
    return out


def main():
    t_start = time.time()
    load_start = os.getloadavg()
    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS

    work = P.PANEL_ROOT / "speed_v2" / "work_stage2"
    work.mkdir(parents=True, exist_ok=True)

    res = {
        "host": os.uname().nodename,
        "threads": THREADS,
        "csls": 0.0,
        "foldseek_binary": str(fs),
        "foldseek_sha256": P.SHA_FS,
        "sw_t548_binary": str(P.BIN_SW),
        "sw_t548_sha256": P.SHA_SW,
        "sw_fast_binary": str(BIN_FAST),
        "sw_fast_sha256": P.sha256(BIN_FAST),
        "sw_fast_source": str(P.PANEL_ROOT / "speed_v2" / "sw_fast_0p.cpp"),
        "sw_fast_source_sha256": P.sha256(P.PANEL_ROOT / "speed_v2" / "sw_fast_0p.cpp"),
        "lib_lol": str(P.LIB_LOL),
        "lib_lol_sha256": P.SHA_LOL,
        "loadavg_start": list(load_start),
        "scope": {},
        "cath": {},
    }

    for bench in ("scope", "cath"):
        print(f"=== Stage-2 Benchmarks: {bench} ===", flush=True)
        res[bench]["foldseek"] = run_foldseek_benchmarks(fs, bench, work / "fs")
        res[bench]["sw_fast_0p"] = run_sw_fast_benchmarks(bench, work)
        res[bench]["stock_lol_warm"] = run_stock_lol_warm(bench, nq=64)

    res["loadavg_end"] = list(os.getloadavg())
    res["wall_seconds"] = time.time() - t_start
    out_p = P.PANEL_ROOT / "speed_v2" / "stage2_results.json"
    P.save_json(out_p, res)
    print(f"[stage2] Saved {out_p} in {res['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
