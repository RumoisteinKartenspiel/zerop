#!/usr/bin/env python3
"""Matched-hardware wall-clock Pareto benchmark (ms/query, csls=0.0).

Per bench (scope q250, cath q1000) on ONE host with --threads T, --runs R warm
runs each (best-of-R reported with mean):

  stage 0 createdb/featurize (one-time cost, ms/domain):
    - fs_createdb     : `foldseek createdb` on real CA PDBs (probe subset)
    - p0_featurize    : mother_block + extract_vc_clean55 rate
  stage 1 prefilter (ms/query):
    - fs_prefilter    : verbatim 3Di prefilter flags on probe query subdb
    - tier0_cos       : 0-fit Tier-0 512D cosine + top-matched-kq (in-process)
  stage 2 alignment (ms/query):
    - fs_search_{type0,type2}_sb1        : stock `foldseek search` (prefiltered)
    - fs_exh_{type0,type2}_sb1           : stock `foldseek search --exhaustive-search 1`
    - lol_{fspref,tier0_matched_kq}_md0  : Stock LoLAlign on shortlist (in-process)
    - p0_sw_{sw,swrev,swrev3d}_{fspref,tier0_matched_kq,exh}_{aa00,aa14}
                                       : 0p int8 SIMD Gotoh SW binary probe

Per-query latency is measured on a --probe-q query probe (same gallery), so
query-side cost is exact; wall totals scale linearly in n_queries.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import fcntl
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P
import step1_export_and_tier0 as S

C = P.C
T547 = P.T547


def run_timed(cmd, log_path):
    with open(log_path, "a") as lf:
        t0 = time.monotonic()
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)
        return time.monotonic() - t0


def best_mean(times):
    return dict(best=min(times), mean=float(np.mean(times)), runs=len(times))


def ensure_probe_qdb(fs, es, tdb, probe_q, work):
    """createsubdb of the first probe_q evalset queries (idempotent)."""
    qdb = work / f"probe{probe_q}_queries"
    if Path(str(qdb) + ".index").exists():
        return qdb
    lock = work / f"probe{probe_q}.lock"
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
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
            run_timed(P.fs_argv(fs, "createsubdb", keys_p, str(tdb) + comp,
                                str(qdb) + comp, "--subdb-mode", "0", "-v", "1"),
                      work / "probe_createdb.log")
        return qdb


def bench_db(bench):
    db_dir = P.PREP_DIR / "db"
    if not (db_dir / f"{P.data_bench(bench)}_target_h").exists():
        db_dir = P.T548.OUT / "prep" / "db"
    return db_dir / f"{P.data_bench(bench)}_target"


def load_gallery_tier0(bench, workers):
    """512D Tier-0 gallery matrix; cached at PANEL_ROOT/tier0_vec512_gallery_{bench}.npz."""
    p = P.PANEL_ROOT / f"tier0_vec512_gallery_{P.data_bench(bench)}.npz"
    if p.exists():
        z = np.load(p)
        return [str(x) for x in z["names"]], z["Z_t0"]
    order = C.T425.read_coords_bin(C.COORDS[P.data_bench(bench)])
    names = [nm for nm, _ in order]
    st = T547.load_stats547(T547.OUT / P.data_bench(bench) / "fc_stats547.npz")
    st_cath = T547.load_stats547(T547.OUT / "cath" / "fc_stats547.npz")
    import step_q1000_prep as QP
    QP._G_ST, QP._G_CATH = st, st_cath
    hv = T547.load_mother(P.data_bench(bench))
    chunk_sz = max(1, (len(order) + 63) // 64)
    chunks = [[(nm, int(L), hv.get(nm)) for nm, L in order[i:i + chunk_sz]]
              for i in range(0, len(order), chunk_sz)]
    del hv
    import multiprocessing as mp
    with mp.get_context("fork").Pool(processes=workers) as pool:
        outs = pool.map(QP._worker_q1000, chunks)
    Z = np.concatenate([o[1] for o in outs], axis=0)
    np.savez(p, names=np.asarray(names), Z_t0=Z)
    return names, Z


_G_ST = None


def _feat_probe_worker(chunk):
    st = _G_ST
    n = 0
    for nm, L, ent in chunk:
        if ent is None or len(ent[0]) != L:
            raise RuntimeError(nm)
        lift, n43, seg = ent
        S.extract_vc_clean55(lift, st["mom_mu"], st["mom_sd"])
        S.extract_n33_clean55(lift, n43, st["mom_mu"], st["mom_sd"])
        n += 1
    return n


def feat_probe(bench, n_dom, workers):
    """0p featurization wall rate (mother_block+extract) over first n_dom domains."""
    global _G_ST
    st = T547.load_stats547(T547.OUT / P.data_bench(bench) / "fc_stats547.npz")
    _G_ST = st
    order = C.T425.read_coords_bin(C.COORDS[P.data_bench(bench)])[:n_dom]
    hv = T547.load_mother(P.data_bench(bench))
    chunks = [[(nm, int(L), hv.get(nm)) for nm, L in order[i:i + 16]]
              for i in range(0, len(order), 16)]
    del hv
    import multiprocessing as mp
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(processes=workers) as pool:
        pool.map(_feat_probe_worker, chunks)
    el = time.monotonic() - t0
    return el, len(order)


def fs_createdb_probe(fs, pdb_dir, n_dom, threads, work, run_idx=0):
    """Stock `foldseek createdb` on the first n_dom real CA PDBs."""
    src = Path(pdb_dir)
    if not src.exists():
        src = P.PANEL_ROOT / "speed_pdb"
    sub = work / f"createdb_pdbs_{n_dom}"
    if not sub.exists():
        sub.mkdir(parents=True)
        for p in sorted(src.glob("*.pdb"))[:n_dom]:
            os.symlink(p.resolve(), sub / p.name)
    out = work / f"createdb_{n_dom}_r{run_idx}"
    for ext in ("", ".index", ".dbtype", ".lookup", ".source", "_h", "_h.index", "_h.dbtype",
                "_ss", "_ss.index", "_ss.dbtype", "_ca", "_ca.index", "_ca.dbtype"):
        fp = Path(str(out) + ext)
        if fp.exists():
            fp.unlink()
    el = run_timed(P.fs_argv(fs, "createdb", sub, out, "--threads", threads),
                   work / f"createdb_{n_dom}.log")
    return el, n_dom


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=["scope", "cath"])
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--probe-q", type=int, default=64)
    ap.add_argument("--probe-dom", type=int, default=512)
    ap.add_argument("--pdb-dir", default=str(P.DATA / "queue_v2" / "T450" / "ca_pdb"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    bench = args.bench
    T = args.threads
    es = P.make_evalset(bench)
    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS
    tdb = bench_db(bench)
    qdb = ensure_probe_qdb(fs, es, tdb, args.probe_q, work)
    nq = int(args.probe_q)
    rec = dict(bench=bench, threads=T, n_queries=len(es.queries), probe_q=nq,
               host=os.uname().nodename, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
               loadavg_at_start=os.getloadavg(),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               methods={})
    out_p = Path(args.out)
    prev = json.loads(out_p.read_text()) if out_p.exists() else {}
    prev[bench] = rec

    def note(name, stage, seconds, per, n_items=None):
        m = rec["methods"].setdefault(name, {})
        m.setdefault("runs_seconds", []).append(seconds)
        m["per"] = per
        m["best_s"] = min(m["runs_seconds"])
        m["mean_s"] = float(np.mean(m["runs_seconds"]))
        m["ms_per_query"] = 1000.0 * m["mean_s"] / nq if per == "query" else None
        m["ms_per_domain"] = 1000.0 * m["mean_s"] / float(n_items) if per == "domain" and n_items else None
        P.save_json(out_p, prev)

    # ---- stage 0 ----
    for r in range(args.runs):
        el, nd = fs_createdb_probe(fs, args.pdb_dir, args.probe_dom, T, work, run_idx=r)
        note("fs_createdb", 0, el, "domain", n_items=nd)
        el2, nd2 = feat_probe(bench, 128, T)
        note("p0_featurize", 0, el2, "domain", n_items=nd2)
        P.save_json(out_p, prev)

    # ---- stage 1: foldseek prefilter (verbatim flags) ----
    pref = work / "prefilter"
    pref.mkdir(exist_ok=True)
    for r in range(args.runs):
        res = pref / f"res_r{r}"
        cmd = P.fs_argv(
            fs, "prefilter", str(qdb) + "_ss", str(tdb) + "_ss", res,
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
            "--spaced-kmer-mode", "1", "--db-load-mode", "0",
            "--pca", "substitution:1.100,context:1.400",
            "--pcb", "substitution:4.100,context:5.800",
            "--compressed", "0", "-v", "3", "--threads", T)
        el = run_timed(cmd, pref / f"pref_r{r}.log")
        note("fs_prefilter", 1, el, "query")

    # ---- stage 1: tier0 cosine ----
    names, Z = load_gallery_tier0(bench, T)
    n2i = {n: i for i, n in enumerate(names)}
    qidx = np.array([n2i[q] for q in es.queries[:nq]], np.int32)
    kq = 1000
    for r in range(args.runs):
        t0 = time.monotonic()
        Scos = (Z[qidx] @ Z.T).astype(np.float64)
        Scos[np.arange(nq), qidx] = -np.inf
        for row in Scos:
            k = min(kq, len(row) - 1)
            p1 = np.argpartition(-row, k)[:k]
            _ = p1[np.argsort(-row[p1])]
        note("tier0_cos", 1, time.monotonic() - t0, "query")

    # ---- stage 2: stock foldseek search (native + exhaustive) ----
    for at in (0, 2):
        for mode in ("native", "exh"):
            for r in range(args.runs):
                res, w2 = work / f"fs_{mode}_t{at}_r{r}_res", work / f"fs_{mode}_t{at}_r{r}_w"
                cmd = P.fs_argv(fs, "search", qdb, tdb, res, w2,
                                "--alignment-type", at,
                                "--sort-by-structure-bits", 1,
                                "--comp-bias-corr", 1, "-e", "inf",
                                "--threads", T)
                if mode == "exh":
                    cmd += ["--exhaustive-search", "1", "--max-seqs", es.N]
                el = run_timed(cmd, work / f"fs_{mode}_t{at}_r{r}.log")
                note(f"fs_{mode}_type{at}_sb1", 2, el, "query")

    # ---- stage 2: LoLAlign on shortlists (in-process) ----
    import t548_common as T548
    bd = P.BenchDataLocal(bench)
    assert bd.N == es.Ng
    lol_b62 = P.stock_scaled_b62_local(with_x=True)
    for cand in ("fspref", "tier0_matched_kq"):
        full = P.load_candset(bench, cand, bd, es)
        probe_lists = [full[r] for r in range(nq)]
        q_idx = np.asarray([bd.di[q] for q in es.queries[:nq]], np.int32)
        if cand == "fspref":
            bd3, feats3 = P.db_bench_local(bench, names=[es.ids[i] for i in es.gi])
            runner3 = T548.LolRunner(bd3, feats3, T, lib=P.LIB_LOL)
            for r in range(args.runs):
                t0 = time.monotonic()
                runner3.score(q_idx, probe_lists, 1, 0, 0.0,
                              np.zeros((21, 21), np.float32),
                              cand_seeds=10, refine_seeds=3, multi_domain=0, mode=5)
                note("lol_fspref_md0_3di", 2, time.monotonic() - t0, "query")
        feats55, p_pos, q_neg, _ = P.lol_feats_local(bench, "vc_clean55")
        runner0 = T548.LolRunner(bd, feats55, T, lib=P.LIB_LOL)
        b62 = P.b62_matrix_local()
        for r in range(args.runs):
            t0 = time.monotonic()
            runner0.score(q_idx, probe_lists, p_pos, q_neg, 1.4, b62,
                          cand_seeds=10, refine_seeds=3, multi_domain=0, mode=0)
            note(f"lol_{cand}_md0_vc55_aa14", 2, time.monotonic() - t0, "query")

    # ---- stage 2: 0p sw binary on probe candsets ----
    dim = P.DIMS["vc_clean55"]
    feat_p = P.feat_bin_path(bench, "vc_clean55")
    coords_p = P.coords_0p_path(bench)
    all_idx = np.arange(bd.N, dtype=np.int32)
    for cand in ("exh", "fspref", "tier0_matched_kq"):
        if cand == "exh":
            clists = [np.delete(all_idx, bd.di[q]) for q in es.queries[:nq]]
        else:
            full = P.load_candset(bench, cand, bd, es)
            clists = [full[r] for r in range(nq)]
        tsv = work / f"probe_cands_{cand}.tsv"
        if not tsv.exists():
            with open(tsv, "w") as f:
                for q, lst in zip(es.queries[:nq], clists):
                    for t in lst:
                        f.write(f"{q}\t{bd.names[int(t)]}\n")
        for var in ("sw", "swrev", "swrev3d"):
            for aa in (0.0, 1.4):
                flags = ["--aa-weight", str(aa), "--csls", "0.0"]
                if var in ("swrev", "swrev3d"):
                    flags += ["--rev", "--comp-bias"]
                if var == "swrev3d":
                    flags += ["--rescore3d"]
                for r in range(args.runs):
                    cmd = [str(P.BIN_SW), str(coords_p), str(feat_p), str(tsv),
                           str(dim)] + flags
                    env = dict(os.environ, OMP_NUM_THREADS=str(T))
                    t0 = time.monotonic()
                    with open(os.devnull, "w") as dn:
                        subprocess.run(cmd, stdout=dn, stderr=subprocess.DEVNULL,
                                       check=True, env=env)
                    note(f"p0_{var}_{cand}_aa{int(round(aa*10)):02d}", 2,
                         time.monotonic() - t0, "query")

    rec["loadavg_at_finish"] = os.getloadavg()
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    P.save_json(out_p, prev)
    print(json.dumps({bench: {k: v.get("ms_per_query") for k, v in rec["methods"].items()}},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
