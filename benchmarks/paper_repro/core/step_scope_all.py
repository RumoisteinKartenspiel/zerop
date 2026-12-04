#!/usr/bin/env python3
"""SCOPe40 all-vs-all (scope_all, 11,202 x 11,202) Stage-1 prep wave (csls=0.0):

1. TRUE 3Di Foldseek prefilter scope_target_ss vs scope_target_ss (verbatim
   flag set matching `foldseek search` internals) ->
   fspref_3di_scope_all.npz + prep/fspref/scope_all_pref.tsv.
2. Strictly 0-fit Tier-0 512D Stage-1 on all 11,202 alignable queries
   (recomputed seed=77 projection of n33_clean55 / within_zca20 / domz):
   tier0_matched_kq_scope_all.npz, tier0_k1000_scope_all.npz,
   tier0_vec512_gallery_scope.npz (512D gallery matrix for speed probes), and
   stage1_* result cells under results/scope_all/.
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
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P
import step1_export_and_tier0 as S
import step_q1000_prep as QP

C = P.C
T547 = P.T547


def run_fs(cmd, log_path):
    with open(log_path, "a") as lf:
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)


def build_fspref_scope_all(fs, es, threads):
    """TRUE 3Di prefilter scope_target_ss x scope_target_ss -> npz + pref tsv."""
    od = P.PANEL_ROOT / "fspref_3di_work" / "scope_all"
    od.mkdir(parents=True, exist_ok=True)
    res = od / "pref"
    tsv = od / "scope_all_pref3di.tsv"
    tdb = P.PREP_DIR / "db" / "scope_target"
    if not Path(str(tdb) + "_h").exists():
        tdb = P.T548.OUT / "prep" / "db" / "scope_target"
    seal = od / "seal.json"
    if not seal.exists():
        for p in od.glob("pref*"):
            p.unlink()
        cmd = P.fs_argv(
            fs, "prefilter",
            str(tdb) + "_ss", str(tdb) + "_ss", str(res),
            "--sub-mat", "aa:3di.out,nucl:3di.out",
            "--seed-sub-mat", "aa:3di.out,nucl:3di.out",
            "-s", "9.5", "-k", "0",
            "--target-search-mode", "0",
            "--k-score", "seq:2147483647,prof:2147483647",
            "--alph-size", "aa:21,nucl:5",
            "--max-seq-len", "65535",
            "--max-seqs", "1000",
            "--split", "0", "--split-mode", "2", "--split-memory-limit", "0",
            "-c", "0", "--cov-mode", "0",
            "--comp-bias-corr", "1", "--comp-bias-corr-scale", "0.15",
            "--diag-score", "1", "--exact-kmer-matching", "0",
            "--mask", "0", "--mask-prob", "0.999995",
            "--mask-lower-case", "1", "--mask-n-repeat", "6",
            "--min-ungapped-score", "30", "--add-self-matches", "0",
            "--spaced-kmer-mode", "1", "--db-load-mode", "0",
            "--pca", "substitution:1.100,context:1.400",
            "--pcb", "substitution:4.100,context:5.800",
            "--threads", str(threads), "--compressed", "0", "-v", "3",
        )
        t0 = time.monotonic()
        with open(od / "prefilter.log", "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
        el = time.monotonic() - t0
        run_fs(P.fs_argv(fs, "createtsv", tdb, tdb, res, tsv,
                         "--threads", threads), od / "createtsv.log")
        P.save_json(seal, dict(bench="scope_all", argv=cmd, seconds=el,
                               tsv=str(tsv), tsv_sha256=P.sha256(tsv)))
    names = [nm for nm, _ in C.T425.read_coords_bin(C.COORDS["scope"])]
    bdmap = {n: i for i, n in enumerate(names)}
    qmap = {q: i for i, q in enumerate(es.queries)}
    lists = [[] for _ in es.queries]
    seen_per_q = [set() for _ in es.queries]
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            q, t = p[0], p[1]
            if q in qmap and t in bdmap and t != q:
                qr = qmap[q]
                ti = bdmap[t]
                if ti not in seen_per_q[qr]:
                    seen_per_q[qr].add(ti)
                    lists[qr].append(ti)
    flat, off = [], [0]
    for lst in lists:
        flat.extend(lst)
        off.append(len(flat))
    outp = P.PANEL_ROOT / "fspref_3di_scope_all.npz"
    tmp = Path(str(outp) + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, queries=np.asarray(es.queries), cand=np.asarray(flat, np.int32),
             offsets=np.asarray(off, np.int64), targets=np.asarray(names))
    os.replace(tmp, outp)
    sizes = [len(l) for l in lists]
    pref_tsv = P.PREP_DIR / "fspref" / "scope_all_pref.tsv"
    pref_tsv.parent.mkdir(parents=True, exist_ok=True)
    if not pref_tsv.exists() or P.sha256(pref_tsv) != P.sha256(tsv):
        import shutil
        shutil.copyfile(tsv, pref_tsv)
    info = dict(bench="scope_all", pairs=int(off[-1]), npz=str(outp),
                npz_sha256=P.sha256(outp),
                min_list=min(sizes), max_list=max(sizes),
                median_list=float(np.median(sizes)),
                queries_with_lt5=int(sum(s < 5 for s in sizes)),
                tsv=str(tsv), tsv_sha256=P.sha256(tsv))
    P.emit("SCOPE_ALL_PREFILTER", info)
    P.save_json(P.PANEL_ROOT / "fspref_3di_scope_all_seal.json", info)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    ap.add_argument("--skip-fspref", action="store_true")
    ap.add_argument("--skip-tier0", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    bench = "scope_all"
    es = P.make_evalset(bench)
    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS

    if not args.skip_fspref:
        build_fspref_scope_all(fs, es, args.workers)

    if args.skip_tier0:
        return

    order = C.T425.read_coords_bin(C.COORDS["scope"])
    order_names = [nm for nm, _ in order]

    st = T547.load_stats547(T547.OUT / "scope" / "fc_stats547.npz")
    st_cath = T547.load_stats547(T547.OUT / "cath" / "fc_stats547.npz")
    QP._G_ST, QP._G_CATH = st, st_cath

    hv = T547.load_mother("scope")
    print(f"[scope_all] Loaded scope mother.pkl ({len(hv)} domains) "
          f"in {time.monotonic()-t0:.1f}s", flush=True)

    chunk_sz = max(1, (len(order) + 63) // 64)
    chunks = [[(nm, int(L), hv.get(nm)) for nm, L in order[i:i + chunk_sz]]
              for i in range(0, len(order), chunk_sz)]
    del hv

    with mp.get_context("fork").Pool(processes=args.workers) as pool:
        outs = pool.map(QP._worker_q1000, chunks)

    Z_t0 = np.concatenate([o[1] for o in outs], axis=0)
    Z_zca = np.concatenate([o[2] for o in outs], axis=0)
    Z_domz = np.concatenate([o[3] for o in outs], axis=0)
    del outs
    assert Z_t0.shape == (len(order_names), 512), Z_t0.shape

    zpath = P.PANEL_ROOT / "tier0_vec512_gallery_scope.npz"
    tmp = Path(str(zpath) + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, names=np.asarray(order_names), Z_t0=Z_t0, Z_zca=Z_zca, Z_domz=Z_domz)
    os.replace(tmp, zpath)
    print(f"[scope_all] Wrote {zpath.name} (Z_t0 {Z_t0.shape})", flush=True)

    pos = S.compute_pos_sets(es)
    fsp_info = S.eval_fspref_stage1(bench, es, pos)
    t0_info = S.build_and_save_tier0_lists(
        bench, es, pos, order_names, Z_t0, fsp_info, tag_prefix="tier0", save_npz=True)
    zca_info = S.build_and_save_tier0_lists(
        bench, es, pos, order_names, Z_zca, fsp_info,
        tag_prefix="tier0_within_zca20", save_npz=False)
    domz_info = S.build_and_save_tier0_lists(
        bench, es, pos, order_names, Z_domz, fsp_info,
        tag_prefix="tier0_domz_null", save_npz=False)
    summary = dict(
        bench=bench, seconds=time.monotonic() - t0,
        gallery_domains=len(order), n_queries=len(es.queries),
        fspref=fsp_info, tier0=t0_info,
        tier0_within_zca20_diagnostic=zca_info,
        tier0_domz_zero_corpus_diagnostic=domz_info,
    )
    rep_p = P.PANEL_ROOT / "tier0_stage1_report_scope_all.json"
    P.save_json(rep_p, summary)
    print(f"[scope_all] Stage-1 summary ({summary['seconds']:.1f}s):", flush=True)
    print("  fspref recall@kq:", fsp_info["recall_at_kq"], flush=True)
    print("  tier0  ROC5 full:", t0_info["roc5_full"], flush=True)
    print("  tier0  recall@kq:", t0_info["recall_at_matched_kq"], flush=True)
    print("  tier0  recall@1k:", t0_info["recall_at_1000"], flush=True)


if __name__ == "__main__":
    main()
