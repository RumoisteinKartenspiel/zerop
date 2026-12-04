#!/usr/bin/env python3
"""SCOPe40 q1000 prep wave (csls=0.0):

1. feat_vc_clean55_cathstats_scope.bin (55D): scope gallery vc_clean55 with the
   45D quadratic block standardized by CATH fc_stats547.npz mom_mu/mom_sd
   (zero SCOPe40 exposure even in the unlabeled scaler statistics).
2. scope_q1000_queries MMseqs2 subdb (999 alignable T097 queries, via
   fs_q1000_driver.ensure_q1000_query_db) + `foldseek prefilter -s 9.5
   --max-seqs 1000` -> fspref_3di_scope_q1000.npz + fspref/scope_q1000_pref.tsv.
3. Strictly 0-fit Tier-0 512D Stage-1 on q1000 (recomputed seed=77 projection of
   n33_clean55 / domz / within_zca20 variants): tier0_matched_kq_scope_q1000.npz,
   tier0_k1000_scope_q1000.npz, and stage1_* result cells under
   results/scope_q1000/.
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
import fs_q1000_driver as FQ

C = P.C
T547 = P.T547

_G_ST = None
_G_CATH = None


def _worker_q1000(chunk):
    st, cath = _G_ST, _G_CATH
    b_vcc = []
    z_t0, z_zca, z_domz = [], [], []
    for nm, L, ent in chunk:
        if ent is None or len(ent[0]) != L:
            raise RuntimeError(f"Missing or length-mismatched domain {nm} (L={L})")
        lift, n43, seg_m = ent
        u_vcc = S.extract_vc_clean55(lift, cath["mom_mu"], cath["mom_sd"])
        u_n33 = S.extract_n33_clean55(lift, n43, st["mom_mu"], st["mom_sd"])
        u_domz = S.extract_n33_clean55_domz(lift, n43, st)
        seg = np.asarray(seg_m, np.int32)
        v0, vz = S.tier0_vec512(u_n33, seg)
        vd, _ = S.tier0_vec512(u_domz, seg)
        b_vcc.append(np.ascontiguousarray(u_vcc, np.float32).tobytes())
        z_t0.append(v0)
        z_zca.append(vz)
        z_domz.append(vd)
    return (
        b"".join(b_vcc),
        np.stack(z_t0, axis=0),
        np.stack(z_zca, axis=0),
        np.stack(z_domz, axis=0),
    )


def run_fs(cmd, log_path):
    with open(log_path, "a") as lf:
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)


def build_fspref_q1000(fs, qdb, es, threads):
    """TRUE 3Di Foldseek prefilter on the _ss dbs (verbatim flag set matching
    `foldseek search` internals, per step1b_fix_true_fspref) ->
    fspref_3di_scope_q1000.npz + fspref/scope_q1000_pref3di.tsv."""
    od = P.PANEL_ROOT / "fspref_3di_work" / "scope_q1000"
    od.mkdir(parents=True, exist_ok=True)
    res = od / "pref"
    tsv = od / "scope_q1000_pref3di.tsv"
    tdb = P.PREP_DIR / "db" / "scope_target"
    if not Path(str(tdb) + "_h").exists():
        tdb = P.T548.OUT / "prep" / "db" / "scope_target"
    seal = od / "seal.json"
    if not seal.exists():
        for p in od.glob("pref*"):
            p.unlink()
        cmd = [
            str(fs), "prefilter",
            str(qdb) + "_ss", str(tdb) + "_ss", str(res),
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
        ]
        with open(od / "prefilter.log", "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
        with open(od / "createtsv.log", "w") as lf:
            subprocess.run([str(fs), "createtsv", str(qdb), str(tdb), str(res), str(tsv),
                            "--threads", str(threads)],
                           stdout=lf, stderr=subprocess.STDOUT, check=True)
        P.save_json(seal, dict(bench="scope_q1000", argv=cmd, tsv=str(tsv),
                               tsv_sha256=P.sha256(tsv)))
    order = C.T425.read_coords_bin(C.COORDS["scope"])
    names = [nm for nm, _ in order]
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
    outp = P.PANEL_ROOT / "fspref_3di_scope_q1000.npz"
    tmp = Path(str(outp) + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, queries=np.asarray(es.queries), cand=np.asarray(flat, np.int32),
             offsets=np.asarray(off, np.int64), targets=np.asarray(names))
    os.replace(tmp, outp)
    sizes = [len(l) for l in lists]
    pref_tsv = P.PREP_DIR / "fspref" / "scope_q1000_pref.tsv"
    pref_tsv.parent.mkdir(parents=True, exist_ok=True)
    if not pref_tsv.exists() or P.sha256(pref_tsv) != P.sha256(tsv):
        import shutil
        shutil.copyfile(tsv, pref_tsv)
    info = dict(bench="scope_q1000", pairs=int(off[-1]), npz=str(outp),
                npz_sha256=P.sha256(outp),
                min_list=min(sizes), max_list=max(sizes),
                median_list=float(np.median(sizes)),
                queries_with_lt5=int(sum(s < 5 for s in sizes)),
                tsv=str(tsv), tsv_sha256=P.sha256(tsv))
    P.emit("Q1000_PREFILTER", info)
    P.save_json(P.PANEL_ROOT / "fspref_3di_scope_q1000_seal.json", info)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "12")))
    ap.add_argument("--skip-feat", action="store_true")
    ap.add_argument("--skip-fspref", action="store_true")
    ap.add_argument("--skip-tier0", action="store_true")
    args = ap.parse_args()

    global _G_ST, _G_CATH
    t0 = time.monotonic()
    bench = "scope_q1000"
    es = P.make_evalset(bench)
    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS

    order = C.T425.read_coords_bin(C.COORDS["scope"])
    order_names = [nm for nm, _ in order]
    total_res = sum(int(L) for _, L in order)

    st = T547.load_stats547(T547.OUT / "scope" / "fc_stats547.npz")
    st_cath = T547.load_stats547(T547.OUT / "cath" / "fc_stats547.npz")
    _G_ST, _G_CATH = st, st_cath

    hv = T547.load_mother("scope")
    print(f"[q1000] Loaded scope mother.pkl ({len(hv)} domains, {total_res} res) "
          f"in {time.monotonic()-t0:.1f}s", flush=True)

    chunk_sz = max(1, (len(order) + 63) // 64)
    chunks = [[(nm, int(L), hv.get(nm)) for nm, L in order[i:i + chunk_sz]]
              for i in range(0, len(order), chunk_sz)]
    del hv

    with mp.get_context("fork").Pool(processes=args.workers) as pool:
        outs = pool.map(_worker_q1000, chunks)

    # 1) feat_vc_clean55_cathstats_scope.bin
    if not args.skip_feat:
        out_p = P.feat_bin_path("scope", "vc_clean55_cathstats")
        tmp_p = Path(str(out_p) + f".{os.getpid()}.tmp")
        with open(tmp_p, "wb") as f:
            for o in outs:
                f.write(o[0])
        os.replace(tmp_p, out_p)
        nbytes = out_p.stat().st_size
        assert nbytes == total_res * 55 * 4, (out_p, nbytes, total_res * 55 * 4)
        print(f"[q1000] Wrote {out_p.name} ({nbytes} B, sha={P.sha256(out_p)[:12]}...)", flush=True)

    Z_t0 = np.concatenate([o[1] for o in outs], axis=0)
    Z_zca = np.concatenate([o[2] for o in outs], axis=0)
    Z_domz = np.concatenate([o[3] for o in outs], axis=0)
    del outs

    # 2) q1000 subdb + native prefilter -> fspref_3di_scope_q1000.npz
    fsp_info = None
    if not args.skip_fspref:
        qdb = FQ.ensure_q1000_query_db(fs)
        build_fspref_q1000(fs, qdb, es, args.workers)

    # 3) Tier-0 stage1 eval + matched-kq / k1000 lists on q1000
    if not args.skip_tier0:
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
            bench=bench, seconds=time.monotonic() - t0, gallery_domains=len(order),
            n_queries=len(es.queries),
            fspref=fsp_info,
            tier0=t0_info,
            tier0_within_zca20_diagnostic=zca_info,
            tier0_domz_zero_corpus_diagnostic=domz_info,
        )
        rep_p = P.PANEL_ROOT / "tier0_stage1_report_scope_q1000.json"
        P.save_json(rep_p, summary)
        print(f"[q1000] Stage-1 summary ({summary['seconds']:.1f}s):", flush=True)
        print("  fspref recall@kq:", fsp_info["recall_at_kq"], flush=True)
        print("  tier0  ROC5 full:", t0_info["roc5_full"], flush=True)
        print("  tier0  recall@kq:", t0_info["recall_at_matched_kq"], flush=True)
        print("  tier0  recall@1k:", t0_info["recall_at_1000"], flush=True)


if __name__ == "__main__":
    main()
