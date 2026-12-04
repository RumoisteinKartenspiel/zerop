#!/usr/bin/env python3
"""Exact Stock Foldseek on SCOPe40 q1000 (999 alignable queries, csls=0.0).

Two modes over the frozen stock binary (sha-pinned):
  --search exh  : `foldseek search --exhaustive-search 1 --max-seqs 11211 -e inf`
                  on the scope_q1000_queries subdb (999 queries x 11201 nonself).
                  Emits fs_type{at}_sb{sb}_cb1_exh_{bits,neglog_evalue,native_order}
                  result cells under results/scope_q1000/.
  --search pref : native `foldseek search` (default prefilter path inside search)
                  used ONLY as the verification anchor for the fspref candset
                  cell built by fs_panelb_driver (pairwise bits parity on shared
                  (q,t) pairs). Receipt + hits.tsv are kept; no result cell.

The scope_q1000_queries MMseqs2 subdb is created here (idempotent + flock) via
`foldseek createsubdb` from scope_target using the 999 alignable query db keys
in EvalSet order.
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
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P


def ensure_q1000_query_db(fs):
    """createsubdb scope_q1000_queries from scope_target (idempotent, flocked)."""
    db_dir = P.PREP_DIR / "db"
    qdb = db_dir / "scope_q1000_queries"
    lock_p = db_dir / "scope_q1000_queries.lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if Path(str(qdb) + ".index").exists() and Path(str(qdb) + "_h.index").exists():
            return qdb
        es = P.make_evalset("scope_q1000")
        tdb = db_dir / "scope_target"
        if not Path(str(tdb) + "_h").exists():
            tdb = P.T548.OUT / "prep" / "db" / "scope_target"
        tdb = str(tdb)
        hdr = {k: v.rstrip(b"\x00").split()[0].decode()
               for k, v in P._db_entries(tdb + "_h").items()}
        aa_keys = set(P._db_entries(tdb))
        name2key = {v: k for k, v in hdr.items() if k in aa_keys}
        keys = [name2key[q] for q in es.queries]
        assert len(keys) == 999
        keys_p = db_dir / "scope_q1000_queries.keys"
        tmp = Path(str(keys_p) + f".{os.getpid()}.tmp")
        tmp.write_text("".join(f"{k}\n" for k in keys))
        os.replace(tmp, keys_p)
        for comp in ("", "_ss", "_ca", "_h"):
            dst = Path(str(qdb) + comp)
            if dst.exists() and Path(str(dst) + ".index").exists():
                continue
            run([fs, "createsubdb", str(keys_p), tdb + comp, str(dst),
                 "--subdb-mode", "0", "-v", "1"],
                db_dir / "scope_q1000_createsubdb.log")
        return qdb


def run(cmd, log_path):
    with open(log_path, "a") as lf:
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)


def eval_cell(fs, es, qdb, tdb, at, sb, cb, threads):
    """Exhaustive search + createtsv + save_result cells for scope_q1000."""
    tag = f"fs_type{at}_sb{sb}_cb{cb}_exh"
    od = P.PANEL_ROOT / "foldseek" / "scope_q1000" / tag
    od.mkdir(parents=True, exist_ok=True)
    if (od / "complete.json").exists():
        return
    res, work, tsv, seal = od / "res", od / "work", od / "hits.tsv", od / "search_receipt.json"
    cell = dict(bench="scope_q1000", alignment_type=at, structure_bits=sb,
                comp_bias=cb, candset="exh", csls=0.0)
    if not seal.exists():
        cmd = [fs, "search", str(qdb), str(tdb), str(res), str(work),
               "--alignment-type", str(at),
               "--sort-by-structure-bits", str(sb),
               "--comp-bias-corr", str(cb), "-e", "inf",
               "--exhaustive-search", "1", "--max-seqs", str(es.N),
               "--threads", str(threads)]
        t0 = time.monotonic()
        run(cmd, od / "search.log")
        elapsed = time.monotonic() - t0
        run([fs, "createtsv", str(qdb), str(tdb), str(res), str(tsv),
             "--threads", str(threads)], od / "createtsv.log")
        P.save_json(seal, dict(
            cell=cell, argv=[str(x) for x in cmd], seconds=elapsed,
            threads=threads, host=os.uname().nodename,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            binary_sha256=P.SHA_FS,
            qdb=str(qdb), tdb=str(tdb), tsv=str(tsv), tsv_sha256=P.sha256(tsv)))
    scores = {k: np.full((len(es.queries), es.N), -np.inf, np.float64)
              for k in ("bits", "neglog_evalue", "native_order")}
    qmap = {q: i for i, q in enumerate(es.queries)}
    seen = np.zeros(len(es.queries), np.int64)
    n_hits = 0
    zero_evals = 0
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            q, tgt = p[0], p[1]
            if q not in qmap or tgt == q:
                continue
            r, c = qmap[q], es.di[tgt]
            if np.isfinite(scores["native_order"][r, c]):
                continue
            bits, evalue = float(p[2]), float(p[4])
            scores["bits"][r, c] = bits
            scores["neglog_evalue"][r, c] = -math.log(evalue) if evalue > 0 else np.finfo(float).max
            scores["native_order"][r, c] = -float(seen[r])
            seen[r] += 1
            zero_evals += int(evalue == 0)
            n_hits += 1
    aa_w = 0.0 if at == 0 else 1.4
    for ranking, mat in scores.items():
        cov = P.coverage_stats(es, mat)
        if ranking == "bits":
            assert cov["listed_nonself_pairs"] == P.EXPECTED_PAIRS["scope_q1000"], cov
            assert cov["queries_with_lt5_diff_fold_listed"] == 0, cov
        P.emit("PANEL_FS_COVERAGE", dict(tag=f"{tag}_{ranking}", ranking=ranking, **cov))
        P.save_result(
            es.perq(mat), es, f"{tag}_{ranking}",
            dict(
                method="Stock Foldseek search --exhaustive-search 1 (Panel A exhaustive)",
                cell=cell,
                ranking=ranking,
                aa_weight=aa_w,
                fold_clean=False,
                descriptor_taint=["3di"],
                qdb=str(qdb),
                tsv=str(tsv),
                tsv_sha256=P.sha256(tsv),
                printed_zero_evalues=zero_evals,
                binary=str(fs),
                binary_sha256=P.SHA_FS,
                **cov,
            ),
        )
    P.save_json(od / "complete.json", dict(cell=cell, verified=True, hits=n_hits))
    print(f"[scope_q1000] {tag} ({n_hits} hits)", flush=True)


def native_pref_search(fs, es, qdb, tdb, at, sb, cb, threads):
    """Native `foldseek search` (prefilter inside search) -> hits.tsv receipt."""
    tag = f"fs_nativepref_type{at}_sb{sb}_cb{cb}"
    od = P.PANEL_ROOT / "foldseek" / "scope_q1000" / tag
    od.mkdir(parents=True, exist_ok=True)
    if (od / "complete.json").exists():
        return od / "hits.tsv"
    res, work, tsv = od / "res", od / "work", od / "hits.tsv"
    cmd = [fs, "search", str(qdb), str(tdb), str(res), str(work),
           "--alignment-type", str(at),
           "--sort-by-structure-bits", str(sb),
           "--comp-bias-corr", str(cb), "-e", "inf",
           "--threads", str(threads)]
    t0 = time.monotonic()
    run(cmd, od / "search.log")
    elapsed = time.monotonic() - t0
    run([fs, "createtsv", str(qdb), str(tdb), str(res), str(tsv),
         "--threads", str(threads)], od / "createtsv.log")
    P.save_json(od / "search_receipt.json", dict(
        cell=dict(bench="scope_q1000", alignment_type=at, structure_bits=sb,
                  comp_bias=cb, candset="native_pref", csls=0.0),
        argv=[str(x) for x in cmd], seconds=elapsed, threads=threads,
        host=os.uname().nodename, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        binary_sha256=P.SHA_FS, tsv=str(tsv), tsv_sha256=P.sha256(tsv)))
    P.save_json(od / "complete.json", dict(verified=True))
    return tsv


def verify_npz_vs_native(es, native_tsv):
    """Symmetric pair-set difference: fspref_3di_scope_q1000.npz vs native
    `foldseek search` (prefilter inside search, type0/sb0/cb1) non-self hits."""
    z = np.load(P.candset_npz_path("scope_q1000", "fspref"))
    flat, off = z["cand"], z["offsets"]
    tgts = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    npz_pairs = set()
    for r in range(len(es.queries)):
        q = es.queries[r]
        for c in flat[off[r]:off[r + 1]]:
            t = tgts[int(c)]
            if t != q:
                npz_pairs.add((q, t))
    search_pairs = set()
    qset = set(es.queries)
    with open(native_tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] in qset and p[1] != p[0]:
                search_pairs.add((p[0], p[1]))
    return dict(npz_pairs=len(npz_pairs), native_pairs=len(search_pairs),
                symmetric_diff=len(npz_pairs ^ search_pairs),
                only_in_npz=len(npz_pairs - search_pairs),
                only_in_native=len(search_pairs - npz_pairs),
                verified=(npz_pairs ^ search_pairs) == set())


def verify_fspref_cell(es, native_tsv, at, sb, cb=1):
    """Bits parity of the fspref-candset structurealign cell vs native search."""
    panel_npz = P.PANEL_ROOT / "perq" / "scope_q1000" / f"fs_type{at}_sb{sb}_cb{cb}_fspref_bits.npz"
    if not panel_npz.exists():
        return dict(skipped=True, reason=f"{panel_npz.name} not yet produced")
    z = np.load(panel_npz)
    perq = z["perq"]
    native = {}
    with open(native_tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            native[(p[0], p[1])] = float(p[2])
    # Recover the fspref cell's pair scores: the saved perq is ROC5, not scores;
    # parity is evaluated on the shared-hit level instead via the structurealign
    # output dir's hits.tsv kept next to the result.
    sa_tsv = P.PANEL_ROOT / "foldseek" / "scope_q1000" / f"fs_type{at}_sb{sb}_cb{cb}_fspref" / "hits.tsv"
    if not sa_tsv.exists():
        return dict(skipped=True, reason=f"{sa_tsv} not yet produced")
    n_common = 0
    max_diff = 0.0
    with open(sa_tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            key = (p[0], p[1])
            if key in native:
                n_common += 1
                max_diff = max(max_diff, abs(float(p[2]) - native[key]))
    return dict(native_hits=len(native), fspref_cell_hits_checked=n_common,
                max_abs_bits_diff=max_diff, verified=(n_common > 0 and max_diff == 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search", required=True, choices=["exh", "pref", "both"])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "12")))
    args = ap.parse_args()

    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS, f"foldseek sha mismatch: {fs}"
    es = P.make_evalset("scope_q1000")
    qdb = ensure_q1000_query_db(fs)
    tdb = P.PREP_DIR / "db" / "scope_target"
    if not Path(str(tdb) + "_h").exists():
        tdb = P.T548.OUT / "prep" / "db" / "scope_target"

    parity = {}
    if args.search in ("exh", "both"):
        for at in (0, 2):
            for sb in (0, 1):
                eval_cell(fs, es, qdb, tdb, at, sb, 1, args.threads)
    if args.search in ("pref", "both"):
        for at in (0, 2):
            for sb in (0, 1):
                tsv = native_pref_search(fs, es, qdb, tdb, at, sb, 1, args.threads)
                parity[f"type{at}_sb{sb}"] = verify_fspref_cell(es, tsv, at, sb)
        tsv0 = P.PANEL_ROOT / "foldseek" / "scope_q1000" / "fs_nativepref_type0_sb0_cb1" / "hits.tsv"
        parity["npz_vs_native_type0_sb0"] = verify_npz_vs_native(es, tsv0)
        P.save_json(P.PANEL_ROOT / "foldseek" / "scope_q1000" / "nativepref_parity.json", parity)
        print("[scope_q1000] native-pref parity:", parity, flush=True)


if __name__ == "__main__":
    main()
