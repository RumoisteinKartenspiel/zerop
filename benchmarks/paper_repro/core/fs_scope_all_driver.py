#!/usr/bin/env python3
"""Exact Stock Foldseek on SCOPe40 all-vs-all (scope_all, 11,202 x 11,202, csls=0.0).

Sharded variant of fs_q1000_driver: the 11,202 alignable queries are split into
N query sub-DBs (scope_all_q{s}) created from scope_target via createsubdb.

  --phase shard   : `foldseek search --exhaustive-search 1 --max-seqs 11211 -e inf`
                    (or native `foldseek search` when --native) for ONE shard of
                    one cell; writes hits_q{s}.tsv + search_receipt_q{s}.json.
  --phase merge   : after all shards of a cell exist, stream-merge shard tsvs and
                    emit fs_type{at}_sb{sb}_cb1_exh_{bits,neglog_evalue,native_order}
                    cells under results/scope_all/ (and nativepref parity json).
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


def target_db():
    tdb = P.PREP_DIR / "db" / "scope_target"
    if not Path(str(tdb) + "_h").exists():
        tdb = P.T548.OUT / "prep" / "db" / "scope_target"
    return tdb


def shard_ranges(n_q, nsh):
    bounds = np.linspace(0, n_q, nsh + 1).astype(int)
    return [(int(bounds[i]), int(bounds[i + 1])) for i in range(nsh)]


def ensure_scope_all_shards(fs, es, nsh):
    """createsubdb scope_all_q{s} for each shard (idempotent, flocked)."""
    db_dir = P.PREP_DIR / "db"
    lock_p = db_dir / "scope_all_shards.lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        tdb = str(target_db())
        hdr = {k: v.rstrip(b"\x00").split()[0].decode()
               for k, v in P._db_entries(tdb + "_h").items()}
        aa_keys = set(P._db_entries(tdb))
        name2key = {v: k for k, v in hdr.items() if k in aa_keys}
        out = []
        for si, (a, b) in enumerate(shard_ranges(len(es.queries), nsh)):
            qdb = db_dir / f"scope_all_q{si}"
            if Path(str(qdb) + ".index").exists() and Path(str(qdb) + "_h.index").exists():
                out.append(qdb)
                continue
            keys = [name2key[q] for q in es.queries[a:b]]
            keys_p = db_dir / f"scope_all_q{si}.keys"
            tmp = Path(str(keys_p) + f".{os.getpid()}.tmp")
            tmp.write_text("".join(f"{k}\n" for k in keys))
            os.replace(tmp, keys_p)
            for comp in ("", "_ss", "_ca", "_h"):
                dst = Path(str(qdb) + comp)
                if dst.exists() and Path(str(dst) + ".index").exists():
                    continue
                run(P.fs_argv(fs, "createsubdb", keys_p, tdb + comp, dst,
                     "--subdb-mode", "0", "-v", "1"),
                    db_dir / f"scope_all_q{si}_createsubdb.log")
            out.append(qdb)
        return out


def run(cmd, log_path):
    with open(log_path, "a") as lf:
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)


def cell_dir(prefix, at, sb, cb):
    return P.PANEL_ROOT / "foldseek" / "scope_all" / f"{prefix}_type{at}_sb{sb}_cb{cb}"


def cell_shard(fs, es, qdb, tdb, at, sb, cb, shard, threads, native=False):
    prefix = "fs_nativepref" if native else "fs"
    od = cell_dir(prefix, at, sb, cb)
    od.mkdir(parents=True, exist_ok=True)
    res, work = od / f"res_q{shard}", od / f"work_q{shard}"
    tsv, seal = od / f"hits_q{shard}.tsv", od / f"search_receipt_q{shard}.json"
    cell = dict(bench="scope_all", alignment_type=at, structure_bits=sb,
                comp_bias=cb, candset=("native_pref" if native else "exh"),
                csls=0.0, shard=shard)
    if seal.exists() and tsv.exists():
        return
    cmd = P.fs_argv(fs, "search", qdb, tdb, res, work,
                    "--alignment-type", at,
                    "--sort-by-structure-bits", sb,
                    "--comp-bias-corr", cb, "-e", "inf",
                    "--threads", threads)
    if not native:
        cmd += ["--exhaustive-search", "1", "--max-seqs", str(es.N)]
    t0 = time.monotonic()
    run(cmd, od / f"search_q{shard}.log")
    elapsed = time.monotonic() - t0
    run(P.fs_argv(fs, "createtsv", qdb, tdb, res, tsv,
                  "--threads", threads), od / f"createtsv_q{shard}.log")
    P.save_json(seal, dict(cell=cell, argv=[str(x) for x in cmd], seconds=elapsed,
                           threads=threads, host=os.uname().nodename,
                           slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                           binary_sha256=P.SHA_FS,
                           qdb=str(qdb), tdb=str(tdb),
                           tsv=str(tsv), tsv_sha256=P.sha256(tsv)))


def merge_cell(fs, es, nsh, at, sb, cb, native=False):
    prefix = "fs_nativepref" if native else "fs"
    od = cell_dir(prefix, at, sb, cb)
    lock_p = od / "merge.lock"
    od.mkdir(parents=True, exist_ok=True)
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if (od / "complete.json").exists():
            return True
        seals = [od / f"search_receipt_q{s}.json" for s in range(nsh)]
        if not all(s.exists() for s in seals):
            return False
        scores = {k: np.full((len(es.queries), es.N), -np.inf, np.float64)
                  for k in ("bits", "neglog_evalue", "native_order")}
        qmap = {q: i for i, q in enumerate(es.queries)}
        seen = np.zeros(len(es.queries), np.int64)
        n_hits = 0
        zero_evals = 0
        for s in range(nsh):
            tsv = od / f"hits_q{s}.tsv"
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
        cell = dict(bench="scope_all", alignment_type=at, structure_bits=sb,
                    comp_bias=cb, candset=("native_pref" if native else "exh"),
                    csls=0.0, merged_shards=nsh)
        if native:
            P.save_json(od / "complete.json", dict(cell=cell, verified=True, hits=n_hits))
            print(f"[scope_all] {prefix}_type{at}_sb{sb}_cb{cb} merged ({n_hits} hits)", flush=True)
            return True
        tag = f"fs_type{at}_sb{sb}_cb{cb}_exh"
        for ranking, mat in scores.items():
            cov = P.coverage_stats(es, mat)
            if ranking == "bits":
                assert cov["listed_nonself_pairs"] == P.EXPECTED_PAIRS["scope_all"], cov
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
                    merged_shards=nsh,
                    printed_zero_evalues=zero_evals,
                    binary=str(fs),
                    binary_sha256=P.SHA_FS,
                    **cov,
                ),
            )
        P.save_json(od / "complete.json", dict(cell=cell, verified=True, hits=n_hits))
        print(f"[scope_all] {tag} merged ({n_hits} hits)", flush=True)
        return True


def verify_npz_vs_native(es, od):
    """Pair-set check: fspref_3di_scope_all.npz vs merged native-pref tsvs."""
    z = np.load(P.candset_npz_path("scope_all", "fspref"))
    flat, off = z["cand"], z["offsets"]
    npz_pairs = set()
    for r in range(len(es.queries)):
        for c in flat[off[r]:off[r + 1]]:
            npz_pairs.add(r * es.N + int(c))
    search_pairs = set()
    qmap = {q: i for i, q in enumerate(es.queries)}
    for tsv in sorted(od.glob("hits_q*.tsv")):
        with open(tsv) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if p[0] in qmap and p[1] != p[0] and p[1] in es.di:
                    search_pairs.add(qmap[p[0]] * es.N + es.di[p[1]])
    return dict(npz_pairs=len(npz_pairs), native_pairs=len(search_pairs),
                symmetric_diff=len(npz_pairs ^ search_pairs),
                verified=(npz_pairs ^ search_pairs) == set())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=["shards", "merge", "parity"])
    ap.add_argument("--nshards", type=int, default=4)
    ap.add_argument("--shard", type=int, default=None,
                    help="single shard id (phase=shards); default runs all")
    ap.add_argument("--native", action="store_true", help="native prefilter search (no --exhaustive-search)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "12")))
    args = ap.parse_args()

    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS, f"foldseek sha mismatch: {fs}"
    es = P.make_evalset("scope_all")
    tdb = target_db()
    qdbs = ensure_scope_all_shards(fs, es, args.nshards)

    if args.phase == "shards":
        shards = [args.shard] if args.shard is not None else list(range(args.nshards))
        for s in shards:
            for at in (0, 2):
                for sb in (0, 1):
                    cell_shard(fs, es, qdbs[s], tdb, at, sb, 1, s, args.threads,
                               native=args.native)
    elif args.phase == "merge":
        for at in (0, 2):
            for sb in (0, 1):
                ok = merge_cell(fs, es, args.nshards, at, sb, 1, native=args.native)
                print(f"[scope_all] merge {'nativepref' if args.native else 'exh'} "
                      f"type{at}_sb{sb}: {'done' if ok else 'waiting'}", flush=True)
    elif args.phase == "parity":
        od = cell_dir("fs_nativepref", 0, 0, 1)
        info = verify_npz_vs_native(es, od)
        P.save_json(P.PANEL_ROOT / "foldseek" / "scope_all" / "nativepref_parity.json", info)
        print("[scope_all] native-pref parity:", info, flush=True)


if __name__ == "__main__":
    main()
