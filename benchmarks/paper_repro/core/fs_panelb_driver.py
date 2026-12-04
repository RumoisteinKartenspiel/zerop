#!/usr/bin/env python3
"""Panel B Stock 3Di SW (sb=0) & swrev3d (sb=1) driver on {fspref, tier0_matched_kq, tier0_k1000}.

Constructs an exact MMseqs2 prefilter DB (DBTYPE_PREFILTER_RES = 7) from the target
candidate .npz and executes the frozen Stock Foldseek binary's `structurealign` + `createtsv`
directly so Stock 3Di SW/swrev3d is evaluated identically across BOTH fspref and tier0_matched_kq!
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P


def _name_to_dbkey(db_base):
    hdr = P._db_entries(str(db_base) + "_h")
    return {v.rstrip(b"\x00").split()[0].decode(): k for k, v in hdr.items()}


def build_mmseqs_pref_db(qdb, tdb, cand_npz_path, out_pref):
    """Write an MMseqs2 DBTYPE_PREFILTER_RES (7) database from a shortlist .npz."""
    import fcntl
    out_pref = Path(out_pref)
    out_pref.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out_pref) + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if Path(str(out_pref) + ".dbtype").exists() and Path(str(out_pref) + ".index").exists() and out_pref.exists():
            return
        q_n2k = _name_to_dbkey(qdb)
        t_n2k = _name_to_dbkey(tdb)

        z = np.load(cand_npz_path)
        flat = z["cand"]
        off = z["offsets"]
        queries = [x.decode() if isinstance(x, bytes) else str(x) for x in z["queries"]]
        targets = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
        t_keys = [t_n2k[nm] for nm in targets]

        # Sort entries by query dbKey (MMseqs2 index convention)
        q_items = sorted((q_n2k[q], r) for r, q in enumerate(queries))
        tmp_dat = Path(str(out_pref) + f".{os.getpid()}.dat.tmp")
        tmp_idx = Path(str(out_pref) + f".{os.getpid()}.idx.tmp")
        tmp_dbt = Path(str(out_pref) + f".{os.getpid()}.dbt.tmp")

        cur_off = 0
        idx_lines = []
        with open(tmp_dat, "wb") as fdat:
            for qk, r in q_items:
                cands = flat[off[r]:off[r + 1]]
                payload = "".join(f"{t_keys[int(c)]}\t100\t0\n" for c in cands).encode("ascii") + b"\x00"
                fdat.write(payload)
                idx_lines.append(f"{qk}\t{cur_off}\t{len(payload)}\n")
                cur_off += len(payload)

        tmp_idx.write_text("".join(idx_lines))
        tmp_dbt.write_bytes(struct.pack("<I", 7))  # Parameters::DBTYPE_PREFILTER_RES = 7

        os.replace(tmp_dat, out_pref)
        os.replace(tmp_idx, str(out_pref) + ".index")
        os.replace(tmp_dbt, str(out_pref) + ".dbtype")


def run_cmd(cmd, log_path):
    with open(log_path, "a") as lf:
        subprocess.run([str(x) for x in cmd], stdout=lf, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=["scope", "cath", "scope_q1000", "scope_all"])
    ap.add_argument("--candset", required=True, choices=["fspref", "tier0_matched_kq", "tier0_k1000"])
    ap.add_argument("--alignment-type", type=int, required=True, choices=[0, 2],
                    help="0 = 3Di only (aa=0.0), 2 = 3Di+AA (aa=1.4)")
    ap.add_argument("--structure-bits", type=int, required=True, choices=[0, 1],
                    help="0 = Stock 1D fwd-rev+cb SW, 1 = Stock swrev3d * sqrt(LDDT*TM)")
    ap.add_argument("--comp-bias", type=int, default=1, choices=[0, 1])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "32")))
    args = ap.parse_args()

    fs = P.BIN_FS if P.BIN_FS.exists() else (P.T548.OUT / "prep" / "foldseek")
    assert P.sha256(fs) == P.SHA_FS, f"foldseek sha mismatch: {fs}"
    es = P.make_evalset(args.bench)

    db_dir = P.PREP_DIR / "db"
    if not (db_dir / f"{P.data_bench(args.bench)}_target_h").exists():
        db_dir = P.T548.OUT / "prep" / "db"
    tdb = db_dir / f"{P.data_bench(args.bench)}_target"
    # scope_all queries = full gallery; the target db itself is the query db.
    qdb = tdb if args.bench == "scope_all" else db_dir / f"{args.bench}_queries"

    cand_npz = P.candset_npz_path(args.bench, args.candset)
    pref_db = P.PANEL_ROOT / "fs_prefdbs" / args.bench / f"pref_{args.candset}"
    build_mmseqs_pref_db(qdb, tdb, cand_npz, pref_db)

    tag = f"fs_type{args.alignment_type}_sb{args.structure_bits}_cb{args.comp_bias}_{args.candset}"
    od = P.PANEL_ROOT / "foldseek" / args.bench / tag
    od.mkdir(parents=True, exist_ok=True)
    if (od / "complete.json").exists():
        return

    aln_db = od / "aln"
    tsv = od / "hits.tsv"
    seal = od / "align_receipt.json"
    cell = dict(
        bench=args.bench,
        alignment_type=args.alignment_type,
        structure_bits=args.structure_bits,
        comp_bias=args.comp_bias,
        candset=args.candset,
        csls=0.0,
    )

    if not seal.exists():
        # Clean partial aln_db if any
        for p in od.glob("aln*"):
            p.unlink()
        cmd = P.fs_argv(
            fs, "structurealign", str(qdb), str(tdb), str(pref_db), str(aln_db),
            "--sub-mat", "aa:3di.out,nucl:3di.out",
            "--alignment-type", str(args.alignment_type),
            "--sort-by-structure-bits", str(args.structure_bits),
            "--comp-bias-corr", str(args.comp_bias),
            "--comp-bias-corr-scale", "0.5",
            "--alignment-mode", "3",
            "--gap-open", "aa:10,nucl:10",
            "--gap-extend", "aa:1,nucl:1",
            "--zdrop", "40",
            "-e", "inf",
            "--threads", str(args.threads),
        )
        t0 = time.monotonic()
        run_cmd(cmd, od / "structurealign.log")
        elapsed = time.monotonic() - t0
        run_cmd(P.fs_argv(fs, "createtsv", str(qdb), str(tdb), str(aln_db), str(tsv),
                 "--threads", str(args.threads)), od / "createtsv.log")
        P.save_json(seal, dict(
            cell=cell, argv=[str(x) for x in cmd], seconds=elapsed,
            threads=args.threads, host=os.uname().nodename,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            binary_sha256=P.SHA_FS, cand_npz=str(cand_npz),
            cand_npz_sha256=P.sha256(cand_npz),
            tsv=str(tsv), tsv_sha256=P.sha256(tsv),
        ))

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

    aa_w = 0.0 if args.alignment_type == 0 else 1.4
    for ranking, mat in scores.items():
        cov = P.coverage_stats(es, mat)
        P.emit("PANEL_FS_COVERAGE", dict(tag=tag, ranking=ranking, **cov))
        P.save_result(
            es.perq(mat), es, f"{tag}_{ranking}",
            dict(
                method="Stock Foldseek structurealign (Panel B shortlist)",
                cell=cell,
                ranking=ranking,
                aa_weight=aa_w,
                fold_clean=False,
                descriptor_taint=["3di"],
                cand_npz=str(cand_npz),
                cand_npz_sha256=P.sha256(cand_npz),
                tsv=str(tsv),
                tsv_sha256=P.sha256(tsv),
                printed_zero_evalues=zero_evals,
                binary=str(fs),
                binary_sha256=P.SHA_FS,
                **cov,
            ),
        )
    P.save_json(od / "complete.json", dict(cell=cell, verified=True, hits=n_hits))


if __name__ == "__main__":
    main()
