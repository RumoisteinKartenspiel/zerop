#!/usr/bin/env python3
"""Panel A & Panel B Gotoh SW driver (sw, swrev, swrev3d float + int-truncated parity, csls=0.0)."""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import fcntl
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P


def make_tag(variant, arm, candset, aa):
    return f"sw_{variant}_{arm}_{candset}_aa{int(round(aa * 10)):02d}"


def emit_all_variants_from_scores(es, scores_float, variant, arm, candset, aa, base_extra):
    """Save primary result; for swrev3d also emit exact Foldseek integer-truncated parity rankings."""
    tag = make_tag(variant, arm, candset, aa)
    cov = P.coverage_stats(es, scores_float)
    if candset == "exh":
        assert cov["listed_nonself_pairs"] == P.EXPECTED_PAIRS[es.bench], cov
        assert cov["queries_with_lt5_diff_fold_listed"] == 0, cov
    P.emit("PANEL_SW_COVERAGE", dict(tag=tag, **cov))
    P.save_result(es.perq(scores_float), es, tag, dict(ranking="float", **base_extra, **cov))

    if variant == "swrev3d":
        # 1) Foldseek half-bit scale int32 truncation: Matcher::result_t::score = int((score_coop / 2.1))
        #    Note: in structurealign.cpp, fwd-rev is int half-bits, multiplied by sqrt(lddt*tm) and cast to int.
        finite = np.isfinite(scores_float)
        scores_int_hb = np.full_like(scores_float, -np.inf)
        scores_int_hb[finite] = np.trunc(scores_float[finite] / 2.1)
        tag_hb = make_tag("swrev3d_int", arm, candset, aa)
        P.save_result(
            es.perq(scores_int_hb), es, tag_hb,
            dict(ranking="int_halfbit_trunc(score/2.1)", **base_extra, **cov),
        )
        # 2) Coop 2.1x scale int32 truncation diagnostic: int(score_coop)
        scores_int_1x = np.full_like(scores_float, -np.inf)
        scores_int_1x[finite] = np.trunc(scores_float[finite])
        tag_1x = make_tag("swrev3d_int1x", arm, candset, aa)
        P.save_result(
            es.perq(scores_int_1x), es, tag_1x,
            dict(ranking="int_coop_trunc(score)", **base_extra, **cov),
        )


def try_merge_shards(es, od, variant, arm, candset, aa, expected_shards):
    lock_p = od / "merge.lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if (od / "complete.json").exists():
            return True
        seals = sorted(glob.glob(str(od / "run_q*_*.json")))
        if len(seals) < expected_shards:
            return False
        exec_shas = set()
        for sp in seals:
            rec = json.loads(Path(sp).read_text())
            dig = rec.get("executed_binary_sha256") or rec.get("binary_sha256")
            if not dig:
                raise RuntimeError(f"Shard receipt missing executed_binary_sha256: {sp}")
            exec_shas.add(dig)
        if len(exec_shas) != 1:
            raise RuntimeError(f"Merged shards disagree on executed_binary_sha256: {sorted(exec_shas)}")
        executed_sha = next(iter(exec_shas))
        scores = np.full((len(es.queries), es.N), -np.inf, np.float64)
        n_rows = 0
        for npz_p in sorted(glob.glob(str(od / "scores_q*_*.npz"))):
            z = np.load(npz_p)
            rows = z["rows"]
            scores[rows] = z["scores"]
            n_rows += len(rows)
        assert n_rows == len(es.queries), (od, n_rows, len(es.queries))
        merged_npz = od / "scores_merged.npz"
        np.savez(merged_npz, scores=scores)
        cell = dict(bench=es.bench, arm=arm, candset=candset, aa=aa, variant=variant, csls=0.0, cb_window=40)
        base_extra = dict(
            method="0p GotohSW t548 (csls=0.0)",
            cell=cell,
            fold_clean=True,
            zero_corpus_scalars=(arm in ("n33_clean55_domz", "vc_clean55_domz")),
            descriptor_taint=[],
            merged_shards=len(seals),
            merged_scores=str(merged_npz),
            merged_scores_sha256=P.sha256(merged_npz),
            feat_bin=str(P.feat_bin_path(es.bench, arm)),
            feat_bin_sha256=P.sha256(P.feat_bin_path(es.bench, arm)),
            binary=str(P.BIN_SW),
            expected_binary_sha256=P.SHA_SW,
            executed_binary_sha256=executed_sha,
            binary_sha256=executed_sha,
        )
        emit_all_variants_from_scores(es, scores, variant, arm, candset, aa, base_extra)
        P.save_json(od / "complete.json", dict(cell=cell, verified=True, shards=len(seals)))
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=["scope", "cath", "scope_q1000", "scope_all"])
    ap.add_argument("--arm", required=True, choices=P.ARMS_0P)
    ap.add_argument("--candset", required=True, choices=["exh", "fspref", "tier0_matched_kq", "tier0_k1000"])
    ap.add_argument("--variant", required=True, choices=["sw", "swrev", "swrev3d"])
    ap.add_argument("--aa", type=float, required=True, choices=[0.0, 1.4])
    ap.add_argument("--q-range", default=None, help="a:b query slice (EvalSet order)")
    ap.add_argument("--expected-shards", type=int, default=4)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "32")))
    args = ap.parse_args()

    assert P.sha256(P.BIN_SW) == P.SHA_SW, f"sw binary sha mismatch: {P.BIN_SW}"
    es = P.make_evalset(args.bench)
    bd = P.BenchDataLocal(args.bench)
    assert bd.N == es.Ng
    assert [bd.names[i] for i in range(bd.N)] == [es.ids[i] for i in es.gi]

    tag = make_tag(args.variant, args.arm, args.candset, args.aa)
    od = P.PANEL_ROOT / "sw" / args.bench / tag
    od.mkdir(parents=True, exist_ok=True)

    if args.merge:
        ok = try_merge_shards(es, od, args.variant, args.arm, args.candset, args.aa, args.expected_shards)
        assert ok, f"Incomplete shards in {od}"
        return

    full_cands = P.load_candset(args.bench, args.candset, bd, es)
    if args.q_range:
        a, b = [int(x) for x in args.q_range.split(":")]
        q_rows = np.arange(a, b, dtype=np.int64)
        sfx = f"_q{a}_{b}"
    else:
        a, b = 0, len(es.queries)
        q_rows = np.arange(len(es.queries), dtype=np.int64)
        sfx = ""

    qnames = [es.queries[r] for r in q_rows]
    cand_lists = [full_cands[r] for r in q_rows]

    cands_tsv = od / f"cands{sfx}.tsv"
    if not cands_tsv.exists():
        tmp_c = Path(str(cands_tsv) + f".{os.getpid()}.tmp")
        with open(tmp_c, "w") as f:
            for q, lst in zip(qnames, cand_lists):
                for t in lst:
                    f.write(f"{q}\t{bd.names[int(t)]}\n")
        os.replace(tmp_c, cands_tsv)

    feat_p = P.feat_bin_path(args.bench, args.arm)
    coords_p = P.coords_0p_path(args.bench)
    dim = P.DIMS[args.arm]
    flags = ["--aa-weight", str(args.aa), "--csls", "0.0"]
    if args.variant in ("swrev", "swrev3d"):
        flags += ["--rev", "--comp-bias"]
    if args.variant == "swrev3d":
        flags += ["--rescore3d"]

    scores_tsv = od / f"scores{sfx}.tsv"
    seal_p = od / (f"run_q{a}_{b}.json" if args.q_range else "run_receipt.json")
    cell = dict(bench=args.bench, arm=args.arm, candset=args.candset, aa=args.aa,
                variant=args.variant, csls=0.0, cb_window=40)

    if not seal_p.exists():
        cmd = [str(P.BIN_SW), str(coords_p), str(feat_p), str(cands_tsv), str(dim)] + flags
        t0 = time.monotonic()
        with open(scores_tsv, "w") as out_f, open(od / f"run{sfx}.log", "w") as err_f:
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
            subprocess.run(cmd, stdout=out_f, stderr=err_f, check=True, env=env)
        elapsed = time.monotonic() - t0

        if args.q_range:
            sub_scores = np.full((len(q_rows), es.N), -np.inf, np.float64)
            local_map = {es.queries[r]: i for i, r in enumerate(q_rows)}
            with open(scores_tsv) as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    sub_scores[local_map[p[0]], es.di[p[1]]] = float(p[2])
            npz_p = od / f"scores_q{a}_{b}.npz"
            np.savez(npz_p, rows=q_rows, scores=sub_scores)
            P.save_json(seal_p, dict(
                cell=cell, shard=(a, b), seconds=elapsed, threads=args.threads,
                host=os.uname().nodename, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                expected_binary_sha256=P.SHA_SW, executed_binary_sha256=P.sha256(P.BIN_SW),
                binary_sha256=P.sha256(P.BIN_SW), feat_sha256=P.sha256(feat_p),
                scores_tsv=str(scores_tsv), scores_sha256=P.sha256(scores_tsv),
                npz=str(npz_p), npz_sha256=P.sha256(npz_p),
            ))
        else:
            P.save_json(seal_p, dict(
                cell=cell, seconds=elapsed, threads=args.threads,
                host=os.uname().nodename, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                expected_binary_sha256=P.SHA_SW, executed_binary_sha256=P.sha256(P.BIN_SW),
                binary_sha256=P.sha256(P.BIN_SW), feat_sha256=P.sha256(feat_p),
                scores_tsv=str(scores_tsv), scores_sha256=P.sha256(scores_tsv),
            ))

    if args.q_range:
        try_merge_shards(es, od, args.variant, args.arm, args.candset, args.aa, args.expected_shards)
        return

    if (od / "complete.json").exists():
        return

    scores = np.full((len(es.queries), es.N), -np.inf, np.float64)
    lddt_m = np.zeros((len(es.queries), es.N), np.float32) if args.variant == "swrev3d" else None
    tm_m = np.zeros((len(es.queries), es.N), np.float32) if args.variant == "swrev3d" else None
    qrow = {q: r for r, q in enumerate(es.queries)}
    n_pairs = 0
    with open(scores_tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            r, c = qrow[p[0]], es.di[p[1]]
            scores[r, c] = float(p[2])
            if args.variant == "swrev3d" and len(p) > 4:
                lddt_m[r, c] = float(p[3])
                tm_m[r, c] = float(p[4])
            n_pairs += 1

    if args.variant == "swrev3d":
        np.savez(od / "rescore_terms.npz", lddt=lddt_m, tm=tm_m)

    if not seal_p.exists():
        raise RuntimeError(f"Missing run receipt (rerun required): {seal_p}")
    seal_rec = json.loads(seal_p.read_text())
    executed_sha = seal_rec.get("executed_binary_sha256") or seal_rec.get("binary_sha256")
    if not executed_sha:
        raise RuntimeError(f"Run receipt missing executed_binary_sha256 (rerun required): {seal_p}")
    base_extra = dict(
        method="0p GotohSW t548 (csls=0.0)",
        cell=cell,
        fold_clean=True,
        zero_corpus_scalars=(args.arm in ("n33_clean55_domz", "vc_clean55_domz")),
        descriptor_taint=[],
        scores_tsv=str(scores_tsv),
        scores_sha256=P.sha256(scores_tsv),
        feat_bin=str(feat_p),
        feat_bin_sha256=P.sha256(feat_p),
        binary=str(P.BIN_SW),
        expected_binary_sha256=P.SHA_SW,
        executed_binary_sha256=executed_sha,
        binary_sha256=executed_sha,
    )
    emit_all_variants_from_scores(es, scores, args.variant, args.arm, args.candset, args.aa, base_extra)
    P.save_json(od / "complete.json", dict(cell=cell, verified=True, pairs=n_pairs))


if __name__ == "__main__":
    main()
