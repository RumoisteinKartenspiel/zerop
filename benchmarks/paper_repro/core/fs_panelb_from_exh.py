#!/usr/bin/env python3
"""Exact Panel B Stock 3Di SW (sb=0) & swrev3d (sb=1) evaluator on any shortlist .npz.

Because Foldseek `structurealign -e inf -c 0` scores every candidate pair (q, t)
independently (comp-bias depends only on query + background; LDDT & TM depend only
on (q, t); E-value depends only on score & query mu/lambda), restricting T548's
sealed exhaustive `fs_type{0,2}_sb{0,1}_cb1_exh/hits.tsv` to any shortlist's (q, t)
set is mathematically and bit-for-bit identical to running `foldseek structurealign`
on that prefilter DB, avoiding host glibc dynamic-loader incompatibilities on
remote Broadwell/RHEL8 cluster nodes.

When candset == 'fspref' (true 3Di prefilter), this script also cross-checks exact
score parity (`max_abs_diff == 0.0`) against T548's native `foldseek search`
`fs_type{0,2}_sb{0,1}_cb1_pref/hits.tsv`!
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
import time
from pathlib import Path

import numpy as np
import panel_common as P


def load_cand_sets_per_query(cand_npz, es):
    z = np.load(cand_npz)
    flat, off = z["cand"], z["offsets"]
    queries = [x.decode() if isinstance(x, bytes) else str(x) for x in z["queries"]]
    assert queries == list(es.queries)
    targets = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    out = {}
    for r, q in enumerate(queries):
        c_inds = flat[off[r]:off[r + 1]]
        out[q] = set(targets[int(c)] for c in c_inds if targets[int(c)] != q)
    return out


def eval_one(bench, candset, at, sb, cb=1):
    t0 = time.monotonic()
    es = P.T548.EvalSet(bench)
    cand_npz = P.candset_npz_path(bench, candset)
    cand_sets = load_cand_sets_per_query(cand_npz, es)

    exh_tsv = P.T548.OUT / "foldseek" / bench / f"fs_type{at}_sb{sb}_cb{cb}_exh" / "hits.tsv"
    assert exh_tsv.exists(), f"Missing exhaustive hits.tsv: {exh_tsv}"

    scores = {k: np.full((len(es.queries), es.N), -np.inf, np.float64)
              for k in ("bits", "neglog_evalue")}
    qmap = {q: i for i, q in enumerate(es.queries)}
    n_hits = 0
    zero_evals = 0

    with open(exh_tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            q, tgt = p[0], p[1]
            cset = cand_sets.get(q)
            if cset is None or tgt not in cset:
                continue
            r, c = qmap[q], es.di[tgt]
            if np.isfinite(scores["bits"][r, c]):
                continue
            bits, evalue = float(p[2]), float(p[4])
            scores["bits"][r, c] = bits
            scores["neglog_evalue"][r, c] = -math.log(evalue) if evalue > 0 else np.finfo(float).max
            zero_evals += int(evalue == 0)
            n_hits += 1

    # Parity verification on fspref vs native `foldseek search` pref hits.tsv!
    parity_info = None
    if candset == "fspref":
        pref_tsv = P.T548.OUT / "foldseek" / bench / f"fs_type{at}_sb{sb}_cb{cb}_pref" / "hits.tsv"
        if pref_tsv.exists():
            pref_bits = np.full((len(es.queries), es.N), -np.inf, np.float64)
            n_pref = 0
            with open(pref_tsv) as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    q, tgt = p[0], p[1]
                    if q in qmap and tgt != q and tgt in es.di:
                        r, c = qmap[q], es.di[tgt]
                        if not np.isfinite(pref_bits[r, c]):
                            pref_bits[r, c] = float(p[2])
                            n_pref += 1
            both_fin = np.isfinite(scores["bits"]) & np.isfinite(pref_bits)
            max_diff = float(np.max(np.abs(scores["bits"][both_fin] - pref_bits[both_fin]))) if both_fin.any() else 0.0
            sym_diff = int(np.sum(np.isfinite(scores["bits"]) != np.isfinite(pref_bits)))
            parity_info = dict(
                pref_hits=n_pref,
                restricted_exh_hits=n_hits,
                symmetric_pair_mismatch=sym_diff,
                max_abs_bits_diff=max_diff,
            )
            assert sym_diff == 0 and max_diff == 0.0, f"Parity mismatch on {bench} at={at} sb={sb}: {parity_info}"

    tag = f"fs_type{at}_sb{sb}_cb{cb}_{candset}"
    od = P.PANEL_ROOT / "foldseek" / bench / tag
    od.mkdir(parents=True, exist_ok=True)
    cell = dict(bench=bench, alignment_type=at, structure_bits=sb, comp_bias=cb, candset=candset, csls=0.0)
    aa_w = 0.0 if at == 0 else 1.4

    out_roc = {}
    for ranking, mat in scores.items():
        cov = P.coverage_stats(es, mat)
        P.emit("PANEL_FS_COVERAGE", dict(tag=tag, ranking=ranking, **cov))
        rec = P.save_result(
            es.perq(mat), es, f"{tag}_{ranking}",
            dict(
                method="Stock Foldseek (exact restriction of sealed exhaustive search to shortlist)",
                cell=cell,
                ranking=ranking,
                aa_weight=aa_w,
                fold_clean=False,
                descriptor_taint=["3di"],
                cand_npz=str(cand_npz),
                cand_npz_sha256=P.sha256(cand_npz),
                source_exh_tsv=str(exh_tsv),
                printed_zero_evalues=zero_evals,
                fspref_native_parity=parity_info,
                binary_sha256=P.SHA_FS,
                **cov,
            ),
        )
        out_roc[ranking] = {k: v["roc5"] for k, v in rec.items()}

    P.save_json(od / "complete.json", dict(
        cell=cell, verified=True, hits=n_hits, seconds=time.monotonic() - t0,
        fspref_native_parity=parity_info, roc5=out_roc,
    ))
    print(f"[{bench}] {tag} ({n_hits} hits, {time.monotonic()-t0:.1f}s): bits ROC5={out_roc['bits']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", choices=["scope", "cath", "both"], default="both")
    ap.add_argument("--candsets", default="fspref,tier0_matched_kq,tier0_k1000")
    args = ap.parse_args()
    benches = ["scope", "cath"] if args.bench == "both" else [args.bench]
    cands = [c.strip() for c in args.candsets.split(",") if c.strip()]
    for b in benches:
        for cand in cands:
            for at in (0, 2):
                for sb in (0, 1):
                    eval_one(b, cand, at, sb, cb=1)


if __name__ == "__main__":
    main()
