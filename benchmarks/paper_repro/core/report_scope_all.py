#!/usr/bin/env python3
"""scope_all (11,202 x 11,202) final report: ROC1 + ROC5 + heldout10203 (csls=0.0).

For every cell with a usable score source this emits ROC1 and ROC5
(Fam/SFam/Fold, exclusive levels) on:
  - the full 11,202-query panel ("all")
  - the untouched 10,203-query slice ("heldout10203" = scope_all minus q1000)
with paired fold-cluster bootstrap 95% CIs (10,000 draws, seed 20261107).

Score sources:
  sw cells   : sw/scope_all/<tag>/scores_merged.npz (exh) or scores.tsv (candset)
  fs cells   : foldseek/scope_all/fs_<cell>/hits_q*.tsv (native exh)
               foldseek/scope_all_lbl/fs_<cell>_<candset>/hits.tsv (candset, lbl)
  stage-1    : tier0_vec512_gallery_scope.npz cosine + fspref_3di_scope_all.npz order
  LoL        : lol/scope_all/<tag>/scores_merged.npz (skipped when absent)

Writes results/scope_all_roc1_roc5_and_heldout10203.json.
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
import time
from pathlib import Path

import numpy as np
import panel_common as P
import conformal_c1c2 as CC

C = P.C
N_DRAW = 10000
EXPECTED = 11202 * 11201  # 125,473,602 non-self pairs


def heldout_idx(es):
    """scope_all minus q1000 -> 10,203 untouched queries (EvalSet order)."""
    import json as _json
    rec = _json.loads((P.DATA / "queue_v2/T097/scores/receipt.json").read_text())
    q1000 = set(rec["metadata"]["queries"])
    mask = np.array([q not in q1000 for q in es.queries], dtype=bool)
    return np.where(mask)[0]


def eval_matrix(name, S, es, idx_all, idx_held, draws_all, draws_held, extra=None):
    """ROC1+ROC5 for one score matrix on both panels."""
    pq = CC.perq_roc_multi(S, es, np.asarray(es.qi, np.int64), (1, 5))
    rec = dict(cell=name)
    for pname, idx, dr in (("all", idx_all, draws_all), ("heldout10203", idx_held, draws_held)):
        _, mult, ncl = dr
        sub = {}
        for n_fp, a in ((1, pq[1][idx]), (5, pq[5][idx])):
            bm = C.boot_mean(a, mult)
            sub[f"roc{n_fp}"] = dict(
                fam=float(np.nanmean(a[:, 0])), sfam=float(np.nanmean(a[:, 1])),
                fold=float(np.nanmean(a[:, 2])),
                ci95_cluster=[np.quantile(bm[:, k], [.025, .975]).tolist() for k in range(3)],
                eligible=[int(np.isfinite(a[:, k]).sum()) for k in range(3)])
        sub["n_queries"] = int(len(idx))
        sub["n_clusters"] = int(ncl)
        rec[pname] = sub
    if extra:
        rec.update(extra)
    return rec


def load_sw_cell(tag, es):
    """Merged npz preferred; else full-run scores.tsv -> dense matrix."""
    od = P.PANEL_ROOT / "sw" / "scope_all" / tag
    mp = od / "scores_merged.npz"
    if mp.exists():
        return np.load(mp)["scores"], f"npz:{mp}"
    tp = od / "scores.tsv"
    if tp.exists():
        S = np.full((len(es.queries), es.N), -np.inf, np.float64)
        qmap = {q: i for i, q in enumerate(es.queries)}
        n = 0
        with open(tp) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3 or p[0] not in qmap or p[1] not in es.di:
                    continue
                S[qmap[p[0]], es.di[p[1]]] = float(p[2])
                n += 1
        return S, f"tsv:{tp}:pairs={n}"
    return None, str(mp)


def load_fs_exh(at, sb, es):
    """Native exh cell -> bits matrix from shard hits_q*.tsv."""
    od = P.PANEL_ROOT / "foldseek" / "scope_all" / f"fs_type{at}_sb{sb}_cb1"
    if not od.exists():
        return None, str(od)
    qmap = {q: i for i, q in enumerate(es.queries)}
    S = np.full((len(es.queries), es.N), -np.inf, np.float64)
    n = 0
    for tsv in sorted(od.glob("hits_q*.tsv")):
        with open(tsv) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3 or p[0] not in qmap or p[1] not in es.di or p[1] == p[0]:
                    continue
                S[qmap[p[0]], es.di[p[1]]] = float(p[2])
                n += 1
    return S, f"tsv:{od}:pairs={n}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.monotonic()

    es = P.make_evalset("scope_all")
    idx_all = np.arange(len(es.queries))
    idx_held = heldout_idx(es)
    assert len(idx_held) == 10203, len(idx_held)
    draws_all = (idx_all, *C.cluster_draws(es.cluster[idx_all], N_DRAW))
    draws_held = (idx_held, *C.cluster_draws(es.cluster[idx_held], N_DRAW))

    cells = {}
    missing = []
    prov = {}

    def add(tag, S, src, extra=None):
        if S is None:
            missing.append(tag)
            print(f"[scope_all] SKIP {tag}: {src}", flush=True)
            return
        ex = dict(source=src)
        if extra:
            ex.update(extra)
        ex["listed_pairs"] = int(np.isfinite(S).sum())
        cells[tag] = eval_matrix(tag, S, es, idx_all, idx_held, draws_all, draws_held, ex)
        prov[tag] = src
        print(f"[scope_all] {tag}: ROC5 fold all={cells[tag]['all']['roc5']['fold']:.4f} "
              f"held={cells[tag]['heldout10203']['roc5']['fold']:.4f} "
              f"({time.monotonic()-t0:.0f}s)", flush=True)

    # --- SW cells: exh (merged npz) + candset (scores.tsv) ---
    for var in ("sw", "swrev", "swrev3d"):
        for aa in ("aa00", "aa14"):
            for cand in ("exh", "fspref", "tier0_matched_kq"):
                tag = f"sw_{var}_vc_clean55_{cand}_{aa}"
                S, src = load_sw_cell(tag, es)
                if S is not None and cand == "exh":
                    nonself = int(np.isfinite(S).sum())
                    assert nonself == EXPECTED, (tag, nonself)
                add(tag, S, src, dict(variant=var, arm="vc_clean55", candset=cand, aa=aa))

    # --- Control arms: swrev3d on tier0_matched_kq (polymer_null, unitless) ---
    for arm in ("vc_clean55_polymer_null", "vc_clean55_unitless"):
        for aa in ("aa00", "aa14"):
            tag = f"sw_swrev3d_{arm}_tier0_matched_kq_{aa}"
            S, src = load_sw_cell(tag, es)
            add(tag, S, src, dict(variant="swrev3d", arm=arm,
                                  candset="tier0_matched_kq", aa=aa))

    # --- Stock Foldseek exh (native shards; bits are identical across sb,
    #     so sb0/sb1 share the bits matrix) ---
    for at, aal in ((0, "aa00"), (2, "aa14")):
        S, src = load_fs_exh(at, 0, es)
        for sb in (0, 1):
            add(f"fs_type{at}_sb{sb}_cb1_exh_bits", S, src,
                dict(aligner="stock_foldseek", at=at, sb=sb, candset="exh", aa=aal))

    # --- Stock Foldseek candset (lbl structurealign hits) ---
    for at, aal in ((0, "aa00"), (2, "aa14")):
        for sb in (0, 1):
            for cand in ("fspref", "tier0_matched_kq"):
                tag = f"fs_type{at}_sb{sb}_cb1_{cand}_bits"
                S, src = CC.load_fs_hits_scores(
                    "scope_all", at, sb, cand, es,
                    root=P.PANEL_ROOT / "foldseek" / "scope_all_lbl")
                add(tag, S, src,
                    dict(aligner="stock_foldseek", at=at, sb=sb, candset=cand, aa=aal))

    # --- LoLAlign scope_all (if merged npz exists) ---
    for md in (0, 1):
        for aa in ("aa00", "aa14"):
            for cand in ("exh", "fspref", "tier0_matched_kq"):
                tag = f"lol_vc_clean55_md{md}_{aa}_{cand}"
                od = P.PANEL_ROOT / "lol" / "scope_all" / tag
                mp = od / "scores_merged.npz"
                if mp.exists():
                    add(tag, np.load(mp)["scores"], f"npz:{mp}",
                        dict(aligner="0p_lolalign", md=md, candset=cand, aa=aa))
                else:
                    missing.append(tag)

    # --- 2x2 prefilter x aligner table (swrev3d vs Stock FS sb1) ---
    tab22 = {}
    for cand in ("fspref", "tier0_matched_kq"):
        for aa, at in (("aa00", 0), ("aa14", 2)):
            for name, tag in (("0p swrev3d", f"sw_swrev3d_vc_clean55_{cand}_{aa}"),
                              ("Stock FS sb1", f"fs_type{at}_sb1_cb1_{cand}_bits")):
                if tag in cells:
                    r = cells[tag]["all"]
                    tab22[f"{cand}|{aa}|{name}"] = dict(
                        tag=tag, roc1=r["roc1"], roc5=r["roc5"])

    rep = dict(
        bench="scope_all", n_queries=len(es.queries), n_gallery=int(es.N),
        expected_nonself_pairs=EXPECTED,
        panels=dict(all=int(len(idx_all)), heldout10203=int(len(idx_held))),
        bootstrap=dict(method="paired fold-cluster bootstrap", n_draw=N_DRAW,
                       seed=C.BOOT_SEED, unit="query fold cluster"),
        seconds=round(time.monotonic() - t0, 1),
        cells=cells, prefilter_aligner_2x2=tab22, missing=missing,
        provenance=prov, label_receipt=es.label_receipt,
    )
    out = P.PANEL_ROOT / "results" / "scope_all_roc1_roc5_and_heldout10203.json"
    P.save_json(out, rep)
    print(f"[saved] {out} ({time.monotonic()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
