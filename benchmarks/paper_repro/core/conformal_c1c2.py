#!/usr/bin/env python3
"""Fold-cluster conformal C1 + Stage-2 C2 (csls=0.0).

Exchangeability design: on SCOPe40 all-vs-all (11,202 queries, 1,194
folds) and CATH q1000 (999 queries, 263 topologies), partition WHOLE
fold/topology clusters 50/50 into calibration folds vs held-out test folds for
20 seeds (100..119). Calibration is at the fold-cluster level via
`cluster_ids_cal` with the exact `1/(G_cal + 1)` CRC slack inside
level_fnr_crc / fdr_crc (never the deprecated weighted "Hierarchical" FNR).

Stage-1 arms (score per query-gallery pair; csls=0.0):
  tier0                : seed-77 512D cosine, S(q,t) over full gallery
  tier0_domz           : Z_domz (n33_clean55_domz Tier-0, 0 corpus scalars)
  tier0_polymer_null   : Tier-0 built on vc_clean55_polymer_null 55D rows
                         zero-padded to 88D ([u55|0_33]) through the same
                         seed-77 projector (documented; 0 corpus scalars)
  fspref_native_order  : Foldseek native prefilter order (score = -rank)
  fspref_prefscore     : Foldseek prefilter score (where pref tsv exists)

Stage-1 C1 (conformal_k protocol, Ron 2026-10-21): raw dot-product s(q,t) with
per-query candidate depth K_q = |{t != q : s(q,t) >= lambda}| clipped to
[K_MIN=32, K_MAX=4096] (always align a few; speed cap). CRC is fit on the
CLIPPED-set Fold/SFam FNR loss (monotone in lambda), lambda* = largest
threshold with (n/(n+1))*Rhat + 1/(n+1) <= alpha over fold-cluster units.
Pure Fold-FNR alpha in {0.10,0.20,0.30}; pure SFam-FNR alpha in {0.10,0.20}.
Unclipped level_fnr_crc diagnostics sit at "{lv}@{a}"; the clipped-loss
conformal_k entries sit at "{lv}@{a}:clip32_4096" and drive every C1 set.

Stage-2 C2 (for C1 calibrated at Fold alpha in {0.10,0.20}):
  swrev3d_aa00 / swrev3d_aa14 : 0p swrev3d exh merged scores masked to C1 set
  lol_md{0,1}_aa{00,14}      : 0p LoLAlign merged scores (tier0_matched_kq
                               shortlist where exh LoLAlign does not exist)
  fs_type{0,2}_sb0_cb1_bits   : stock Foldseek structurealign bits on its own
                               fspref candidate pairs (restricted to C1 set)
  FNR at Fold {0.10,0.20} + SFam {0.10,0.20}; FDR at {0.05,0.10,0.20}
  (nonhomolog = different Fold/Topology) via BOTH Ron's Learn-Then-Test
  get_thresh_FDR (protein_conformal/util.py port, delta=0.5, N=100) AND the
  per-query monotone-envelope fdr_crc.

Downstream ROC comparator (conformal_k budget control): on held-out queries
the C1-clipped candidate set is reranked by each stage-2 score -> per-query
ROC1 + ROC5 (exclusive Fam/SFam/Fold, FP cutoff 1/5). Fixed-budget control:
K_fix = round(mean K_q over the SAME held-out rows) candidates by stage-1
score -> same rerank -> ROC1/ROC5, with a paired fold-cluster bootstrap on
the delta (2k draws). roc_full records the unmasked stage-2 ranking.

Outputs: results/conformal_fold_sfam_c1c2.json  (per-seed rows + mean/SD).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import math
import re
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import panel_common as P
import step1_export_and_tier0 as S1

sys.path.insert(0, _P("LIB"))
import conformal_crc as CRC  # noqa: E402

SEEDS = list(range(100, 120))
ALPHAS_FOLD = (0.10, 0.20, 0.30)
ALPHAS_SFAM = (0.10, 0.20)
ALPHAS_FDR = (0.05, 0.10, 0.20)
C2_FOLD_ALPHAS = (0.10, 0.20)
K_MIN, K_MAX = 32, 4096          # conformal_k clipped candidate depth
LTT_DELTA, LTT_N = 0.5, 100      # get_thresh_FDR defaults (protein_conformal)
BOOT_DRAWS = 2000                # paired fold-cluster bootstrap draws for ROC deltas

LEVEL_ARR = {"Family": "fam_arr", "Superfamily": "sfam_arr", "Fold": "fold_arr"}


# ---------------------------------------------------------------------------
# score-matrix builders
# ---------------------------------------------------------------------------
def es_space_scores(S_gal, order_names, es):
    es_idx = np.array([es.di[nm] for nm in order_names], dtype=np.int64)
    S = np.full((S_gal.shape[0], es.N), -np.inf, np.float32)   # float32 score arrays (peak-RAM cap)
    S[:, es_idx] = S_gal
    return S


def cosine_scores(Z_order, order_names, es):
    qidx = np.array([{nm: i for i, nm in enumerate(order_names)}[q] for q in es.queries])
    Zf = Z_order.astype(np.float32)
    S = Zf[qidx] @ Zf.T
    S[np.arange(len(es.queries)), qidx] = -np.inf
    return es_space_scores(S, order_names, es)


def quantize_unit(Z, bits):
    """Per-vector symmetric int{bits} quantization (int8: +-127, int4: +-7) of the Tier-0 512D
    vectors, dequantized and re-normalised to unit length before the cosine."""
    qmax = float(2 ** (bits - 1) - 1)
    Z = Z.astype(np.float32)
    scale = np.maximum(np.abs(Z).max(1, keepdims=True), 1e-12) / qmax
    Zq = np.clip(np.rint(Z / scale), -qmax, qmax) * scale
    return Zq / np.maximum(np.linalg.norm(Zq, axis=1, keepdims=True), 1e-12)


def load_tier0_scores(bench, key, es, workers=8, quant_bits=None):
    db = P.data_bench(bench)
    z = np.load(P.PANEL_ROOT / f"tier0_vec512_gallery_{db}.npz")
    if key in z.files:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in z["names"]]
        Z = z[key].astype(np.float32)
        if quant_bits:
            Z = quantize_unit(Z, quant_bits)
        return cosine_scores(Z, names, es)
    if key == "Z_domz":
        cache = P.PANEL_ROOT / f"tier0_vec512_domz_{db}.npz"
        if cache.exists():
            zc = np.load(cache)
            names = [str(x) for x in zc["names"]]
            return cosine_scores(zc["Z"].astype(np.float32), names, es)
        hv = P.T547.load_mother(db)
        order = C_ORDER(db)
        raw = np.frombuffer(P.feat_bin_path(bench, "n33_clean55_domz").read_bytes(), np.float32)
        off, chunks, names = 0, [], []
        for sid, L in order:
            L = int(L)
            X88 = np.array(raw[off * 88:(off + L) * 88].reshape(L, 88), copy=True)
            off += L
            names.append(sid)
            chunks.append((sid, hv[sid][2], X88))
        del hv, raw
        csz = max(1, (len(chunks) + workers - 1) // workers)
        parts = [chunks[i:i + csz] for i in range(0, len(chunks), csz)]
        with mp.get_context("fork").Pool(workers) as pool:
            outs = pool.map(_t0_poly_worker, parts)
        Z = np.concatenate(outs).astype(np.float32)
        np.savez(cache, names=np.asarray(names), Z=Z)
        return cosine_scores(Z.astype(np.float32), names, es)
    raise KeyError(key)


def _t0_poly_worker(chunk):
    out = []
    for nm, seg, X in chunk:
        L = len(X)
        if L < 5 or not np.isfinite(X).all():
            out.append(np.zeros(512, np.float32))
            continue
        if X.shape[1] == 88:
            X88 = X
        else:
            X88 = np.zeros((L, 88), np.float32)
            X88[:, :55] = X
        v, _ = S1.tier0_vec512(S1.l2n(X88), seg)
        out.append(v)
    return np.stack(out)


def build_polymer_null_tier0(bench, es, workers=8):
    """Tier-0 512D from vc_clean55_polymer_null rows zero-padded to 88D (seed-77)."""
    db = P.data_bench(bench)
    cache = P.PANEL_ROOT / f"tier0_vec512_polymer_null_{db}.npz"
    if cache.exists():
        z = np.load(cache)
        names = [str(x) for x in z["names"]]
        return cosine_scores(z["Z"].astype(np.float32), names, es), str(cache)
    t0 = time.monotonic()
    hv = P.T547.load_mother(db)
    order = C_ORDER(db)
    # 55D feat rows per domain (in coords order); seg from mother
    raw = np.frombuffer(P.feat_bin_path(bench, "vc_clean55_polymer_null").read_bytes(), np.float32)
    off = 0
    chunks = []
    names = []
    for i, (sid, L) in enumerate(order):
        L = int(L)
        X = np.array(raw[off * 55:(off + L) * 55].reshape(L, 55), copy=True)
        off += L
        seg = hv[sid][2]
        names.append(sid)
        chunks.append((sid, seg, X))
    del hv, raw
    csz = max(1, (len(chunks) + workers - 1) // workers)
    parts = [chunks[i:i + csz] for i in range(0, len(chunks), csz)]
    with mp.get_context("fork").Pool(workers) as pool:
        outs = pool.map(_t0_poly_worker, parts)
    Z = np.concatenate(outs).astype(np.float32)
    np.savez(cache, names=np.asarray(names), Z=Z)
    print(f"[tier0_polymer_null:{db}] Z {Z.shape} cached ({time.monotonic()-t0:.1f}s)", flush=True)
    return cosine_scores(Z.astype(np.float32), names, es), str(cache)


def C_ORDER(db):
    return P.C.T425.read_coords_bin(P.C.COORDS[db])


def load_fspref_scores(bench, es):
    """Foldseek stage-1: native order (-rank) matrix + prefscore matrix if a tsv exists."""
    z = np.load(P.candset_npz_path(bench, "fspref"))
    flat, off = z["cand"], z["offsets"]
    tgt = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    tgt_to_es = np.array([es.di[nm] for nm in tgt], dtype=np.int64)
    S_order = np.full((len(es.queries), es.N), -np.inf, np.float32)
    for r in range(len(es.queries)):
        c = tgt_to_es[flat[off[r]:off[r + 1]]]
        if len(c):
            S_order[r, c] = -np.arange(len(c), dtype=np.float64)
    # prefilter score tsv (optional)
    cands = [P.PREP_DIR / "fspref" / f"{bench}_pref.tsv",
             P.T548.OUT / "prep" / "fspref" / f"{bench}_pref.tsv",
             P.PANEL_ROOT / "fspref_3di_work" / P.data_bench(bench) / f"{P.data_bench(bench)}_pref3di.tsv"]
    S_pref = None
    src = None
    for tsv in cands:
        if tsv.exists() and tsv.stat().st_size > 1024:
            src = tsv
            break
    if src is not None:
        S_pref = np.full((len(es.queries), es.N), -np.inf, np.float32)
        qmap = {q: i for i, q in enumerate(es.queries)}
        with open(src) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3:
                    continue
                q, t = p[0], p[1]
                if q in qmap and t in es.di and t != q:
                    S_pref[qmap[q], es.di[t]] = float(p[2])
    return S_order, S_pref


def load_sw_merged(bench, variant, aa, arm="vc_clean55", es=None):
    p = P.PANEL_ROOT / "sw" / bench / f"sw_{variant}_{arm}_exh_aa{int(round(aa*10)):02d}" / "scores_merged.npz"
    if p.exists():
        return np.load(p)["scores"].astype(np.float32), str(p)
    if bench == "scope_q1000" and es is not None:
        # scope_q1000 queries are a subset of the scope_all queries over the same gallery: slice the
        # scope_all exhaustive matrix (same binary, same features, same candidate order).
        pa = P.PANEL_ROOT / "sw" / "scope_all" / f"sw_{variant}_{arm}_exh_aa{int(round(aa*10)):02d}" / "scores_merged.npz"
        if pa.exists():
            es_all = P.make_evalset("scope_all")
            assert es_all.N == es.N and list(es_all.di.items())[:50] == list(es.di.items())[:50]
            qmap = {q: i for i, q in enumerate(es_all.queries)}
            rows = np.array([qmap[q] for q in es.queries], dtype=np.int64)
            return np.load(pa, mmap_mode="r")["scores"][rows].astype(np.float32), f"{pa} [rows of scope_q1000]"
    return None, str(p)


def load_lol_merged(bench, md, aa, arm="vc_clean55", candset="tier0_matched_kq"):
    p = P.PANEL_ROOT / "lol" / bench / f"lol_{arm}_md{md}_aa{int(round(aa*10)):02d}_{candset}" / "scores_merged.npz"
    if not p.exists():
        return None, str(p)
    return np.load(p)["scores"].astype(np.float32), str(p)


def load_fs_hits_scores(bench, at, sb, candset="fspref", es=None, root=None):
    root = Path(root) if root else P.PANEL_ROOT / "foldseek" / bench
    tsv = root / f"fs_type{at}_sb{sb}_cb1_{candset}" / "hits.tsv"
    if not tsv.exists():
        return None, str(tsv)
    S = np.full((len(es.queries), es.N), -np.inf, np.float32)
    qmap = {q: i for i, q in enumerate(es.queries)}
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            q, t = p[0], p[1]
            if q in qmap and t in es.di and t != q:
                r, c = qmap[q], es.di[t]
                if not np.isfinite(S[r, c]):
                    S[r, c] = float(p[2])
    return S, str(tsv)


# ---------------------------------------------------------------------------
# evalset helpers
# ---------------------------------------------------------------------------
def build_pos(es):
    """hits[level][r] = sorted gallery cols (es space) sharing level label, excl self."""
    qidx = es.qi
    hits = {}
    for lv, attr in LEVEL_ARR.items():
        arr = getattr(es, attr)
        lq = arr[qidx]
        eq = arr[None, :] == lq[:, None]
        eq[np.arange(len(es.queries)), qidx] = False
        hits[lv] = [np.flatnonzero(eq[r]) for r in range(len(es.queries))]
    return hits


def nonhomolog_mask(es, level, n_q):
    arr = getattr(es, LEVEL_ARR[level])
    lq = arr[es.qi]
    return arr[None, :] != lq[:, None]


def cluster_split(es, seed):
    """50/50 whole-fold(topology) partition of query clusters."""
    rng = np.random.default_rng(seed)
    cl = np.asarray(es.cluster)
    uniq = np.unique(cl)
    rng.shuffle(uniq)
    half = len(uniq) // 2
    cal_folds = set(uniq[:half].tolist())
    cal_rows = np.array([r for r in range(len(es.queries)) if cl[r] in cal_folds], dtype=np.int64)
    test_rows = np.array([r for r in range(len(es.queries)) if cl[r] not in cal_folds], dtype=np.int64)
    return cal_rows, test_rows, len(cal_folds), len(uniq) - len(cal_folds)


# ---------------------------------------------------------------------------
# fold-cluster-weighted evaluation: the CRC guarantee is on the mean over
# held-out FOLD CLUSTERS of the within-cluster query mean, so every held-out metric
# is reported both cluster-weighted ("*_cw", the guaranteed estimand) and
# query-weighted (the legacy key).
# ---------------------------------------------------------------------------
def cluster_mean(vals, cl):
    """mean over unique clusters of the within-cluster mean of vals (cl aligned with vals)."""
    vals = np.asarray(vals, dtype=np.float64)
    cl = np.asarray(cl)
    if len(vals) == 0:
        return float("nan")
    _, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=vals)
    cnts = np.bincount(inv)
    return float((sums / cnts).mean())


def fnr_both(cand, hits_test, cl_test):
    """per-level {query-weighted FNR, cluster-weighted FNR, #eligible queries, #eligible clusters}."""
    q, cw, n_el, n_cl = {}, {}, {}, {}
    for lv in CRC.VALID_LEVELS:
        if lv not in hits_test:
            continue
        rows = [r for r, pos in enumerate(hits_test[lv]) if len(pos) > 0]
        vals = np.array([1.0 - float(cand[r, np.asarray(hits_test[lv][r], dtype=np.int64)].mean())
                         for r in rows])
        q[lv] = float(vals.mean()) if len(vals) else float("nan")
        cw[lv] = cluster_mean(vals, np.asarray(cl_test)[rows]) if len(vals) else float("nan")
        n_el[lv] = len(vals)
        n_cl[lv] = int(len(np.unique(np.asarray(cl_test)[rows]))) if len(vals) else 0
    return q, cw, n_el, n_cl


def evaluate_fnr_and_size(St, hits_test, lam, self_cols, cl_test):
    """CRC.evaluate_fnr_and_size + fold-cluster-weighted FNR (`fnr_cw`); same legacy keys."""
    lam = float(lam)
    cand = St >= lam
    for r, c in enumerate(self_cols):
        if 0 <= int(c) < cand.shape[1]:
            cand[r, int(c)] = False
    sizes = cand.sum(axis=1)
    q, cw, n_el, n_cl = fnr_both(cand, hits_test, cl_test)
    return dict(lambda_=lam, mean_k=float(sizes.mean()), median_k=float(np.median(sizes)),
                p90_k=float(np.percentile(sizes, 90)), fnr=q, fnr_cw=cw,
                recall={k: 1.0 - v for k, v in q.items()}, recall_cw={k: 1.0 - v for k, v in cw.items()},
                eligible=n_el, eligible_clusters=n_cl, n_queries=int(len(sizes)))


def summarize(rows, key):
    v = np.array([r[key] for r in rows], dtype=np.float64)
    return dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)),
                min=float(np.nanmin(v)), max=float(np.nanmax(v)), n=int(np.isfinite(v).sum()))


# ---------------------------------------------------------------------------
# core per-seed evaluation
# ---------------------------------------------------------------------------
def split_cal_folds(cal_cl, seed):
    """Disjoint 50/50 split of the calibration FOLDS (not queries) into a C1-calibration set and a
    C2-calibration set -> positions into cal_rows. lambda_1 is fit on the C1 folds only, so every
    C2 calibration unit's loss is a fixed function of (fold, lambda_1): exact two-stage C1->C2
    exchangeability."""
    rng = np.random.default_rng(10_000 + seed)
    uniq = np.unique(cal_cl)
    rng.shuffle(uniq)
    half = len(uniq) // 2
    c1_folds = set(uniq[:half].tolist())
    in_c1 = np.array([c in c1_folds for c in cal_cl])
    return np.flatnonzero(in_c1), np.flatnonzero(~in_c1)


def c1_fold_lambda(variant, Sc, rc, hits_c, a1, cl_c):
    """Fold-FNR CRC lambda_1 for C1 variant 'unclipped' (K_MIN=0, K_MAX=inf; primary) or
    'clip{K_MIN}_{K_MAX}' on the given calibration rows."""
    if variant == "unclipped":
        return CRC.level_fnr_crc(Sc, hits_c, a1, level="Fold", cluster_ids_cal=cl_c)
    return clipped_fnr_crc(Sc, rc, hits_c, a1, level="Fold", cluster_ids_cal=cl_c)


def c1_mask(variant, S, ranks, lam):
    if variant == "unclipped":
        return clipped_mask(S, ranks, lam, 0, math.inf)
    return clipped_mask(S, ranks, lam)


C1_VARIANTS = ("unclipped", f"clip{K_MIN}_{K_MAX}")   # unclipped = primary, clipped = optional


def run_seed(seed, es, hits, S1_arms, S2_arms, nh_fold, nh_sfam, keep_masks=False, c2_s1_arms=None):
    cal_rows, test_rows, g_cal, g_test = cluster_split(es, seed)
    cl = np.asarray(es.cluster)
    cal_cl, test_cl = cl[cal_rows], cl[test_rows]
    c1_pos, c2_pos = split_cal_folds(cal_cl, seed)
    self_cols = np.asarray(es.qi, dtype=np.int64)
    out = dict(seed=seed, g_cal=int(g_cal), g_test=int(g_test),
               n_cal=int(len(cal_rows)), n_test=int(len(test_rows)),
               c1c2_split=dict(n_cal_c1_queries=int(len(c1_pos)), n_cal_c2_queries=int(len(c2_pos)),
                               g_cal_c1=int(len(np.unique(cal_cl[c1_pos]))),
                               g_cal_c2=int(len(np.unique(cal_cl[c2_pos])))),
               stage1={}, stage2={}, roc={}, roc_full={})
    if keep_masks:
        out["c1_masks"] = {}
    hits_cal = {lv: [hits[lv][r] for r in cal_rows] for lv in hits}
    hits_test = {lv: [hits[lv][r] for r in test_rows] for lv in hits}
    hits_c1 = {lv: [hits_cal[lv][i] for i in c1_pos] for lv in hits}
    hits_c2 = {lv: [hits_cal[lv][i] for i in c2_pos] for lv in hits}
    cl_c1, cl_c2 = cal_cl[c1_pos], cal_cl[c2_pos]
    nh_cal2 = nh_fold[cal_rows[c2_pos]]
    nh_tst = nh_fold[test_rows]
    qi_test = self_cols[test_rows]

    for arm, S in S1_arms.items():
        Sc, St = S[cal_rows], S[test_rows]
        rc, rt = rank_index(Sc), rank_index(St)        # per-arm only (peak-RAM cap)
        for lv, alphas in (("Fold", ALPHAS_FOLD), ("Superfamily", ALPHAS_SFAM)):
            for a in alphas:
                # standalone Stage-1 C1 on ALL calibration folds. "{lv}@{a}" = UNCLIPPED (primary),
                # ":clip32_4096" = clipped (optional); both report query- and cluster-weighted test FNR
                crc = CRC.level_fnr_crc(Sc, hits_cal[lv], a, level=lv, cluster_ids_cal=cal_cl)
                ev = evaluate_fnr_and_size(St, hits_test, crc["lambda_"], qi_test, test_cl)
                out["stage1"].setdefault(arm, {})[f"{lv}@{a}"] = dict(crc=crc, test=ev)
                crc_c = clipped_fnr_crc(Sc, rc, hits_cal[lv], a, level=lv, cluster_ids_cal=cal_cl)
                ev_c = eval_clipped(St, rt, hits_test, crc_c["lambda_"], qi_test, test_cl)
                out["stage1"][arm][f"{lv}@{a}:clip{K_MIN}_{K_MAX}"] = dict(crc=crc_c, test=ev_c)
        # Stage-2: lambda_1 from the C1 folds only, C2 calibrated on the DISJOINT C2 folds
        for variant in (C1_VARIANTS if (c2_s1_arms is None or arm in c2_s1_arms) else ()):
            vsuf = "" if variant == "unclipped" else f":{variant}"
            for a1 in C2_FOLD_ALPHAS:
                c1 = c1_fold_lambda(variant, Sc[c1_pos], rc[c1_pos], hits_c1["Fold"], a1, cl_c1)
                lam1 = c1["lambda_"]
                mask_cal2 = c1_mask(variant, Sc[c2_pos], rc[c2_pos], lam1)
                mask_tst = c1_mask(variant, St, rt, lam1)
                for r, qr in enumerate(cal_rows[c2_pos]):
                    mask_cal2[r, int(self_cols[qr])] = False
                for r, c in enumerate(qi_test):
                    mask_tst[r, int(c)] = False
                if keep_masks:
                    out["c1_masks"][f"{arm}|C1Fold@{a1}{vsuf}"] = mask_tst.copy()
                c1_info = dict(crc=c1, n_cal_c1_units=c1["n_units"])
                for s2name, S2 in S2_arms.items():
                    Sc2 = np.where(mask_cal2, S2[cal_rows[c2_pos]], -np.inf)
                    St2 = np.where(mask_tst, S2[test_rows], -np.inf)
                    cell = dict(c1=c1_info)
                    for lv, alphas in (("Fold", (0.10, 0.20)), ("Superfamily", (0.10, 0.20))):
                        for a2 in alphas:
                            crc = CRC.level_fnr_crc(Sc2, hits_c2[lv], a2, level=lv, cluster_ids_cal=cl_c2)
                            ev = evaluate_fnr_and_size(St2, hits_test, crc["lambda_"], qi_test, test_cl)
                            cell[f"fnr_{lv}@{a2}"] = dict(crc=crc, test=ev)
                    for afd in ALPHAS_FDR:
                        crc = CRC.fdr_crc(Sc2, nh_cal2, afd, cluster_ids_cal=cl_c2)
                        ev = fdr_test(St2, nh_tst, crc["lambda_"], qi_test, test_cl)
                        cell[f"fdr_Fold@{afd}"] = dict(crc=crc, test=ev)
                        ltt = ltt_fdr_threshold(Sc2, ~nh_cal2, afd)
                        ev2 = fdr_test(St2, nh_tst, ltt["lhat"], qi_test, test_cl)
                        cell[f"ltt_fdr_Fold@{afd}"] = dict(ltt=ltt, test=ev2)
                    out["stage2"].setdefault(f"{arm}|{s2name}", {})[f"C1Fold@{a1}{vsuf}"] = cell
                    out["roc"].setdefault(f"{arm}|{s2name}", {})[f"C1Fold@{a1}{vsuf}"] = roc_cell(
                        rt, mask_tst, S2[test_rows], es, qi_test, test_cl, seed)
                    del Sc2, St2
        del Sc, St, rc, rt
    for s2name, S2 in S2_arms.items():
        S2t = np.array(S2[test_rows], copy=True)
        for r, c in enumerate(qi_test):
            S2t[r, int(c)] = -np.inf
        res = {}
        pq_all = perq_roc_multi(S2t, es, qi_test, (1, 5))
        for n_fp in (1, 5):
            res[f"roc{n_fp}"] = {lv: float(np.nanmean(pq_all[n_fp][:, k]))
                                 for k, lv in enumerate(("fam", "sfam", "fold"))}
        out["roc_full"][s2name] = res
        del S2t
    return out


def matched_topk(S_order, k, S2):
    """Stage-2 score masked to the top-k of the stage-1 order matrix."""
    n_q, N = S_order.shape
    out = np.full_like(S2, -np.inf)
    kk = min(k, N - 1)
    for r in range(n_q):
        row = S_order[r]
        fin = np.isfinite(row)
        if not fin.any():
            continue
        idx = np.flatnonzero(fin)
        top = idx[np.argsort(-row[idx])[:kk]]
        keep = np.isfinite(S2[r, top])
        out[r, top[keep]] = S2[r, top[keep]]
    return out


def fdr_test(St2, nh_test, lam, self_cols, cl_test):
    """Empirical FDR on held-out rows at threshold lam: query-weighted `mean_fdr` and
    fold-cluster-weighted `mean_fdr_cw`; empty sets count as FDP = 0 (frac_empty reported)."""
    cand = St2 >= float(lam)
    cand &= np.isfinite(St2)
    for r, c in enumerate(self_cols):
        if 0 <= int(c) < cand.shape[1]:
            cand[r, int(c)] = False
    n_ret = cand.sum(1)
    n_fp = (cand & nh_test).sum(1)
    fdrs = np.where(n_ret > 0, n_fp / np.maximum(n_ret, 1), 0.0)
    return dict(lambda_=float(lam), mean_fdr=float(fdrs.mean()),
                mean_fdr_cw=cluster_mean(fdrs, cl_test),
                mean_k=float(n_ret.mean()), frac_empty=float((n_ret == 0).mean()),
                n_queries=int(len(fdrs)))


# ---------------------------------------------------------------------------
# conformal_k clipped candidate sets (K_q in [K_MIN, K_MAX]) + LTT + ROC
# ---------------------------------------------------------------------------
def rank_index(S):
    """rank[r,c] = 1-based rank of col c in row r under (score desc, col asc) ties."""
    n, N = S.shape
    order = np.argsort(-S, axis=1, kind="stable")
    ranks = np.empty((n, N), np.int32)
    rows = np.broadcast_to(np.arange(n)[:, None], (n, N))
    ranks[rows, order] = np.broadcast_to(np.arange(1, N + 1, dtype=np.int32)[None, :], (n, N))
    return ranks


def clipped_mask(S, ranks, lam, k_min=K_MIN, k_max=K_MAX):
    """C_q(lam): finite-score entries with rank<=k_max and (s>=lam or rank<=k_min)."""
    fin = np.isfinite(S)
    return fin & (((S >= lam) & (ranks <= k_max)) | (ranks <= k_min))


def topk_mask(ranks, k):
    return (ranks >= 1) & (ranks <= max(1, int(k)))


def clipped_fnr_crc(scores_cal, ranks_cal, pos_indices_cal, alpha, *,
                    level, cluster_ids_cal, k_min=K_MIN, k_max=K_MAX):
    """CRC lambda for the CLIPPED candidate set (conformal_k Amendment 1 loss).

    Positive p of query q is missed iff rank_p > k_max OR (s_p < lam AND rank_p > k_min);
    monotone non-increasing in lam, so the exact-breakpoint CRC applies.
    """
    scores_cal = np.asarray(scores_cal)
    use = [r for r, pos in enumerate(pos_indices_cal) if len(pos) > 0]
    if not use:
        raise ValueError(f"No {level}-eligible calibration queries")
    pos_scores, always, npos = [], [], []
    for r in use:
        p = np.asarray(pos_indices_cal[r], dtype=np.int64)
        rk = ranks_cal[r, p]
        s = scores_cal[r, p]
        band = (rk > k_min) & (rk <= k_max)
        pos_scores.append(np.sort(s[band]))
        always.append(int((rk > k_max).sum()))
        npos.append(len(p))
    finite_pos = np.concatenate([s[np.isfinite(s)] for s in pos_scores])
    grid = np.r_[-np.inf, np.unique(finite_pos), np.inf]
    q_losses = np.empty((len(use), len(grid)), dtype=np.float64)
    for i, s in enumerate(pos_scores):
        q_losses[i] = (always[i] + np.searchsorted(s, grid, side="left")) / float(npos[i])
    unit_losses, n_units = CRC._aggregate_clusters(q_losses, use, cluster_ids_cal)
    upper = (unit_losses.sum(axis=0) + 1.0) / (float(n_units) + 1.0)
    feasible = np.flatnonzero(upper <= alpha)
    j = int(feasible[-1]) if len(feasible) > 0 else 0
    return dict(level=level, alpha=float(alpha), lambda_=float(grid[j]),
                n_units=int(n_units),
                unit_type="fold_cluster" if cluster_ids_cal is not None else "query",
                n_eligible_queries=len(use), n_total_queries=len(pos_indices_cal),
                calibration_fnr=float(unit_losses[:, j].mean()),
                calibration_query_fnr=float(q_losses[:, j].mean()),
                crc_upper=float(upper[j]), certified=bool(len(feasible) > 0),
                k_min=k_min, k_max=k_max, loss="clipped_set_fnr",
                full_set_fallback=not len(feasible))


def eval_clipped(St, ranks_t, hits_test, lam, self_cols, cl_test, k_min=K_MIN, k_max=K_MAX):
    """Held-out FNR (query- and cluster-weighted) + K_q stats for the clipped candidate set at lam."""
    lam = float(lam)
    mask = clipped_mask(St, ranks_t, lam, k_min, k_max)
    for r, c in enumerate(self_cols):
        if 0 <= int(c) < mask.shape[1]:
            mask[r, int(c)] = False
    n_thresh = ((St >= lam) & np.isfinite(St)).sum(1)
    sizes = mask.sum(1)
    q, cw, n_el, n_cl = fnr_both(mask, hits_test, cl_test)
    return dict(lambda_=lam, mean_k=float(sizes.mean()),
                median_k=float(np.median(sizes)), p90_k=float(np.percentile(sizes, 90)),
                max_k=int(sizes.max()),
                frac_at_kmin=float((n_thresh < k_min).mean()),
                frac_at_kmax=float((n_thresh > k_max).mean()),
                fnr=q, fnr_cw=cw, eligible=n_el, eligible_clusters=n_cl, n_queries=int(len(sizes)))


def _clt_p_value(r_hat, std_hat, n, alpha):
    return 0.5 * (1.0 + math.erf(((r_hat - alpha) / (std_hat / math.sqrt(n))) / math.sqrt(2.0)))


def ltt_fdr_threshold(sims_cal, labels_cal, alpha, delta=LTT_DELTA, N=LTT_N):
    """Port of protein_conformal/util.py get_thresh_FDR (2-D branch).

    Learn-Then-Test FDR control: per-query loss L_q(lam) = FP_q/max(|C_q|,1);
    risk(lam) = mean_q L_q; CLT p-value vs alpha; lhat = smallest lambda with
    every lambda >= it p <= delta. The [0,1] clamp in the original is cosine
    specific and is NOT applied (alignment scores are unbounded); -inf masked
    entries are excluded from the lambda grid and never count as discoveries.
    """
    sims = np.asarray(sims_cal)
    labels = np.asarray(labels_cal, dtype=bool)
    fin = np.isfinite(sims)
    if not fin.any():
        return dict(lhat=float("inf"), cal_risk=0.0, n=int(len(labels)), grid=None)
    lambdas = np.linspace(float(sims[fin].min()), float(sims[fin].max()), N)
    n = len(labels)
    risks = np.empty(N)
    stds = np.empty(N)
    for j, lam in enumerate(lambdas):
        lam = float(lam)
        td = (sims >= lam).sum(1)
        fd = (~labels & (sims >= lam)).sum(1)
        per_q = fd / np.maximum(td, 1)
        risks[j] = per_q.mean()
        stds[j] = max(per_q.std(), 1e-6)
    pvals = np.array([_clt_p_value(r, s, n, alpha) for r, s in zip(risks, stds)])
    below = pvals <= delta
    ok_all = np.array([np.all(below[j:]) for j in range(N)])
    lhat = float(lambdas[int(np.argmax(ok_all))])
    return dict(lhat=lhat, cal_risk=float(risks[int(np.argmax(ok_all))]),
                n=int(n), grid=dict(lo=float(lambdas[0]), hi=float(lambdas[-1]), N=N))


def perq_roc_multi(S, es, qi, cutoffs=(1, 5)):
    """{n_fp: (n_q,3)} exclusive fam/sfam/fold ROC at each FP cutoff (perq_roc5 math)."""
    n_q, N = S.shape
    order = np.argsort(-S, axis=1, kind="stable")
    outs = {n_fp: np.full((n_q, 3), np.nan) for n_fp in cutoffs}
    for r in range(n_q):
        o = order[r]
        qf, qs, qd = es.fam_arr[qi[r]], es.sfam_arr[qi[r]], es.fold_arr[qi[r]]
        is_f = es.fam_arr[o] == qf
        is_s = (es.sfam_arr[o] == qs) & ~is_f
        is_d = (es.fold_arr[o] == qd) & (es.sfam_arr[o] != qs)
        negs = np.flatnonzero(es.fold_arr[o] != qd)
        for k, m in enumerate((is_f, is_s, is_d)):
            n_tot = int(m.sum())
            if n_tot <= 0:
                continue
            cs = np.cumsum(m)
            for n_fp in cutoffs:
                fp = negs[:n_fp]
                s_tp = float(cs[fp].sum()) + (n_fp - len(fp)) * float(cs[-1])
                outs[n_fp][r, k] = s_tp / (n_fp * n_tot)
    return outs


def roc_cell(ranks_t, mask_c1, S2_t, es, qi_t, cl_test, boot_seed):
    """Conformal-K vs fixed-K downstream ROC1/ROC5 + paired cluster-bootstrap CI."""
    k_c = mask_c1.sum(1)
    k_fix = max(1, int(round(float(k_c.mean()))))
    mask_fix = topk_mask(ranks_t, k_fix)
    res = dict(mean_k=float(k_c.mean()), median_k=float(np.median(k_c)),
               p90_k=float(np.percentile(k_c, 90)), max_k=int(k_c.max()),
               k_fix=int(k_fix))
    pq = {}
    for name, mask in (("conformal", mask_c1), ("fixed_k", mask_fix)):
        S2m = np.where(mask, S2_t, -np.inf)
        for r, c in enumerate(qi_t):
            S2m[r, int(c)] = -np.inf
        pq[name] = perq_roc_multi(S2m, es, qi_t, (1, 5))
    mult, ncl = P.C.cluster_draws(cl_test, BOOT_DRAWS, seed=boot_seed)
    for n_fp in (1, 5):
        key = f"roc{n_fp}"
        res[key] = {}
        d = pq["conformal"][n_fp] - pq["fixed_k"][n_fp]
        for k, lv in enumerate(("fam", "sfam", "fold")):
            res[key][lv] = dict(conformal=float(np.nanmean(pq["conformal"][n_fp][:, k])),
                                fixed_k=float(np.nanmean(pq["fixed_k"][n_fp][:, k])))
        bm = P.C.boot_mean(d, mult)
        for k, lv in enumerate(("fam", "sfam", "fold")):
            res[key][lv]["delta"] = dict(mean=float(np.nanmean(d[:, k])),
                                         lo=float(np.quantile(bm[:, k], .025)),
                                         hi=float(np.quantile(bm[:, k], .975)))
    return res


# ---------------------------------------------------------------------------
def run_bench(bench, arms_wanted, s2_wanted, workers, seed_lo=None, seed_hi=None, c2_s1_arms=None):
    t0 = time.monotonic()
    es = P.make_evalset(bench)
    print(f"[conformal:{bench}] evalset n_q={len(es.queries)} N={es.N} "
          f"folds={len(np.unique(es.cluster))}", flush=True)
    hits = build_pos(es)
    nh_fold = nonhomolog_mask(es, "Fold", len(es.queries))
    nh_sfam = nonhomolog_mask(es, "Superfamily", len(es.queries))

    S1_arms, prov = {}, {"stage1_sources": {}, "stage2_sources": {}}
    for arm in arms_wanted:
        if arm == "tier0":
            S1_arms[arm] = load_tier0_scores(bench, "Z_t0", es)
            prov["stage1_sources"][arm] = f"tier0_vec512_gallery_{P.data_bench(bench)}.npz:Z_t0"
        elif arm in ("tier0_int8", "tier0_int4"):
            bits = int(arm[-1])
            S1_arms[arm] = load_tier0_scores(bench, "Z_t0", es, quant_bits=bits)
            prov["stage1_sources"][arm] = (f"tier0_vec512_gallery_{P.data_bench(bench)}.npz:Z_t0 quantized in-script: "
                                           f"per-vector symmetric int{bits}, dequantized, re-normalised, cosine")
        elif arm == "tier0_domz":
            S1_arms[arm] = load_tier0_scores(bench, "Z_domz", es)
            prov["stage1_sources"][arm] = f"tier0_vec512_gallery_{P.data_bench(bench)}.npz:Z_domz"
        elif arm == "tier0_polymer_null":
            S1_arms[arm], pth = build_polymer_null_tier0(bench, es, workers)
            prov["stage1_sources"][arm] = pth
        elif arm in ("fspref_native_order", "fspref_prefscore"):
            continue
        else:
            raise ValueError(arm)
    if any(a in arms_wanted for a in ("fspref_native_order", "fspref_prefscore")):
        So, Sp = load_fspref_scores(bench, es)
        if "fspref_native_order" in arms_wanted:
            S1_arms["fspref_native_order"] = So
            prov["stage1_sources"]["fspref_native_order"] = str(P.candset_npz_path(bench, "fspref"))
        if "fspref_prefscore" in arms_wanted and Sp is not None:
            S1_arms["fspref_prefscore"] = Sp
            prov["stage1_sources"]["fspref_prefscore"] = "pref tsv"

    S2_arms = {}
    for s2 in s2_wanted:
        if re.match(r"^(sw|swrev|swrev3d)(_\w+?)?_aa\d\d$", s2):
            # "swrev3d_aa00" (arm vc_clean55) or "swrev3d_int8_aa00" (arm vc_clean55_int8)
            mm = re.match(r"^(sw|swrev|swrev3d)(?:_(\w+?))?_aa(\d\d)$", s2)
            v, armsuf, aa = mm.group(1), mm.group(2), mm.group(3)
            M, pth = load_sw_merged(bench, v, float(aa) / 10.0,
                                    arm="vc_clean55" + (f"_{armsuf}" if armsuf else ""), es=es)
            if M is None and bench == "scope_q1000":
                print(f"[conformal:{bench}] SKIP {s2}: missing {pth}", flush=True)
                prov["stage2_sources"][s2] = f"MISSING {pth}"
                continue
            assert M is not None, f"missing merged sw matrix {pth}"
            S2_arms[s2] = M
            prov["stage2_sources"][s2] = pth
        elif s2.startswith("lol_md"):
            md = int(s2[6]); aa = float(s2[-2:]) / 10.0
            M, pth = load_lol_merged(bench, md, aa)
            if M is None:
                print(f"[conformal:{bench}] SKIP {s2}: missing {pth}", flush=True)
                prov["stage2_sources"][s2] = f"MISSING {pth}"
                continue
            S2_arms[s2] = M
            prov["stage2_sources"][s2] = pth
        elif s2.startswith("fs_type"):
            at = int(s2[7]); sb = int(s2[11])
            M, pth = load_fs_hits_scores(bench, at, sb, "fspref", es,
                                         root=P.PANEL_ROOT / "foldseek" / f"{bench}_lbl"
                                         if bench == "scope_all" else None)
            if M is None:
                M, pth = load_fs_hits_scores(bench, at, sb, "fspref", es)
            assert M is not None, f"missing fs hits {pth}"
            S2_arms[s2] = M
            prov["stage2_sources"][s2] = pth
        else:
            raise ValueError(s2)

    seeds = SEEDS if seed_lo is None else list(range(seed_lo, seed_hi + 1))
    t_seeds = time.monotonic()
    keep = any(a.startswith("tier0_int") for a in S1_arms)
    if workers > 1 and len(seeds) > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            rows = pool.starmap(run_seed, [(s, es, hits, S1_arms, S2_arms,
                                          nh_fold, nh_sfam, keep, c2_s1_arms) for s in seeds])
    else:
        rows = [run_seed(s, es, hits, S1_arms, S2_arms, nh_fold, nh_sfam, keep, c2_s1_arms) for s in seeds]
    quant_parity = quant_parity_rows(rows) if keep else None
    for r in rows:
        r.pop("c1_masks", None)
    print(f"[conformal:{bench}] {len(seeds)} seeds done ({time.monotonic()-t_seeds:.1f}s)", flush=True)

    rep = dict(
        bench=bench, n_queries=len(es.queries), n_gallery=int(es.N),
        n_fold_clusters=int(len(np.unique(es.cluster))),
        design=dict(cluster_unit="fold" if bench != "cath" else "topology",
                    split="50/50 whole-cluster cal/test", seeds=seeds,
                    slack="1/(G_cal+1) inside level_fnr_crc/fdr_crc via cluster_ids_cal",
                    alphas_fold=list(ALPHAS_FOLD), alphas_sfam=list(ALPHAS_SFAM),
                    alphas_fdr=list(ALPHAS_FDR), c2_fold_alphas=list(C2_FOLD_ALPHAS),
                    csls=0.0, score_dtype="float32", workers=workers,
                    c1_variants=dict(unclipped="K_MIN=0, K_MAX=inf (PRIMARY; stage-1 key '{lv}@{a}', stage-2 key 'C1Fold@{a}')",
                                     clipped=f"K_MIN={K_MIN}, K_MAX={K_MAX} (optional; key suffix ':clip{K_MIN}_{K_MAX}')"),
                    c1c2_exchangeability=("stage-2 only: calibration FOLDS split 50/50 into disjoint C1-folds "
                                          "(lambda_1 fit) and C2-folds (lambda_2 / FDR fit on the C1-masked scores); "
                                          "stage-1 standalone rows use ALL calibration folds"),
                    test_estimands=("every held-out FNR/FDR is reported query-weighted (legacy keys fnr / mean_fdr) AND "
                                    "fold-cluster-weighted (fnr_cw / mean_fdr_cw = mean over unique test clusters of the "
                                    "within-cluster query mean) -- the *_cw value is the estimand the CRC guarantee covers"),
                    fdr_empty_set_convention="FDP = 0 for empty sets; frac_empty reported next to FDR",
                    c2_stage1_arms=(list(c2_s1_arms) if c2_s1_arms else "all stage-1 arms")),
        stage1_arms=list(S1_arms), stage2_arms=list(S2_arms),
        provenance=prov,
        label_receipt=es.label_receipt,
        per_seed=rows,
    )
    if quant_parity is not None:
        rep["quant_parity"] = quant_parity
    # mean/SD summary: walk per-seed structures, collect {crc,test}/{ltt,test} leaves
    def leaves(sec):
        flat = {}
        for r in rows:
            stack = [((), r[sec])]
            while stack:
                path, node = stack.pop()
                if isinstance(node, dict) and (("crc" in node and "test" in node)
                                           or ("ltt" in node and "test" in node)):
                    flat.setdefault(path, []).append(node)
                elif isinstance(node, dict):
                    for k, v in node.items():
                        if isinstance(v, dict):
                            stack.append((path + (str(k),), v))
        return flat
    summary = {}
    for sec in ("stage1", "stage2"):
        for path, cells in leaves(sec).items():
            box = cells[0]["crc"] if "crc" in cells[0] else cells[0]["ltt"]
            lams = [c[("crc" if "crc" in c else "ltt")].get("lambda_")
                    if "crc" in c else c["ltt"].get("lhat") for c in cells]
            lams = [x for x in lams if x is not None]
            kbar = [c["test"].get("mean_k") for c in cells if "mean_k" in c["test"]]
            d = dict(n=len(cells))
            if lams:
                d["lambda"] = dict(mean=float(np.nanmean(lams)), sd=float(np.nanstd(lams)))
            if kbar:
                d["mean_k"] = dict(mean=float(np.nanmean(kbar)), sd=float(np.nanstd(kbar)))
            if "mean_fdr" in cells[0]["test"]:
                for kk, nm in (("mean_fdr", "test_fdr"), ("mean_fdr_cw", "test_fdr_cw"), ("frac_empty", "frac_empty")):
                    v = [c["test"][kk] for c in cells]
                    d[nm] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
            if "fnr" in cells[0]["test"]:
                for lv in cells[0]["test"]["fnr"]:
                    v = [c["test"]["fnr"].get(lv) for c in cells]
                    d[f"test_fnr_{lv}"] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
                    v = [c["test"]["fnr_cw"].get(lv) for c in cells]
                    d[f"test_fnr_cw_{lv}"] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
            if "calibration_fnr" in box:
                v = [c["crc"]["calibration_fnr"] for c in cells]
                d["cal_fnr"] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
            if "calibration_fdr" in box:
                v = [c["crc"]["calibration_fdr"] for c in cells]
                d["cal_fdr"] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)))
            summary[f"{sec}/{'/'.join(path)}"] = d
    # ROC comparator summary (conformal vs fixed_k, per level/metric)
    roc_flat = {}
    for r in rows:
        for cell, per_a1 in r["roc"].items():
            for a1, res in per_a1.items():
                for mkey in ("roc1", "roc5"):
                    for lv, dd in res[mkey].items():
                        p = f"roc/{cell}/{a1}/{mkey}/{lv}"
                        roc_flat.setdefault(p, []).append(dd)
    for p, ds in roc_flat.items():
        summary[p] = dict(
            n=len(ds),
            conformal=dict(mean=float(np.nanmean([d["conformal"] for d in ds])),
                           sd=float(np.nanstd([d["conformal"] for d in ds]))),
            fixed_k=dict(mean=float(np.nanmean([d["fixed_k"] for d in ds])),
                         sd=float(np.nanstd([d["fixed_k"] for d in ds]))),
            delta=dict(mean=float(np.nanmean([d["delta"]["mean"] for d in ds])),
                       sd=float(np.nanstd([d["delta"]["mean"] for d in ds])),
                       lo=float(np.nanmean([d["delta"]["lo"] for d in ds])),
                       hi=float(np.nanmean([d["delta"]["hi"] for d in ds]))),
            k_fix=dict(mean=float(np.nanmean(
                [r["roc"][p.split("/")[1]][p.split("/")[2]]["k_fix"]
                 for r in rows]))),
        )
    # unmasked stage-2 baseline ROC
    for s2name in rows[0]["roc_full"]:
        vs = [r["roc_full"][s2name] for r in rows if s2name in r["roc_full"]]
        summary[f"roc_full/{s2name}"] = {
            mk: {lv: dict(mean=float(np.nanmean([v[mk][lv] for v in vs])),
                         sd=float(np.nanstd([v[mk][lv] for v in vs])))
                 for lv in ("fam", "sfam", "fold")}
            for mk in ("roc1", "roc5")}
    rep["summary20"] = summary
    rep["seconds"] = round(time.monotonic() - t0, 1)
    return rep


def quant_parity_rows(rows):
    """fp32 vs int8 vs int4 Tier-0: Jaccard overlap of the held-out C1 candidate sets and the
    seed-mean C1 lambda / mean K / cluster-weighted test FNR + downstream C2 cluster-weighted FNR."""
    out = {}
    keys = [k for k in rows[0]["c1_masks"] if k.startswith("tier0|")]
    for k in keys:
        suf = k.split("|", 1)[1]
        for q in ("tier0_int8", "tier0_int4"):
            jac = []
            for r in rows:
                a, b = r["c1_masks"][k], r["c1_masks"][f"{q}|{suf}"]
                jac.append(float((a & b).sum() / max((a | b).sum(), 1)))
            out[f"jaccard_C1_{q}_vs_tier0/{suf}"] = dict(mean=float(np.mean(jac)), min=float(np.min(jac)),
                                                         sd=float(np.std(jac)), n=len(jac))
    return out


def _jfinite(o):
    """Recursively map non-finite floats to sentinels so allow_nan=False save_json
    never crashes: -inf/inf lambdas (full-set CRC fallback) and nan means are real
    values, e.g. "lambda_": "-inf"."""
    if isinstance(o, dict):
        return {k: _jfinite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jfinite(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        if math.isnan(o):
            return "nan"
        return "inf" if o > 0 else "-inf"
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", choices=["scope_all", "cath", "both", "quant"], default="both",
                    help="both = scope_all + cath + the scope_q1000 int8/int4 quantization-parity run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-lo", type=int, default=None)
    ap.add_argument("--seed-hi", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--c2-s1-arms", default=None,
                    help="comma list of stage-1 arms that get the C1->C2 composition (default: all); "
                         "stage-1 standalone rows are always computed for every arm")
    ap.add_argument("--quant-seed-hi", type=int, default=None,
                    help="last seed of the scope_q1000 quantization-parity run (default: --seed-hi)")
    args = ap.parse_args()
    arms = ["tier0", "tier0_domz", "tier0_polymer_null",
            "fspref_native_order", "fspref_prefscore"]
    s2 = ["swrev3d_aa00", "swrev3d_aa14",
          "lol_md0_aa00", "lol_md0_aa14", "lol_md1_aa00", "lol_md1_aa14",
          "fs_type0_sb0", "fs_type2_sb0"]
    c2_arms = set(args.c2_s1_arms.split(",")) if args.c2_s1_arms else None
    out = Path(args.out) if args.out else P.PANEL_ROOT / "results" / "conformal_fold_sfam_c1c2.json"
    reps = {}

    def checkpoint(done):
        # write after every bench so a late crash cannot lose finished benches
        P.save_json(out, _jfinite(dict(reps, _complete=bool(done))))
        print(f"[saved] {out} ({'complete' if done else 'partial: ' + ','.join(reps)})", flush=True)

    if args.bench in ("both", "quant"):
        # scope_q1000: Tier-0 512D fp32 vs int8 vs int4 (quantized in-script; no int4 artifact exists)
        # C1; C2 = fp 55D swrev3d (vc_clean55, rows sliced from the scope_all exhaustive matrix because
        # scope_q1000 has no merged exhaustive swrev3d matrix) masked to each C1 set. The int8 55D
        # alignment-feature arm has no merged matrix on scope_q1000, so quantization parity here is
        # Tier-0 (C1) parity end-to-end through the C2 stage, not 55D-feature int8 parity.
        reps["scope_q1000_quant_parity"] = run_bench(
            "scope_q1000", ["tier0", "tier0_int8", "tier0_int4"],
            ["swrev3d_aa00", "swrev3d_aa14"], args.workers, args.seed_lo,
            args.quant_seed_hi if args.quant_seed_hi is not None else args.seed_hi)
        checkpoint(args.bench == "quant")
    for b in (["cath", "scope_all"] if args.bench == "both" else [] if args.bench == "quant" else [args.bench]):
        reps[b] = run_bench(b, arms, s2, args.workers, args.seed_lo, args.seed_hi, c2_arms)
        checkpoint(False)
    checkpoint(True)

if __name__ == "__main__":
    main()
