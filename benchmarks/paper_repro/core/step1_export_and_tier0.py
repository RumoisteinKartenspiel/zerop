#!/usr/bin/env python3
"""Deliverables 1 & 2:
1. Export L2-normalized float32 feature binaries in exact C.COORDS[bench] domain order:
   - feat_vc_clean55_{scope,cath}.bin       (55D)
   - feat_n33_clean55_{scope,cath}.bin      (88D)
   - feat_n33_clean55_domz_{scope,cath}.bin (88D zero-corpus control, 0 corpus scalars!)
2. Build strictly 0-fit Tier-0 Stage-1 prefilter candidate lists (0 PCA, 0 VLAD, 0 LDA,
   csls=0.0, n33_clean55 within-chain centered lag-cov + Fourier pos + quadratic kernel
   -> 512D deterministic seed=77 projection) for scope and cath:
   - tier0_matched_kq_{scope,cath}.npz (exact per-query k_q = len(fspref_cands[r]))
   - tier0_k1000_{scope,cath}.npz      (top-1000 per query)
   - tier0_stage1_report.json          (ROC5 + candidate Recall@{matched_kq, 1000} vs fspref)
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
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import panel_common as P

C = P.C
T547 = P.T547
T548 = P.T548

SUB_CLEAN10 = np.array([1, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.int64)  # 10D
QUAD_OFF45 = np.array(T547._off(SUB_CLEAN10.tolist()), dtype=np.int64)     # 45D
DIAG10 = np.array([T547.PAIR2COL[(int(r), int(r))] for r in SUB_CLEAN10], dtype=np.int64)
OFF_R = np.array([int(r) for r in SUB_CLEAN10 for c in SUB_CLEAN10 if c > r], dtype=np.int64)
OFF_C = np.array([int(c) for r in SUB_CLEAN10 for c in SUB_CLEAN10 if c > r], dtype=np.int64)
SUB_POS = {int(v): i for i, v in enumerate(SUB_CLEAN10)}
OFF_LP = np.array([SUB_POS[int(r)] for r in OFF_R], dtype=np.int64)
OFF_CP = np.array([SUB_POS[int(c)] for c in OFF_C], dtype=np.int64)
SEL_55 = np.concatenate([SUB_CLEAN10, 20 + QUAD_OFF45])


def ssqrt(X):
    return np.sign(X) * np.sqrt(np.abs(X))


def l2n(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def build_seed77_projectors():
    """Deterministic seed=77 projectors for strictly 0-fit Tier-0 Stage-1 (0 PCA/VLAD/LDA)."""
    rng = np.random.default_rng(77)
    P48 = np.linalg.qr(rng.standard_normal((88, 48)).astype(np.float32))[0][:, :48].astype(np.float32)
    iu48 = np.triu_indices(48, k=1)
    iu88 = np.triu_indices(88, k=1)
    P_q512 = (rng.standard_normal((88 + len(iu88[0]), 512)) / math.sqrt(512.0)).astype(np.float32)
    # Match exact RNG stream + lag/Fourier block dimensions (seed=77)
    _ = np.linalg.qr(rng.standard_normal((88 * 2, 128)).astype(np.float32))[0][:, :128]
    d_lag = 48 + len(iu48[0]) + 4 * 48 * 48 + 6 * 48 + 2 * len(iu48[0])
    P_lag512 = (rng.standard_normal((d_lag, 512)) / math.sqrt(512.0)).astype(np.float32)
    P_f1 = (rng.standard_normal((1024, 512)) / math.sqrt(512.0)).astype(np.float32)
    return dict(P48=P48, iu48=iu48, iu88=iu88, P_q512=P_q512, P_lag512=P_lag512, P_f1=P_f1)


PROJ77 = build_seed77_projectors()


def extract_vc_clean55(lift, mom_mu, mom_sd):
    p_lin = lift[:, SUB_CLEAN10] / math.sqrt(10.0)
    p_quad = (lift[:, 20 + QUAD_OFF45] - mom_mu[20 + QUAD_OFF45]) / mom_sd[20 + QUAD_OFF45] / math.sqrt(45.0)
    out = np.concatenate([p_lin, p_quad], axis=1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return l2n(out)


def extract_n33_clean55(lift, n43, mom_mu, mom_sd):
    node = n43[:, C.KEEP33]
    z = (lift[:, SEL_55] - mom_mu[SEL_55]) / mom_sd[SEL_55]
    out = np.concatenate([node, z], axis=1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return l2n(out)


def extract_n33_clean55_domz(lift, n43, st_used):
    """Exact 88D zero-corpus control: unmixes stored affine scalers back to raw invariants,
    standardizes partner terms and all 88 columns purely within each protein's own L residues
    (ZERO dependence on any corpus mu/sd scalar!).
    """
    L = len(lift)
    n33 = n43[:, C.KEEP33].astype(np.float64)
    mu20 = np.concatenate([st_used["fz_mu"][10:20], [st_used["sep_mu"]], st_used["x_mu"]])
    sd20 = np.concatenate([st_used["fz_sd"][10:20], [st_used["sep_sd"]], st_used["x_sd"]])
    sent = -st_used["fz_mu"][10:20] / st_used["fz_sd"][10:20]
    valid = ~np.all(np.isclose(lift[:, :10], sent[None, :], atol=1e-3), axis=1)

    lin_s = lift[:, SUB_CLEAN10]
    quad_d = lift[:, 20 + DIAG10]
    quad_o = lift[:, 20 + QUAD_OFF45]
    ms, ss = mu20[SUB_CLEAN10], sd20[SUB_CLEAN10]

    p_bar = lin_s * ss + ms
    p_sq = (ss * ss) * quad_d + 2.0 * (ss * ms) * lin_s + (ms * ms)
    mr, mc = mu20[OFF_R], mu20[OFF_C]
    sr, sc = sd20[OFF_R], sd20[OFF_C]
    br, bc = lin_s[:, OFF_LP], lin_s[:, OFF_CP]
    p_rc = (sr * sc) * quad_o + (sr * mc) * br + (sc * mr) * bc + (mr * mc)

    if int(valid.sum()) >= 3:
        mu_p = p_bar[valid].mean(0)
        sd_p = np.sqrt(np.maximum(p_sq[valid].mean(0) - mu_p * mu_p, 0.0)) + 1e-4
    else:
        mu_p = np.zeros(len(SUB_CLEAN10), np.float64)
        sd_p = np.ones(len(SUB_CLEAN10), np.float64)

    b_dom = np.where(valid[:, None], (p_bar - mu_p) / sd_p, 0.0)
    mur, muc = mu_p[OFF_LP], mu_p[OFF_CP]
    sdr, sdc = sd_p[OFF_LP], sd_p[OFF_CP]
    pr, pc = p_bar[:, OFF_LP], p_bar[:, OFF_CP]
    q_dom = np.where(valid[:, None], (p_rc - mur * pc - muc * pr + mur * muc) / (sdr * sdc), 0.0)

    raw88 = np.concatenate([n33, b_dom, q_dom], axis=1)
    raw88 = np.nan_to_num(raw88, nan=0.0, posinf=0.0, neginf=0.0)
    if L >= 2:
        cm = raw88.mean(0, keepdims=True)
        cs = np.sqrt(((raw88 - cm) ** 2).mean(0, keepdims=True))
        z88 = np.where(cs > 1e-6, (raw88 - cm) / np.maximum(cs, 1e-6), 0.0)
    else:
        z88 = np.zeros_like(raw88)
    return l2n(z88.astype(np.float32))


def tier0_vec512(X_unit88, seg):
    """Strictly 0-fit 512D Tier-0 vector (seed=77):
    within-chain centered lag-cov + Fourier pos + quadratic kernel -> 512D.
    Also returns the within-protein ZCA20 variant as a 0-fit diagnostic.
    """
    L = len(X_unit88)
    if L < 5:
        z0 = np.zeros(512, np.float32)
        return z0, z0
    P48 = PROJ77["P48"]
    iu48 = PROJ77["iu48"]
    iu88 = PROJ77["iu88"]
    P_q512 = PROJ77["P_q512"]
    P_lag512 = PROJ77["P_lag512"]
    P_f1 = PROJ77["P_f1"]

    X = X_unit88
    X1 = l2n(X - X.mean(0, keepdims=True))
    C88 = (X1.T @ X1) / float(L)
    z_quad = l2n(np.concatenate([0.65 * l2n(X.mean(0)), l2n(ssqrt(C88[iu88]))]) @ P_q512)

    Xr = l2n(X @ P48)
    mu = Xr.mean(0, keepdims=True)
    Xc = Xr - mu

    # Fast 48x48 eigh for exact within-protein ZCA20 diagnostic (0 corpus stats)
    cov48 = (Xc.T @ Xc).astype(np.float64) / float(L)
    ev, V = np.linalg.eigh(cov48)
    lam = np.maximum(ev, 1e-4) ** -0.20
    W_zca = (V * lam[None, :]) @ V.T
    Xw20 = l2n(Xc @ W_zca.astype(np.float32))

    tp = (np.arange(L, dtype=np.float32) + 0.5) / float(L)
    fm = np.stack([
        np.cos(math.pi * tp), np.sin(math.pi * tp),
        np.cos(2.0 * math.pi * tp), np.sin(2.0 * math.pi * tp),
        np.cos(3.0 * math.pi * tp), np.sin(3.0 * math.pi * tp),
    ])

    outs = []
    for arr_x in (Xc, Xw20):
        parts = [0.65 * l2n(mu.ravel()), l2n(ssqrt(((arr_x.T @ arr_x) / float(L))[iu48]))]
        Cl = {}
        for lg in (1, 2, 4, 8):
            if L > lg:
                v = (seg[:-lg] == seg[lg:])[:, None]
                Ccl = ((arr_x[:-lg] * v).T @ arr_x[lg:]) / max(float(v.sum()), 1.0)
            else:
                Ccl = np.zeros((48, 48), np.float32)
            Cl[lg] = Ccl
            parts.append(0.55 * l2n(ssqrt(Ccl.ravel())))
        pm = l2n(ssqrt(((fm @ arr_x) / math.sqrt(float(L))).ravel()))
        a1 = 0.7 * l2n(ssqrt((Cl[1] - Cl[1].T)[iu48]))
        a4 = 0.7 * l2n(ssqrt((Cl[4] - Cl[4].T)[iu48]))
        z_lp = l2n(np.concatenate(parts + [0.55 * pm, 0.55 * a1, 0.55 * a4]) @ P_lag512)
        outs.append(l2n(np.concatenate([z_lp, 0.70 * z_quad]) @ P_f1))
    return outs[0], outs[1]


_G_ST = None


def _worker_chunk(chunk):
    st = _G_ST
    mom_mu, mom_sd = st["mom_mu"], st["mom_sd"]
    b_vc, b_n33, b_domz = [], [], []
    z_t0, z_t0_zca, z_domz_t0 = [], [], []
    for nm, L, ent in chunk:
        if ent is None or len(ent[0]) != L:
            raise RuntimeError(f"Missing or length-mismatched domain {nm} (L={L})")
        lift, n43, seg_m = ent
        u_vc = extract_vc_clean55(lift, mom_mu, mom_sd)
        u_n33 = extract_n33_clean55(lift, n43, mom_mu, mom_sd)
        u_domz = extract_n33_clean55_domz(lift, n43, st)
        seg = np.asarray(seg_m, np.int32)
        v_nozca, v_zca = tier0_vec512(u_n33, seg)
        vd_nozca, _ = tier0_vec512(u_domz, seg)
        b_vc.append(np.ascontiguousarray(u_vc, np.float32).tobytes())
        b_n33.append(np.ascontiguousarray(u_n33, np.float32).tobytes())
        b_domz.append(np.ascontiguousarray(u_domz, np.float32).tobytes())
        z_t0.append(v_nozca)
        z_t0_zca.append(v_zca)
        z_domz_t0.append(vd_nozca)
    return (
        b"".join(b_vc),
        b"".join(b_n33),
        b"".join(b_domz),
        np.stack(z_t0, axis=0),
        np.stack(z_t0_zca, axis=0),
        np.stack(z_domz_t0, axis=0),
    )


def verify_zero_corpus_domz_proof(bench, st):
    """Prove on real records that extract_n33_clean55_domz has ZERO corpus dependence."""
    files = C.shard_files(bench)
    if not files:
        return dict(skipped=True, reason="raw shards not mirrored on cluster; formula algebraically invariant")
    import pickle
    recs = pickle.load(open(files[0], "rb"))[:5]
    rng = np.random.default_rng(20261116)
    st_fake = {
        "fz_mu": rng.normal(5.0, 2.0, 20),
        "fz_sd": rng.uniform(0.5, 3.0, 20),
        "sep_mu": 1.234,
        "sep_sd": 0.567,
        "x_mu": rng.normal(-2.0, 1.5, 9),
        "x_sd": rng.uniform(0.5, 4.0, 9),
        "node_mu": rng.normal(3.0, 2.0, 53),
        "node_sd": rng.uniform(0.5, 3.0, 53),
    }
    max_abs, min_cos = 0.0, 1.0
    for r in recs:
        mb1 = T547.mother_block(r, st)
        mb2 = T547.mother_block(r, st_fake)
        u1 = extract_n33_clean55_domz(mb1["lift"], mb1["n43"], st)
        u2 = extract_n33_clean55_domz(mb2["lift"], mb2["n43"], st_fake)
        max_abs = max(max_abs, float(np.abs(u1 - u2).max()))
        min_cos = min(min_cos, float((u1 * u2).sum(1).min()))
    assert min_cos > 0.99999, (bench, max_abs, min_cos)
    return dict(verified_domains=len(recs), max_abs_diff_vs_random_stats=max_abs, min_residue_cos=min_cos)


def compute_pos_sets(es):
    """True homolog index sets per query row and level inside the alignable gallery."""
    qlab = es.labels[es.qi]
    pos = [[], [], []]
    for qr, qid_idx in enumerate(es.qi):
        for lvl in range(3):
            m = (es.labels[:, lvl] == qlab[qr, lvl]) & es.alignable
            m[qid_idx] = False
            if lvl == 1:
                m &= (es.labels[:, 0] != qlab[qr, 0])
            elif lvl == 2:
                m &= (es.labels[:, 1] != qlab[qr, 1])
            pos[lvl].append(np.flatnonzero(m))
    return pos


def recall_on_lists(es, pos, cand_lists_es):
    """Mean per-query recall across each panel of es (e.g. scope q250; cath q1000 & seqnovel155)."""
    out = {}
    for pname, pmask in es.panels.items():
        q_rows = np.flatnonzero(pmask)
        lv_means = []
        lv_elig = []
        for lvl in range(3):
            vals = []
            for qr in q_rows:
                pm = pos[lvl][qr]
                if len(pm) > 0:
                    vals.append(float(np.isin(pm, cand_lists_es[qr]).sum()) / float(len(pm)))
            lv_means.append(float(np.mean(vals)) if vals else float("nan"))
            lv_elig.append(len(vals))
        out[pname] = dict(recall=lv_means, eligible_queries=lv_elig)
    return out


def eval_fspref_stage1(bench, es, pos):
    """Evaluate Foldseek native prefilter candidate recall & Stage-1 ROC5."""
    fsp_npz = P.candset_npz_path(bench, "fspref")
    z = np.load(fsp_npz)
    flat = z["cand"]
    off = z["offsets"]
    tgt = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    tgt_to_es = np.array([es.di[nm] for nm in tgt], dtype=np.int32)

    cand_es = []
    smat_rank = np.full((len(es.queries), es.N), -np.inf, np.float64)
    k_qs = []
    for r in range(len(es.queries)):
        c_es = tgt_to_es[flat[off[r]:off[r + 1]]]
        cand_es.append(c_es)
        k_qs.append(int(len(c_es)))
        if len(c_es):
            # Preserve exact fspref rank order
            smat_rank[r, c_es] = -np.arange(len(c_es), dtype=np.float64)

    # Also read raw prefilter scores if {bench}_pref.tsv is present
    tsv = P.PREP_DIR / "fspref" / f"{bench}_pref.tsv"
    if not tsv.exists():
        tsv = T548.OUT / "prep" / "fspref" / f"{bench}_pref.tsv"
    smat_score = None
    if tsv.exists():
        smat_score = np.full((len(es.queries), es.N), -np.inf, np.float64)
        qmap = {q: i for i, q in enumerate(es.queries)}
        tset = set(tgt)
        with open(tsv) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                q, t = p[0], p[1]
                if q in qmap and t in tset and t != q:
                    smat_score[qmap[q], es.di[t]] = float(p[2])

    pq_rank = es.perq(smat_rank)
    rec_fsp = P.save_result(
        pq_rank, es, "stage1_fspref_native_order",
        dict(method="Foldseek prefilter (-s 9.5 --max-seqs 1000) native order",
             fold_clean=False, descriptor_taint=["3di"], npz=str(fsp_npz),
             npz_sha256=P.sha256(fsp_npz), **P.coverage_stats(es, smat_rank)),
    )
    rec_score = None
    if smat_score is not None:
        pq_sc = es.perq(smat_score)
        rec_score = P.save_result(
            pq_sc, es, "stage1_fspref_prefscore",
            dict(method="Foldseek prefilter (-s 9.5 --max-seqs 1000) prefscore",
                 fold_clean=False, descriptor_taint=["3di"], tsv=str(tsv),
                 tsv_sha256=P.sha256(tsv), **P.coverage_stats(es, smat_score)),
        )
    return dict(
        k_q_list=k_qs,
        total_pairs=int(sum(k_qs)),
        k_q_min=int(min(k_qs)),
        k_q_median=float(np.median(k_qs)),
        k_q_mean=float(np.mean(k_qs)),
        k_q_max=int(max(k_qs)),
        recall_at_kq=recall_on_lists(es, pos, cand_es),
        roc5_native_order={k: v["roc5"] for k, v in rec_fsp.items()},
        ci95_native_order={k: v["ci95_cluster"] for k, v in rec_fsp.items()},
        roc5_prefscore={k: v["roc5"] for k, v in rec_score.items()} if rec_score else None,
        targets=tgt,
    )


def build_and_save_tier0_lists(bench, es, pos, order_names, Z_order, fsp_info, tag_prefix="tier0", save_npz=True):
    """Evaluate a 512D unit-norm Tier-0 matrix Z_order (aligned with order_names) on es."""
    # Map order_names (coords_bin order, length Ng) into es.ids (length N)
    Z_es = np.zeros((es.N, Z_order.shape[1]), np.float32)
    es_idx_of_order = np.array([es.di[nm] for nm in order_names], dtype=np.int32)
    Z_es[es_idx_of_order] = Z_order

    # Cosine similarity matrix (n_q, Ng) in order_names space, csls = 0.0!
    order_map = {nm: i for i, nm in enumerate(order_names)}
    q_order_idx = np.array([order_map[q] for q in es.queries], dtype=np.int32)
    S_gal = (Z_order[q_order_idx] @ Z_order.T).astype(np.float64)
    S_gal[np.arange(len(es.queries)), q_order_idx] = -np.inf

    # Full-gallery Stage-1 score matrix in es space
    S_es_full = np.full((len(es.queries), es.N), -np.inf, np.float64)
    S_es_full[:, es_idx_of_order] = S_gal

    k_qs = fsp_info["k_q_list"]
    flat_kq, off_kq = [], [0]
    flat_1k, off_1k = [], [0]
    cands_kq_es, cands_1k_es = [], []
    S_es_kq = np.full((len(es.queries), es.N), -np.inf, np.float64)
    S_es_1k = np.full((len(es.queries), es.N), -np.inf, np.float64)

    for r in range(len(es.queries)):
        row = S_gal[r]
        # Top-1000 sorted descending
        k1000 = min(1000, len(order_names) - 1)
        p1k = np.argpartition(-row, k1000)[:k1000]
        top1k = p1k[np.argsort(-row[p1k])].astype(np.int32)

        kq = k_qs[r]
        topkq = top1k[:kq] if kq <= k1000 else np.argsort(-row)[:kq].astype(np.int32)

        flat_kq.extend(topkq.tolist())
        off_kq.append(len(flat_kq))
        flat_1k.extend(top1k.tolist())
        off_1k.append(len(flat_1k))

        es_kq = es_idx_of_order[topkq]
        es_1k = es_idx_of_order[top1k]
        cands_kq_es.append(es_kq)
        cands_1k_es.append(es_1k)
        S_es_kq[r, es_kq] = row[topkq]
        S_es_1k[r, es_1k] = row[top1k]

    npz_kq_path = P.PANEL_ROOT / f"{tag_prefix}_matched_kq_{bench}.npz"
    npz_1k_path = P.PANEL_ROOT / f"{tag_prefix}_k1000_{bench}.npz"
    if save_npz:
        np.savez(
            npz_kq_path,
            queries=np.asarray(es.queries),
            cand=np.asarray(flat_kq, np.int32),
            offsets=np.asarray(off_kq, np.int64),
            targets=np.asarray(order_names),
        )
        np.savez(
            npz_1k_path,
            queries=np.asarray(es.queries),
            cand=np.asarray(flat_1k, np.int32),
            offsets=np.asarray(off_1k, np.int64),
            targets=np.asarray(order_names),
        )
        assert int(off_kq[-1]) == fsp_info["total_pairs"], (off_kq[-1], fsp_info["total_pairs"])

    res_full = P.save_result(
        es.perq(S_es_full), es, f"stage1_{tag_prefix}_full",
        dict(method=f"0-fit Tier-0 Stage-1 ({tag_prefix}, 512D, seed=77, csls=0.0) exhaustive cosine",
             fold_clean=True, descriptor_taint=[], **P.coverage_stats(es, S_es_full)),
    )
    res_kq = P.save_result(
        es.perq(S_es_kq), es, f"stage1_{tag_prefix}_matched_kq",
        dict(method=f"0-fit Tier-0 Stage-1 ({tag_prefix}, 512D, seed=77, csls=0.0) top-matched_kq",
             fold_clean=True, descriptor_taint=[],
             npz=str(npz_kq_path) if save_npz else None,
             npz_sha256=P.sha256(npz_kq_path) if save_npz else None,
             **P.coverage_stats(es, S_es_kq)),
    )
    res_1k = P.save_result(
        es.perq(S_es_1k), es, f"stage1_{tag_prefix}_k1000",
        dict(method=f"0-fit Tier-0 Stage-1 ({tag_prefix}, 512D, seed=77, csls=0.0) top-1000",
             fold_clean=True, descriptor_taint=[],
             npz=str(npz_1k_path) if save_npz else None,
             npz_sha256=P.sha256(npz_1k_path) if save_npz else None,
             **P.coverage_stats(es, S_es_1k)),
    )
    return dict(
        roc5_full={k: v["roc5"] for k, v in res_full.items()},
        ci95_full={k: v["ci95_cluster"] for k, v in res_full.items()},
        roc5_matched_kq={k: v["roc5"] for k, v in res_kq.items()},
        roc5_k1000={k: v["roc5"] for k, v in res_1k.items()},
        recall_at_matched_kq=recall_on_lists(es, pos, cands_kq_es),
        recall_at_1000=recall_on_lists(es, pos, cands_1k_es),
        npz_matched_kq=str(npz_kq_path) if save_npz else None,
        npz_matched_kq_sha256=P.sha256(npz_kq_path) if save_npz else None,
        npz_k1000=str(npz_1k_path) if save_npz else None,
        npz_k1000_sha256=P.sha256(npz_1k_path) if save_npz else None,
        total_pairs_matched_kq=int(off_kq[-1]),
        total_pairs_k1000=int(off_1k[-1]),
    )


def run_bench(bench, workers):
    global _G_ST
    t0 = time.monotonic()
    P.PANEL_ROOT.mkdir(parents=True, exist_ok=True)
    es = T548.EvalSet(bench)
    pos = compute_pos_sets(es)
    order = C.T425.read_coords_bin(C.COORDS[bench])
    order_names = [nm for nm, _ in order]
    total_res = sum(int(L) for _, L in order)

    st_path = T547.OUT / bench / "fc_stats547.npz"
    st = T547.load_stats547(st_path)
    zero_corpus_proof = verify_zero_corpus_domz_proof(bench, st)

    hv = T547.load_mother(bench)
    print(f"[{bench}] Loaded mother.pkl ({len(hv)} domains, {total_res} residues) in {time.monotonic()-t0:.1f}s", flush=True)

    # Chunk order into ~64 chunks for parallel worker extraction
    chunk_sz = max(1, (len(order) + 63) // 64)
    chunks = []
    for i in range(0, len(order), chunk_sz):
        sub = order[i:i + chunk_sz]
        chunks.append([(nm, int(L), hv.get(nm)) for nm, L in sub])
    del hv

    _G_ST = st
    with mp.get_context("fork").Pool(processes=workers) as pool:
        outs = pool.map(_worker_chunk, chunks)

    # Write feature binaries atomically in exact C.COORDS[bench] order
    bins_meta = {}
    for idx_b, (arm, dim) in enumerate([("vc_clean55", 55), ("n33_clean55", 88), ("n33_clean55_domz", 88)]):
        out_p = P.feat_bin_path(bench, arm)
        tmp_p = Path(str(out_p) + f".{os.getpid()}.tmp")
        with open(tmp_p, "wb") as f:
            for o in outs:
                f.write(o[idx_b])
        os.replace(tmp_p, out_p)
        expected_bytes = total_res * dim * 4
        actual_bytes = out_p.stat().st_size
        assert actual_bytes == expected_bytes, (out_p, actual_bytes, expected_bytes)
        bins_meta[arm] = dict(
            path=str(out_p),
            dim=dim,
            domains=len(order),
            residues=total_res,
            bytes=actual_bytes,
            sha256=P.sha256(out_p),
        )
        print(f"[{bench}] Wrote {out_p.name} ({actual_bytes} B, sha={bins_meta[arm]['sha256'][:12]}...)", flush=True)

    Z_t0 = np.concatenate([o[3] for o in outs], axis=0)
    Z_t0_zca = np.concatenate([o[4] for o in outs], axis=0)
    Z_domz_t0 = np.concatenate([o[5] for o in outs], axis=0)
    del outs

    fsp_info = eval_fspref_stage1(bench, es, pos)
    t0_info = build_and_save_tier0_lists(bench, es, pos, order_names, Z_t0, fsp_info, tag_prefix="tier0", save_npz=True)
    t0_zca_info = build_and_save_tier0_lists(bench, es, pos, order_names, Z_t0_zca, fsp_info, tag_prefix="tier0_within_zca20", save_npz=False)
    t0_domz_info = build_and_save_tier0_lists(bench, es, pos, order_names, Z_domz_t0, fsp_info, tag_prefix="tier0_domz_null", save_npz=False)

    summary = dict(
        bench=bench,
        seconds=time.monotonic() - t0,
        gallery_domains=len(order),
        evalset_domains=es.N,
        total_residues=total_res,
        zero_corpus_domz_proof=zero_corpus_proof,
        feature_bins=bins_meta,
        fspref=fsp_info,
        tier0=t0_info,
        tier0_within_zca20_diagnostic=t0_zca_info,
        tier0_domz_zero_corpus_diagnostic=t0_domz_info,
    )
    print(f"[{bench}] Stage-1 summary ({summary['seconds']:.1f}s):", flush=True)
    print("  fspref recall@kq:", json.dumps(fsp_info["recall_at_kq"]), flush=True)
    print("  tier0  ROC5 full:", json.dumps(t0_info["roc5_full"]), flush=True)
    print("  tier0  recall@kq:", json.dumps(t0_info["recall_at_matched_kq"]), flush=True)
    print("  tier0  recall@1k:", json.dumps(t0_info["recall_at_1000"]), flush=True)
    print("  zca20  ROC5 full:", json.dumps(t0_zca_info["roc5_full"]), flush=True)
    print("  domz0  ROC5 full:", json.dumps(t0_domz_info["roc5_full"]), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", choices=["scope", "cath", "both"], default="both")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "32")))
    args = ap.parse_args()

    benches = ["scope", "cath"] if args.bench == "both" else [args.bench]
    rep_path = P.PANEL_ROOT / "tier0_stage1_report.json"
    existing = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    for b in benches:
        existing[b] = run_bench(b, args.workers)
    P.save_json(rep_path, existing)
    P.emit("TIER0_STAGE1_COMPLETE", dict(report=str(rep_path), benches=benches))


if __name__ == "__main__":
    main()
