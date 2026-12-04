#!/usr/bin/env python3
"""Part 1: Stage-1 FAISS & low-bit breakdown on SCOPe40, CATH, and 1M gallery scale.

Benchmarks 0p Tier-0 (512D polymer_null, csls = 0.0) on 16 threads (warm runs,
reporting mean and best ms/query separately from one-time index build/load):
  (0) Legacy speed_pareto.py baseline (float32 GEMM -> float64 cast -> Python argpartition)
      with exact 3-part latency decomposition.
  (a) FAISS IndexFlatIP (float32)
  (b) FAISS IndexScalarQuantizer (QT_8bit, QT_4bit)
  (c) FAISS IndexIVFScalarQuantizer (QT_8bit, nlist=1024, nprobe=16, 32) at 1,000,000 scale
  (d) Decomposed GEMM vs top-1000 vs unclipped conformal threshold (score >= lambda_1)
      via both FAISS range_search and vectorized float32 GEMM + mask.
Also verifies Stage-1 shortlist overlap and biological Fam/SFam/Fold recall@1000 and
recall@matched_kq on SCOPe40 and CATH.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
import sys

THREADS = int(os.environ.get("BENCH_THREADS", "16"))
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(THREADS)

sys.path.insert(0, (_P("PANEL") + "/speed_v2/pylib"))
sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import gc
import json
import time
from pathlib import Path

import faiss
import numpy as np
import panel_common as P

faiss.omp_set_num_threads(THREADS)


def l2_norm_rows(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return np.ascontiguousarray(X / np.maximum(nrm, 1e-12), dtype=np.float32)


def time_warm(fn, warmup=2, runs=5):
    for _ in range(warmup):
        fn()
    secs = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        secs.append(time.perf_counter() - t0)
    return {
        "warmup_runs": warmup,
        "runs": runs,
        "runs_seconds": secs,
        "best_s": float(min(secs)),
        "mean_s": float(np.mean(secs)),
    }


def add_per_query(d, nq):
    out = dict(d)
    out["n_queries"] = int(nq)
    out["best_ms_per_query"] = 1000.0 * d["best_s"] / float(nq)
    out["mean_ms_per_query"] = 1000.0 * d["mean_s"] / float(nq)
    return out


def topk_nonself_from_faiss(I, q_gal_idx, k):
    """Drop self index per query from (nq, k+1) FAISS top-(k+1) array -> (nq, k)."""
    nq = I.shape[0]
    out = np.empty((nq, k), dtype=np.int32)
    for r in range(nq):
        row = I[r]
        keep = row[row != q_gal_idx[r]]
        out[r] = keep[:k]
    return out


def stage1_bio_recall(es, gal_names, cand_rows):
    """Query-weighted and fold-cluster-weighted Stage-1 recall across Fam/SFam/Fold (or S35/H/T)."""
    gal_es_idx = np.array([es.di[nm] for nm in gal_names], dtype=np.int64)
    nq = len(es.queries)
    levels = es.label_receipt["levels"]
    arrs = [es.fam_arr, es.sfam_arr, es.fold_arr]
    res = {}
    for lv_name, lv_arr in zip(levels, arrs):
        rec_q = []
        for r in range(nq):
            qi = es.qi[r]
            pos = (lv_arr == lv_arr[qi])
            pos[qi] = False
            # Restrict to alignable gallery (matches EvalSet)
            pos &= es.alignable
            n_pos = int(pos.sum())
            if n_pos == 0:
                continue
            chosen_es = gal_es_idx[cand_rows[r]]
            chosen_es = chosen_es[chosen_es != qi]
            hits = int(pos[chosen_es].sum())
            rec_q.append(hits / float(n_pos))
        res[lv_name] = {
            "eligible_queries": len(rec_q),
            "mean_recall": float(np.mean(rec_q)) if rec_q else None,
        }
    return res


def shortlist_overlap(ref_topk, test_topk):
    nq, k = ref_topk.shape
    ov = []
    for r in range(nq):
        ov.append(len(set(ref_topk[r].tolist()) & set(test_topk[r].tolist())) / float(k))
    return float(np.mean(ov))


def calibrated_lambdas():
    """Extract mean certified unclipped Stage-1 conformal thresholds from conformal_fold_sfam_c1c2.json."""
    p = P.PANEL_ROOT / "results" / "conformal_fold_sfam_c1c2.json"
    d = json.loads(p.read_text())
    out = {"scope": {}, "cath": {}}
    # CATH has tier0_polymer_null directly; scope_q1000_quant_parity has tier0
    for seed_row in d["cath"]["per_seed"]:
        s1 = seed_row["stage1"].get("tier0_polymer_null", {})
        for cell in ("Fold@0.1", "Fold@0.2"):
            lam = s1.get(cell, {}).get("crc", {}).get("lambda_")
            if isinstance(lam, (int, float)) and np.isfinite(lam):
                out["cath"].setdefault(cell, []).append(float(lam))
    for seed_row in d["scope_q1000_quant_parity"]["per_seed"]:
        s1 = seed_row["stage1"].get("tier0", {})
        for cell in ("Fold@0.1", "Fold@0.2"):
            lam = s1.get(cell, {}).get("crc", {}).get("lambda_")
            if isinstance(lam, (int, float)) and np.isfinite(lam):
                out["scope"].setdefault(cell, []).append(float(lam))
    # Also compute exact Fold@0.10 / Fold@0.20 empirical quantile threshold directly on scope polymer_null
    # if polymer_null wasn't in scope_q1000_quant_parity, or use mean calibrated threshold.
    return {
        b: {c: float(np.mean(v)) for c, v in kv.items()}
        for b, kv in out.items()
    }


def build_sq_index(Z_gal, qtype_name):
    d = Z_gal.shape[1]
    qtype = getattr(faiss.ScalarQuantizer, qtype_name)
    t0 = time.perf_counter()
    idx = faiss.IndexScalarQuantizer(d, qtype, faiss.METRIC_INNER_PRODUCT)
    idx.train(Z_gal)
    idx.add(Z_gal)
    build_s = time.perf_counter() - t0
    code_bytes = int(Z_gal.shape[0] * idx.code_size)
    return idx, build_s, code_bytes


def benchmark_real_gallery(bench, Z_gal, gal_names, npz_path, lambdas, matched_kq_arr):
    es = P.make_evalset(bench)
    n2i = {nm: i for i, nm in enumerate(gal_names)}
    q_all_idx = np.array([n2i[q] for q in es.queries], dtype=np.int32)
    Zq_all = np.ascontiguousarray(Z_gal[q_all_idx], dtype=np.float32)
    nq_full = len(es.queries)
    N_gal, D = Z_gal.shape
    k = 1000

    out = {
        "bench": bench,
        "gallery_npz": str(npz_path),
        "gallery_npz_sha256": P.sha256(npz_path),
        "n_gallery": int(N_gal),
        "n_evalset_total_domains": int(es.N),
        "dim": int(D),
        "csls": 0.0,
        "threads": THREADS,
        "n_queries_full": int(nq_full),
        "methods": {},
        "recall_and_parity": {},
        "decomposed": {},
    }

    # If SCOPe40 (11,202 alignable vs 11,211 total with 9 no-coords domains), also build 11,211 padded gallery check
    if bench == "scope" and es.N == 11211 and N_gal == 11202:
        Z_11211 = np.zeros((es.N, D), dtype=np.float32)
        for i, nm in enumerate(gal_names):
            Z_11211[es.di[nm]] = Z_gal[i]
        t0 = time.perf_counter()
        idx_11211 = faiss.IndexFlatIP(D)
        idx_11211.add(Z_11211)
        b_11211 = time.perf_counter() - t0
        Zq64 = np.ascontiguousarray(Z_11211[es.qi[:64]], dtype=np.float32)
        Zq250 = np.ascontiguousarray(Z_11211[es.qi], dtype=np.float32)
        out["scope_11211_full_check"] = {
            "n_gallery": 11211,
            "db_build_s": float(b_11211),
            "flat_ip_q64": add_per_query(time_warm(lambda: idx_11211.search(Zq64, k + 1)), 64),
            "flat_ip_q250": add_per_query(time_warm(lambda: idx_11211.search(Zq250, k + 1)), 250),
        }

    # Build indices once (measuring DB build/quantize separately from warm query search)
    t0 = time.perf_counter()
    idx_flat = faiss.IndexFlatIP(D)
    idx_flat.add(Z_gal)
    flat_build_s = time.perf_counter() - t0

    idx_sq8, sq8_build_s, sq8_bytes = build_sq_index(Z_gal, "QT_8bit")
    idx_sq4, sq4_build_s, sq4_bytes = build_sq_index(Z_gal, "QT_4bit")

    # Verify accuracy & shortlist parity on FULL query panel
    D_flat, I_flat = idx_flat.search(Zq_all, k + 1)
    D_sq8, I_sq8 = idx_sq8.search(Zq_all, k + 1)
    D_sq4, I_sq4 = idx_sq4.search(Zq_all, k + 1)

    topk_flat = topk_nonself_from_faiss(I_flat, q_gal_idx=q_all_idx, k=k)
    topk_sq8  = topk_nonself_from_faiss(I_sq8,  q_gal_idx=q_all_idx, k=k)
    topk_sq4  = topk_nonself_from_faiss(I_sq4,  q_gal_idx=q_all_idx, k=k)

    # Also exact BLAS reference top-1000
    S_ref = Zq_all @ Z_gal.T
    S_ref[np.arange(nq_full), q_all_idx] = -np.inf
    topk_blas = np.empty((nq_full, k), dtype=np.int32)
    for r in range(nq_full):
        p1 = np.argpartition(-S_ref[r], k)[:k]
        topk_blas[r] = p1[np.argsort(-S_ref[r, p1])]

    # Matched k_q slices
    mkq_flat = [topk_flat[r, :matched_kq_arr[r]] for r in range(nq_full)]
    mkq_sq8  = [topk_sq8[r,  :matched_kq_arr[r]] for r in range(nq_full)]
    mkq_sq4  = [topk_sq4[r,  :matched_kq_arr[r]] for r in range(nq_full)]

    out["recall_and_parity"] = {
        "top1000_overlap_vs_blas": {
            "IndexFlatIP_fp32": shortlist_overlap(topk_blas, topk_flat),
            "IndexScalarQuantizer_QT_8bit": shortlist_overlap(topk_flat, topk_sq8),
            "IndexScalarQuantizer_QT_4bit": shortlist_overlap(topk_flat, topk_sq4),
        },
        "bio_recall_at_1000": {
            "IndexFlatIP_fp32": stage1_bio_recall(es, gal_names, topk_flat),
            "IndexScalarQuantizer_QT_8bit": stage1_bio_recall(es, gal_names, topk_sq8),
            "IndexScalarQuantizer_QT_4bit": stage1_bio_recall(es, gal_names, topk_sq4),
        },
        "bio_recall_at_matched_kq": {
            "mean_matched_kq": float(np.mean(matched_kq_arr)),
            "IndexFlatIP_fp32": stage1_bio_recall(es, gal_names, mkq_flat),
            "IndexScalarQuantizer_QT_8bit": stage1_bio_recall(es, gal_names, mkq_sq8),
            "IndexScalarQuantizer_QT_4bit": stage1_bio_recall(es, gal_names, mkq_sq4),
        },
    }

    # Benchmark across batch sizes: q=64 (matches speed_pareto.py probe_q=64), q=250, and q=nq_full (if >250)
    batch_sizes = [64, 250] if nq_full == 250 else [64, 250, nq_full]
    for bq in batch_sizes:
        Zq = np.ascontiguousarray(Zq_all[:bq], dtype=np.float32)
        qidx = q_all_idx[:bq]
        sfx = f"q{bq}"

        # (0) Legacy speed_pareto.py lines 246-254 verbatim
        def legacy_all():
            Scos = (Zq @ Z_gal.T).astype(np.float64)
            Scos[np.arange(bq), qidx] = -np.inf
            for row in Scos:
                kk = min(k, len(row) - 1)
                p1 = np.argpartition(-row, kk)[:kk]
                _ = p1[np.argsort(-row[p1])]

        out["methods"][f"legacy_speed_pareto_py_{sfx}"] = {
            "db_build_s": 0.0,
            "gallery_bytes": int(Z_gal.nbytes),
            **add_per_query(time_warm(legacy_all, warmup=2, runs=5), bq),
        }

        # (a) FAISS IndexFlatIP (float32)
        out["methods"][f"faiss_IndexFlatIP_fp32_{sfx}"] = {
            "db_build_s": float(flat_build_s),
            "gallery_bytes": int(N_gal * D * 4),
            "bytes_per_domain": int(D * 4),
            **add_per_query(time_warm(lambda: idx_flat.search(Zq, k + 1), warmup=2, runs=7), bq),
        }

        # (b1) FAISS IndexScalarQuantizer (QT_8bit)
        out["methods"][f"faiss_IndexScalarQuantizer_QT_8bit_{sfx}"] = {
            "db_build_s": float(sq8_build_s),
            "gallery_bytes": int(sq8_bytes),
            "bytes_per_domain": int(sq8_bytes // N_gal),
            **add_per_query(time_warm(lambda: idx_sq8.search(Zq, k + 1), warmup=2, runs=7), bq),
        }

        # (b2) FAISS IndexScalarQuantizer (QT_4bit)
        out["methods"][f"faiss_IndexScalarQuantizer_QT_4bit_{sfx}"] = {
            "db_build_s": float(sq4_build_s),
            "gallery_bytes": int(sq4_bytes),
            "bytes_per_domain": int(sq4_bytes // N_gal),
            **add_per_query(time_warm(lambda: idx_sq4.search(Zq, k + 1), warmup=2, runs=7), bq),
        }

    # (d) Decomposed GEMM vs top-K vs conformal threshold selection (at q=250)
    bq = 250
    Zq = np.ascontiguousarray(Zq_all[:bq], dtype=np.float32)
    qidx = q_all_idx[:bq]
    S_buf = np.empty((bq, N_gal), dtype=np.float32)

    t_gemm = add_per_query(time_warm(lambda: np.matmul(Zq, Z_gal.T, out=S_buf), warmup=3, runs=7), bq)
    np.matmul(Zq, Z_gal.T, out=S_buf)
    t_f64_cast = add_per_query(time_warm(lambda: S_buf.astype(np.float64), warmup=2, runs=5), bq)

    S64 = S_buf.astype(np.float64)
    S64[np.arange(bq), qidx] = -np.inf
    def py_argpart_f64():
        for row in S64:
            p1 = np.argpartition(-row, k)[:k]
            _ = p1[np.argsort(-row[p1])]
    t_py_sel_f64 = add_per_query(time_warm(py_argpart_f64, warmup=2, runs=5), bq)

    def vec_argpart_f32():
        np.matmul(Zq, Z_gal.T, out=S_buf)
        S_buf[np.arange(bq), qidx] = -np.inf
        p1 = np.argpartition(-S_buf, k, axis=1)[:, :k]
        vals = np.take_along_axis(S_buf, p1, axis=1)
        order = np.argsort(-vals, axis=1)
        _ = np.take_along_axis(p1, order, axis=1)
    t_gemm_vec_top1000 = add_per_query(time_warm(vec_argpart_f32, warmup=2, runs=7), bq)

    t_faiss_flat_q250 = out["methods"]["faiss_IndexFlatIP_fp32_q250"]

    # Threshold selection (score >= lambda_1) via FAISS range_search AND vectorized mask
    thresh_decomp = {}
    for cell_name, lam in lambdas.items():
        lam_f32 = float(lam)
        # 1) FAISS IndexFlatIP.range_search
        lims, D_rs, I_rs = idx_flat.range_search(Zq, lam_f32)
        mean_k_rs = float(np.mean((np.diff(lims) - 1).clip(min=0)))  # minus self-hit
        t_rs_flat = add_per_query(time_warm(lambda: idx_flat.range_search(Zq, lam_f32), warmup=2, runs=7), bq)
        t_rs_sq8  = add_per_query(time_warm(lambda: idx_sq8.range_search(Zq, lam_f32), warmup=2, runs=7), bq)

        # 2) float32 GEMM + vectorized mask extraction (and pure mask extraction alone)
        np.matmul(Zq, Z_gal.T, out=S_buf)
        S_buf[np.arange(bq), qidx] = -np.inf
        def mask_only():
            m_bool = S_buf >= lam_f32
            _ = [np.flatnonzero(m_bool[r]) for r in range(bq)]
        def gemm_plus_mask():
            np.matmul(Zq, Z_gal.T, out=S_buf)
            S_buf[np.arange(bq), qidx] = -np.inf
            m_bool = S_buf >= lam_f32
            _ = [np.flatnonzero(m_bool[r]) for r in range(bq)]

        t_mask_only = add_per_query(time_warm(mask_only, warmup=2, runs=7), bq)
        t_gemm_mask = add_per_query(time_warm(gemm_plus_mask, warmup=2, runs=7), bq)
        thresh_decomp[cell_name] = {
            "lambda_1": lam_f32,
            "mean_shortlist_k_unclipped": mean_k_rs,
            "faiss_IndexFlatIP_range_search": t_rs_flat,
            "faiss_QT_8bit_range_search": t_rs_sq8,
            "blas_gemm_plus_vectorized_mask": t_gemm_mask,
            "vectorized_mask_selection_only": t_mask_only,
        }

    out["decomposed"] = {
        "n_queries": bq,
        "pure_blas_fp32_gemm": t_gemm,
        "legacy_fp32_to_fp64_cast_only": t_f64_cast,
        "legacy_python_argpartition_f64_only": t_py_sel_f64,
        "blas_fp32_gemm_plus_vec_top1000": t_gemm_vec_top1000,
        "faiss_IndexFlatIP_top1000_total": {
            "best_ms_per_query": t_faiss_flat_q250["best_ms_per_query"],
            "mean_ms_per_query": t_faiss_flat_q250["mean_ms_per_query"],
        },
        "implied_faiss_topk_selection_ms_per_query": max(
            0.0, t_faiss_flat_q250["mean_ms_per_query"] - t_gemm["mean_ms_per_query"]
        ),
        "implied_vec_topk_selection_ms_per_query": max(
            0.0, t_gemm_vec_top1000["mean_ms_per_query"] - t_gemm["mean_ms_per_query"]
        ),
        "threshold_selection": thresh_decomp,
    }
    return out


def benchmark_1m_scale(Z_scope, Z_cath, scope_queries_idx, lambda_1m):
    """Benchmark 1,000,000-domain gallery scale on 512D polymer_null vectors."""
    N_1M = 1_000_000
    D = 512
    k = 1000
    print(f"[stage1] Synthesizing realistic {N_1M:,}-domain 512D unit-norm gallery...", flush=True)
    t_gen0 = time.perf_counter()
    rng = np.random.default_rng(20261118)
    pool = np.concatenate([Z_scope, Z_cath], axis=0)  # 41,946 real protein domain 512D vectors
    Z_1m = np.empty((N_1M, D), dtype=np.float32)
    n_sc = Z_scope.shape[0]
    Z_1m[:n_sc] = Z_scope  # embed exact SCOPe40 gallery at 0..11201

    # Generate remaining 988,798 vectors in chunks to keep peak RAM small
    rem = N_1M - n_sc
    chunk = 100_000
    off = n_sc
    while off < N_1M:
        m = min(chunk, N_1M - off)
        tpl_idx = rng.integers(0, pool.shape[0], size=m)
        noise = rng.standard_normal((m, D), dtype=np.float32) * np.float32(0.25 / np.sqrt(D))
        Z_1m[off:off + m] = l2_norm_rows(pool[tpl_idx] + noise)
        off += m
    gen_s = time.perf_counter() - t_gen0
    print(f"[stage1] Built 1M gallery ({Z_1m.nbytes / 1e9:.2f} GB) in {gen_s:.2f}s", flush=True)

    Zq_250 = np.ascontiguousarray(Z_scope[scope_queries_idx[:250]], dtype=np.float32)
    Zq_64  = np.ascontiguousarray(Zq_250[:64], dtype=np.float32)
    qidx_250 = scope_queries_idx[:250]
    qidx_64  = scope_queries_idx[:64]

    out = {
        "n_gallery": N_1M,
        "dim": D,
        "csls": 0.0,
        "threads": THREADS,
        "generation_note": "Exact 11,202 SCOPe40 polymer_null vectors at [0:11202] + 988,798 perturbed & L2-renormalized templates drawn from real SCOPe+CATH polymer_null 512D pool (seed 20261118, sigma=0.25/sqrt(512))",
        "methods": {},
        "ann_recall_vs_exact_flat_ip": {},
        "decomposed_q250": {},
    }

    # (a) FAISS IndexFlatIP (float32, 2.048 GB)
    print("[stage1:1M] IndexFlatIP...", flush=True)
    t0 = time.perf_counter()
    idx_flat = faiss.IndexFlatIP(D)
    idx_flat.add(Z_1m)
    flat_build_s = time.perf_counter() - t0
    D_exact, I_exact = idx_flat.search(Zq_250, k + 1)
    topk_exact = topk_nonself_from_faiss(I_exact, qidx_250, k)

    out["methods"]["faiss_IndexFlatIP_fp32_q64"] = {
        "db_build_s": float(flat_build_s),
        "gallery_bytes": int(N_1M * D * 4),
        "bytes_per_domain": D * 4,
        **add_per_query(time_warm(lambda: idx_flat.search(Zq_64, k + 1), warmup=1, runs=4), 64),
    }
    out["methods"]["faiss_IndexFlatIP_fp32_q250"] = {
        "db_build_s": float(flat_build_s),
        "gallery_bytes": int(N_1M * D * 4),
        "bytes_per_domain": D * 4,
        **add_per_query(time_warm(lambda: idx_flat.search(Zq_250, k + 1), warmup=1, runs=4), 250),
    }

    # Decomposed GEMM vs top-1000 vs range_search at 1M (q=64 & q=250)
    print("[stage1:1M] Decomposed GEMM & range_search...", flush=True)
    S_buf64 = np.empty((64, N_1M), dtype=np.float32)
    t_gemm64 = add_per_query(time_warm(lambda: np.matmul(Zq_64, Z_1m.T, out=S_buf64), warmup=1, runs=4), 64)
    del S_buf64
    gc.collect()

    S_buf250 = np.empty((250, N_1M), dtype=np.float32)
    t_gemm250 = add_per_query(time_warm(lambda: np.matmul(Zq_250, Z_1m.T, out=S_buf250), warmup=1, runs=4), 250)

    lam_f32 = float(lambda_1m)
    lims_1m, _, _ = idx_flat.range_search(Zq_250, lam_f32)
    mean_k_1m = float(np.mean((np.diff(lims_1m) - 1).clip(min=0)))
    t_rs_flat_1m = add_per_query(time_warm(lambda: idx_flat.range_search(Zq_250, lam_f32), warmup=1, runs=4), 250)

    np.matmul(Zq_250, Z_1m.T, out=S_buf250)
    S_buf250[np.arange(250), qidx_250] = -np.inf
    def mask_only_1m():
        mb = S_buf250 >= lam_f32
        _ = [np.flatnonzero(mb[r]) for r in range(250)]
    t_mask_only_1m = add_per_query(time_warm(mask_only_1m, warmup=1, runs=4), 250)
    del S_buf250
    gc.collect()

    # Legacy speed_pareto.py at 1M on q=64 (to show float64 + Python argpartition blowup at 1M!)
    def legacy_1m_q64():
        Scos = (Zq_64 @ Z_1m.T).astype(np.float64)
        Scos[np.arange(64), qidx_64] = -np.inf
        for row in Scos:
            p1 = np.argpartition(-row, k)[:k]
            _ = p1[np.argsort(-row[p1])]
    out["methods"]["legacy_speed_pareto_py_q64"] = {
        "db_build_s": 0.0,
        "gallery_bytes": int(N_1M * D * 4),
        **add_per_query(time_warm(legacy_1m_q64, warmup=1, runs=3), 64),
    }

    del idx_flat
    gc.collect()

    # (b) FAISS IndexScalarQuantizer QT_8bit (512 MB) and QT_4bit (256 MB)
    print("[stage1:1M] IndexScalarQuantizer QT_8bit & QT_4bit...", flush=True)
    idx_sq8, sq8_build_s, sq8_bytes = build_sq_index(Z_1m, "QT_8bit")
    _, I_sq8 = idx_sq8.search(Zq_250, k + 1)
    topk_sq8 = topk_nonself_from_faiss(I_sq8, qidx_250, k)
    out["ann_recall_vs_exact_flat_ip"]["IndexScalarQuantizer_QT_8bit_top1000_recall"] = shortlist_overlap(topk_exact, topk_sq8)
    out["methods"]["faiss_IndexScalarQuantizer_QT_8bit_q64"] = {
        "db_build_s": float(sq8_build_s),
        "gallery_bytes": sq8_bytes,
        "bytes_per_domain": sq8_bytes // N_1M,
        **add_per_query(time_warm(lambda: idx_sq8.search(Zq_64, k + 1), warmup=1, runs=4), 64),
    }
    out["methods"]["faiss_IndexScalarQuantizer_QT_8bit_q250"] = {
        "db_build_s": float(sq8_build_s),
        "gallery_bytes": sq8_bytes,
        "bytes_per_domain": sq8_bytes // N_1M,
        **add_per_query(time_warm(lambda: idx_sq8.search(Zq_250, k + 1), warmup=1, runs=4), 250),
    }
    t_rs_sq8_1m = add_per_query(time_warm(lambda: idx_sq8.range_search(Zq_250, lam_f32), warmup=1, runs=4), 250)
    del idx_sq8
    gc.collect()

    idx_sq4, sq4_build_s, sq4_bytes = build_sq_index(Z_1m, "QT_4bit")
    _, I_sq4 = idx_sq4.search(Zq_250, k + 1)
    topk_sq4 = topk_nonself_from_faiss(I_sq4, qidx_250, k)
    out["ann_recall_vs_exact_flat_ip"]["IndexScalarQuantizer_QT_4bit_top1000_recall"] = shortlist_overlap(topk_exact, topk_sq4)
    out["methods"]["faiss_IndexScalarQuantizer_QT_4bit_q64"] = {
        "db_build_s": float(sq4_build_s),
        "gallery_bytes": sq4_bytes,
        "bytes_per_domain": sq4_bytes // N_1M,
        **add_per_query(time_warm(lambda: idx_sq4.search(Zq_64, k + 1), warmup=1, runs=4), 64),
    }
    out["methods"]["faiss_IndexScalarQuantizer_QT_4bit_q250"] = {
        "db_build_s": float(sq4_build_s),
        "gallery_bytes": sq4_bytes,
        "bytes_per_domain": sq4_bytes // N_1M,
        **add_per_query(time_warm(lambda: idx_sq4.search(Zq_250, k + 1), warmup=1, runs=4), 250),
    }
    del idx_sq4
    gc.collect()

    # (c) FAISS IndexIVFScalarQuantizer (QT_8bit, nlist=1024, nprobe=16, 32, 64)
    print("[stage1:1M] IndexIVFScalarQuantizer (QT_8bit, nlist=1024)...", flush=True)
    nlist = 1024
    t0 = time.perf_counter()
    quantizer = faiss.IndexFlatIP(D)
    idx_ivf = faiss.IndexIVFScalarQuantizer(
        quantizer, D, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT, False
    )
    # Train on 65,536 subsampled gallery rows (standard FAISS 64*nlist training)
    train_idx = rng.choice(N_1M, size=min(65536, N_1M), replace=False)
    Z_train = np.ascontiguousarray(Z_1m[train_idx], dtype=np.float32)
    t_tr0 = time.perf_counter()
    idx_ivf.train(Z_train)
    ivf_train_s = time.perf_counter() - t_tr0
    t_add0 = time.perf_counter()
    idx_ivf.add(Z_1m)
    ivf_add_s = time.perf_counter() - t_add0
    ivf_total_build_s = time.perf_counter() - t0
    ivf_bytes = int(N_1M * (idx_ivf.code_size + 8) + nlist * D * 4)

    ivf_rs_timings = {}
    for nprobe in (16, 32, 64):
        idx_ivf.nprobe = nprobe
        _, I_ivf = idx_ivf.search(Zq_250, k + 1)
        topk_ivf = topk_nonself_from_faiss(I_ivf, qidx_250, k)
        rec = shortlist_overlap(topk_exact, topk_ivf)
        out["ann_recall_vs_exact_flat_ip"][f"IndexIVFScalarQuantizer_QT_8bit_nlist1024_nprobe{nprobe}_top1000_recall"] = rec
        out["methods"][f"faiss_IndexIVFSQ_QT_8bit_nlist1024_nprobe{nprobe}_q64"] = {
            "db_train_s": float(ivf_train_s),
            "db_add_s": float(ivf_add_s),
            "db_build_s": float(ivf_total_build_s),
            "nlist": nlist,
            "nprobe": nprobe,
            "gallery_bytes_approx": ivf_bytes,
            "top1000_recall_vs_flat": rec,
            **add_per_query(time_warm(lambda: idx_ivf.search(Zq_64, k + 1), warmup=2, runs=7), 64),
        }
        out["methods"][f"faiss_IndexIVFSQ_QT_8bit_nlist1024_nprobe{nprobe}_q250"] = {
            "db_train_s": float(ivf_train_s),
            "db_add_s": float(ivf_add_s),
            "db_build_s": float(ivf_total_build_s),
            "nlist": nlist,
            "nprobe": nprobe,
            "gallery_bytes_approx": ivf_bytes,
            "top1000_recall_vs_flat": rec,
            **add_per_query(time_warm(lambda: idx_ivf.search(Zq_250, k + 1), warmup=2, runs=7), 250),
        }
        if nprobe in (16, 32):
            ivf_rs_timings[f"nprobe{nprobe}"] = add_per_query(
                time_warm(lambda: idx_ivf.range_search(Zq_250, lam_f32), warmup=2, runs=7), 250
            )

    out["decomposed_q250"] = {
        "pure_blas_fp32_gemm_q64": t_gemm64,
        "pure_blas_fp32_gemm_q250": t_gemm250,
        "faiss_IndexFlatIP_top1000_q250": {
            "best_ms_per_query": out["methods"]["faiss_IndexFlatIP_fp32_q250"]["best_ms_per_query"],
            "mean_ms_per_query": out["methods"]["faiss_IndexFlatIP_fp32_q250"]["mean_ms_per_query"],
        },
        "implied_faiss_topk_selection_ms_per_query": max(
            0.0,
            out["methods"]["faiss_IndexFlatIP_fp32_q250"]["mean_ms_per_query"] - t_gemm250["mean_ms_per_query"],
        ),
        "threshold_selection_lambda1": {
            "lambda_1": lam_f32,
            "mean_shortlist_k_unclipped": mean_k_1m,
            "faiss_IndexFlatIP_range_search": t_rs_flat_1m,
            "faiss_QT_8bit_range_search": t_rs_sq8_1m,
            "faiss_IVFSQ_QT_8bit_range_search": ivf_rs_timings,
            "vectorized_mask_selection_only": t_mask_only_1m,
        },
    }
    return out


def main():
    t_start = time.time()
    load_start = os.getloadavg()
    lams = calibrated_lambdas()
    print("[stage1] Calibrated conformal lambdas:", lams, flush=True)

    # Load SCOPe40 polymer_null
    p_scope = P.PANEL_ROOT / "tier0_vec512_polymer_null_scope.npz"
    z_sc = np.load(p_scope)
    names_sc = [str(x) for x in z_sc["names"]]
    Z_sc = l2_norm_rows(z_sc["Z"])
    es_sc = P.make_evalset("scope")
    bd_sc = P.BenchDataLocal("scope")
    mkq_sc = np.array([len(c) for c in P.load_candset("scope", "tier0_matched_kq", bd_sc, es_sc)], dtype=np.int32)

    # Calibrate exact CRC Fold@0.10 and Fold@0.20 on held-out calibration fold-half of scope_q1000 (seed 100, zero test leakage)
    n2i_sc = {nm: i for i, nm in enumerate(names_sc)}
    qidx_sc = np.array([n2i_sc[q] for q in es_sc.queries], dtype=np.int32)
    sys.path.insert(0, _P("LIB"))
    import conformal_crc as CRC
    es_sc1k = P.make_evalset("scope_q1000")
    uniq_folds = sorted(set(es_sc1k.cluster.tolist()))
    rng_cal = np.random.default_rng(100)
    rng_cal.shuffle(uniq_folds)
    cal_folds = set(uniq_folds[:len(uniq_folds) // 2])
    cal_mask = np.array([c in cal_folds for c in es_sc1k.cluster], dtype=bool)
    qidx_cal = np.array([n2i_sc[es_sc1k.queries[r]] for r in np.flatnonzero(cal_mask)], dtype=np.int32)
    S_cal = Z_sc[qidx_cal] @ Z_sc.T
    S_cal[np.arange(len(qidx_cal)), qidx_cal] = -np.inf
    gal_es_sc = np.array([es_sc1k.di[nm] for nm in names_sc], dtype=np.int64)
    S_cal_es = np.full((len(qidx_cal), es_sc1k.N), -np.inf, np.float32)
    S_cal_es[:, gal_es_sc] = S_cal
    qi_cal = es_sc1k.qi[cal_mask]
    pos_idx_cal = []
    for qi in qi_cal:
        pm = (es_sc1k.fold_arr == es_sc1k.fold_arr[qi]) & es_sc1k.alignable
        pm[qi] = False
        pos_idx_cal.append(np.flatnonzero(pm))
    crc10_sc = CRC.level_fnr_crc(S_cal_es, pos_idx_cal, alpha=0.10, level="Fold", cluster_ids_cal=es_sc1k.cluster[cal_mask])
    crc20_sc = CRC.level_fnr_crc(S_cal_es, pos_idx_cal, alpha=0.20, level="Fold", cluster_ids_cal=es_sc1k.cluster[cal_mask])
    lams_sc = {
        "Fold@0.10_polymer_null": float(crc10_sc["lambda_"]),
        "Fold@0.20_polymer_null": float(crc20_sc["lambda_"]),
    }
    print("[stage1] SCOPe polymer_null CRC lambdas:", lams_sc, flush=True)

    print("[stage1] Running SCOPe40 benchmark...", flush=True)
    res_scope = benchmark_real_gallery("scope", Z_sc, names_sc, p_scope, lams_sc, mkq_sc)

    # Load CATH polymer_null AND tier0_vec512_gallery_cath (both 30,744 x 512)
    p_cath_poly = P.PANEL_ROOT / "tier0_vec512_polymer_null_cath.npz"
    p_cath_gal  = P.PANEL_ROOT / "tier0_vec512_gallery_cath.npz"
    z_ca_poly = np.load(p_cath_poly)
    names_ca = [str(x) for x in z_ca_poly["names"]]
    Z_ca_poly = l2_norm_rows(z_ca_poly["Z"])

    z_ca_gal = np.load(p_cath_gal)
    names_ca_gal = [str(x) for x in z_ca_gal["names"]]
    Z_ca_gal = l2_norm_rows(z_ca_gal["Z_t0"])
    assert names_ca == names_ca_gal

    es_ca = P.make_evalset("cath")
    bd_ca = P.BenchDataLocal("cath")
    mkq_ca = np.array([len(c) for c in P.load_candset("cath", "tier0_matched_kq", bd_ca, es_ca)], dtype=np.int32)
    lams_ca = {
        "Fold@0.10_polymer_null": lams["cath"]["Fold@0.1"],
        "Fold@0.20_polymer_null": lams["cath"]["Fold@0.2"],
    }
    print("[stage1] Running CATH polymer_null benchmark...", flush=True)
    res_cath = benchmark_real_gallery("cath", Z_ca_poly, names_ca, p_cath_poly, lams_ca, mkq_ca)

    # Also record recall/timing parity on tier0_vec512_gallery_cath.npz as requested in brief
    idx_ca_t0 = faiss.IndexFlatIP(512)
    idx_ca_t0.add(Z_ca_gal)
    n2i_ca = {nm: i for i, nm in enumerate(names_ca)}
    qidx_ca = np.array([n2i_ca[q] for q in es_ca.queries], dtype=np.int32)
    Zq_ca250 = np.ascontiguousarray(Z_ca_gal[qidx_ca[:250]], dtype=np.float32)
    _, I_ca_t0 = idx_ca_t0.search(np.ascontiguousarray(Z_ca_gal[qidx_ca], dtype=np.float32), 1001)
    topk_ca_t0 = topk_nonself_from_faiss(I_ca_t0, qidx_ca, 1000)
    res_cath["tier0_vec512_gallery_cath_check"] = {
        "npz": str(p_cath_gal),
        "sha256": P.sha256(p_cath_gal),
        "flat_ip_q250": add_per_query(time_warm(lambda: idx_ca_t0.search(Zq_ca250, 1001), warmup=2, runs=7), 250),
        "bio_recall_at_1000": stage1_bio_recall(es_ca, names_ca, topk_ca_t0),
    }

    # 1,000,000-domain gallery benchmark
    res_1m = benchmark_1m_scale(Z_sc, Z_ca_poly, qidx_sc, lams_sc["Fold@0.20_polymer_null"])

    out_all = {
        "host": os.uname().nodename,
        "threads": THREADS,
        "faiss_version": faiss.__version__,
        "numpy_version": np.__version__,
        "csls": 0.0,
        "loadavg_start": list(load_start),
        "loadavg_end": list(os.getloadavg()),
        "wall_seconds": time.time() - t_start,
        "scope40": res_scope,
        "cath": res_cath,
        "sim_1m": res_1m,
    }
    out_p = Path((_P("PANEL") + "/speed_v2/stage1_faiss_results.json"))
    P.save_json(out_p, out_all)
    print(f"[stage1] Saved {out_p} in {out_all['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
