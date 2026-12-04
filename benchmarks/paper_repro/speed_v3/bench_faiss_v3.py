#!/usr/bin/env python3
"""Task 2: FAISS 1.16.0 SuperKMeans / FastScan / RaBitQFastScan / PQFastScan / EDEN / SQ8 suite.

Benchmarks on 16 threads (csls = 0.0 strictly enforced everywhere, 0 neural weights):
  1. Upstream audit: PyPI faiss-cpu==1.16.0 vs standalone PyPI emeans==0.1.1 vs FAISS 1.16.0's
     built-in SuperKMeans + IndexSQFastScan + IndexIVFSQFastScan + IndexRaBitQFastScan +
     IndexIVFRaBitQFastScan + IndexIVFPQFastScan + IndexEDEN + IndexIVFEDEN + ScalarQuantizer
     (QT_8bit, QT_fp16, QT_8bit_tqmse, QT_8bit_eden).
  2. SuperKMeans(spherical=True) vs standard faiss.Clustering(spherical=True) IVF centroid training
     speed & quantization objective on SCOPe40 (11,202 x 512), CATH (30,744 x 512), and 1M gallery
     (65,536 & 262,144 training subsets, nlist=1024).
  3. Warm 16-thread query latency (best / mean ms/q on q=250), shortlist overlap vs exact BLAS,
     and biological recall@1000 (Fam/SFam/Fold on SCOPe40; S35/H/T on CATH; top-1000 recall at 1M)
     across Flat/Quantized/FastScan/IVF (+ optional exact fp32 RefineFlat reranking).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

THREADS = int(os.environ.get("BENCH_THREADS", "16"))
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(THREADS)

sys.path.insert(0, (_P("PANEL") + "/speed_v2/pylib"))
sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import faiss
import numpy as np
import panel_common as P

faiss.omp_set_num_threads(THREADS)


def l2_norm_rows(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return np.ascontiguousarray(X / np.maximum(nrm, 1e-12), dtype=np.float32)


def time_warm(fn, warmup=2, runs=6):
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
        "runs_seconds": [float(x) for x in secs],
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
    nq = I.shape[0]
    out = np.empty((nq, k), dtype=np.int32)
    for r in range(nq):
        row = I[r]
        keep = row[row != q_gal_idx[r]]
        if len(keep) >= k:
            out[r] = keep[:k]
        else:
            out[r, :len(keep)] = keep
            out[r, len(keep):] = -1
    return out


def shortlist_overlap(ref_topk, test_topk):
    nq, k = ref_topk.shape
    ov = []
    for r in range(nq):
        s_test = set(int(x) for x in test_topk[r] if x >= 0)
        ov.append(len(set(ref_topk[r].tolist()) & s_test) / float(k))
    return float(np.mean(ov))


def stage1_bio_recall(es, gal_names, cand_rows):
    gal_es_idx = np.array([es.di[nm] for nm in gal_names], dtype=np.int64)
    nq = len(es.queries)
    levels = es.label_receipt["levels"]
    arrs = [es.fam_arr, es.sfam_arr, es.fold_arr]
    res = {}
    for lv_name, lv_arr in zip(levels, arrs):
        rec_q = []
        for r in range(nq):
            qi = es.qi[r]
            pos = (lv_arr == lv_arr[qi]) & es.alignable
            pos[qi] = False
            n_pos = int(pos.sum())
            if n_pos == 0:
                continue
            valid_c = cand_rows[r][cand_rows[r] >= 0]
            chosen_es = gal_es_idx[valid_c]
            chosen_es = chosen_es[chosen_es != qi]
            hits = int(pos[chosen_es].sum())
            rec_q.append(hits / float(n_pos))
        res[lv_name] = {
            "eligible_queries": len(rec_q),
            "mean_recall": float(np.mean(rec_q)) if rec_q else None,
        }
    return res


def check_upstream_pypi():
    info = {
        "faiss_installed_version": faiss.__version__,
        "faiss_compile_options": faiss.get_compile_options(),
        "faiss_has_emeans_symbol": any("emeans" in x.lower() for x in dir(faiss)),
        "faiss_1_16_0_suite": {
            "SuperKMeans": hasattr(faiss, "SuperKMeans"),
            "ClusteringParameters_use_super_kmeans": hasattr(faiss.ClusteringParameters(), "use_super_kmeans"),
            "IndexSQFastScan": hasattr(faiss, "IndexSQFastScan"),
            "IndexIVFSQFastScan": hasattr(faiss, "IndexIVFSQFastScan"),
            "IndexRaBitQ": hasattr(faiss, "IndexRaBitQ"),
            "IndexRaBitQFastScan": hasattr(faiss, "IndexRaBitQFastScan"),
            "IndexIVFRaBitQ": hasattr(faiss, "IndexIVFRaBitQ"),
            "IndexIVFRaBitQFastScan": hasattr(faiss, "IndexIVFRaBitQFastScan"),
            "IndexPQFastScan": hasattr(faiss, "IndexPQFastScan"),
            "IndexIVFPQFastScan": hasattr(faiss, "IndexIVFPQFastScan"),
            "IndexEDEN": hasattr(faiss, "IndexEDEN"),
            "IndexIVFEDEN": hasattr(faiss, "IndexIVFEDEN"),
            "ScalarQuantizer_types": sorted([a for a in dir(faiss.ScalarQuantizer) if a.startswith("QT_")]),
        },
        "pypi": {},
    }
    for pkg in ("faiss-cpu", "emeans", "superkmeans"):
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=5) as r:
                d = json.loads(r.read().decode())
                info["pypi"][pkg] = {
                    "latest_version": d["info"]["version"],
                    "summary": d["info"].get("summary"),
                    "home_page": d["info"].get("home_page") or (d["info"].get("project_urls") or {}),
                }
        except Exception as e:
            info["pypi"][pkg] = {"error": str(e)}
    return info


def benchmark_clustering(X_train, k, niter=20, seed=1234):
    """Compare standard FAISS Lloyd's spherical K-means vs FAISS 1.16.0 SuperKMeans(spherical=True)."""
    d = X_train.shape[1]
    X_eval = X_train[:min(16384, X_train.shape[0])]

    # 1. Standard FAISS spherical Clustering
    cp = faiss.ClusteringParameters()
    cp.niter = niter
    cp.spherical = True
    cp.seed = seed
    cp.use_super_kmeans = False
    cp.max_points_per_centroid = max(256, (X_train.shape[0] + k - 1) // k)
    clus = faiss.Clustering(d, k, cp)
    q_std = faiss.IndexFlatIP(d)
    t0 = time.perf_counter()
    clus.train(X_train, q_std)
    t_std = time.perf_counter() - t0
    D_std, _ = q_std.search(X_eval, 1)

    # 2. FAISS 1.16.0 SuperKMeans (hierarchical GEMM-pruned spherical K-means)
    skp = faiss.SuperKMeansParameters()
    skp.niter = niter
    skp.spherical = True
    skp.seed = seed
    skp.max_points_per_centroid = max(256, (X_train.shape[0] + k - 1) // k)
    skm = faiss.SuperKMeans(d, k, skp)
    t0 = time.perf_counter()
    skm.train(X_train)
    t_skm = time.perf_counter() - t0
    cents_skm = np.ascontiguousarray(faiss.vector_to_array(skm.centroids).reshape(k, d), dtype=np.float32)
    q_skm = faiss.IndexFlatIP(d)
    q_skm.add(cents_skm)
    D_skm, _ = q_skm.search(X_eval, 1)
    pruning_rates = [float(x) for x in faiss.vector_to_array(skm.gemm_pruning_rates)]

    return {
        "n_train": int(X_train.shape[0]),
        "dim": int(d),
        "nlist": int(k),
        "niter": int(niter),
        "standard_spherical_kmeans": {
            "train_s": float(t_std),
            "mean_nearest_ip": float(np.mean(D_std)),
        },
        "super_kmeans_spherical": {
            "train_s": float(t_skm),
            "speedup_vs_standard_x": float(t_std / max(t_skm, 1e-9)),
            "mean_nearest_ip": float(np.mean(D_skm)),
            "mean_gemm_pruning_rate": float(np.mean(pruning_rates)) if pruning_rates else None,
            "final_iter_gemm_pruning_rate": float(pruning_rates[-1]) if pruning_rates else None,
        },
        "cents_skm": cents_skm,
    }


def make_prequantized_ivf(factory_spec, d, nlist, cents_skm, X_train, X_add):
    """Build an IVF index seeded with SuperKMeans centroids so clustering time is separated cleanly."""
    t0 = time.perf_counter()
    idx = faiss.index_factory(d, factory_spec, faiss.METRIC_INNER_PRODUCT)
    ivf = faiss.extract_index_ivf(idx)
    ivf.quantizer.reset()
    ivf.quantizer.add(cents_skm)
    ivf.cp.niter = 0  # centroids already trained by SuperKMeans!
    t_tr0 = time.perf_counter()
    idx.train(X_train)
    tr_s = time.perf_counter() - t_tr0
    t_ad0 = time.perf_counter()
    idx.add(X_add)
    ad_s = time.perf_counter() - t_ad0
    return idx, tr_s, ad_s, time.perf_counter() - t0


def bench_real_panel(bench, Z_gal, gal_names, nlist):
    es = P.make_evalset(bench)
    n2i = {nm: i for i, nm in enumerate(gal_names)}
    q_all_idx = np.array([n2i[q] for q in es.queries], dtype=np.int32)
    Zq_all = np.ascontiguousarray(Z_gal[q_all_idx], dtype=np.float32)
    Zq_250 = np.ascontiguousarray(Zq_all[:250], dtype=np.float32)
    N_gal, D = Z_gal.shape
    k = 1000

    # Exact BLAS reference
    S_ref = Zq_all @ Z_gal.T
    S_ref[np.arange(len(q_all_idx)), q_all_idx] = -np.inf
    topk_blas = np.empty((len(q_all_idx), k), dtype=np.int32)
    for r in range(len(q_all_idx)):
        p1 = np.argpartition(-S_ref[r], k)[:k]
        topk_blas[r] = p1[np.argsort(-S_ref[r, p1])]

    clus_res = benchmark_clustering(Z_gal, nlist, niter=20)
    cents_skm = clus_res.pop("cents_skm")

    methods = {}

    def eval_idx(name, idx, build_s, approx_bytes, extra=None, runs=7):
        _, I_all = idx.search(Zq_all, k + 1)
        tk = topk_nonself_from_faiss(I_all, q_all_idx, k)
        ov = shortlist_overlap(topk_blas, tk)
        bio = stage1_bio_recall(es, gal_names, tk)
        tm = add_per_query(time_warm(lambda: idx.search(Zq_250, k + 1), warmup=2, runs=runs), 250)
        entry = {
            "db_build_s": float(build_s),
            "gallery_bytes_approx": int(approx_bytes),
            "bytes_per_domain": float(approx_bytes) / float(N_gal),
            "top1000_overlap_vs_blas": ov,
            "bio_recall_at_1000": bio,
            **tm,
        }
        if extra:
            entry.update(extra)
        methods[name] = entry
        print(f"[{bench}] {name:38s}: best={entry['best_ms_per_query']:6.3f} ms/q, mean={entry['mean_ms_per_query']:6.3f} ms/q, ov={ov:.4f}", flush=True)

    # 1. Flat / ScalarQuantizer / FastScan / RaBitQ / EDEN non-IVF indices
    for name, spec, bpd in [
        ("IndexFlatIP_fp32", "Flat", D * 4),
        ("IndexScalarQuantizer_QT_8bit", "SQ8", D),
        ("IndexScalarQuantizer_QT_fp16", "SQfp16", D * 2),
        ("IndexSQFastScan_QT_4bit", "SQ4fs", D // 2),
        ("IndexSQFastScan_QT_4bit_RefineFlat3x", "SQ4fs,RFlat", D * 4 + D // 2),
        ("IndexRaBitQFastScan_1bit", "RaBitQfs_32", D // 8 + 16),
        ("IndexRaBitQFastScan_RefineFlat4x", "RaBitQfs_32,RFlat", D * 4 + D // 8 + 16),
        ("IndexEDEN_4bit", "EDEN4", D // 2 + 8),
        ("IndexEDEN_8bit", "EDEN8", D + 8),
    ]:
        t0 = time.perf_counter()
        idx = faiss.index_factory(D, spec, faiss.METRIC_INNER_PRODUCT)
        if spec.endswith(",RFlat"):
            idx.k_factor = 4.0 if "RaBitQ" in spec else 3.0
        idx.train(Z_gal)
        idx.add(Z_gal)
        eval_idx(name, idx, time.perf_counter() - t0, N_gal * bpd)

    # Also QT_8bit_tqmse and QT_8bit_eden via IndexScalarQuantizer
    for qname, bpd in [("QT_8bit_tqmse", D), ("QT_8bit_eden", D)]:
        t0 = time.perf_counter()
        idx = faiss.IndexScalarQuantizer(D, getattr(faiss.ScalarQuantizer, qname), faiss.METRIC_INNER_PRODUCT)
        idx.train(Z_gal)
        idx.add(Z_gal)
        eval_idx(f"IndexScalarQuantizer_{qname}", idx, time.perf_counter() - t0, N_gal * bpd)

    # 2. SuperKMeans-trained IVF indices on real gallery
    nprobes = [16, 32] if nlist == 128 else [16, 32, 64]
    for base_name, spec, bpd, k_fac in [
        (f"SuperKMeans_IVF{nlist}_SQ8", f"IVF{nlist},SQ8", D + 8, None),
        (f"SuperKMeans_IVF{nlist}_SQ4fs", f"IVF{nlist},SQ4fs", D // 2 + 8, None),
        (f"SuperKMeans_IVF{nlist}_RaBitQfs", f"IVF{nlist},RaBitQfs", D // 8 + 20, None),
        (f"SuperKMeans_IVF{nlist}_RaBitQfs_RFlat4x", f"IVF{nlist},RaBitQfs,RFlat", D * 4 + D // 8 + 20, 4.0),
        (f"SuperKMeans_IVF{nlist}_PQ128x4fs", f"IVF{nlist},PQ128x4fs", 64 + 8, None),
        (f"SuperKMeans_IVF{nlist}_PQ128x4fs_RFlat3x", f"IVF{nlist},PQ128x4fs,RFlat", D * 4 + 64 + 8, 3.0),
        (f"SuperKMeans_IVF{nlist}_EDEN8", f"IVF{nlist},EDEN8", D + 16, None),
    ]:
        idx, tr_s, ad_s, tot_s = make_prequantized_ivf(spec, D, nlist, cents_skm, Z_gal, Z_gal)
        if k_fac is not None:
            idx.k_factor = k_fac
        ivf = faiss.extract_index_ivf(idx)
        for npb in nprobes:
            ivf.nprobe = npb
            eval_idx(
                f"{base_name}_nprobe{npb}",
                idx,
                tot_s + clus_res["super_kmeans_spherical"]["train_s"],
                N_gal * bpd + nlist * D * 4,
                extra={"nlist": nlist, "nprobe": npb, "skm_train_s": clus_res["super_kmeans_spherical"]["train_s"], "quant_train_s": tr_s, "add_s": ad_s},
            )

    return {
        "bench": bench,
        "n_gallery": int(N_gal),
        "dim": int(D),
        "csls": 0.0,
        "threads": THREADS,
        "clustering_benchmark": clus_res,
        "methods": methods,
    }


def bench_1m_panel(Z_sc, Z_ca, scope_qidx):
    N_1M = 1_000_000
    D = 512
    k = 1000
    nlist = 1024

    rng = np.random.default_rng(20261118)
    pool = np.concatenate([Z_sc, Z_ca], axis=0)
    Z_1m = np.empty((N_1M, D), dtype=np.float32)
    n_sc = Z_sc.shape[0]
    Z_1m[:n_sc] = Z_sc
    off = n_sc
    while off < N_1M:
        m = min(100_000, N_1M - off)
        tpl_idx = rng.integers(0, pool.shape[0], size=m)
        noise = rng.standard_normal((m, D), dtype=np.float32) * np.float32(0.25 / np.sqrt(D))
        Z_1m[off:off + m] = l2_norm_rows(pool[tpl_idx] + noise)
        off += m

    Zq_250 = np.ascontiguousarray(Z_sc[scope_qidx[:250]], dtype=np.float32)
    qidx_250 = scope_qidx[:250]

    # Exact 1M FlatIP ground truth
    t0 = time.perf_counter()
    idx_flat = faiss.IndexFlatIP(D)
    idx_flat.add(Z_1m)
    flat_build_s = time.perf_counter() - t0
    _, I_exact = idx_flat.search(Zq_250, k + 1)
    topk_exact = topk_nonself_from_faiss(I_exact, qidx_250, k)

    methods = {}
    methods["IndexFlatIP_fp32_q250"] = {
        "db_build_s": float(flat_build_s),
        "gallery_bytes_approx": N_1M * D * 4,
        "bytes_per_domain": D * 4,
        "top1000_recall_vs_flat": 1.0,
        **add_per_query(time_warm(lambda: idx_flat.search(Zq_250, k + 1), warmup=1, runs=4), 250),
    }
    del idx_flat
    gc.collect()

    # SuperKMeans vs Standard Clustering on 65,536 and 262,144 training vectors (nlist=1024)
    idx_65k = rng.choice(N_1M, size=65536, replace=False)
    Z_tr65 = np.ascontiguousarray(Z_1m[idx_65k], dtype=np.float32)
    clus_65k = benchmark_clustering(Z_tr65, nlist, niter=20)
    cents_65k = clus_65k.pop("cents_skm")

    idx_262k = rng.choice(N_1M, size=262144, replace=False)
    Z_tr262 = np.ascontiguousarray(Z_1m[idx_262k], dtype=np.float32)
    clus_262k = benchmark_clustering(Z_tr262, nlist, niter=20)
    cents_262k = clus_262k.pop("cents_skm")
    del Z_tr262
    gc.collect()

    print(
        f"[1M] SuperKMeans nlist=1024: 65k={clus_65k['super_kmeans_spherical']['train_s']:.3f}s "
        f"({clus_65k['super_kmeans_spherical']['speedup_vs_standard_x']:.2f}x vs std {clus_65k['standard_spherical_kmeans']['train_s']:.3f}s); "
        f"262k={clus_262k['super_kmeans_spherical']['train_s']:.3f}s "
        f"({clus_262k['super_kmeans_spherical']['speedup_vs_standard_x']:.2f}x vs std {clus_262k['standard_spherical_kmeans']['train_s']:.3f}s)",
        flush=True,
    )

    def eval_1m(name, idx, build_s, approx_bytes, extra=None, warmup=1, runs=5):
        _, I_t = idx.search(Zq_250, k + 1)
        tk = topk_nonself_from_faiss(I_t, qidx_250, k)
        rec = shortlist_overlap(topk_exact, tk)
        tm = add_per_query(time_warm(lambda: idx.search(Zq_250, k + 1), warmup=warmup, runs=runs), 250)
        entry = {
            "db_build_s": float(build_s),
            "gallery_bytes_approx": int(approx_bytes),
            "bytes_per_domain": float(approx_bytes) / float(N_1M),
            "top1000_recall_vs_flat": rec,
            **tm,
        }
        if extra:
            entry.update(extra)
        methods[name] = entry
        print(f"[1M] {name:42s}: best={entry['best_ms_per_query']:6.3f} ms/q, mean={entry['mean_ms_per_query']:6.3f} ms/q, rec@1000={rec:.4f}", flush=True)

    # Non-IVF FastScan / SQ8 at 1M
    for name, spec, bpd in [
        ("IndexScalarQuantizer_QT_8bit", "SQ8", D),
        ("IndexSQFastScan_QT_4bit", "SQ4fs", D // 2),
        ("IndexRaBitQFastScan_1bit", "RaBitQfs_32", D // 8 + 16),
    ]:
        t0 = time.perf_counter()
        idx = faiss.index_factory(D, spec, faiss.METRIC_INNER_PRODUCT)
        idx.train(Z_tr65)
        idx.add(Z_1m)
        eval_1m(name, idx, time.perf_counter() - t0, N_1M * bpd, warmup=1, runs=4)
        del idx
        gc.collect()

    # SuperKMeans (262k-trained centroids!) IVF suite at 1M (nlist=1024, nprobe=16, 32, 64, 128)
    skm_s = clus_262k["super_kmeans_spherical"]["train_s"]
    for base_name, spec, bpd in [
        ("SuperKMeans_IVF1024_SQ8", "IVF1024,SQ8", D + 8),
        ("SuperKMeans_IVF1024_SQ4fs", "IVF1024,SQ4fs", D // 2 + 8),
        ("SuperKMeans_IVF1024_RaBitQfs", "IVF1024,RaBitQfs", D // 8 + 20),
        ("SuperKMeans_IVF1024_PQ64x4fs", "IVF1024,PQ64x4fs", 32 + 8),
        ("SuperKMeans_IVF1024_PQ128x4fs", "IVF1024,PQ128x4fs", 64 + 8),
        ("SuperKMeans_IVF1024_EDEN4", "IVF1024,EDEN4", D // 2 + 16),
        ("SuperKMeans_IVF1024_EDEN8", "IVF1024,EDEN8", D + 16),
    ]:
        idx, tr_s, ad_s, tot_s = make_prequantized_ivf(spec, D, nlist, cents_262k, Z_tr65, Z_1m)
        ivf = faiss.extract_index_ivf(idx)
        for npb in (16, 32, 64, 128):
            ivf.nprobe = npb
            eval_1m(
                f"{base_name}_nprobe{npb}",
                idx,
                tot_s + skm_s,
                N_1M * bpd + nlist * D * 4,
                extra={"nlist": nlist, "nprobe": npb, "skm_train_s": skm_s, "quant_train_s": tr_s, "add_s": ad_s},
                warmup=2,
                runs=6,
            )
            # Also evaluate two-stage FastScan -> exact fp32 rerank (top 3000 -> 1000) for FastScan/RaBitQ/EDEN4!
            if npb in (32, 64) and ("fs" in spec or "EDEN4" in spec):
                k_pre = 3000
                def fs_rerank():
                    _, I_pre = idx.search(Zq_250, k_pre)
                    # Vectorized exact inner-product reranking on Z_1m
                    for r in range(250):
                        ids = I_pre[r]
                        ids = ids[ids >= 0]
                        dots = Z_1m[ids] @ Zq_250[r]
                        if len(dots) > k + 1:
                            p1 = np.argpartition(-dots, k + 1)[:k + 1]
                            _ = ids[p1[np.argsort(-dots[p1])]]
                _, I_pre0 = idx.search(Zq_250, k_pre)
                I_rr = np.full((250, k + 1), -1, dtype=np.int64)
                for r in range(250):
                    ids = I_pre0[r]
                    ids = ids[ids >= 0]
                    dots = Z_1m[ids] @ Zq_250[r]
                    kk = min(k + 1, len(dots))
                    p1 = np.argpartition(-dots, kk - 1)[:kk]
                    I_rr[r, :kk] = ids[p1[np.argsort(-dots[p1])]]
                rec_rr = shortlist_overlap(topk_exact, topk_nonself_from_faiss(I_rr, qidx_250, k))
                tm_rr = add_per_query(time_warm(fs_rerank, warmup=1, runs=5), 250)
                rname = f"{base_name}_nprobe{npb}_rerank3000_fp32"
                methods[rname] = {
                    "db_build_s": float(tot_s + skm_s),
                    "gallery_bytes_approx": int(N_1M * (bpd + D * 4) + nlist * D * 4),
                    "bytes_per_domain": float(bpd + D * 4),
                    "top1000_recall_vs_flat": rec_rr,
                    "nlist": nlist,
                    "nprobe": npb,
                    "rerank_k": k_pre,
                    **tm_rr,
                }
                print(f"[1M] {rname:42s}: best={tm_rr['best_ms_per_query']:6.3f} ms/q, mean={tm_rr['mean_ms_per_query']:6.3f} ms/q, rec@1000={rec_rr:.4f}", flush=True)
        del idx
        gc.collect()

    return {
        "n_gallery": N_1M,
        "dim": D,
        "csls": 0.0,
        "threads": THREADS,
        "clustering_65k": clus_65k,
        "clustering_262k": clus_262k,
        "methods": methods,
    }


def main():
    t0 = time.time()
    load_start = list(os.getloadavg())
    upstream = check_upstream_pypi()
    print("[faiss_v3] Upstream check:", json.dumps(upstream["pypi"], indent=2), flush=True)

    p_sc = P.PANEL_ROOT / "tier0_vec512_polymer_null_scope.npz"
    z_sc = np.load(p_sc)
    names_sc = [str(x) for x in z_sc["names"]]
    Z_sc = l2_norm_rows(z_sc["Z"])
    es_sc = P.make_evalset("scope")
    n2i_sc = {nm: i for i, nm in enumerate(names_sc)}
    qidx_sc = np.array([n2i_sc[q] for q in es_sc.queries], dtype=np.int32)

    p_ca = P.PANEL_ROOT / "tier0_vec512_polymer_null_cath.npz"
    z_ca = np.load(p_ca)
    names_ca = [str(x) for x in z_ca["names"]]
    Z_ca = l2_norm_rows(z_ca["Z"])

    res_sc = bench_real_panel("scope", Z_sc, names_sc, nlist=128)
    res_ca = bench_real_panel("cath", Z_ca, names_ca, nlist=256)
    res_1m = bench_1m_panel(Z_sc, Z_ca, qidx_sc)

    out = {
        "host": os.uname().nodename,
        "threads": THREADS,
        "csls": 0.0,
        "loadavg_start": load_start,
        "loadavg_end": list(os.getloadavg()),
        "wall_seconds": time.time() - t0,
        "upstream_audit": upstream,
        "scope40": res_sc,
        "cath": res_ca,
        "sim_1m": res_1m,
    }
    out_p = Path((_P("PANEL") + "/speed_v3/faiss_v3_results.json"))
    P.save_json(out_p, out)
    print(f"[faiss_v3] Saved {out_p} in {out['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
