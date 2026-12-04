#!/usr/bin/env python3
"""Comprehensive CPU (16-thread) benchmark of Meta FAIR's e-means (faiss.contrib.e_means)
against standard faiss.Clustering (25-iter Lloyd's k-means) and faiss.SuperKMeans (Faiss 1.16.0)
on 512D 0p polymer_null domain vectors (csls = 0.0 strictly enforced, 0 neural parameters).

Scales & nlist configurations:
  1. SCOPe40:  11,202 vectors, nlist = 256
  2. CATH S40: 30,744 vectors, nlist = 256 and nlist = 512
  3. 262,144:  262,144 vectors, nlist = 1024
  4. 1,000,000: 1,000,000 vectors, nlist = 1024 (full 1M & 256*k subsample) and nlist = 4096

Records:
  - Offline IVF centroid training time (seconds & speedup x over 25-iter Lloyd's k-means)
  - Spherical inner-product objective (mean max <x_i, c_j>) & spherical L2 distortion (2 - 2*IP)
  - Cluster occupancy & imbalance factor k * sum(n_j^2) / N^2
  - Online Stage-1 IVF query latency (best/mean ms/query on q=250, 16 threads) at nprobe = 16, 32, 64
  - Shortlist Recall@1000 vs exact IndexFlatIP + biological Recall@1000 & Recall@matched_kq
    across Flat (IndexIVFFlat), QT_8bit (IndexIVFScalarQuantizer), SQ4FastScan (IndexIVFSQFastScan),
    and SQ4FastScan + RefineFlat3x.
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
from pathlib import Path

THREADS = int(os.environ.get("BENCH_THREADS", "16"))
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(THREADS)

sys.path.insert(0, (_P("PANEL") + "/speed_v2/pylib"))
sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from faiss.contrib.e_means.e_means_spherical import normalize_into
import panel_common as P

faiss.omp_set_num_threads(THREADS)

OUT_DIR = Path((_P("PANEL") + "/emeans_bench"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "emeans_cpu_results.json"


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
            row = cand_rows[r]
            valid_c = row[row >= 0]
            chosen_es = gal_es_idx[valid_c]
            chosen_es = chosen_es[chosen_es != qi]
            hits = int(pos[chosen_es].sum())
            rec_q.append(hits / float(n_pos))
        res[lv_name] = {
            "eligible_queries": len(rec_q),
            "mean_recall": float(np.mean(rec_q)) if rec_q else None,
        }
    return res


def stage1_exclusive_fold_recall(es, gal_names, cand_rows):
    """Exclusive Fold/Topology recall (same Fold & different SFam, matching Fig. 3b & §5.2b)."""
    gal_es_idx = np.array([es.di[nm] for nm in gal_names], dtype=np.int64)
    nq = len(es.queries)
    rec_q = []
    for r in range(nq):
        qi = es.qi[r]
        pos = (es.fold_arr == es.fold_arr[qi]) & (es.sfam_arr != es.sfam_arr[qi]) & es.alignable
        pos[qi] = False
        n_pos = int(pos.sum())
        if n_pos == 0:
            continue
        row = cand_rows[r]
        valid_c = row[row >= 0]
        chosen_es = gal_es_idx[valid_c]
        chosen_es = chosen_es[chosen_es != qi]
        hits = int(pos[chosen_es].sum())
        rec_q.append(hits / float(n_pos))
    return {
        "eligible_queries": len(rec_q),
        "mean_exclusive_fold_recall": float(np.mean(rec_q)) if rec_q else None,
    }


def eval_centroids(X_eval, cents):
    """Evaluate unit-projected centroids on full gallery X_eval for exact IP & spherical L2 distortion."""
    k, d = cents.shape
    cents_u = np.empty_like(cents, dtype=np.float32)
    normalize_into(np.ascontiguousarray(cents, dtype=np.float32), cents_u)
    q_idx = faiss.IndexFlatIP(d)
    q_idx.add(cents_u)
    D_ip, I_lbl = q_idx.search(X_eval, 1)
    ips = D_ip.ravel().astype(np.float64)
    lbls = I_lbl.ravel()
    counts = np.bincount(lbls, minlength=k).astype(np.float64)
    N = float(len(X_eval))
    imbalance = float(k * np.dot(counts, counts) / (N * N))
    mean_ip = float(np.mean(ips))
    return {
        "cents_unit": cents_u,
        "mean_nearest_ip": mean_ip,
        "spherical_l2_distortion": float(2.0 - 2.0 * mean_ip),
        "nonempty_clusters": int((counts > 0).sum()),
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "imbalance_factor": imbalance,
    }


def run_clustering_suite(X, k, niter=25, seed=1234, max_ppc_override=None, repeats=1):
    N, d = X.shape
    mppc = max_ppc_override if max_ppc_override is not None else max(256, (N + k - 1) // k)

    results = {}

    # 1. Standard faiss.Clustering (25-iter Lloyd's spherical k-means)
    t_runs = []
    cents_lloyd = None
    for rep in range(repeats):
        cp = faiss.ClusteringParameters()
        cp.niter = niter
        cp.spherical = True
        cp.seed = seed
        cp.use_super_kmeans = False
        cp.max_points_per_centroid = mppc
        clus = faiss.Clustering(d, k, cp)
        q_std = faiss.IndexFlatIP(d)
        t0 = time.perf_counter()
        clus.train(X, q_std)
        t_runs.append(time.perf_counter() - t0)
        if rep == 0:
            cents_lloyd = q_std.reconstruct_n(0, k)
    t_lloyd = float(min(t_runs))
    ev_lloyd = eval_centroids(X, cents_lloyd)
    cents_lloyd_u = ev_lloyd.pop("cents_unit")
    results["faiss_Clustering_lloyd25_spherical"] = {
        "algorithm": f"faiss.Clustering (Lloyd's spherical k-means, {niter} passes)",
        "n_passes": niter,
        "max_points_per_centroid": mppc,
        "train_runs_s": [float(x) for x in t_runs],
        "train_s": t_lloyd,
        "speedup_vs_lloyd25_x": 1.0,
        **ev_lloyd,
    }
    print(f"  [clus N={N:,} k={k}] Lloyd25: {t_lloyd:.3f}s | IP={ev_lloyd['mean_nearest_ip']:.6f} | dist={ev_lloyd['spherical_l2_distortion']:.6f}", flush=True)

    # 2. faiss.SuperKMeans (25-iter hierarchical GEMM-pruned spherical k-means)
    t_runs_skm = []
    cents_skm = None
    pruning_rates = []
    for rep in range(repeats):
        skp = faiss.SuperKMeansParameters()
        skp.niter = niter
        skp.spherical = True
        skp.seed = seed
        skp.max_points_per_centroid = mppc
        skm = faiss.SuperKMeans(d, k, skp)
        t0 = time.perf_counter()
        skm.train(X)
        t_runs_skm.append(time.perf_counter() - t0)
        if rep == 0:
            cents_skm = np.ascontiguousarray(faiss.vector_to_array(skm.centroids).reshape(k, d), dtype=np.float32)
            pruning_rates = [float(x) for x in faiss.vector_to_array(skm.gemm_pruning_rates)]
    t_skm = float(min(t_runs_skm))
    ev_skm = eval_centroids(X, cents_skm)
    cents_skm_u = ev_skm.pop("cents_unit")
    results["faiss_SuperKMeans25_spherical"] = {
        "algorithm": f"faiss.SuperKMeans (triangle-inequality GEMM-pruned spherical k-means, {niter} passes)",
        "n_passes": niter,
        "max_points_per_centroid": mppc,
        "train_runs_s": [float(x) for x in t_runs_skm],
        "train_s": t_skm,
        "speedup_vs_lloyd25_x": float(t_lloyd / max(t_skm, 1e-9)),
        "mean_gemm_pruning_rate": float(np.mean(pruning_rates)) if pruning_rates else None,
        "final_gemm_pruning_rate": float(pruning_rates[-1]) if pruning_rates else None,
        **ev_skm,
    }
    print(f"  [clus N={N:,} k={k}] SuperKMeans25: {t_skm:.3f}s ({t_lloyd/t_skm:.2f}x) | IP={ev_skm['mean_nearest_ip']:.6f}", flush=True)

    # 3. Meta FAIR e-means (faiss.contrib.e_means.NumpyEmeans) variants
    emeans_specs = [
        ("emeans_spherical_5ep", dict(nepochs=5, spherical=True, batch_law="auto")),
        ("emeans_spherical_3ep", dict(nepochs=3, spherical=True, batch_law="auto")),
        ("emeans_spherical_2p5ep", dict(nepochs=2.5, spherical=True, batch_law="auto")),
        ("emeans_spherical_5ep_quality", dict(nepochs=5, spherical=True, batch_law="quality")),
        ("emeans_l2_5ep_unitproj", dict(nepochs=5, spherical=False, batch_law="auto")),
    ]
    cents_map = {
        "faiss_Clustering_lloyd25_spherical": cents_lloyd_u,
        "faiss_SuperKMeans25_spherical": cents_skm_u,
    }
    for em_name, kw in emeans_specs:
        t_runs_em = []
        em_obj = None
        cents_em = None
        for rep in range(repeats):
            em = NumpyEmeans(
                d, k,
                seed=seed,
                capture_assignments=False,
                max_points_per_centroid=max_ppc_override,
                **kw,
            )
            t0 = time.perf_counter()
            c_out, _ = em.train(X)
            t_runs_em.append(time.perf_counter() - t0)
            if rep == 0:
                em_obj = em
                cents_em = c_out.copy()
        t_em = float(min(t_runs_em))
        ev_em = eval_centroids(X, cents_em)
        cents_em_u = ev_em.pop("cents_unit")
        cents_map[em_name] = cents_em_u
        rcp = em_obj.recipe
        results[em_name] = {
            "algorithm": f"Meta FAIR e-means NumpyEmeans (spherical={kw['spherical']}, nepochs={kw['nepochs']}, batch_law={rcp['batch_law']})",
            "n_passes": float(kw["nepochs"]),
            "spherical_flag": bool(kw["spherical"]),
            "batch_law": str(rcp["batch_law"]),
            "batch_size": int(rcp["batch_size"]),
            "alpha0": float(rcp["alpha0"]),
            "total_steps": int(rcp["total_steps"]),
            "n_splits_revived": int(em_obj.n_splits),
            "max_points_per_centroid": max_ppc_override,
            "train_runs_s": [float(x) for x in t_runs_em],
            "train_s": t_em,
            "speedup_vs_lloyd25_x": float(t_lloyd / max(t_em, 1e-9)),
            "speedup_vs_superkmeans25_x": float(t_skm / max(t_em, 1e-9)),
            "delta_ip_vs_lloyd25": float(ev_em["mean_nearest_ip"] - ev_lloyd["mean_nearest_ip"]),
            "delta_distortion_vs_lloyd25": float(ev_em["spherical_l2_distortion"] - ev_lloyd["spherical_l2_distortion"]),
            **ev_em,
        }
        print(
            f"  [clus N={N:,} k={k}] {em_name:28s}: {t_em:.3f}s ({t_lloyd/t_em:.2f}x vs Lloyd25) | "
            f"B={rcp['batch_size']} alpha0={rcp['alpha0']:.4f} | IP={ev_em['mean_nearest_ip']:.6f} (Δ={ev_em['mean_nearest_ip']-ev_lloyd['mean_nearest_ip']:+.6f})",
            flush=True,
        )

    return results, cents_map


def build_seeded_ivf(spec, d, nlist, cents_u, X_quant_train, X_add, k_factor=None):
    t0 = time.perf_counter()
    idx = faiss.index_factory(d, spec, faiss.METRIC_INNER_PRODUCT)
    if k_factor is not None:
        idx.k_factor = float(k_factor)
    ivf = faiss.extract_index_ivf(idx)
    ivf.quantizer.reset()
    ivf.quantizer.add(cents_u)
    t_tr0 = time.perf_counter()
    idx.train(X_quant_train)
    tr_s = time.perf_counter() - t_tr0
    t_ad0 = time.perf_counter()
    idx.add(X_add)
    ad_s = time.perf_counter() - t_ad0
    return idx, ivf, tr_s, ad_s, time.perf_counter() - t0


def run_online_ivf_suite(
    label,
    X_gal,
    X_quant_train,
    Zq_250,
    qidx_250,
    topk_exact_250,
    nlist,
    cents_map,
    clus_results,
    nprobes=(16, 32, 64),
    es=None,
    gal_names=None,
    Zq_full=None,
    qidx_full=None,
    topk_exact_full=None,
    matched_kq_arr=None,
):
    N, d = X_gal.shape
    k = 1000
    online = {}

    trainers_to_eval = [
        "faiss_Clustering_lloyd25_spherical",
        "faiss_SuperKMeans25_spherical",
        "emeans_spherical_5ep",
        "emeans_spherical_3ep",
        "emeans_spherical_5ep_quality",
    ]
    payload_specs = [
        ("Flat", f"IVF{nlist},Flat", d * 4 + 8, None),
        ("QT_8bit", f"IVF{nlist},SQ8", d + 8, None),
        ("SQ4FastScan", f"IVF{nlist},SQ4fs", d // 2 + 8, None),
        ("SQ4FastScan_RefineFlat3x", f"IVF{nlist},SQ4fs,RFlat", d * 4 + d // 2 + 8, 3.0),
    ]

    for tr_name in trainers_to_eval:
        if tr_name not in cents_map:
            continue
        cents_u = cents_map[tr_name]
        clus_train_s = clus_results[tr_name]["train_s"]
        online[tr_name] = {}

        for pay_name, spec, bpd, k_fac in payload_specs:
            # Skip Flat + RefineFlat redundancy, and at 1M skip RFlat if RAM heavy? No, 1M * 2KB = 2GB, fits easily in 128GB RAM!
            idx, ivf, qtr_s, add_s, build_no_clus_s = build_seeded_ivf(
                spec, d, nlist, cents_u, X_quant_train, X_gal, k_factor=k_fac
            )
            online[tr_name][pay_name] = {}
            for npb in nprobes:
                if npb > nlist:
                    continue
                ivf.nprobe = int(npb)
                runs = 6 if N <= 300_000 else 5
                warmup = 2 if N <= 300_000 else 1
                tm = add_per_query(time_warm(lambda: idx.search(Zq_250, k + 1), warmup=warmup, runs=runs), 250)

                _, I_250 = idx.search(Zq_250, k + 1)
                tk_250 = topk_nonself_from_faiss(I_250, qidx_250, k)
                rec1k_250 = shortlist_overlap(topk_exact_250, tk_250)

                entry = {
                    "nlist": int(nlist),
                    "nprobe": int(npb),
                    "centroid_trainer": tr_name,
                    "payload_encoding": pay_name,
                    "faiss_factory": spec,
                    "centroid_train_s": float(clus_train_s),
                    "quantizer_train_s": float(qtr_s),
                    "index_add_s": float(add_s),
                    "total_offline_build_s": float(clus_train_s + build_no_clus_s),
                    "approx_bytes_per_domain": float(bpd),
                    "recall_at_1000_q250": float(rec1k_250),
                    **tm,
                }

                if es is not None and gal_names is not None and Zq_full is not None:
                    _, I_full = idx.search(Zq_full, k + 1)
                    tk_full = topk_nonself_from_faiss(I_full, qidx_full, k)
                    entry["recall_at_1000_full_panel"] = shortlist_overlap(topk_exact_full, tk_full)
                    entry["bio_recall_at_1000"] = stage1_bio_recall(es, gal_names, tk_full)
                    entry["exclusive_fold_recall_at_1000"] = stage1_exclusive_fold_recall(es, gal_names, tk_full)
                    if matched_kq_arr is not None:
                        mkq_rows = [tk_full[r, :matched_kq_arr[r]] for r in range(len(qidx_full))]
                        entry["bio_recall_at_matched_kq"] = stage1_bio_recall(es, gal_names, mkq_rows)
                        entry["exclusive_fold_recall_at_matched_kq"] = stage1_exclusive_fold_recall(es, gal_names, mkq_rows)

                online[tr_name][pay_name][f"nprobe_{npb}"] = entry
            print(
                f"  [ivf {label} | {tr_name} | {pay_name}] "
                + " | ".join(
                    f"np={npb}: {online[tr_name][pay_name][f'nprobe_{npb}']['best_ms_per_query']:.3f}ms "
                    f"(R@1k={online[tr_name][pay_name][f'nprobe_{npb}']['recall_at_1000_q250']:.4f})"
                    for npb in nprobes if f"nprobe_{npb}" in online[tr_name][pay_name]
                ),
                flush=True,
            )
            del idx, ivf
            gc.collect()

    return online


def exact_topk(X_gal, Zq, qidx, k=1000):
    idx_flat = faiss.IndexFlatIP(X_gal.shape[1])
    idx_flat.add(X_gal)
    _, I_ex = idx_flat.search(Zq, k + 1)
    tk = topk_nonself_from_faiss(I_ex, qidx, k)
    tm = add_per_query(time_warm(lambda: idx_flat.search(Zq[:250], k + 1), warmup=1, runs=5), 250)
    del idx_flat
    gc.collect()
    return tk, tm


def main():
    t_start = time.time()
    out = {
        "schema": "emeans_cpu_benchmark_v1",
        "host": os.uname().nodename,
        "threads": THREADS,
        "faiss_version": faiss.__version__,
        "numpy_version": np.__version__,
        "csls": 0.0,
        "neural_parameters": 0,
        "loadavg_start": list(os.getloadavg()),
        "panels": {},
    }

    # Load SCOPe40 & CATH polymer_null 512D vectors
    p_scope = P.PANEL_ROOT / "tier0_vec512_polymer_null_scope.npz"
    z_sc = np.load(p_scope)
    names_sc = [str(x) for x in z_sc["names"]]
    Z_sc = l2_norm_rows(z_sc["Z"])
    es_sc = P.make_evalset("scope")
    bd_sc = P.BenchDataLocal("scope")
    mkq_sc = np.array([len(c) for c in P.load_candset("scope", "tier0_matched_kq", bd_sc, es_sc)], dtype=np.int32)
    n2i_sc = {nm: i for i, nm in enumerate(names_sc)}
    qidx_sc = np.array([n2i_sc[q] for q in es_sc.queries], dtype=np.int32)
    Zq_sc250 = np.ascontiguousarray(Z_sc[qidx_sc[:250]], dtype=np.float32)

    p_cath = P.PANEL_ROOT / "tier0_vec512_polymer_null_cath.npz"
    z_ca = np.load(p_cath)
    names_ca = [str(x) for x in z_ca["names"]]
    Z_ca = l2_norm_rows(z_ca["Z"])
    es_ca = P.make_evalset("cath")
    bd_ca = P.BenchDataLocal("cath")
    mkq_ca = np.array([len(c) for c in P.load_candset("cath", "tier0_matched_kq", bd_ca, es_ca)], dtype=np.int32)
    n2i_ca = {nm: i for i, nm in enumerate(names_ca)}
    qidx_ca_full = np.array([n2i_ca[q] for q in es_ca.queries], dtype=np.int32)
    Zq_ca_full = np.ascontiguousarray(Z_ca[qidx_ca_full], dtype=np.float32)
    Zq_ca250 = np.ascontiguousarray(Zq_ca_full[:250], dtype=np.float32)
    qidx_ca250 = qidx_ca_full[:250]

    # Exact FlatIP baselines on SCOPe & CATH
    tk_sc_exact, tm_sc_flat = exact_topk(Z_sc, Zq_sc250, qidx_sc, k=1000)
    tk_ca_exact_full, tm_ca_flat = exact_topk(Z_ca, Zq_ca_full, qidx_ca_full, k=1000)
    tk_ca_exact_250 = tk_ca_exact_full[:250]

    # 1. SCOPe40 (11,202 x 512, nlist=256)
    print("\n=== Panel 1: SCOPe40 (N=11,202, nlist=256) ===", flush=True)
    clus_sc256, cents_sc256 = run_clustering_suite(Z_sc, 256, niter=25, repeats=3)
    ivf_sc256 = run_online_ivf_suite(
        "scope_nlist256", Z_sc, Z_sc, Zq_sc250, qidx_sc, tk_sc_exact, 256,
        cents_sc256, clus_sc256, nprobes=(16, 32, 64),
        es=es_sc, gal_names=names_sc, Zq_full=Zq_sc250, qidx_full=qidx_sc,
        topk_exact_full=tk_sc_exact, matched_kq_arr=mkq_sc,
    )
    out["panels"]["scope_11k_nlist256"] = {
        "n_vectors": int(Z_sc.shape[0]),
        "dim": 512,
        "nlist": 256,
        "exact_flat_ip_q250": tm_sc_flat,
        "exact_flat_ip_bio_recall_at_1000": stage1_bio_recall(es_sc, names_sc, tk_sc_exact),
        "exact_flat_ip_exclusive_fold_recall_at_matched_kq": stage1_exclusive_fold_recall(
            es_sc, names_sc, [tk_sc_exact[r, :mkq_sc[r]] for r in range(len(qidx_sc))]
        ),
        "clustering": clus_sc256,
        "online_ivf": ivf_sc256,
    }
    P.save_json(OUT_JSON, out)

    # 2. CATH S40 (30,744 x 512, nlist=256 and nlist=512)
    for nlist_ca in (256, 512):
        print(f"\n=== Panel 2: CATH S40 (N=30,744, nlist={nlist_ca}) ===", flush=True)
        clus_ca, cents_ca = run_clustering_suite(Z_ca, nlist_ca, niter=25, repeats=3)
        ivf_ca = run_online_ivf_suite(
            f"cath_nlist{nlist_ca}", Z_ca, Z_ca, Zq_ca250, qidx_ca250, tk_ca_exact_250, nlist_ca,
            cents_ca, clus_ca, nprobes=(16, 32, 64),
            es=es_ca, gal_names=names_ca, Zq_full=Zq_ca_full, qidx_full=qidx_ca_full,
            topk_exact_full=tk_ca_exact_full, matched_kq_arr=mkq_ca,
        )
        out["panels"][f"cath_31k_nlist{nlist_ca}"] = {
            "n_vectors": int(Z_ca.shape[0]),
            "dim": 512,
            "nlist": nlist_ca,
            "exact_flat_ip_q250": tm_ca_flat,
            "exact_flat_ip_bio_recall_at_1000": stage1_bio_recall(es_ca, names_ca, tk_ca_exact_full),
            "exact_flat_ip_bio_recall_at_matched_kq": stage1_bio_recall(
                es_ca, names_ca, [tk_ca_exact_full[r, :mkq_ca[r]] for r in range(len(qidx_ca_full))]
            ),
            "exact_flat_ip_exclusive_fold_recall_at_matched_kq": stage1_exclusive_fold_recall(
                es_ca, names_ca, [tk_ca_exact_full[r, :mkq_ca[r]] for r in range(len(qidx_ca_full))]
            ),
            "clustering": clus_ca,
            "online_ivf": ivf_ca,
        }
        P.save_json(OUT_JSON, out)

    # Synthesize deterministic 1,000,000-domain 512D polymer_null gallery (verbatim seed 20261118 from v2/v3)
    N_1M = 1_000_000
    D = 512
    print(f"\n[gen] Building deterministic {N_1M:,} x {D} polymer_null gallery (seed=20261118)...", flush=True)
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

    # 3. 262,144-domain gallery (nlist = 1024)
    N_262K = 262_144
    Z_262k = np.ascontiguousarray(Z_1m[:N_262K], dtype=np.float32)
    print(f"\n=== Panel 3: 262,144-domain gallery (N={N_262K:,}, nlist=1024) ===", flush=True)
    tk_262k_exact, tm_262k_flat = exact_topk(Z_262k, Zq_sc250, qidx_sc[:250], k=1000)
    clus_262k, cents_262k = run_clustering_suite(Z_262k, 1024, niter=25, repeats=1)
    ivf_262k = run_online_ivf_suite(
        "sim262k_nlist1024", Z_262k, Z_262k[:65536], Zq_sc250, qidx_sc[:250], tk_262k_exact, 1024,
        cents_262k, clus_262k, nprobes=(16, 32, 64),
    )
    out["panels"]["sim_262k_nlist1024"] = {
        "n_vectors": N_262K,
        "dim": 512,
        "nlist": 1024,
        "exact_flat_ip_q250": tm_262k_flat,
        "clustering": clus_262k,
        "online_ivf": ivf_262k,
    }
    del Z_262k
    gc.collect()
    P.save_json(OUT_JSON, out)

    # Exact FlatIP on 1,000,000-domain gallery
    print(f"\n[1M] Computing exact FlatIP ground truth on {N_1M:,} vectors...", flush=True)
    tk_1m_exact, tm_1m_flat = exact_topk(Z_1m, Zq_sc250, qidx_sc[:250], k=1000)
    Z_tr65 = np.ascontiguousarray(Z_1m[:65536], dtype=np.float32)

    # 4. 1,000,000-domain gallery (nlist = 1024, full 1M training + FAISS-default 256*k subsample check)
    print(f"\n=== Panel 4a: 1,000,000-domain gallery (N={N_1M:,}, nlist=1024, full 1M training) ===", flush=True)
    clus_1m_1024, cents_1m_1024 = run_clustering_suite(Z_1m, 1024, niter=25, repeats=1)
    print(f"\n=== Panel 4a-sub: 1,000,000-domain gallery (nlist=1024, max_points_per_centroid=256 subsample) ===", flush=True)
    clus_1m_1024_sub256, _ = run_clustering_suite(Z_1m, 1024, niter=25, max_ppc_override=256, repeats=1)
    ivf_1m_1024 = run_online_ivf_suite(
        "sim1m_nlist1024", Z_1m, Z_tr65, Zq_sc250, qidx_sc[:250], tk_1m_exact, 1024,
        cents_1m_1024, clus_1m_1024, nprobes=(16, 32, 64),
    )
    out["panels"]["sim_1m_nlist1024"] = {
        "n_vectors": N_1M,
        "dim": 512,
        "nlist": 1024,
        "exact_flat_ip_q250": tm_1m_flat,
        "clustering_full_1m": clus_1m_1024,
        "clustering_subsampled_256ppc": clus_1m_1024_sub256,
        "online_ivf": ivf_1m_1024,
    }
    P.save_json(OUT_JSON, out)

    # 5. 1,000,000-domain gallery (nlist = 4096, full 1M training)
    print(f"\n=== Panel 4b: 1,000,000-domain gallery (N={N_1M:,}, nlist=4096, full 1M training) ===", flush=True)
    clus_1m_4096, cents_1m_4096 = run_clustering_suite(Z_1m, 4096, niter=25, repeats=1)
    ivf_1m_4096 = run_online_ivf_suite(
        "sim1m_nlist4096", Z_1m, Z_tr65, Zq_sc250, qidx_sc[:250], tk_1m_exact, 4096,
        cents_1m_4096, clus_1m_4096, nprobes=(16, 32, 64),
    )
    out["panels"]["sim_1m_nlist4096"] = {
        "n_vectors": N_1M,
        "dim": 512,
        "nlist": 4096,
        "exact_flat_ip_q250": tm_1m_flat,
        "clustering_full_1m": clus_1m_4096,
        "online_ivf": ivf_1m_4096,
    }

    out["loadavg_end"] = list(os.getloadavg())
    out["wall_seconds"] = time.time() - t_start
    P.save_json(OUT_JSON, out)
    print(f"\n[done] Saved {OUT_JSON} in {out['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
