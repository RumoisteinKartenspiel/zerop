#!/usr/bin/env python3
"""PyTorch CPU & CUDA GPU benchmark for Meta FAIR's faiss.contrib.e_means:
  - Emeans (TorchBackend CPU 16 threads & CUDA Triton BF16 / FP16 / native FP32)
  - QuantizedEmeans + Int8Quantizer (quantizer_int8.py) + CastQuantizer
  - faiss.contrib.e_means.ivf_flat.IndexIVFFlat (padded BMM & native FP32 routing + search_1nn)
Strict 0 neural weights, csls = 0.0.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def l2_norm_rows(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return np.ascontiguousarray(X / np.maximum(nrm, 1e-12), dtype=np.float32)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def eval_cents_torch(X_dev, cents_f32):
    from faiss.contrib.e_means.e_means_spherical import normalize_into
    c_u = torch.empty_like(cents_f32, dtype=torch.float32)
    normalize_into(cents_f32.float(), c_u)
    N = X_dev.shape[0]
    chunk = 32768
    ip_sum = 0.0
    counts = torch.zeros(c_u.shape[0], dtype=torch.float64, device="cpu")
    for b in range(0, N, chunk):
        xb = X_dev[b:min(b + chunk, N)].float()
        sim = xb @ c_u.t()
        mx, lbl = sim.max(dim=1)
        ip_sum += float(mx.double().sum().item())
        counts += torch.bincount(lbl, minlength=c_u.shape[0]).cpu().double()
    mean_ip = ip_sum / float(N)
    k = c_u.shape[0]
    imbalance = float(k * torch.dot(counts, counts).item() / (float(N) ** 2))
    return {
        "mean_nearest_ip": mean_ip,
        "spherical_l2_distortion": 2.0 - 2.0 * mean_ip,
        "nonempty_clusters": int((counts > 0).sum().item()),
        "imbalance_factor": imbalance,
        "cents_unit": c_u,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pylib", default=(_P("PANEL") + "/speed_v2/pylib"))
    ap.add_argument("--scope-npz", default=(_P("PANEL") + "/tier0_vec512_polymer_null_scope.npz"))
    ap.add_argument("--cath-npz", default=(_P("PANEL") + "/tier0_vec512_polymer_null_cath.npz"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.pylib)
    from faiss.contrib.e_means.e_means_torch import Emeans
    from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
    from faiss.contrib.e_means.ivf_flat import IndexIVFFlat
    from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer, _check_int8_support

    torch.set_num_threads(args.threads)
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dev = torch.device(dev_str)

    Z_sc = l2_norm_rows(np.load(args.scope_npz)["Z"])
    Z_ca = l2_norm_rows(np.load(args.cath_npz)["Z"])

    # Build deterministic 1M gallery (same seed 20261118)
    N_1M, D = 1_000_000, 512
    rng = np.random.default_rng(20261118)
    pool = np.concatenate([Z_sc, Z_ca], axis=0)
    Z_1m = np.empty((N_1M, D), dtype=np.float32)
    Z_1m[:len(Z_sc)] = Z_sc
    off = len(Z_sc)
    while off < N_1M:
        m = min(100_000, N_1M - off)
        tpl_idx = rng.integers(0, pool.shape[0], size=m)
        noise = rng.standard_normal((m, D), dtype=np.float32) * np.float32(0.25 / np.sqrt(D))
        Z_1m[off:off + m] = l2_norm_rows(pool[tpl_idx] + noise)
        off += m
    Z_262k = np.ascontiguousarray(Z_1m[:262144], dtype=np.float32)

    info = {
        "host": os.uname().nodename,
        "device": str(dev),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "threads": args.threads if dev.type == "cpu" else None,
        "csls": 0.0,
        "int8_quantizer_audit": {},
        "panels": {},
    }
    if dev.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        try:
            import triton
            info["triton_version"] = triton.__version__
        except Exception as e:
            info["triton_version"] = f"unavailable: {e}"

    # 1. Benchmark Int8Quantizer (quantizer_int8.py) fidelity & speed on CATH 30,744 x 512 & 1M x 512
    X_ca_dev = torch.from_numpy(Z_ca).to(dev)
    sync(dev)
    t0 = time.perf_counter()
    q8 = Int8Quantizer(D)
    q8.train(X_ca_dev)
    q8.to(dev)
    codes_ca = q8.compute_codes(X_ca_dev)
    dec_ca = q8.decode(codes_ca)
    sync(dev)
    q8_time = time.perf_counter() - t0
    cos_fid = float(torch.nn.functional.cosine_similarity(X_ca_dev, dec_ca, dim=1).mean().item())
    mse_err = float(((X_ca_dev - dec_ca) ** 2).sum(dim=1).mean().item())
    max_abs = float((X_ca_dev - dec_ca).abs().max().item())

    int8_gpu_support = "cpu_only_preproc"
    if dev.type == "cuda":
        try:
            _check_int8_support(dev)
            int8_gpu_support = "supported_triton_sm80_90_100"
        except Exception as e:
            int8_gpu_support = f"rejected_by_check_int8_support: {e}"

    info["int8_quantizer_audit"] = {
        "dataset": "CATH_30744x512_polymer_null",
        "exponent": int(q8.exponent),
        "scale": float(q8.scale),
        "encode_decode_s": float(q8_time),
        "mean_cosine_similarity_decoded_vs_fp32": cos_fid,
        "mean_l2_sq_reconstruction_error": mse_err,
        "max_abs_coord_error": max_abs,
        "triton_int8_assignment_support_on_device": int8_gpu_support,
    }

    # Warmup JIT / BLAS once before timed runs
    Xw = torch.from_numpy(Z_ca[:4096]).to(dev)
    if dev.type == "cuda":
        _ = Emeans(D, 64, nepochs=2, spherical=True, capture_assignments=False).train(Xw)
        _ = QuantizedEmeans(D, 64, nepochs=2, quantizer=None, spherical=True, assignment_backend="native", capture_assignments=False).train(Xw)
        if info["gpu_capability"][0] >= 8:
            _ = QuantizedEmeans(D, 64, nepochs=2, quantizer=None, spherical=True, assignment_backend="triton", capture_assignments=False).train(Xw)
        sync(dev)
    else:
        _ = Emeans(D, 64, nepochs=2, spherical=True, capture_assignments=False).train(Xw)

    configs = [
        ("cath_31k_nlist256", Z_ca, 256),
        ("cath_31k_nlist512", Z_ca, 512),
        ("sim_262k_nlist1024", Z_262k, 1024),
        ("sim_1m_nlist1024", Z_1m, 1024),
        ("sim_1m_nlist4096", Z_1m, 4096),
    ]
    if dev.type == "cpu":
        # On CPU, TorchBackend is benchmarked on CATH & 262k (NumpyEmeans covers full 1M in bench_emeans_cpu.py)
        configs = [
            ("cath_31k_nlist256", Z_ca, 256),
            ("cath_31k_nlist512", Z_ca, 512),
            ("sim_262k_nlist1024", Z_262k, 1024),
        ]

    Xq_250 = torch.from_numpy(Z_sc[:250]).to(dev)

    for cname, X_np, nlist in configs:
        X_t = torch.from_numpy(X_np).to(dev)
        sync(dev)
        panel_res = {"n_vectors": int(len(X_np)), "nlist": int(nlist), "methods": {}, "ivf_flat_contrib": {}}

        if dev.type == "cuda":
            variants = [
                ("Emeans_auto_bf16_spherical_5ep", lambda: Emeans(D, nlist, nepochs=5, spherical=True, capture_assignments=False)),
                ("Emeans_auto_bf16_spherical_3ep", lambda: Emeans(D, nlist, nepochs=3, spherical=True, capture_assignments=False)),
                ("QuantizedEmeans_fp32_triton_spherical_5ep", lambda: QuantizedEmeans(D, nlist, nepochs=5, quantizer=None, spherical=True, assignment_backend="triton", capture_assignments=False)),
                ("QuantizedEmeans_fp32_native_torch_spherical_5ep", lambda: QuantizedEmeans(D, nlist, nepochs=5, quantizer=None, spherical=True, assignment_backend="native", capture_assignments=False)),
            ]
        else:
            variants = [
                ("Emeans_torch_cpu_fp32_spherical_5ep", lambda: Emeans(D, nlist, nepochs=5, spherical=True, capture_assignments=False)),
                ("Emeans_torch_cpu_fp32_spherical_3ep", lambda: Emeans(D, nlist, nepochs=3, spherical=True, capture_assignments=False)),
            ]

        best_cents = None
        for vname, fn_make in variants:
            runs = 3 if len(X_np) <= 50_000 else 2
            ts = []
            em = None
            c_out = None
            for r in range(runs):
                m = fn_make()
                sync(dev)
                t0 = time.perf_counter()
                c, _ = m.train(X_t)
                sync(dev)
                ts.append(time.perf_counter() - t0)
                if r == 0:
                    em = m
                    c_out = c.detach().clone()
            ev = eval_cents_torch(X_t, c_out)
            c_u = ev.pop("cents_unit")
            if best_cents is None:
                best_cents = c_u
            panel_res["methods"][vname] = {
                "assignment_backend": em.recipe.get("assignment_backend"),
                "batch_size": int(em.recipe["batch_size"]),
                "alpha0": float(em.recipe["alpha0"]),
                "train_runs_s": [float(x) for x in ts],
                "train_best_s": float(min(ts)),
                "train_mean_s": float(np.mean(ts)),
                **ev,
            }
            print(f"[{dev}:{cname}] {vname}: {min(ts)*1000:.2f} ms (backend={em.recipe.get('assignment_backend')}, IP={ev['mean_nearest_ip']:.6f})", flush=True)

        # Benchmark faiss.contrib.e_means.ivf_flat.IndexIVFFlat (route + search_1nn) at nprobe=16, 32, 64
        ivf_c = IndexIVFFlat(best_cents, nprobe=16)
        if dev.type == "cpu":
            ivf_c.implem = 2  # native fp32 on CPU
        else:
            ivf_c.implem = 4
            ivf_c.dtype = "bf16"
        sync(dev)
        t_add0 = time.perf_counter()
        ivf_c.add(X_t)
        sync(dev)
        add_s = time.perf_counter() - t_add0

        # Exact 1-NN reference for 1-NN recall check on q=250
        sim_ref = Xq_250.float() @ X_t.float().t()
        exact_1nn = sim_ref.argmax(dim=1).cpu().numpy()

        for npb in (16, 32, 64):
            if npb > nlist:
                continue
            ivf_c.nprobe = npb
            # Warmup
            _ = ivf_c.search_1nn(Xq_250)
            sync(dev)
            ts_q = []
            for _ in range(5):
                t0 = time.perf_counter()
                _, cid = ivf_c.search_1nn(Xq_250)
                sync(dev)
                ts_q.append(time.perf_counter() - t0)
            rec_1nn = float((cid.cpu().numpy() == exact_1nn).mean())
            panel_res["ivf_flat_contrib"][f"nprobe_{npb}"] = {
                "implem": int(ivf_c.implem),
                "dtype": ivf_c._policy_key("fine"),
                "add_s": float(add_s),
                "best_ms_per_query": 1000.0 * min(ts_q) / 250.0,
                "mean_ms_per_query": 1000.0 * float(np.mean(ts_q)) / 250.0,
                "recall_at_1_vs_exact": rec_1nn,
            }

        info["panels"][cname] = panel_res
        del X_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2))
    print(f"[done] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
