#!/usr/bin/env python3
"""Direct 0p First-Principles Multimer Benchmark vs Foldseek-Multimer & Stock LoLAlign.

Evaluates:
  - 0p vc_clean55_polymer_null (55D, 0 dataset scalars)
  - 0p vc_clean55_unitless     (55D, 0 dataset scalars)
  - 0p vc_clean55              (55D, fold-clean SCOPe 110 scalars, verified 0 overlap)
  - 0p Tier-0 512D (seed=77, 0 PCA/VLAD/LDA) + rectangular Hungarian + pure Fold-FNR CRC (C1)
  - Aligners: sw_gotoh_t548_bdw (sw, swrev3d, csls=0.0, aa in {0.0, 1.4}) + Stock LoLAlign (md0, md1)
  - Baselines: Foldseek-Multimer (qTM, tTM, avgTM) & Stock 3Di + Stock LoLAlign (md0, md1)
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))

import panel_common as P
import step1_export_and_tier0 as S1
import test_zero_std_arms as T0
import t365_cplx_eval as E
import t365_mm_eval as M
from conformal_crc import level_fnr_crc

DATA = Path(_P("MPNN_DATA"))
Q2 = DATA / "queue_v2"
T365, T387, T417, T431 = Q2 / "T365", Q2 / "T387", Q2 / "T417", Q2 / "T431"
OUT = P.PANEL_ROOT / "multimer_0p"
OUT.mkdir(parents=True, exist_ok=True)


def strip_coords_to_0p(src_path, dst_path):
    names, xs, ys, zs, aas, _ = P.T548.read_coords_full(src_path)
    with open(dst_path, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for nm, x, y, z, aa in zip(names, xs, ys, zs, aas):
            L = len(x)
            f.write(struct.pack("<i", len(nm)))
            f.write(nm.encode())
            f.write(struct.pack("<i", L))
            f.write(np.ascontiguousarray(x, np.float32).tobytes())
            f.write(np.ascontiguousarray(y, np.float32).tobytes())
            f.write(np.ascontiguousarray(z, np.float32).tobytes())
            f.write(aa.encode())
            f.write(b"A" * L)
    return names


def hungarian(chain, chain_idx, cx, sids, mode="min"):
    n = len(sids)
    C = np.full((n, n), -np.inf, dtype=np.float64)
    for i, q in enumerate(sids):
        qi = [chain_idx[c] for c in cx[q]["chains"]]
        for j, t in enumerate(sids):
            if i == j:
                continue
            ti = [chain_idx[c] for c in cx[t]["chains"]]
            sub = chain[np.ix_(qi, ti)].astype(np.float64)
            a, b = linear_sum_assignment(-sub)
            denom = (
                min(sub.shape) if mode == "min"
                else max(sub.shape) if mode == "max"
                else 0.5 * (sub.shape[0] + sub.shape[1])
            )
            C[i, j] = sub[a, b].sum() / denom
    return C


def fin(S):
    S = np.where(np.isfinite(S), S, -1e9).astype(np.float64)
    np.fill_diagonal(S, -np.inf)
    return S


def boot_delta(a, b, draw):
    out = []
    for k in range(3):
        d = a[:, k] - b[:, k]
        ok = np.isfinite(d)
        m = np.where(ok, d, 0.0)
        bs = m[draw].sum(1) / np.maximum(ok[draw].sum(1), 1)
        out.append([round(float(d[ok].mean()), 4),
                    round(float(np.percentile(bs, 2.5)), 4),
                    round(float(np.percentile(bs, 97.5)), 4)])
    return out


def main():
    t0 = time.monotonic()
    src_coords = T365 / "cplx/bins/coords_38k_s42.bin"
    coords_0p = OUT / "coords_mm_0p.bin"
    ids = strip_coords_to_0p(src_coords, coords_0p)
    n_ch = len(ids)
    chain_idx = {s: i for i, s in enumerate(ids)}
    recs = pickle.loads((T365 / "cplx/records.pkl").read_bytes())
    st_scope = P.T547.load_stats547(P.T547.OUT / "scope" / "fc_stats547.npz")

    arms_buf = {k: [] for k in ("vc_clean55_polymer_null", "vc_clean55_unitless", "vc_clean55")}
    t0_vecs = []
    for cid in ids:
        r = recs[cid]
        ent = P.T547.mother_block(r, st_scope)
        lift = ent["lift"] if isinstance(ent, dict) else ent[0]
        n43 = ent["n43"] if isinstance(ent, dict) else ent[1]
        u_vc = S1.extract_vc_clean55(lift, st_scope["mom_mu"], st_scope["mom_sd"])
        _, u_ul, _, u_poly, _ = T0.build_four_arms_one_domain(lift, st_scope)
        arms_buf["vc_clean55"].append(u_vc)
        arms_buf["vc_clean55_unitless"].append(u_ul)
        arms_buf["vc_clean55_polymer_null"].append(u_poly)
        # Strictly 0-corpus-scalar Tier-0 512D chain vector from n33_clean55_domz
        u88_domz = S1.extract_n33_clean55_domz(lift, n43, st_scope)
        v512, _ = S1.tier0_vec512(u88_domz, r["segments"])
        t0_vecs.append(v512)

    print(f"[mm_0p] Featurized {n_ch} chains in {time.monotonic()-t0:.2f}s", flush=True)

    Z512 = np.stack(t0_vecs).astype(np.float32)
    Z512 /= np.maximum(np.linalg.norm(Z512, axis=1, keepdims=True), 1e-8)
    S_chain_t0 = (Z512 @ Z512.T).astype(np.float64)

    pair_tsv = OUT / "pairs_all.tsv"
    with open(pair_tsv, "w") as f:
        for q in ids:
            for t in ids:
                if q != t:
                    f.write(f"{q}\t{t}\n")

    feat_paths = {}
    for arm, arrs in arms_buf.items():
        fp = OUT / f"feat_{arm}.bin"
        fp.write_bytes(b"".join(np.ascontiguousarray(x, np.float32).tobytes() for x in arrs))
        feat_paths[arm] = fp

    env = {**os.environ, "OMP_NUM_THREADS": "16"}
    chain_mats = {"tier0_domz_512": S_chain_t0}

    for arm in ("vc_clean55_polymer_null", "vc_clean55_unitless", "vc_clean55"):
        for mode, extra in [("sw", []), ("swrev3d", ["--rev", "--comp-bias", "--rescore3d"])]:
            for aa in (0.0, 1.4):
                tag = f"{mode}_{arm}_aa{int(round(aa*10)):02d}"
                out_tsv = OUT / f"{tag}.tsv"
                t1 = time.monotonic()
                need_run = True
                if out_tsv.exists() and out_tsv.stat().st_size > 1_000_000:
                    with open(out_tsv) as fc:
                        if sum(1 for _ in fc) == n_ch * (n_ch - 1):
                            need_run = False
                if need_run:
                    with open(out_tsv, "w") as fo:
                        subprocess.run(
                            [str(P.BIN_SW), str(coords_0p), str(feat_paths[arm]), str(pair_tsv), "55",
                             "--aa-weight", str(aa), "--csls", "0.0"] + extra,
                            stdout=fo, stderr=subprocess.DEVNULL, env=env, check=True,
                        )
                mat = np.zeros((n_ch, n_ch), dtype=np.float64)
                with open(out_tsv) as f:
                    for line in f:
                        q, t, sc = line.rstrip("\n").split("\t")[:3]
                        mat[chain_idx[q], chain_idx[t]] = float(sc)
                chain_mats[tag] = mat
                print(f"[mm_0p] {tag:40s} {'cached' if not need_run else 'done'} in {time.monotonic()-t1:.2f}s", flush=True)

    labels = json.loads((T365 / "cplx/labels.json").read_text())
    sids = sorted(labels["complexes"])
    s2i = {s: idx for idx, s in enumerate(sids)}
    cx = {c["sid"]: c for c in pickle.loads((T365 / "cplx/chains.pkl").read_bytes())["complexes"]}
    g = json.loads((T431 / "mm_gallery_clean.json").read_text())
    perm = np.random.default_rng(0).permutation(200)
    cal_idx = sorted(perm[:100].tolist())
    test_idx = sorted(perm[100:].tolist())

    drop_e = set(g["subsets"]["gq_exact"]["drop_gallery"])
    drop_d = set(g["subsets"]["gq_dom"]["drop_gallery"])
    panels = {}
    for name, dropset in (("heldout100", set()), ("gq_exact", drop_e), ("gq_dom", drop_d), ("all200", None)):
        if name == "all200":
            gal, q = list(range(200)), list(range(200))
        else:
            gal = [i for i in range(200) if sids[i] not in dropset]
            pos = {x: j for j, x in enumerate(gal)}
            q = sorted(pos[i] for i in test_idx if sids[i] not in dropset)
        sub = [sids[i] for i in gal]
        panels[name] = dict(gal=gal, sids=sub, q=q, rel=M.rel_labels(labels, sub), erel=E.pos_sets(labels, sub))

    mats = {}
    for k, cm in chain_mats.items():
        mats[f"0p_{k}__min"] = hungarian(cm, chain_idx, cx, sids, mode="min")
        mats[f"0p_{k}__avg"] = hungarian(cm, chain_idx, cx, sids, mode="avg")
        mats[f"0p_{k}__max"] = hungarian(cm, chain_idx, cx, sids, mode="max")

    for nm, f in (("qTM", "mm_qtm"), ("tTM", "mm_ttm"), ("avgTM", "mm_avgtm")):
        mats[f"fsmm_{nm}"] = np.load(T365 / f"results/{f}.npy")
    for md in (0, 1):
        mats[f"stock_chain_lol_md{md}"] = np.load(T417 / f"eval/chain_lolscore_md{md}_complex.npy")

    # Conformal C1 Stage-1 -> Stage-2 (pure Fold-FNR CRC on cal_idx=100 -> test_idx=100)
    S1_cplx = fin(mats["0p_tier0_domz_512__avg"])
    S1_z = np.full_like(S1_cplx, -np.inf)
    for i in range(200):
        row = np.delete(S1_cplx[i], i)
        mu, sd = float(row.mean()), float(max(row.std(), 1e-8))
        S1_z[i] = (S1_cplx[i] - mu) / sd
        S1_z[i, i] = -np.inf

    rel_all = M.rel_labels(labels, sids)
    pos_fold = [
        np.array(sorted({s2i[s] for lv in ("fam", "sfam", "fold") for s in rel_all[i][0][lv]}), dtype=np.int64)
        for i in range(200)
    ]
    cal_q = [i for i in cal_idx if len(pos_fold[i]) > 0]
    test_q = [i for i in test_idx if len(pos_fold[i]) > 0]
    crc_rep = {}
    for alpha in (0.10, 0.20):
        res_crc = level_fnr_crc(
            S1_z[cal_q], [pos_fold[i] for i in cal_q], alpha=alpha
        )
        lam = res_crc["lambda_"]
        fnrs, ks = [], []
        mask = S1_z >= lam
        for i in range(200):
            mask[i, i] = False
            if mask[i].sum() < 8:
                top8 = np.argsort(-S1_z[i])[:8]
                mask[i, top8] = True
        for i in test_q:
            p = pos_fold[i]
            fnrs.append(float(1.0 - mask[i, p].mean()))
        for i in test_idx:
            ks.append(int(mask[i].sum()))
        crc_rep[f"alpha_{alpha:.2f}"] = dict(
            threshold=round(float(lam), 4),
            cal_n=len(cal_q),
            test_emp_fold_fnr=round(float(np.mean(fnrs)), 4),
            test_mean_kq=round(float(np.mean(ks)), 2),
        )
        for tag in ("0p_swrev3d_vc_clean55_polymer_null_aa00__avg", "0p_swrev3d_vc_clean55_polymer_null_aa14__avg",
                    "0p_swrev3d_vc_clean55_polymer_null_aa00__max", "0p_swrev3d_vc_clean55_polymer_null_aa14__max"):
            S2 = fin(mats[tag]).copy()
            S2[~mask] = S1_z[~mask] - 1e6
            np.fill_diagonal(S2, -np.inf)
            mats[f"{tag}__crc{int(round(alpha*100)):02d}"] = S2

    pq = {}
    summary = {"conformal_c1": crc_rep, "panels": {}, "deltas_heldout100_vs_fsmm_avgTM": {}}
    for pn, p in panels.items():
        summary["panels"][pn] = {}
        for k, Cmat in mats.items():
            Sp = fin(Cmat)[np.ix_(p["gal"], p["gal"])]
            m = M.metrics_for(Sp, p["sids"], p["rel"])
            pq[(k, pn)] = m["roc5"][p["q"]]
            e = E.metrics_for(Sp, p["sids"], p["erel"], p["q"])
            r5 = [round(float(x), 4) for x in np.nanmean(pq[(k, pn)], 0)]
            r1 = [round(float(e["roc1"][l][0]), 4) for l in ("fam", "sfam", "fold")]
            summary["panels"][pn][k] = {"roc5": r5, "roc1": r1}

    draws = np.random.default_rng(20261110).integers(0, len(panels["heldout100"]["q"]), (10000, len(panels["heldout100"]["q"])))
    for k in mats:
        if k.startswith("0p_"):
            summary["deltas_heldout100_vs_fsmm_avgTM"][k] = boot_delta(
                pq[(k, "heldout100")], pq[("fsmm_avgTM", "heldout100")], draws
            )

    out_json = P.PANEL_ROOT / "results" / "multimer_0p_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[mm_0p] Wrote {out_json} in {time.monotonic()-t0:.2f}s", flush=True)
    for pn in ("heldout100", "gq_dom", "all200"):
        print(f"\n=== {pn} ===")
        for k, v in summary["panels"][pn].items():
            print(f"  {k:55s}: ROC5={v['roc5']} ROC1={v['roc1']}")
    print("\n=== Conformal C1 ===", crc_rep)


if __name__ == "__main__":
    main()
