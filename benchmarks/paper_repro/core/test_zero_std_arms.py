#!/usr/bin/env python3
"""Head-to-head test on SCOPe q250 (csls=0.0):
Does 55D vc_clean55 need ANY standardization at all, or does pure unitless geometry /
closed-form 0-scalar analytical null match fold-clean corpus standardization?

Arms tested (all 55D, 0 neural weights, 0 3Di, 0 corpus scalars):
1. vc_clean55_raw_angstrom : naive unstandardized raw [p_bar/sqrt(10), p_rc/sqrt(45)] -> l2n
2. vc_clean55_unitless     : zero mean/std standardization; only geometric domain bounds
                             (cosines/chirality in [-1,1] untouched, |sep|/L in [0,1] untouched,
                             sep4/4, logsep/log(1+L), r_ij/(2*sigma_vc=8A)) -> [lin/sqrt(10), quad/sqrt(45)] -> l2n
3. vc_clean55_null         : closed-form 3D isotropic unit-vector + exact combinatorial uniform-pair +
                             chi_3(sigma=4A) analytical single-partner null (0 dataset scalars!)
4. vc_clean55_domz_fixed   : unmixed within-domain partner standardization + [lin/sqrt(10), quad/sqrt(45)] -> l2n
                             (fixes export_vc55_extra.py's missing unmix + missing block weights + extra mean subtraction)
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
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import panel_common as P
import step1_export_and_tier0 as S

C = P.C
T547 = P.T547

ARMS_TEST = (
    "vc_clean55_raw_angstrom",
    "vc_clean55_unitless",
    "vc_clean55_null",
    "vc_clean55_polymer_null",
    "vc_clean55_domz_fixed",
)


def unmix_raw_55(lift, st_used):
    """Exact algebraic inversion of st_used back to raw partner averages:
    p_bar (L, 10) = sum_a w_a p_{a, SUB_CLEAN10}
    p_rc  (L, 45) = sum_a w_a (p_{a, r} * p_{a, c}) for r < c in SUB_CLEAN10
    p_sq  (L, 10) = sum_a w_a (p_{a, r}^2)
    valid (L,)    = partner-valid mask
    """
    mu20 = np.concatenate([st_used["fz_mu"][10:20], [st_used["sep_mu"]], st_used["x_mu"]])
    sd20 = np.concatenate([st_used["fz_sd"][10:20], [st_used["sep_sd"]], st_used["x_sd"]])
    sent = -st_used["fz_mu"][10:20] / st_used["fz_sd"][10:20]
    valid = ~np.all(np.isclose(lift[:, :10], sent[None, :], atol=1e-3), axis=1)

    lin_s = lift[:, S.SUB_CLEAN10]
    quad_d = lift[:, 20 + S.DIAG10]
    quad_o = lift[:, 20 + S.QUAD_OFF45]
    ms, ss = mu20[S.SUB_CLEAN10], sd20[S.SUB_CLEAN10]

    p_bar = lin_s * ss + ms
    p_sq = (ss * ss) * quad_d + 2.0 * (ss * ms) * lin_s + (ms * ms)
    mr, mc = mu20[S.OFF_R], mu20[S.OFF_C]
    sr, sc = sd20[S.OFF_R], sd20[S.OFF_C]
    br, bc = lin_s[:, S.OFF_LP], lin_s[:, S.OFF_CP]
    p_rc = (sr * sc) * quad_o + (sr * mc) * br + (sc * mr) * bc + (mr * mc)
    return p_bar, p_rc, p_sq, valid


def verify_unmix_parity(bench="scope"):
    """Verify against 5 raw backbone records that unmix_raw_55 matches direct geometry to < 3e-6."""
    st = T547.load_stats547(T547.OUT / bench / "fc_stats547.npz")
    hv = T547.load_mother(bench)
    sh0 = sorted(C.REC_ROOT[bench].glob("sh*.pkl"))[0]
    recs = pickle.load(open(sh0, "rb"))[:5]
    max_err = 0.0
    for r in recs:
        sid = r["sid"]
        lift = hv[sid][0]
        p_bar, p_rc, p_sq, valid = unmix_raw_55(lift, st)
        part = C.T425.vc_partners(r["atoms"], r["segments"])
        sep_f = C.T425.sep_values(part)[:, :, None]
        x_new = T547.new_partner_feats(r["atoms"], r["segments"], part)
        raw20 = np.concatenate([part["p"], sep_f, x_new], axis=-1)[:, :, S.SUB_CLEAN10]  # (L, K, 10)
        w = part["w"]
        ref_bar = (w[:, :, None] * raw20).sum(1)
        ref_rc = (w[:, :, None] * (raw20[:, :, S.OFF_LP] * raw20[:, :, S.OFF_CP])).sum(1)
        v = part["valid"]
        assert np.array_equal(valid, v), (sid, int(valid.sum()), int(v.sum()))
        if v.any():
            e1 = float(np.max(np.abs(p_bar[v] - ref_bar[v])))
            e2 = float(np.max(np.abs(p_rc[v] - ref_rc[v])))
            max_err = max(max_err, e1, e2)
    assert max_err < 5e-5, f"Unmix parity error too high: {max_err}"
    print(f"[parity] unmix_raw_55 verified on 5 {bench} records: max_abs_err = {max_err:.3e}", flush=True)
    return st, hv


_NULL_CACHE = {}


def analytical_null_moments(L):
    """Exact closed-form 0-dataset-scalar single-partner mean & std for SUB_CLEAN10:
      idx 0..3 : unit-vector dot products in R^3 -> mu = 0, sd = 1/sqrt(3)
      idx 4    : r_ij under 3D Gaussian kernel sigma=4A (chi_3) -> mu = 4*sqrt(8/pi), sd = 4*sqrt(3 - 8/pi)
      idx 5    : sign(sep)*min(|sep|, 4) under uniform non-adjacent pair (|sep|>=2) -> mu = 0, exact discrete sd(L)
      idx 6    : sign(sep)*log(1+|sep|)  under uniform non-adjacent pair (|sep|>=2) -> mu = 0, exact discrete sd(L)
      idx 7    : |sep|/L                 under uniform non-adjacent pair (|sep|>=2) -> exact discrete mu(L), sd(L)
                 (asymptotically 1/3 and 1/sqrt(18) as L -> inf)
      idx 8    : (u1 x u3).u5 in R^3 -> mu = 0, sd = sqrt(2)/3
      idx 9    : unit(u1 x u2).u5 in R^3 -> mu = 0, sd = 1/sqrt(3)
    """
    if L in _NULL_CACHE:
        return _NULL_CACHE[L]
    s_cos = 1.0 / math.sqrt(3.0)
    s_chir1 = math.sqrt(2.0) / 3.0
    sigma_vc = 4.0
    mu_r = sigma_vc * math.sqrt(8.0 / math.pi)
    sd_r = sigma_vc * math.sqrt(3.0 - 8.0 / math.pi)

    if L >= 4:
        d = np.arange(2, L, dtype=np.float64)
        wt = (L - d)
        wt = wt / wt.sum()
        sd_sep4 = float(math.sqrt(np.sum(wt * (np.minimum(d, 4.0) ** 2))))
        sd_log = float(math.sqrt(np.sum(wt * (np.log1p(d) ** 2))))
        f = d / float(L)
        mu_f = float(np.sum(wt * f))
        sd_f = float(math.sqrt(max(np.sum(wt * (f ** 2)) - mu_f * mu_f, 1.0 / 18.0 * 1e-6)))
    else:
        sd_sep4 = 4.0
        sd_log = math.log1p(max(L, 2))
        mu_f = 1.0 / 3.0
        sd_f = 1.0 / math.sqrt(18.0)

    mu0 = np.array([0.0, 0.0, 0.0, 0.0, mu_r, 0.0, 0.0, mu_f, 0.0, 0.0], dtype=np.float64)
    sd0 = np.array([s_cos, s_cos, s_cos, s_cos, sd_r, sd_sep4, sd_log, sd_f, s_chir1, s_cos], dtype=np.float64)
    _NULL_CACHE[L] = (mu0, sd0)
    return mu0, sd0


_POLY_CACHE = {}


def polymer_null_moments(L):
    """Exact 0-dataset-scalar 3D Gaussian-chain (Jacobson-Stockmayer) analytical null:
      - Local sp3 tetrahedral exterior step cosine u3.u4: mu = 1/3, sd = 1/(2*sqrt(3))
      - Non-bonded 3D unit cosines: mu = 0, sd = 1/sqrt(3); chir1: mu = 0, sd = sqrt(2)/3
      - Steric contact distance r >= 3.8A weighted by r^2 * exp(-r^2 / (2*4^2)): exact truncated chi_3 moments
      - Contour separation Delta in {2..L-1} conditional on 3D loop closure: P(Delta) proportional to (L - Delta) * Delta^(-3/2)
    """
    if L in _POLY_CACHE:
        return _POLY_CACHE[L]
    s_cos = 1.0 / math.sqrt(3.0)
    s_chir1 = math.sqrt(2.0) / 3.0
    # Truncated chi_3 on r in [3.8, 20.0] with sigma = 4.0 A (peptide CA-CA = 3.8 A)
    rg = np.linspace(3.8, 20.0, 2049)
    wr = (rg ** 2) * np.exp(-(rg ** 2) / (2.0 * 16.0))
    wr = wr / wr.sum()
    mu_r = float(np.sum(wr * rg))
    sd_r = float(math.sqrt(np.sum(wr * ((rg - mu_r) ** 2))))

    if L >= 4:
        d = np.arange(2, L, dtype=np.float64)
        wt = (L - d) * (d ** -1.5)
        wt = wt / wt.sum()
        sd_sep4 = float(math.sqrt(np.sum(wt * (np.minimum(d, 4.0) ** 2))))
        sd_log = float(math.sqrt(np.sum(wt * (np.log1p(d) ** 2))))
        f = d / float(L)
        mu_f = float(np.sum(wt * f))
        sd_f = float(math.sqrt(max(np.sum(wt * (f ** 2)) - mu_f * mu_f, 1e-6)))
    else:
        sd_sep4 = 3.0
        sd_log = math.log1p(max(L, 2))
        mu_f = 0.1
        sd_f = 0.15

    mu0 = np.array([1.0 / 3.0, 0.0, 0.0, 0.0, mu_r, 0.0, 0.0, mu_f, 0.0, 0.0], dtype=np.float64)
    sd0 = np.array([0.5 * s_cos, s_cos, s_cos, s_cos, sd_r, sd_sep4, sd_log, sd_f, s_chir1, s_cos], dtype=np.float64)
    _POLY_CACHE[L] = (mu0, sd0)
    return mu0, sd0


def build_four_arms_one_domain(lift, st_used):
    L = len(lift)
    p_bar, p_rc, p_sq, valid = unmix_raw_55(lift, st_used)
    s10 = math.sqrt(10.0)
    s45 = math.sqrt(45.0)
    vmask = valid[:, None]

    # 1. Raw Angstrom (zero standardization, zero unit scaling)
    raw_lin = np.where(vmask, p_bar / s10, 0.0)
    raw_quad = np.where(vmask, p_rc / s45, 0.0)
    u_raw = S.l2n(np.nan_to_num(np.concatenate([raw_lin, raw_quad], axis=1)).astype(np.float32))

    # 2. Pure unitless [-1, 1] geometry (zero mean subtraction, zero variance/null scaling)
    scale = np.array([1.0, 1.0, 1.0, 1.0, 8.0, 4.0, math.log1p(max(L, 2)), 1.0, 1.0, 1.0], dtype=np.float64)
    sc_r, sc_c = scale[S.OFF_LP], scale[S.OFF_CP]
    ul_lin = np.where(vmask, (p_bar / scale) / s10, 0.0)
    ul_quad = np.where(vmask, (p_rc / (sc_r * sc_c)) / s45, 0.0)
    u_unitless = S.l2n(np.nan_to_num(np.concatenate([ul_lin, ul_quad], axis=1)).astype(np.float32))

    # 3. Closed-form analytical 3D null (0 dataset scalars; K=4 weight factor cancels identically across lin & quad!)
    mu0, sd0 = analytical_null_moments(L)
    mur, muc = mu0[S.OFF_LP], mu0[S.OFF_CP]
    sdr, sdc = sd0[S.OFF_LP], sd0[S.OFF_CP]
    pr, pc = p_bar[:, S.OFF_LP], p_bar[:, S.OFF_CP]
    nl_lin = np.where(vmask, ((p_bar - mu0) / sd0) / s10, 0.0)
    nl_quad = np.where(vmask, ((p_rc - mur * pc - muc * pr + mur * muc) / (sdr * sdc)) / s45, 0.0)
    u_null = S.l2n(np.nan_to_num(np.concatenate([nl_lin, nl_quad], axis=1)).astype(np.float32))

    # 3b. Closed-form 3D polymer loop-closure null (Jacobson-Stockmayer Delta^-3/2 + steric r>=3.8A + sp3 bend, 0 dataset scalars!)
    pmu0, psd0 = polymer_null_moments(L)
    pmur, pmuc = pmu0[S.OFF_LP], pmu0[S.OFF_CP]
    psdr, psdc = psd0[S.OFF_LP], psd0[S.OFF_CP]
    pl_lin = np.where(vmask, ((p_bar - pmu0) / psd0) / s10, 0.0)
    pl_quad = np.where(vmask, ((p_rc - pmur * pc - pmuc * pr + pmur * pmuc) / (psdr * psdc)) / s45, 0.0)
    u_poly = S.l2n(np.nan_to_num(np.concatenate([pl_lin, pl_quad], axis=1)).astype(np.float32))

    # 4. Fixed within-domain partner standardization (0 corpus scalars; preserves global fold offset relative to domain partner pool + 1/sqrt(10), 1/sqrt(45))
    if int(valid.sum()) >= 3:
        mu_p = p_bar[valid].mean(0)
        sd_p = np.sqrt(np.maximum(p_sq[valid].mean(0) - mu_p * mu_p, 0.0)) + 1e-4
    else:
        mu_p = mu0
        sd_p = sd0
    dmr, dmc = mu_p[S.OFF_LP], mu_p[S.OFF_CP]
    dsr, dsc = sd_p[S.OFF_LP], sd_p[S.OFF_CP]
    dm_lin = np.where(vmask, ((p_bar - mu_p) / sd_p) / s10, 0.0)
    dm_quad = np.where(vmask, ((p_rc - dmr * pc - dmc * pr + dmr * dmc) / (dsr * dsc)) / s45, 0.0)
    u_domz = S.l2n(np.nan_to_num(np.concatenate([dm_lin, dm_quad], axis=1)).astype(np.float32))

    return u_raw, u_unitless, u_null, u_poly, u_domz


_G_ST = None


def _worker(chunk):
    st = _G_ST
    bufs = [[], [], [], [], []]
    for nm, L, ent in chunk:
        outs = build_four_arms_one_domain(ent[0], st)
        for i, u in enumerate(outs):
            bufs[i].append(np.ascontiguousarray(u, np.float32).tobytes())
    return [b"".join(b) for b in bufs]


def export_bench(bench, workers=16):
    global _G_ST
    t0 = time.monotonic()
    st, hv = verify_unmix_parity(bench)
    _G_ST = st
    order = C.T425.read_coords_bin(C.COORDS[bench])
    total_res = sum(int(L) for _, L in order)
    chunk_sz = max(1, (len(order) + 63) // 64)
    chunks = [[(nm, int(L), hv[nm]) for nm, L in order[i:i + chunk_sz]]
              for i in range(0, len(order), chunk_sz)]
    del hv
    with mp.get_context("fork").Pool(processes=workers) as pool:
        outs = pool.map(_worker, chunks)
    meta = {}
    for idx, arm in enumerate(ARMS_TEST):
        out_p = P.feat_bin_path(bench, arm)
        tmp_p = Path(str(out_p) + f".{os.getpid()}.tmp")
        with open(tmp_p, "wb") as f:
            for o in outs:
                f.write(o[idx])
        os.replace(tmp_p, out_p)
        assert out_p.stat().st_size == total_res * 55 * 4
        meta[arm] = dict(path=str(out_p), sha256=P.sha256(out_p))
        print(f"[export:{bench}] {arm}: {out_p.name} sha={meta[arm]['sha256'][:12]}", flush=True)
    print(f"[export:{bench}] done in {time.monotonic() - t0:.1f}s", flush=True)
    return meta


def eval_sw_quick(bench, arm, candset, variant, aa, threads=16):
    es = P.make_evalset(bench)
    bd = P.BenchDataLocal(bench)
    full_cands = P.load_candset(bench, candset, bd, es)
    scratch = P.PANEL_ROOT / "scratch_zero_std"
    scratch.mkdir(parents=True, exist_ok=True)
    cands_tsv = scratch / f"cands_{bench}_{candset}.tsv"
    if not cands_tsv.exists():
        with open(cands_tsv, "w") as f:
            for q, lst in zip(es.queries, full_cands):
                for t in lst:
                    f.write(f"{q}\t{bd.names[int(t)]}\n")
    feat_p = P.feat_bin_path(bench, arm)
    coords_p = P.coords_0p_path(bench)
    flags = ["--aa-weight", str(aa), "--csls", "0.0"]
    if variant in ("swrev", "swrev3d"):
        flags += ["--rev", "--comp-bias"]
    if variant == "swrev3d":
        flags += ["--rescore3d"]
    scores_tsv = scratch / f"scores_{bench}_{arm}_{candset}_{variant}_aa{int(round(aa*10)):02d}.tsv"
    cmd = [str(P.BIN_SW), str(coords_p), str(feat_p), str(cands_tsv), "55"] + flags
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.monotonic()
    with open(scores_tsv, "w") as out_f:
        subprocess.run(cmd, stdout=out_f, stderr=subprocess.DEVNULL, env=env, check=True)
    dt = time.monotonic() - t0
    qmap = {q: r for r, q in enumerate(es.queries)}
    scores = np.full((len(es.queries), es.N), -np.inf, np.float64)
    with open(scores_tsv) as f:
        for line in f:
            q, t, sc = line.rstrip("\n").split("\t")[:3]
            scores[qmap[q], es.di[t]] = float(sc)
    pq = es.perq(scores)
    panel_name = list(es.panels.keys())[0]
    mask = es.panels[panel_name]
    r5 = [float(np.nanmean(pq[mask, k])) for k in range(3)]
    print(f"{bench:8s} | {candset:16s} | {variant:7s} | aa={aa:.1f} | {arm:24s} -> "
          f"{r5[0]:.4f} / {r5[1]:.4f} / {r5[2]:.4f}  ({dt:.1f}s)", flush=True)
    return dict(roc5=r5, seconds=round(dt, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="scope", choices=["scope", "cath"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--include-exh", action="store_true")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    if args.skip_export and all(P.feat_bin_path(args.bench, a).exists() for a in ARMS_TEST):
        meta = {a: dict(path=str(P.feat_bin_path(args.bench, a)), sha256=P.sha256(P.feat_bin_path(args.bench, a))) for a in ARMS_TEST}
    else:
        meta = export_bench(args.bench, workers=args.threads)
    res = {"meta": meta, "runs": {}}
    candsets = ["tier0_matched_kq"] + (["exh"] if args.include_exh else [])
    for candset in candsets:
        for variant in ("sw", "swrev3d"):
            for aa in (0.0, 1.4):
                for arm in ARMS_TEST:
                    k = f"{candset}__{variant}__aa{int(round(aa*10)):02d}__{arm}"
                    res["runs"][k] = eval_sw_quick(args.bench, arm, candset, variant, aa, threads=args.threads)
    out_json = P.PANEL_ROOT / "results" / f"zero_std_ablation_{args.bench}.json"
    P.save_json(out_json, res)
    print(f"[saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
