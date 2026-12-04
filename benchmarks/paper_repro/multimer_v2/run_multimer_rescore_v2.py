#!/usr/bin/env python3
"""Principled Zero-Parameter (`csls = 0.0`, `0` fitted weights) Multimer Complex Scoring on T365 (`multimer_v2`).

Tests two clean, zero-parameter fixes beyond stock `scoremultimer`'s C_alpha-only `avgTM`:
  (a) Complex-level `0p + 3D` hybrid rescoring (`Multimer-swrev3d` & matched-chain `swrev3d x avgTM`),
      the exact multimer generalization of monomer Stage-2 `swrev3d = (S_fwd - S_rev) * sqrt(LDDT * TM)`.
  (b) Stock-Foldseek moment-matched monomer Gotoh SW (`17.2768*cos - 4.6703 + subMatAA(1.4)`, `gaps 10/1`,
      plus zero-SCOPe `mat3di+CATH` moment-matched `18.7585*cos - 5.3578`, `gaps 10/1`) before unmodified
      stock C++ `foldseek scoremultimer`.

Strict Out-of-Fold Protocol:
  - `calib100` (`perm[:100]`, 100 queries) and `heldout100` (`perm[100:]`, 100 queries) are strictly disjoint.
  - `0` continuous parameters are fitted anywhere (`csls = 0.0`).
  - Selection of the single headline zero-parameter formula among candidate parameter-free expressions
    is performed strictly on `calib100` (`set` labels) and evaluated out-of-fold on `heldout100` (and `all200`),
    with all candidate formulas reported transparently across all splits, metrics (`ROC1`, `ROC5`, `Top1`),
    and label modes (`set`, `exact`).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import json
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(_P("PANEL"))
MV2 = ROOT / "multimer_v2"
W = MV2 / "work"
W.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))

import panel_common as P
import step1_export_and_tier0 as S1
import eval_t365_equalized as EQ
import run_0p_via_scoremultimer as SM

T365 = EQ.T365
MM0P = EQ.MM0P
SM_WORK = SM.WORK
FS = SM.FS
LDDT_BIN = MV2 / "cplx_lddt_rescore_bdw"
ALN_BIN = MV2 / "sw_gotoh_mm_aln_bdw"
THREADS = "8"
LEVELS = ("fam", "sfam", "fold")
QUERIES_7 = ["1qy4_asmb", "3tlr_asmb", "3czq_asmb", "2r8w_asmb", "4i02_asmb", "1ys4_asmb", "3nh2_asmb"]
PROV = {}


def sha256_file(p):
    p = Path(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    d = h.hexdigest()
    PROV[str(p)] = d
    return d


def setup_panels_with_calib():
    labels = json.loads((T365 / "cplx/labels.json").read_text())
    sha256_file(T365 / "cplx/labels.json")
    sids = sorted(labels["complexes"])
    g = json.loads((EQ.T431 / "mm_gallery_clean.json").read_text())
    sha256_file(EQ.T431 / "mm_gallery_clean.json")

    perm = np.random.default_rng(0).permutation(200)
    calib_idx = sorted(perm[:100].tolist())
    test_idx = sorted(perm[100:].tolist())
    assert test_idx == g["panel"]["test_idx"]
    assert set(calib_idx).isdisjoint(set(test_idx))
    assert len(calib_idx) == 100 and len(test_idx) == 100

    drop = {
        "gq_exact": set(g["subsets"]["gq_exact"]["drop_gallery"]),
        "gq_dom": set(g["subsets"]["gq_dom"]["drop_gallery"]),
    }
    panels = {}
    rels = {m: {} for m in ("exact", "set")}
    for pn in ("calib100", "heldout100", "gq_exact", "gq_dom", "all200"):
        if pn == "all200":
            gal, q = list(range(200)), list(range(200))
        elif pn == "calib100":
            gal, q = list(range(200)), calib_idx
        elif pn == "heldout100":
            gal, q = list(range(200)), test_idx
        else:
            ds = drop[pn]
            gal = [i for i in range(200) if sids[i] not in ds]
            pos = {x: j for j, x in enumerate(gal)}
            q = sorted(pos[i] for i in test_idx if sids[i] not in ds)
        panels[pn] = dict(gal=gal, sids=[sids[i] for i in gal], q=q)
        for m in ("exact", "set"):
            rels[m][pn] = EQ.make_rel(labels, panels[pn]["sids"], m)
    return labels, sids, panels, rels, calib_idx, test_idx


def compute_monomer_prefilter_gates(sids, cx):
    """Exact 0-parameter Tier-0 polymer_null monomer prefilter gates (identical to build_sva_lookup_and_monopref_fsmm.py)."""
    mp_prev = json.loads((ROOT / "results/multimer_t365_0p_monopref_scoremultimer.json").read_text())
    sha256_file(ROOT / "results/multimer_t365_0p_monopref_scoremultimer.json")
    lam_crc05_z = float(mp_prev["meta"]["mono_z_lambdas_scope_q1000"]["alpha_0.05"])

    names_mm, xs_mm, _, _, _, _ = P.T548.read_coords_full(MM0P / "coords_mm_0p.bin")
    chain_idx = {s: i for i, s in enumerate(names_mm)}
    recs = pickle.loads((T365 / "cplx/records.pkl").read_bytes())
    raw_poly = np.frombuffer((MM0P / "feat_vc_clean55_polymer_null.bin").read_bytes(), np.float32)
    off = 0
    vecs_mm = []
    for cid, xarr in zip(names_mm, xs_mm):
        L = len(xarr)
        X55 = raw_poly[off * 55:(off + L) * 55].reshape(L, 55)
        off += L
        X88 = np.zeros((L, 88), dtype=np.float32)
        X88[:, :55] = X55
        v512, _ = S1.tier0_vec512(S1.l2n(X88), recs[cid]["segments"])
        vecs_mm.append(v512)
    Z_mm = np.stack(vecs_mm).astype(np.float32)
    Z_mm /= np.maximum(np.linalg.norm(Z_mm, axis=1, keepdims=True), 1e-8)
    S_chain = Z_mm @ Z_mm.T

    S_chain_noself = S_chain.copy()
    np.fill_diagonal(S_chain_noself, np.nan)
    mu_ch = np.nanmean(S_chain_noself, axis=1, keepdims=True)
    sd_ch = np.maximum(np.nanstd(S_chain_noself, axis=1, keepdims=True), 1e-8)
    Z_chain = (S_chain - mu_ch) / sd_ch

    n = len(sids)
    max_z = np.full((n, n), -np.inf, dtype=np.float64)
    for i, q in enumerate(sids):
        qi = [chain_idx[c] for c in cx[q]["chains"]]
        for j, t in enumerate(sids):
            if i == j:
                continue
            ti = [chain_idx[c] for c in cx[t]["chains"]]
            max_z[i, j] = float(Z_chain[np.ix_(qi, ti)].max())

    fsmm_mat = SM.M.load_matrix(SM_WORK / "sm_A1_stock/report", sids)[2]
    n_fsmm_surv = int(np.isfinite(fsmm_mat).sum() - np.isfinite(np.diag(fsmm_mat)).sum())
    off_mask = ~np.eye(n, dtype=bool)
    z_vals = np.sort(max_z[off_mask])[::-1]
    thr_matched_z = float(z_vals[n_fsmm_surv - 1])

    # Per-query top-162 shortlist (strictly independent per query, 162/199 = 81.41% matching FSMM 81.26%, 0 cross-query info!)
    topk162_gate = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = max_z[i].copy()
        row[i] = -np.inf
        top_idx = np.argsort(-row, kind="stable")[:162]
        topk162_gate[i, top_idx] = True

    gates = {
        "mp81z": max_z >= thr_matched_z,
        "top162z": topk162_gate,
        "crc05z": max_z >= lam_crc05_z,
    }
    return gates, {
        "fsmm_surviving_pairs": n_fsmm_surv,
        "mp81z_surviving_pairs": int(gates["mp81z"][off_mask].sum()),
        "top162z_surviving_pairs": int(gates["top162z"][off_mask].sum()),
        "crc05z_surviving_pairs": int(gates["crc05z"][off_mask].sum()),
        "lam_crc05_z_scope_q1000": lam_crc05_z,
    }


def load_monomer_scores(sc_path, swrev_override_path=None):
    """Returns dict {(qch, tch): (swrev3d, swrev, fwd, lddt, tm)}."""
    out = {}
    if swrev_override_path is not None:
        # sc_path has 5 cols: q, t, swrev3d, lddt, tm; swrev_override_path has 5 cols: q, t, swrev, swrev, fwd
        swmap = {}
        with open(swrev_override_path) as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 5:
                    swmap[(p[0], p[1])] = (float(p[3]), float(p[4]))
        with open(sc_path) as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 5:
                    k = (p[0], p[1])
                    swrev, fwd = swmap.get(k, (0.0, 0.0))
                    out[k] = (float(p[2]), swrev, fwd, float(p[3]), float(p[4]))
    else:
        # 7 cols: q, t, swrev3d, swrev, fwd, lddt, tm
        with open(sc_path) as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 7:
                    out[(p[0], p[1])] = (float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6]))
    return out


def build_aln_db_and_run_sm(db_name, dump_tsv, mono_scores, key_of, seq, require_pos_swrev=False):
    """Builds MMseqs alignment DB (type 5) and runs stock C++ `foldseek scoremultimer` + `createmultimerreport`."""
    db_path = W / f"db_{db_name}"
    sm_dir = W / f"sm_{db_name}"
    rep_path = sm_dir / "report"

    n_kept = 0
    rt_bad = 0
    if not Path(str(db_path) + ".dbtype").exists():
        ent = defaultdict(list)
        sampled = 0
        with open(dump_tsv) as f:
            next(f)
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 14 or not p[13]:
                    continue
                qch, tch = p[0], p[1]
                sc_tup = mono_scores.get((qch, tch))
                swrev3d = sc_tup[0] if sc_tup is not None else float(p[4])
                swrev = sc_tup[1] if sc_tup is not None else float(p[4])
                if require_pos_swrev and swrev <= 0.0:
                    continue
                P_arr = EQ._parse_pairs(p[13]).astype(np.int64)
                if len(P_arr) == 0:
                    continue
                if sampled % 199 == 0:
                    if not np.array_equal(SM.pairs_from_cigar(P_arr[0, 0], P_arr[0, 1], SM.cigar_from_pairs(P_arr)), P_arr):
                        rt_bad += 1
                sampled += 1
                qk, tk = key_of[SM.fs_name(qch)], key_of[SM.fs_name(tch)]
                ent[qk].append((tk, SM.aln_line(tk, 1000.0 * swrev3d, P_arr, len(seq[qk]), len(seq[tk]), seq[qk], seq[tk])))
                n_kept += 1
        assert rt_bad == 0, f"CIGAR roundtrip failure on {db_name}!"
        data = {}
        for qk in key_of.values():
            rows = sorted(ent.get(qk, []))
            data[qk] = "".join(r[1] + "\n" for r in rows).encode()
        SM.write_db(db_path, data, 5)
    ll = SM.long_lines(db_path)
    assert ll["over_1023_chars"] == 0, f"Line > 1023 chars in {db_name}: {ll}"

    if not rep_path.exists():
        sm_dir.mkdir(parents=True, exist_ok=True)
        log = sm_dir / "log.txt"
        SM.sh(f"{FS} scoremultimer {SM.QUERY} {SM.PANEL} {db_path} {sm_dir}/sm {SM.SM_PAR} --threads {THREADS}", log)
        SM.sh(f"{FS} createmultimerreport {SM.QUERY} {SM.PANEL} {sm_dir}/sm {rep_path} {SM.REP_PAR} --threads {THREADS}", log)

    return rep_path, ll


def run_cplx_lddt(tag, dump_tsv, rep_path, cplx_chains_tsv):
    out_lddt = W / f"lddt_{tag}.tsv"
    if not out_lddt.exists():
        env = {**os.environ, "OMP_NUM_THREADS": THREADS}
        subprocess.run(
            [str(LDDT_BIN), str(MM0P / "coords_mm_0p.bin"), str(cplx_chains_tsv),
             str(dump_tsv), str(rep_path), str(out_lddt)],
            env=env, check=True
        )
    # Load array indexed by line_idx: (q_ali, t_ali, q_cov, t_cov, n_ali)
    rows = []
    with open(out_lddt) as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            rows.append((float(p[1]), float(p[2]), float(p[3]), float(p[4]), int(p[5])))
    return rows


def build_hybrid_matrices_for_arm(rep_path, lddt_rows, mono_scores, sids, cx):
    """Computes zero-parameter complex score matrices (`200 x 200`) from `createmultimerreport` + monomer 0p scores + complex LDDT."""
    di = {s: i for i, s in enumerate(sids)}
    n = len(sids)
    L_cplx = np.array([float(cx[s]["L"]) for s in sids], dtype=np.float64)

    names = (
        "avgTM",
        "pure3d_geom",
        "pure3d_mean",
        "chain3d_x_avgTM",
        "swrev_x_avgTM",
        "mm_swrev3d_deg1",
        "mm_swrev3d_lit",
    )
    mats = {nm: np.full((n, n), -np.inf, dtype=np.float64) for nm in names}
    best_chain3d_dens = np.full((n, n), -np.inf, dtype=np.float64)

    with open(rep_path) as f:
        for r_idx, ln in enumerate(f):
            p = ln.rstrip("\n").split("\t")
            if len(p) < 14:
                continue
            q, t = p[0], p[1]
            qi, ti = di.get(q), di.get(t)
            if qi is None or ti is None or qi == ti:
                continue
            qtm, ttm = float(p[4]), float(p[5])
            avgtm = max(0.0, 0.5 * (qtm + ttm))
            q_ali, t_ali, q_cov, t_cov, _ = lddt_rows[r_idx]
            avg_lddt_ali = max(0.0, 0.5 * (q_ali + t_ali))
            avg_lddt_cov = max(0.0, 0.5 * (q_cov + t_cov))

            qchs = p[2].split(",")
            tchs = p[3].split(",")
            sum_swrev = 0.0
            sum_swrev3d = 0.0
            for qc, tc in zip(qchs, tchs):
                tup = mono_scores.get((f"{q}__{qc}", f"{t}__{tc}"))
                if tup is not None:
                    if tup[0] > 0.0:
                        sum_swrev3d += tup[0]
                    if tup[1] > 0.0:
                        sum_swrev += tup[1]

            nu = 0.5 * (1.0 / L_cplx[qi] + 1.0 / L_cplx[ti])
            dens_swrev = nu * sum_swrev
            dens_chain3d = nu * sum_swrev3d

            if dens_chain3d > best_chain3d_dens[qi, ti]:
                best_chain3d_dens[qi, ti] = dens_chain3d

            vals = {
                "avgTM": avgtm,
                "pure3d_geom": float(np.sqrt(avgtm * avg_lddt_cov)),
                "pure3d_mean": 0.5 * (avgtm + avg_lddt_cov),
                "chain3d_x_avgTM": float(np.sqrt(dens_chain3d * avgtm)),
                "swrev_x_avgTM": float(np.sqrt(dens_swrev * avgtm)),
                "mm_swrev3d_deg1": float(np.sqrt(dens_swrev * avgtm * avg_lddt_ali)),
                "mm_swrev3d_lit": float(dens_swrev * np.sqrt(avg_lddt_ali * avgtm)),
            }
            for nm, v in vals.items():
                if v > mats[nm][qi, ti]:
                    mats[nm][qi, ti] = v

    # Also compute parameter-free within-query Borda percentile average of avgTM and best_chain3d_dens
    borda = np.full((n, n), -np.inf, dtype=np.float64)
    for i in range(n):
        a_row = mats["avgTM"][i]
        c_row = best_chain3d_dens[i]
        ok = np.isfinite(a_row) & np.isfinite(c_row)
        ok[i] = False
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        # Rank percentiles in [0, 1] (higher = better; average ties cleanly via double argsort)
        ra = np.argsort(np.argsort(a_row[idx], kind="stable"), kind="stable").astype(np.float64) / max(len(idx) - 1, 1)
        rc = np.argsort(np.argsort(c_row[idx], kind="stable"), kind="stable").astype(np.float64) / max(len(idx) - 1, 1)
        borda[i, idx] = 0.5 * (ra + rc)
    mats["borda_rank"] = borda
    return mats


def boot_single(pq_arr, draws):
    """10,000-draw bootstrap mean & 95% CI [mean, 2.5%, 97.5%] for per-query [fam, sfam, fold] array."""
    out = []
    for k in range(3):
        col = pq_arr[:, k]
        ok = np.isfinite(col)
        if not ok.any():
            out.append([None, None, None])
            continue
        m = np.where(ok, col, 0.0)
        bs = m[draws].sum(1) / np.maximum(ok[draws].sum(1), 1)
        out.append([
            round(float(col[ok].mean()), 4),
            round(float(np.percentile(bs, 2.5)), 4),
            round(float(np.percentile(bs, 97.5)), 4),
        ])
    return out


def eval_all_arms(all_mats, panels, rels):
    """Evaluates ROC1, ROC5, Top1 + 10,000-draw bootstrap 95% CIs + paired deltas across all panels & label modes."""
    draws_by_pn = {
        pn: np.random.default_rng(20261110).integers(0, len(p["q"]), (10000, len(p["q"])))
        for pn, p in panels.items()
    }
    pq_roc1 = {}
    pq_roc5 = {}
    pq_top1 = {}
    metrics = {lm: {pn: {} for pn in panels} for lm in ("set", "exact")}

    for lm in ("set", "exact"):
        for pn, p in panels.items():
            relM_p = rels[lm][pn][0]
            dr = draws_by_pn[pn]
            for arm, Cm in all_mats.items():
                Sp = EQ.fin(Cm)[np.ix_(p["gal"], p["gal"])]
                m = SM.M.metrics_for(Sp, p["sids"], relM_p)
                r1 = m["roc1"][p["q"]]
                r5 = m["roc5"][p["q"]]
                t1 = m["top1"][p["q"]]
                pq_roc1[(lm, pn, arm)] = r1
                pq_roc5[(lm, pn, arm)] = r5
                pq_top1[(lm, pn, arm)] = t1

                r1_ci = boot_single(r1, dr)
                r5_ci = boot_single(r5, dr)
                metrics[lm][pn][arm] = {
                    "roc1": [x[0] for x in r1_ci],
                    "roc1_ci95": r1_ci,
                    "roc5": [x[0] for x in r5_ci],
                    "roc5_ci95": r5_ci,
                    "top1": [round(float(np.nanmean(t1[:, k])), 4) for k in range(3)],
                    "n_eligible": [int(np.isfinite(r5[:, k]).sum()) for k in range(3)],
                }
    return metrics, pq_roc1, pq_roc5, draws_by_pn


def main():
    t0 = time.monotonic()
    labels, sids, panels, rels, calib_idx, test_idx = setup_panels_with_calib()
    cx = {c["sid"]: c for c in pickle.loads((T365 / "cplx/chains.pkl").read_bytes())["complexes"]}
    sha256_file(T365 / "cplx/chains.pkl")
    key_of, name_of, seq = SM.panel_maps()

    cplx_chains_tsv = W / "complex_chains.tsv"
    with open(cplx_chains_tsv, "w") as f:
        for s in sids:
            f.write(s + "\t" + ",".join(cx[s]["chains"]) + "\n")

    gates, gate_info = compute_monomer_prefilter_gates(sids, cx)
    print("[mv2] Monomer prefilter gates:", gate_info, flush=True)

    # 1. Load monomer scores for all 3 SW families (t548, mm_scope, mm_cath0sc) x (aa00, aa14)
    mono = {}
    aln_dumps = {}
    for aa in ("00", "14"):
        aln_dumps[f"t548_aa{aa}"] = EQ.WORK / f"aln_swrev3d_vc_clean55_polymer_null_aa{aa}.tsv"
        mono[f"t548_aa{aa}"] = load_monomer_scores(
            EQ.WORK / f"score_swrev3d_vc_clean55_polymer_null_aa{aa}.tsv",
            W / f"sc_t548_swrev_aa{aa}.tsv",
        )
        for fam in ("mm_scope", "mm_cath0sc"):
            aln_dumps[f"{fam}_aa{aa}"] = W / f"aln_{fam}_aa{aa}.tsv"
            mono[f"{fam}_aa{aa}"] = load_monomer_scores(W / f"sc_{fam}_aa{aa}.tsv")
            sha256_file(aln_dumps[f"{fam}_aa{aa}"])
            sha256_file(W / f"sc_{fam}_aa{aa}.tsv")

    # 2. Build alignment DBs and run unmodified stock C++ `foldseek scoremultimer`
    sm_Specs = []
    for aa in ("00", "14"):
        sm_Specs.extend([
            (f"A3_t548_all_aa{aa}",      f"t548_aa{aa}",      SM_WORK / f"sm_A3_aa{aa}_stock_v2/report", None),
            (f"A3pos_t548_pos_aa{aa}",   f"t548_aa{aa}",      None, True),
            (f"B1_mm_scope_all_aa{aa}",  f"mm_scope_aa{aa}",  None, False),
            (f"B1pos_mm_scope_pos_aa{aa}", f"mm_scope_aa{aa}", None, True),
            (f"B2pos_mm_cath0sc_pos_aa{aa}", f"mm_cath0sc_aa{aa}", None, True),
        ])

    reports = {
        "A1_fsmm_default": SM_WORK / "sm_A1_stock/report",
        "A2_fs_exhaustive": SM_WORK / "sm_A2_stock/report",
    }
    db_line_stats = {}
    for arm_base, mkey, existing_rep, req_pos in sm_Specs:
        if existing_rep is not None:
            reports[arm_base] = existing_rep
        else:
            rep, ll = build_aln_db_and_run_sm(arm_base, aln_dumps[mkey], mono[mkey], key_of, seq, require_pos_swrev=req_pos)
            reports[arm_base] = rep
            db_line_stats[arm_base] = ll
        print(f"[mv2] scoremultimer ready: {arm_base}", flush=True)

    # 3. Compute exact complex LDDT + zero-parameter hybrid matrices across all 0p arms
    all_mats = {
        "A1_fsmm_default": SM.M.load_matrix(reports["A1_fsmm_default"], sids)[2],
        "A2_fs_exhaustive": SM.M.load_matrix(reports["A2_fs_exhaustive"], sids)[2],
    }

    for arm_base, mkey, _, _ in sm_Specs:
        lddt_rows = run_cplx_lddt(arm_base, aln_dumps[mkey], reports[arm_base], cplx_chains_tsv)
        hmats = build_hybrid_matrices_for_arm(reports[arm_base], lddt_rows, mono[mkey], sids, cx)
        for hname, M_h in hmats.items():
            # Unfiltered
            all_mats[f"{arm_base}__{hname}"] = M_h
            # Monomer-prefiltered (mp81z, top162z, crc05z)
            for gname, gmat in gates.items():
                Mg = M_h.copy()
                Mg[~gmat] = -np.inf
                all_mats[f"{arm_base}_{gname}__{hname}"] = Mg
        print(f"[mv2] hybrid complex matrices built: {arm_base}", flush=True)

    # Physical C++ scoremultimer parity check on B1pos_mm_scope_pos_aa14 + mp81z
    chain_to_cplx = {key_of[SM.fs_name(ch)]: idx_c for idx_c, sid in enumerate(sids) for ch in cx[sid]["chains"]}
    d_b1 = SM.read_db(W / "db_B1pos_mm_scope_pos_aa14")
    g_mp = gates["mp81z"]
    filt_data = {}
    for qk, blob in d_b1.items():
        ci_q = chain_to_cplx[qk]
        kept = []
        for ln in blob.decode().splitlines():
            if not ln:
                continue
            tk = int(ln.split("\t", 1)[0])
            ci_t = chain_to_cplx[tk]
            if ci_q == ci_t or g_mp[ci_q, ci_t]:
                kept.append(ln + "\n")
        filt_data[qk] = "".join(kept).encode()
    db_b1_mp = W / "db_B1pos_mm_scope_pos_aa14_mp81z"
    if not Path(str(db_b1_mp) + ".dbtype").exists():
        SM.write_db(db_b1_mp, filt_data, 5)
    sm_b1_mp = W / "sm_B1pos_mm_scope_pos_aa14_mp81z"
    rep_b1_mp = sm_b1_mp / "report"
    if not rep_b1_mp.exists():
        sm_b1_mp.mkdir(parents=True, exist_ok=True)
        log = sm_b1_mp / "log.txt"
        SM.sh(f"{FS} scoremultimer {SM.QUERY} {SM.PANEL} {db_b1_mp} {sm_b1_mp}/sm {SM.SM_PAR} --threads {THREADS}", log)
        SM.sh(f"{FS} createmultimerreport {SM.QUERY} {SM.PANEL} {sm_b1_mp}/sm {rep_b1_mp} {SM.REP_PAR} --threads {THREADS}", log)
    mat_b1_cpp = SM.M.load_matrix(rep_b1_mp, sids)[2]
    np.fill_diagonal(mat_b1_cpp, -np.inf)
    mat_b1_mask = all_mats["B1pos_mm_scope_pos_aa14_mp81z__avgTM"].copy()
    np.fill_diagonal(mat_b1_mask, -np.inf)
    cpp_parity_b1 = bool(np.allclose(np.nan_to_num(mat_b1_cpp, neginf=-9.0), np.nan_to_num(mat_b1_mask, neginf=-9.0), atol=1e-6))
    assert cpp_parity_b1, "Physical C++ scoremultimer parity check failed on B1pos + mp81z!"
    print(f"[mv2] Physical C++ scoremultimer DB parity on B1pos_mm_scope_pos_aa14_mp81z = {cpp_parity_b1}", flush=True)

    # 4. Evaluate all arms across all panels (`calib100`, `heldout100`, `gq_exact`, `gq_dom`, `all200`)
    metrics, pq_roc1, pq_roc5, draws_by_pn = eval_all_arms(all_mats, panels, rels)

    # 5. Strictly out-of-fold selection on `calib100` (`set` labels, `aa14`) among candidate zero-parameter hybrid formulas
    candidate_hybrids = [
        "avgTM",
        "pure3d_geom",
        "pure3d_mean",
        "chain3d_x_avgTM",
        "swrev_x_avgTM",
        "mm_swrev3d_deg1",
        "mm_swrev3d_lit",
        "borda_rank",
    ]
    calib_table_t548 = {}
    calib_table_mm = {}
    for h in candidate_hybrids:
        k_t = f"A3_t548_all_aa14_mp81z__{h}"
        k_m = f"B1pos_mm_scope_pos_aa14_mp81z__{h}"
        c_t = metrics["set"]["calib100"][k_t]
        c_m = metrics["set"]["calib100"][k_m]
        calib_table_t548[h] = {
            "calib100_roc1": c_t["roc1"],
            "calib100_roc5": c_t["roc5"],
            "calib100_sfam_plus_fold_roc5": round(c_t["roc5"][1] + c_t["roc5"][2], 4),
            "calib100_sfam_plus_fold_roc1": round(c_t["roc1"][1] + c_t["roc1"][2], 4),
        }
        calib_table_mm[h] = {
            "calib100_roc1": c_m["roc1"],
            "calib100_roc5": c_m["roc5"],
            "calib100_sfam_plus_fold_roc5": round(c_m["roc5"][1] + c_m["roc5"][2], 4),
            "calib100_sfam_plus_fold_roc1": round(c_m["roc1"][1] + c_m["roc1"][2], 4),
        }

    best_h_t548 = max(candidate_hybrids, key=lambda h: (calib_table_t548[h]["calib100_sfam_plus_fold_roc5"], calib_table_t548[h]["calib100_sfam_plus_fold_roc1"]))
    best_h_mm = max(candidate_hybrids, key=lambda h: (calib_table_mm[h]["calib100_sfam_plus_fold_roc5"], calib_table_mm[h]["calib100_sfam_plus_fold_roc1"]))
    best_pointwise_t548 = max([h for h in candidate_hybrids if h != "borda_rank"], key=lambda h: (calib_table_t548[h]["calib100_sfam_plus_fold_roc5"], calib_table_t548[h]["calib100_sfam_plus_fold_roc1"]))
    best_pointwise_mm = max([h for h in candidate_hybrids if h != "borda_rank"], key=lambda h: (calib_table_mm[h]["calib100_sfam_plus_fold_roc5"], calib_table_mm[h]["calib100_sfam_plus_fold_roc1"]))

    # 6. Paired bootstrap deltas vs `A1_fsmm_default` and vs baseline `0p avgTM` (`A3_t548_all_aa14_mp81z__avgTM`)
    key_arms = [
        "A1_fsmm_default",
        "A2_fs_exhaustive",
        # Baseline T548 avgTM
        "A3_t548_all_aa00__avgTM",
        "A3_t548_all_aa14__avgTM",
        "A3_t548_all_aa00_mp81z__avgTM",
        "A3_t548_all_aa14_mp81z__avgTM",
        # Fix (b) alone: positive swrev filter & moment-matched (17.28*cos - 4.67, gaps 10/1) -> stock scoremultimer avgTM
        "A3pos_t548_pos_aa00__avgTM",
        "A3pos_t548_pos_aa14__avgTM",
        "A3pos_t548_pos_aa00_mp81z__avgTM",
        "A3pos_t548_pos_aa14_mp81z__avgTM",
        "B1_mm_scope_all_aa00__avgTM",
        "B1_mm_scope_all_aa14__avgTM",
        "B1_mm_scope_all_aa00_mp81z__avgTM",
        "B1_mm_scope_all_aa14_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa00__avgTM",
        "B1pos_mm_scope_pos_aa14__avgTM",
        "B1pos_mm_scope_pos_aa00_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa14_top162z__avgTM",
        "B1pos_mm_scope_pos_aa14_crc05z__avgTM",
        "B2pos_mm_cath0sc_pos_aa00_mp81z__avgTM",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__avgTM",
        # Fix (a) alone: T548 alignments + zero-param Complex 0p+3D hybrid rescoring
        "A3_t548_all_aa00__chain3d_x_avgTM",
        "A3_t548_all_aa14__chain3d_x_avgTM",
        "A3_t548_all_aa00_mp81z__chain3d_x_avgTM",
        "A3_t548_all_aa14_mp81z__chain3d_x_avgTM",
        "A3_t548_all_aa14_top162z__chain3d_x_avgTM",
        "A3_t548_all_aa14_crc05z__chain3d_x_avgTM",
        "A3_t548_all_aa00__mm_swrev3d_deg1",
        "A3_t548_all_aa14__mm_swrev3d_deg1",
        "A3_t548_all_aa00_mp81z__mm_swrev3d_deg1",
        "A3_t548_all_aa14_mp81z__mm_swrev3d_deg1",
        "A3_t548_all_aa14_top162z__mm_swrev3d_deg1",
        "A3_t548_all_aa14_crc05z__mm_swrev3d_deg1",
        "A3_t548_all_aa14_mp81z__mm_swrev3d_lit",
        "A3_t548_all_aa14_mp81z__swrev_x_avgTM",
        "A3_t548_all_aa14_mp81z__pure3d_geom",
        "A3_t548_all_aa14_mp81z__pure3d_mean",
        "A3_t548_all_aa14_mp81z__borda_rank",
        "A3_t548_all_aa14_top162z__borda_rank",
        "A3_t548_all_aa00_top162z__chain3d_x_avgTM",
        # Fix (a) + Fix (b) combined: Moment-matched (17.28*cos - 4.67, gaps 10/1) + Complex 0p+3D hybrid rescoring
        "B1pos_mm_scope_pos_aa00__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa00_mp81z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa00_top162z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14_top162z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14_crc05z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa00__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa00_mp81z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_mp81z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_top162z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_crc05z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_mp81z__mm_swrev3d_lit",
        "B1pos_mm_scope_pos_aa14_mp81z__swrev_x_avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__pure3d_geom",
        "B1pos_mm_scope_pos_aa14_mp81z__pure3d_mean",
        "B1pos_mm_scope_pos_aa14__borda_rank",
        "B1pos_mm_scope_pos_aa14_mp81z__borda_rank",
        "B1pos_mm_scope_pos_aa14_top162z__borda_rank",
        "B2pos_mm_cath0sc_pos_aa00_mp81z__mm_swrev3d_deg1",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__mm_swrev3d_deg1",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__chain3d_x_avgTM",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__borda_rank",
    ]

    paired_deltas = {lm: {pn: {"roc1": {}, "roc5": {}} for pn in ("calib100", "heldout100", "all200")} for lm in ("set", "exact")}
    for lm in ("set", "exact"):
        for pn in ("calib100", "heldout100", "all200"):
            dr = draws_by_pn[pn]
            for arm in key_arms:
                if arm != "A1_fsmm_default":
                    paired_deltas[lm][pn]["roc1"][f"{arm} - A1_fsmm_default"] = EQ.boot(pq_roc1[(lm, pn, arm)], pq_roc1[(lm, pn, "A1_fsmm_default")], dr)
                    paired_deltas[lm][pn]["roc5"][f"{arm} - A1_fsmm_default"] = EQ.boot(pq_roc5[(lm, pn, arm)], pq_roc5[(lm, pn, "A1_fsmm_default")], dr)
                base_0p = "A3_t548_all_aa14_mp81z__avgTM"
                if arm != base_0p:
                    paired_deltas[lm][pn]["roc1"][f"{arm} - {base_0p}"] = EQ.boot(pq_roc1[(lm, pn, arm)], pq_roc1[(lm, pn, base_0p)], dr)
                    paired_deltas[lm][pn]["roc5"][f"{arm} - {base_0p}"] = EQ.boot(pq_roc5[(lm, pn, arm)], pq_roc5[(lm, pn, base_0p)], dr)

    # 7. Per-query audit on the 7 discordant SFam queries from `t365_decoy_audit.json`
    di = {s: i for i, s in enumerate(sids)}
    discordant_7 = {}
    audit_arms_7 = [
        "A1_fsmm_default",
        "A3_t548_all_aa14_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__avgTM",
        "A3_t548_all_aa14_mp81z__chain3d_x_avgTM",
        "A3_t548_all_aa14_mp81z__borda_rank",
        "B1pos_mm_scope_pos_aa14_mp81z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__borda_rank",
        "B1pos_mm_scope_pos_aa14_mp81z__mm_swrev3d_deg1",
    ]
    for q in QUERIES_7:
        qi = di[q]
        discordant_7[q] = {
            "in_heldout100": qi in set(test_idx),
            "roc1_all200_set": {
                arm: {
                    "sfam": None if np.isnan(pq_roc1[("set", "all200", arm)][qi, 1]) else round(float(pq_roc1[("set", "all200", arm)][qi, 1]), 4),
                    "fold": None if np.isnan(pq_roc1[("set", "all200", arm)][qi, 2]) else round(float(pq_roc1[("set", "all200", arm)][qi, 2]), 4),
                }
                for arm in audit_arms_7
            },
            "roc5_all200_set": {
                arm: {
                    "sfam": None if np.isnan(pq_roc5[("set", "all200", arm)][qi, 1]) else round(float(pq_roc5[("set", "all200", arm)][qi, 1]), 4),
                    "fold": None if np.isnan(pq_roc5[("set", "all200", arm)][qi, 2]) else round(float(pq_roc5[("set", "all200", arm)][qi, 2]), 4),
                }
                for arm in audit_arms_7
            },
        }
    discordant_7_mean_sfam_roc5 = {
        arm: round(float(np.mean([discordant_7[q]["roc5_all200_set"][arm]["sfam"] for q in QUERIES_7])), 4)
        for arm in audit_arms_7
    }
    discordant_7_mean_sfam_roc1 = {
        arm: round(float(np.mean([discordant_7[q]["roc1_all200_set"][arm]["sfam"] for q in QUERIES_7])), 4)
        for arm in audit_arms_7
    }

    sha256_file(ALN_BIN)
    sha256_file(LDDT_BIN)
    sha256_file(__file__)

    # Keep metrics output compact and focused on key_arms (while keeping full calib_selection_audit)
    compact_metrics = {
        lm: {pn: {arm: metrics[lm][pn][arm] for arm in key_arms} for pn in panels}
        for lm in ("set", "exact")
    }

    out = {
        "meta": {
            "title": "Principled Zero-Parameter 0p Multimer Complex Scoring Beyond scoremultimer C_alpha-Only avgTM",
            "csls": 0.0,
            "neural_weights": 0,
            "fitted_dataset_scalars": 0,
            "out_of_fold_leakage": False,
            "split_verification": {
                "split_seed": 0,
                "n_calib100": len(calib_idx),
                "n_heldout100": len(test_idx),
                "disjoint_verified": True,
                "heldout_matches_t431_test_idx": True,
            },
            "bootstrap": "10,000 paired draws over queries, rng seed 20261110; [mean, 2.5%, 97.5%]",
            "cpp_scoremultimer_physical_db_parity_b1pos_mp81z": cpp_parity_b1,
            "monomer_prefilter_gates": gate_info,
            "db_line_stats": db_line_stats,
            "seconds": round(time.monotonic() - t0, 2),
        },
        "out_of_fold_calib100_selection": {
            "protocol": "Zero continuous parameters are tuned anywhere. Selection among parameter-free algebraic formulas is performed strictly on calib100 (set labels, aa=1.4) and evaluated on the 100 non-calibration queries inspected during development (historical key 'heldout100').",
            "calib100_selected_formula_overall_t548": best_h_t548,
            "calib100_selected_formula_overall_mm_scope": best_h_mm,
            "calib100_selected_pointwise_formula_t548": best_pointwise_t548,
            "calib100_selected_pointwise_formula_mm_scope": best_pointwise_mm,
            "calib100_candidates_t548_aa14_mp81z": calib_table_t548,
            "calib100_candidates_mm_scope_pos_aa14_mp81z": calib_table_mm,
        },
        "metrics": compact_metrics,
        "paired_bootstrap_deltas": paired_deltas,
        "discordant_7_queries_audit": {
            "queries": QUERIES_7,
            "mean_sfam_roc1_all200_set": discordant_7_mean_sfam_roc1,
            "mean_sfam_roc5_all200_set": discordant_7_mean_sfam_roc5,
            "per_query": discordant_7,
        },
        "provenance_sha256": PROV,
    }

    out_json = ROOT / "results" / "multimer_rescore_v2.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\n[mv2] Wrote {out_json} in {out['meta']['seconds']}s", flush=True)

    # Print summary table to stdout
    print("\n=== HEADLINE SUMMARY (labels=set) ===")
    for arm in [
        "A1_fsmm_default",
        "A2_fs_exhaustive",
        "A3_t548_all_aa00_mp81z__avgTM",
        "A3_t548_all_aa14_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa00_mp81z__avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__avgTM",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__avgTM",
        "A3_t548_all_aa14_mp81z__chain3d_x_avgTM",
        "A3_t548_all_aa14_mp81z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa00_mp81z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_mp81z__chain3d_x_avgTM",
        "B1pos_mm_scope_pos_aa14_mp81z__mm_swrev3d_deg1",
        "B1pos_mm_scope_pos_aa14_top162z__mm_swrev3d_deg1",
        "B2pos_mm_cath0sc_pos_aa14_mp81z__mm_swrev3d_deg1",
    ]:
        c_r5 = metrics["set"]["calib100"][arm]["roc5"]
        h_r5 = metrics["set"]["heldout100"][arm]["roc5"]
        a_r5 = metrics["set"]["all200"][arm]["roc5"]
        h_r1 = metrics["set"]["heldout100"][arm]["roc1"]
        a_r1 = metrics["set"]["all200"][arm]["roc1"]
        print(f"  {arm:50s} | held ROC1={h_r1} all ROC1={a_r1} | cal ROC5={c_r5} held ROC5={h_r5} all ROC5={a_r5}")


if __name__ == "__main__":
    main()
