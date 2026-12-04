#!/usr/bin/env python3
"""Equalized T365 200-complex head-to-head: 0p vs Stock LoLAlign vs Foldseek-Multimer.

Every method is scored on the same footing:
  * panels  : heldout100, gq_exact, gq_dom (T431 gallery-clean), all200
  * labels  : exact-multiplicity (t365_labels.py tuples) AND stoichiometry-agnostic set-equality
  * aggregation of chain-pair scores to a complex score: Hungarian, divided by
    min(nQ,nT) | 0.5*(nQ+nT) | max(nQ,nT)   (assignment is identical across the three)
  * 0p additionally gets a true complex-level rigid quaternary TM (qTM/tTM/avgTM/minTM) from
    sw_gotoh_t548aln_bdw --dump-aln residue alignments, for (H) the Hungarian-matched chains and
    (S) a single-frame chain re-assignment seeded from top chain pairs (quat_tm.consistent_assignment).
All 0p runs use csls = 0.0.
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
import multiprocessing as mp
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(_P("PANEL"))
Q2 = Path((_P("MPNN_DATA") + "/queue_v2"))
T365, T417, T431 = Q2 / "T365", Q2 / "T417", Q2 / "T431"
MM0P = ROOT / "multimer_0p"
WORK = ROOT / "multimer_3dcomplex" / "work" / "t365_equalized"
WORK.mkdir(parents=True, exist_ok=True)
BIN_ALN = ROOT / "bin" / "sw_gotoh_t548aln_bdw"
sys.path.insert(0, str(ROOT / "multimer_3dcomplex" / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(T365 / "scripts"))
sys.path.insert(0, _P("LIB"))
import quat_tm as QT  # noqa: E402
import t365_cplx_eval as E  # noqa: E402
import t365_mm_eval as M  # noqa: E402
import panel_common as P  # noqa: E402

NPROC = int(os.environ.get("EQ_NPROC", "24"))
LEVELS = ("fam", "sfam", "fold")
NORMS = ("min", "avg", "max")
ARMS = tuple(os.environ.get("EQ_ARMS", "vc_clean55_polymer_null,vc_clean55_unitless,vc_clean55").split(","))
AAS = (0.0, 1.4)
PROV = {}


def sha(p):
    p = Path(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    PROV[str(p)] = h.hexdigest()
    return PROV[str(p)]


def fin(S):
    S = np.where(np.isfinite(S), S, -1e9).astype(np.float64)
    np.fill_diagonal(S, -np.inf)
    return S


# ----------------------------------------------------------------------------- labels
def make_rel(labels, sids, mode):
    """-> (M-format rel with sid lists, E-format rel with index sets).
    mode 'exact' reproduces t365_mm_eval.rel_labels (sorted-tuple equality, multiplicity kept);
    mode 'set' uses set(lq[lvl]) == set(lt[lvl]) (stoichiometry-agnostic). Same exclusivity."""
    cl = labels["comp_label"]
    di = {s: i for i, s in enumerate(sids)}
    keyf = (lambda x: tuple(x)) if mode == "exact" else (lambda x: frozenset(x))
    Mrel, Erel = [], []
    for q in sids:
        lq = cl.get(q)
        pm = {k: [] for k in LEVELS}
        pe = {k: set() for k in LEVELS}
        fpm, fpe = [], set()
        if lq is None:
            Mrel.append((pm, fpm, False))
            Erel.append((pe, fpe, False))
            continue
        for t in sids:
            if t == q:
                continue
            lt = cl.get(t)
            if lt is None:
                fpm.append(t)
                fpe.add(di[t])
                continue
            sf = keyf(lt["fam"]) == keyf(lq["fam"])
            ss = keyf(lt["sfam"]) == keyf(lq["sfam"])
            sd = keyf(lt["fold"]) == keyf(lq["fold"])
            for cond, k in ((sf, "fam"), (ss and not sf, "sfam"), (sd and not ss, "fold")):
                if cond:
                    pm[k].append(t)
                    pe[k].add(di[t])
            if not sd:
                fpm.append(t)
                fpe.add(di[t])
        Mrel.append((pm, fpm, True))
        Erel.append((pe, fpe, True))
    return Mrel, Erel


# ----------------------------------------------------------------------------- Hungarian
def hungarian_all(chain, chain_idx, cx, sids):
    """-> {norm: C}, assignment {(i,j): [(a_chain_idx, b_chain_idx)...]} (a,b are chain indices)."""
    n = len(sids)
    out = {k: np.full((n, n), -np.inf) for k in NORMS}
    asg = {}
    qis = [[chain_idx[c] for c in cx[s]["chains"]] for s in sids]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sub = chain[np.ix_(qis[i], qis[j])].astype(np.float64)
            a, b = linear_sum_assignment(-sub)
            tot = sub[a, b].sum()
            r, c = sub.shape
            out["min"][i, j] = tot / min(r, c)
            out["avg"][i, j] = tot / (0.5 * (r + c))
            out["max"][i, j] = tot / max(r, c)
            asg[(i, j)] = [(qis[i][x], qis[j][y]) for x, y in zip(a, b)]
    return out, asg


def read_chain_tsv(path, chain_idx, ncol_score=2):
    n = len(chain_idx)
    mat = np.zeros((n, n))
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            mat[chain_idx[p[0]], chain_idx[p[1]]] = float(p[ncol_score])
    return mat


# ----------------------------------------------------------------------------- 0p quaternary
_G = {}


def _parse_pairs(s):
    return np.array(s.replace(":", ",").split(","), dtype=np.int32).reshape(-1, 2)


def _worker(ij):
    i, j = ij
    g = _G
    qc, tc = g["qis"][i], g["qis"][j]
    Lq = float(sum(g["clen"][c] for c in qc))
    Lt = float(sum(g["clen"][c] for c in tc))
    pairs, cs = {}, np.zeros((len(qc), len(tc)))
    for a, ca in enumerate(qc):
        for b, cb in enumerate(tc):
            s = g["aln"].get((ca, cb))
            cs[a, b] = g["chain"][ca, cb]
            if not s:
                continue
            ix = _parse_pairs(s)
            if len(ix) >= 3:
                pairs[(a, b)] = (g["xyz"][ca][ix[:, 0]], g["xyz"][cb][ix[:, 1]])
    # (H) Hungarian-matched chains
    hm = []
    for (ca, cb) in g["asg"][(i, j)]:
        a, b = qc.index(ca), tc.index(cb)
        if (a, b) in pairs:
            hm.append((a, b))
    if hm:
        Pq = np.concatenate([pairs[k][0] for k in hm])
        Qt = np.concatenate([pairs[k][1] for k in hm])
        qh, th, _, _ = QT.tm_search(Pq, Qt, Lq, Lt)
    else:
        qh = th = 0.0
    # (S) single-frame chain re-assignment
    qs, ts, _ = QT.consistent_assignment(pairs, len(qc), len(tc), Lq, Lt, cs)
    return i, j, qh, th, qs, ts


def run_aln_dump(arm, aa, pairs_tsv, feat, coords, tag):
    out_tsv = WORK / f"aln_{tag}.tsv"
    sc_tsv = WORK / f"score_{tag}.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 1e6 and sc_tsv.exists():
        return out_tsv, sc_tsv, 0.0
    t0 = time.monotonic()
    env = {**os.environ, "OMP_NUM_THREADS": "16"}
    with open(sc_tsv, "w") as fo:
        subprocess.run([str(BIN_ALN), str(coords), str(feat), str(pairs_tsv), "55", "--aa-weight", str(aa),
                        "--csls", "0.0", "--rev", "--comp-bias", "--rescore3d", "--dump-aln", str(out_tsv)],
                       stdout=fo, stderr=subprocess.DEVNULL, env=env, check=True)
    return out_tsv, sc_tsv, time.monotonic() - t0


def quaternary_0p(arm, aa, chain, chain_idx, cx, sids, asg, xyz, clen, coords, pairs_tsv):
    tag = f"swrev3d_{arm}_aa{int(round(aa * 10)):02d}"
    out_tsv, sc_tsv, t_dump = run_aln_dump(arm, aa, pairs_tsv, MM0P / f"feat_{arm}.bin", coords, tag)
    aln = {}
    with open(out_tsv) as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            aln[(chain_idx[p[0]], chain_idx[p[1]])] = p[13] if len(p) > 13 else ""
    # parity: dumped score column == cached swrev3d score
    cached = read_chain_tsv(MM0P / f"{tag}.tsv", chain_idx)
    dumped = read_chain_tsv(sc_tsv, chain_idx)
    parity = float(np.abs(cached - dumped).max())
    # geometric parity: Kabsch RMSD of the dumped pairs == binary's ca_rmsd column
    chk = []
    with open(out_tsv) as f:
        next(f)
        for k, line in enumerate(f):
            if k % 997:
                continue
            p = line.rstrip("\n").split("\t")
            ix = _parse_pairs(p[13]) if len(p) > 13 and p[13] else np.zeros((0, 2), np.int32)
            if len(ix) >= 3:
                A, B = xyz[chain_idx[p[0]]][ix[:, 0]], xyz[chain_idx[p[1]]][ix[:, 1]]
                R, t = QT.kabsch(A, B)
                chk.append(abs(float(np.sqrt(((A @ R.T + t - B) ** 2).sum(1).mean())) - float(p[12])))
    assert not chk or max(chk) < 1e-3, f"Kabsch RMSD mismatch vs C++ dump-aln (wrong index base?): max={max(chk)}"
    _G.clear()
    _G.update(qis=[[chain_idx[c] for c in cx[s]["chains"]] for s in sids], clen=clen, aln=aln,
              chain=chain, asg=asg, xyz=xyz)
    n = len(sids)
    jobs = [(i, j) for i in range(n) for j in range(n) if i != j]
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(NPROC) as pool:
        res = pool.map(_worker, jobs, chunksize=64)
    mats = {k: np.full((n, n), -np.inf) for k in ("H_qTM", "H_tTM", "S_qTM", "S_tTM")}
    for i, j, qh, th, qs, ts in res:
        mats["H_qTM"][i, j], mats["H_tTM"][i, j], mats["S_qTM"][i, j], mats["S_tTM"][i, j] = qh, th, qs, ts
    meta = dict(dump_seconds=t_dump, tm_seconds=time.monotonic() - t0,
                score_parity_max_abs_vs_cached_swrev3d=parity,
                ca_rmsd_check_max_abs=float(max(chk)) if chk else None, ca_rmsd_check_n=len(chk),
                aln_sha256=sha(out_tsv))
    out = {}
    for v in ("H", "S"):
        q, t = mats[f"{v}_qTM"], mats[f"{v}_tTM"]
        out[f"quat{v}_qTM"], out[f"quat{v}_tTM"] = q, t
        out[f"quat{v}_avgTM"] = 0.5 * (q + t)
        out[f"quat{v}_minTM"] = np.minimum(q, t)
    return out, meta


# ----------------------------------------------------------------------------- Foldseek / stock
def fsmm_minTM_rowwise(report, sids):
    di = {s: i for i, s in enumerate(sids)}
    n = len(sids)
    best = np.full((n, n), -np.inf)
    for line in open(report):
        p = line.rstrip("\n").split("\t")
        if len(p) < 14 or p[0] not in di or p[1] not in di:
            continue
        v = min(float(p[4]), float(p[5]))
        a, b = di[p[0]], di[p[1]]
        if v > best[a, b]:
            best[a, b] = v
    return best


def stock_chain_matrix(tsv, chain_idx):
    n = len(chain_idx)
    mat = np.full((n, n), -1e9)
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 12 or p[0] == p[1]:
                continue
            mat[chain_idx[p[0]], chain_idx[p[1]]] = float(p[10])
    return mat


# ----------------------------------------------------------------------------- metrics
def boot(pa, pb, draw):
    out = []
    for k in range(3):
        dlt = pa[:, k] - pb[:, k]
        ok = np.isfinite(dlt)
        m = np.where(ok, dlt, 0.0)
        bs = m[draw].sum(1) / np.maximum(ok[draw].sum(1), 1)
        out.append([round(float(dlt[ok].mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                    round(float(np.percentile(bs, 97.5)), 4)])
    return out


def main():
    t_start = time.monotonic()
    labels = json.loads((T365 / "cplx/labels.json").read_text())
    sha(T365 / "cplx/labels.json")
    sids = sorted(labels["complexes"])
    n = len(sids)
    cx = {c["sid"]: c for c in pickle.loads((T365 / "cplx/chains.pkl").read_bytes())["complexes"]}
    sha(T365 / "cplx/chains.pkl")
    coords_bin = MM0P / "coords_mm_0p.bin"
    names, xs, ys, zs, _, _ = P.T548.read_coords_full(coords_bin)
    chain_idx = {s: i for i, s in enumerate(names)}
    xyz = [np.stack([x, y, z], 1).astype(np.float64) for x, y, z in zip(xs, ys, zs)]
    clen = [len(x) for x in xyz]
    g = json.loads((T431 / "mm_gallery_clean.json").read_text())
    sha(T431 / "mm_gallery_clean.json")
    perm = np.random.default_rng(0).permutation(200)
    test_idx = sorted(perm[100:].tolist())
    assert test_idx == g["panel"]["test_idx"]
    drop = {"gq_exact": set(g["subsets"]["gq_exact"]["drop_gallery"]),
            "gq_dom": set(g["subsets"]["gq_dom"]["drop_gallery"])}
    rels = {m: {} for m in ("exact", "set")}
    panels = {}
    for pn in ("heldout100", "gq_exact", "gq_dom", "all200"):
        if pn == "all200":
            gal, q = list(range(200)), list(range(200))
        else:
            ds = drop.get(pn, set())
            gal = [i for i in range(200) if sids[i] not in ds]
            pos = {x: j for j, x in enumerate(gal)}
            q = sorted(pos[i] for i in test_idx if sids[i] not in ds)
        sub = [sids[i] for i in gal]
        panels[pn] = dict(gal=gal, sids=sub, q=q)
        for m in ("exact", "set"):
            rels[m][pn] = make_rel(labels, sub, m)
        if pn in drop:
            assert len(q) == g["subsets"][pn]["n_queries"] and len(gal) == g["subsets"][pn]["n_gallery"]

    # ---------------- complex score matrices
    mats, meta = {}, {}
    # Foldseek-Multimer (T365)
    for nm, f in (("qTM", "mm_qtm"), ("tTM", "mm_ttm"), ("avgTM", "mm_avgtm")):
        sha(T365 / f"results/{f}.npy")
        mats[f"fsmm_{nm}"] = np.load(T365 / f"results/{f}.npy")
    mats["fsmm_minTM"] = np.minimum(mats["fsmm_qTM"], mats["fsmm_tTM"])
    sha(T365 / "results/mm_at2_report")
    mats["fsmm_minTM_rowwise"] = fsmm_minTM_rowwise(T365 / "results/mm_at2_report", sids)
    meta["fsmm_minTM"] = "elementwise min of the two per-pair maxima (qTM max, tTM max) from mm_{qtm,ttm}.npy"
    meta["fsmm_minTM_rowwise"] = "max over assignments of min(qTM,tTM) from mm_at2_report"
    # Stock Foldseek-Multimer with LoLAlign alignments (T417)
    for md in (0, 1):
        rep = T417 / f"mm_at3e_md{md}_report"
        sha(rep)
        q, t, a, _ = M.load_matrix(rep, sids)
        mats[f"stockmm_qTM_md{md}"], mats[f"stockmm_tTM_md{md}"], mats[f"stockmm_avgTM_md{md}"] = q, t, a
        mats[f"stockmm_minTM_md{md}"] = np.minimum(q, t)
        tsv = T417 / f"chain_at3e_md{md}.tsv"
        sha(tsv)
        C, _ = hungarian_all(stock_chain_matrix(tsv, chain_idx), chain_idx, cx, sids)
        for k in NORMS:
            mats[f"stocklol_md{md}__{k}"] = C[k]
        ref = np.load(T417 / f"eval/chain_lolscore_md{md}_complex.npy")
        ok = np.isfinite(ref) & np.isfinite(C["min"])
        meta[f"stocklol_md{md}__min_parity_vs_T417"] = float(np.abs(ref[ok] - C["min"][ok]).max())
    # 0p
    pairs_tsv = MM0P / "pairs_all.tsv"
    quat_meta = {}
    for arm in ARMS:
        for mode in ("sw", "swrev3d"):
            for aa in AAS:
                tag = f"{mode}_{arm}_aa{int(round(aa * 10)):02d}"
                sha(MM0P / f"{tag}.tsv")
                chain = read_chain_tsv(MM0P / f"{tag}.tsv", chain_idx)
                C, asg = hungarian_all(chain, chain_idx, cx, sids)
                for k in NORMS:
                    mats[f"0p_{tag}__{k}"] = C[k]
                if mode == "swrev3d":
                    t0 = time.monotonic()
                    qm, qmeta = quaternary_0p(arm, aa, chain, chain_idx, cx, sids, asg, xyz, clen, coords_bin, pairs_tsv)
                    quat_meta[tag] = qmeta
                    for k, v in qm.items():
                        mats[f"0p_{tag}__{k}"] = v
                    print(f"[eq] {tag}: quaternary done {time.monotonic() - t0:.1f}s parity={qmeta['score_parity_max_abs_vs_cached_swrev3d']:.2e}"
                          f" rmsd_chk={qmeta['ca_rmsd_check_max_abs']}", flush=True)
    meta["0p_quaternary"] = quat_meta
    for f in ("feat_vc_clean55", "feat_vc_clean55_polymer_null", "feat_vc_clean55_unitless"):
        sha(MM0P / f"{f}.bin")
    sha(coords_bin), sha(BIN_ALN)

    # ---------------- label diagnostics
    diag = {}
    for pn, p in panels.items():
        relE, relS = rels["exact"][pn][1], rels["set"][pn][1]
        s2 = p["sids"]
        nch = np.array([cx[s]["n_chains"] for s in s2])
        d = {}
        for li, lv in enumerate(LEVELS):
            qs = p["q"]
            ne = [len(relE[r][0][lv]) for r in qs]
            ns = [len(relS[r][0][lv]) for r in qs]
            # pairs positive at ANY level under 'set' but FP under 'exact'
            gained = lost_stoich = 0
            for r in qs:
                fpE = relE[r][1]
                posS_any = set().union(*[relS[r][0][k] for k in LEVELS])
                posE_any = set().union(*[relE[r][0][k] for k in LEVELS])
                if lv == "fam":
                    g_ = posS_any - posE_any
                    gained += len(g_)
                    lost_stoich += sum(1 for t in g_ if nch[t] != nch[r])
            d[lv] = dict(eligible_queries_exact=sum(1 for x in ne if x), eligible_queries_set=sum(1 for x in ns if x),
                         mean_pos_exact=round(float(np.mean(ne)), 3), mean_pos_set=round(float(np.mean(ns)), 3))
            if lv == "fam":
                d["pairs_exact_FP_but_set_positive"] = gained
                d["of_which_different_chain_count"] = lost_stoich
        diag[pn] = d

    # ---------------- evaluate
    summary = {"meta": {"task": "equalized T365 200-complex head-to-head", "csls": 0.0,
                        "n_complexes": n, "norm_note": "0p/stock chain-sum / {min,avg,max}(nQ,nT); fsmm has no chain-sum",
                        "label_modes": {"exact": "t365_labels tuples (sorted list equality, multiplicity kept)",
                                        "set": "set(lq[lvl]) == set(lt[lvl]) (stoichiometry-agnostic)"},
                        "panels": {
                            pn: dict(
                                n_queries=len(p["q"]),
                                n_gallery=len(p["gal"]),
                                role=(
                                    "development-inspected 100-complex non-calibration subset "
                                    "(historical key 'heldout100'); not an unseen test set"
                                    if pn == "heldout100"
                                    else "full 200-complex T365 benchmark"
                                ),
                            )
                            for pn, p in panels.items()
                        },
                        "extra": meta, "provenance_sha256": PROV},
               "label_diagnostics": diag, "results": {}, "deltas_vs_fsmm_avgTM": {}}
    pq = {}
    t0 = time.monotonic()
    for lm in ("exact", "set"):
        summary["results"][lm] = {pn: {} for pn in panels}
        for pn, p in panels.items():
            relM_p, relE_p = rels[lm][pn]
            for k, Cm in mats.items():
                Sp = fin(Cm)[np.ix_(p["gal"], p["gal"])]
                m = M.metrics_for(Sp, p["sids"], relM_p)
                pq[(lm, pn, k)] = m["roc5"][p["q"]]
                e = E.metrics_for(Sp, p["sids"], relE_p, p["q"])
                summary["results"][lm][pn][k] = dict(
                    roc5=[round(float(np.nanmean(pq[(lm, pn, k)][:, l])), 4) for l in range(3)],
                    roc1=[round(float(e["roc1"][lv][0]), 4) for lv in LEVELS],
                    top1=[round(float(e["top1"][lv][0]), 4) for lv in LEVELS],
                    n_eligible=[int(e["roc5"][lv][1]) for lv in LEVELS])
        print(f"[eq] evaluated labels={lm} in {time.monotonic() - t0:.1f}s", flush=True)
    refs = ("fsmm_avgTM",)
    for lm in ("exact", "set"):
        summary["deltas_vs_fsmm_avgTM"][lm] = {}
        for pn, p in panels.items():
            dr = np.random.default_rng(20261110).integers(0, len(p["q"]), (10000, len(p["q"])))
            summary["deltas_vs_fsmm_avgTM"][lm][pn] = {
                r: {k: boot(pq[(lm, pn, k)], pq[(lm, pn, r)], dr) for k in mats if k.startswith("0p_") and k != r}
                for r in refs}
    summary["meta"]["seconds"] = round(time.monotonic() - t_start, 1)
    summary["meta"]["script_sha256"] = sha(__file__)
    out = ROOT / "results" / "multimer_t365_equalized_comparison.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"[eq] wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {summary['meta']['seconds']}s", flush=True)
    for lm in ("exact", "set"):
        print(f"\n===== labels={lm}  noncal100 (inspected during dev; historical key 'heldout100') / all200 ROC5 (fam,sfam,fold) =====")
        for k in mats:
            a = summary["results"][lm]["heldout100"][k]["roc5"]
            b = summary["results"][lm]["all200"][k]["roc5"]
            print(f"  {k:62s} {a}  {b}")


if __name__ == "__main__":
    main()
