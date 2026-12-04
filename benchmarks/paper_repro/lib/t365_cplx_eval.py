#!/usr/bin/env python3
"""T365 part 2 eval: our 0-3Di complex pipeline -> conformal C1 + metrics.

Inputs: results/complex_scores_{size}_s{seed}.npy (200x200, -inf self/unmatched)
 averaged over seeds per size. Labels from cplx/labels.json.

Conformal C1(Q) mirroring T352: per-query z-score of complex scores over the
gallery (self excluded), global lambda on z calibrated on a calib split so the
hierarchically-weighted FNR (fam .5 / sfam .35 / fold .15, alpha_1=0.10) is
controlled; Emp FNR then measured on the held-out test split.

Metrics: ROC5/ROC1/PR-AUC/Recall@P/Top-1 per level on test queries (same
exclusive-tuple convention as t365_mm_eval).

Usage: t365_cplx_eval.py --size 4k|38k [--calib-frac 0.5] [--seed 0]
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, _P("LIB"))
from i22_t352_common import emit, save_json  # noqa: E402

ROOT = Path((_P("MPNN_DATA") + '/queue_v2/T365'))
RES = ROOT / 'results'


def san(o):
    if isinstance(o, dict):
        return {k: san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [san(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def emit_s(tag, value):
    emit(tag, san(value))

W = {'fam': 0.50, 'sfam': 0.35, 'fold': 0.15}
ALPHA1 = 0.10


def zscores(S, sids):
    """Per-query z over gallery columns; self -> -inf."""
    n = len(sids)
    Z = np.full((n, n), -np.inf, np.float32)
    for r in range(n):
        row = S[r].astype(np.float64).copy()
        row[r] = -np.inf
        ok = np.isfinite(row) & (row > -1e8)
        if ok.sum() < 2:
            continue
        mu, sd = row[ok].mean(), row[ok].std() + 1e-6
        Z[r, ok] = (row[ok] - mu) / sd
    return Z


def pos_sets(labels, sids):
    """per query: dict level -> set of target indices (positives), fp set."""
    cl = labels['comp_label']
    di = {s: i for i, s in enumerate(sids)}
    out = []
    for q in sids:
        lq = cl.get(q)
        pos = {'fam': set(), 'sfam': set(), 'fold': set()}
        fp = set()
        if lq is None:
            out.append((pos, fp, False))
            continue
        for t in sids:
            if t == q:
                continue
            lt = cl.get(t)
            if lt is None:
                fp.add(di[t]); continue
            sf = lt['fam'] == lq['fam']; ss = lt['sfam'] == lq['sfam']
            sd_ = lt['fold'] == lq['fold']
            if sf: pos['fam'].add(di[t])
            if ss and not sf: pos['sfam'].add(di[t])
            if sd_ and not ss: pos['fold'].add(di[t])
            if not sd_: fp.add(di[t])
        out.append((pos, fp, True))
    return out


def fnr_at_lambda(Zrow, pos, lam):
    """Hierarchically-weighted FNR for one query at z-threshold lam.

    FNR = sum_l w_l * (#positives_l with z<lam)/(#positives_l) / sum w_l(used).
    A level with 0 positives contributes 0 weight (same convention as T352
    losses_at_grid: w_sum normalization).
    """
    num = den = 0.0
    for lvl, w in W.items():
        p = pos[lvl]
        if len(p) == 0:
            continue
        missed = sum(1 for t in p if not np.isfinite(Zrow[t]) or Zrow[t] < lam)
        num += w * missed / len(p)
        den += w
    return num / den if den > 0 else np.nan


def calibrate(Z, calib_idx, pos, grid):
    """Pick largest lambda with crc-adjusted FNR <= alpha on calib queries."""
    L = []
    for r in calib_idx:
        p, fp, ok = pos[r]
        if not ok:
            continue
        L.append([fnr_at_lambda(Z[r], p, lam) for lam in grid])
    L = np.array(L)
    n = len(L)
    if n == 0:
        return None
    crc = (n / (n + 1.0)) * L.mean(axis=0) + 1.0 / (n + 1.0)
    feas = np.where(crc <= ALPHA1)[0]
    if len(feas) == 0:
        return None
    return float(grid[feas[-1]])


def metrics_for(S, sids, rel, q_idx):
    n = len(sids)
    res = {m: {k: [] for k in ('fam', 'sfam', 'fold')} for m in
           ('roc5', 'roc1', 'pr_auc', 'recall_at_p', 'top1')}
    for r in q_idx:
        pos, fp, ok = rel[r]
        if not ok:
            continue
        scores = S[r].astype(np.float64).copy()
        scores[r] = -np.inf
        okk = np.isfinite(scores)
        o = np.flatnonzero(okk)[np.argsort(-scores[okk], kind='stable')]
        for k_i, lvl in enumerate(('fam', 'sfam', 'fold')):
            pset = pos[lvl]
            npos = len(pset)
            if npos == 0:
                for m in res:
                    res[m][lvl].append(np.nan)
                continue
            o_is_pos = np.array([i in pset for i in o])
            o_is_fp = np.array([i in fp for i in o])
            for k, key in ((5, 'roc5'), (1, 'roc1')):
                fps = np.flatnonzero(o_is_fp)[:k]
                cs = np.cumsum(o_is_pos)
                s = float(cs[fps].sum()) if len(fps) else 0.0
                if len(fps) < k:
                    s += (k - len(fps)) * float(cs[-1])
                res[key][lvl].append(s / (k * npos))
            relv = o_is_pos.astype(np.float64)
            ctp = np.cumsum(relv)
            prec = ctp / np.arange(1, len(relv) + 1)
            res['pr_auc'][lvl].append(float((prec * relv).sum() / npos))
            res['recall_at_p'][lvl].append(float(o_is_pos[:npos].sum() / npos))
            res['top1'][lvl].append(float(o_is_pos[0]) if len(o_is_pos) else np.nan)
    return {m: {lvl: (float(np.nanmean(v)) if v else np.nan,
                     int((~np.isnan(np.array(v))).sum()))
                for lvl, v in lv.items()} for m, lv in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', required=True, choices=['4k', '38k'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--calib-frac', type=float, default=0.5)
    ap.add_argument('--split-seed', type=int, default=0)
    args = ap.parse_args()
    lp = ROOT / 'cplx' / 'labels.json'
    for _ in range(720):
        if lp.exists():
            break
        import time; time.sleep(10)
    assert lp.exists(), 'labels.json missing'
    labels = json.loads(lp.read_text())
    sids = sorted(labels['complexes'])  # score matrices are in sorted order
    n = len(sids)
    # average complex score matrices over seeds
    mats = []
    for seed in args.seeds:
        p = RES / f'complex_scores_{args.size}_s{seed}.npy'
        for _ in range(720):
            if p.exists():
                break
            import time; time.sleep(10)
        if p.exists():
            mats.append(np.load(p).astype(np.float64))
    assert mats, f'no complex_scores for {args.size}'
    # -inf (self / no assignment) -> nan; average over seeds with >=1 finite score
    stack = np.stack([np.where(np.isfinite(m), m, np.nan) for m in mats])
    with np.errstate(all='ignore'):
        Cmin = np.nanmean(stack, axis=0)
    Cmin = np.where(np.isnan(Cmin), -1e9, Cmin)
    # NOTE: coop/se3 rerank variants are evaluated by t365_cplx_rerank_eval.py
    # once coop_complex_*/se3_complex_* exist; this script scores Stage-1 only.
    Z = zscores(Cmin, sids)
    rel = pos_sets(labels, sids)
    # calib/test split (stratified by nothing; random but seeded)
    rng = np.random.default_rng(args.split_seed)
    perm = rng.permutation(n)
    ncal = int(round(n * args.calib_frac))
    calib_idx = sorted(perm[:ncal].tolist())
    test_idx = sorted(perm[ncal:].tolist())
    grid = np.linspace(-3.0, 8.0, 221)
    lam = calibrate(Z, calib_idx, rel, grid)
    emit_s('CALIBRATED', dict(size=args.size, lam=(None if lam is None else float(lam)),
                            n_calib=len(calib_idx), n_test=len(test_idx),
                            alpha1=ALPHA1))
    # Emp FNR on test at lambda (and at best-achievable for reference)
    test_fnr = []
    test_sizes = []
    for r in test_idx:
        pos, fp, ok = rel[r]
        if not ok or lam is None:
            continue
        test_fnr.append(fnr_at_lambda(Z[r], pos, lam))
        test_sizes.append(int((Z[r] >= lam).sum()))
    emp_fnr = float(np.mean(test_fnr)) if test_fnr else np.nan
    emit_s('EMP_FNR', dict(size=args.size, lam=lam, emp_fnr=emp_fnr,
                         n_test=len(test_fnr),
                         mean_set_size=float(np.mean(test_sizes)) if test_sizes else np.nan,
                         target=ALPHA1, pass_=bool(emp_fnr <= ALPHA1)))
    # metrics on test queries only
    met = metrics_for(np.where(np.isnan(Cmin), -1e9, Cmin), sids, rel, test_idx)
    for mk, lv in met.items():
        emit_s('RESULT', dict(method=f'03di_{args.size}', split='test',
                            metric=mk,
                            fam=lv['fam'][0], sfam=lv['sfam'][0], fold=lv['fold'][0],
                            n_fam=lv['fam'][1], n_sfam=lv['sfam'][1], n_fold=lv['fold'][1]))
    out = dict(size=args.size, seeds=args.seeds, lambda_=lam, emp_fnr=emp_fnr,
               n_test=len(test_fnr), mean_set_size=(float(np.mean(test_sizes))
               if test_sizes else None), metrics=met,
               calib_idx=calib_idx, test_idx=test_idx)
    save_json(RES / f'cplx_eval_{args.size}.json', san(out))
    emit_s('EVAL_DONE', dict(size=args.size, seconds=0))


if __name__ == '__main__':
    main()
