#!/usr/bin/env python3
"""T365 part 2 eval: Foldseek-Multimer report -> complex score matrix -> metrics.

Report (14 cols): q_complex, t_complex, qchains, tchains, qTM, tTM, U(9), t(3),
qcov, tcov, qchaintms, tchaintms, interflddt, assignid.
Multiple assignment rows per (q,t): keep max qTM (and record mean of q,t TM).
Self pairs (q==t) are excluded from ranking (self-hit).

Labels from cplx/labels.json (chain->CATH fold tuples). Metrics mirror
i11_eval/perq_roc5: exclusive fam/sfam/fold levels, ROC5 to 5th FP,
plus ROC1, PR-AUC, Recall@P, Top-1. Panels: all 200 queries.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, _P("LIB"))
from i22_t352_common import emit, save_json  # noqa: E402

ROOT = Path((_P("MPNN_DATA") + '/queue_v2/T365'))
REPORT = ROOT / 'results' / 'mm_at2_report'
LABELS = ROOT / 'cplx' / 'labels.json'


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


def load_matrix(path, sids):
    di = {s: i for i, s in enumerate(sids)}
    n = len(sids)
    best_q = np.full((n, n), -np.inf, np.float64)   # max qTM per (q,t)
    best_t = np.full((n, n), -np.inf, np.float64)
    best_avg = np.full((n, n), -np.inf, np.float64)
    n_assign = np.zeros((n, n), np.int32)
    for line in open(path):
        p = line.rstrip('\n').split('\t')
        if len(p) < 14:
            continue
        q, t = p[0], p[1]
        if q not in di or t not in di:
            continue
        qi, ti = di[q], di[t]
        qt, tt = float(p[4]), float(p[5])
        avg = 0.5 * (qt + tt)
        n_assign[qi, ti] += 1
        if qt > best_q[qi, ti]:
            best_q[qi, ti] = qt
        if tt > best_t[qi, ti]:
            best_t[qi, ti] = tt
        if avg > best_avg[qi, ti]:
            best_avg[qi, ti] = avg
    return best_q, best_t, best_avg, n_assign


def rel_labels(labels, sids):
    """Return per-query dict of positive target-index sets per level + FP mask."""
    cl = labels['comp_label']
    out = []
    for q in sids:
        lq = cl.get(q)
        pos = {'fam': [], 'sfam': [], 'fold': []}
        fp = []
        if lq is None:
            out.append((pos, fp, False))
            continue
        for t in sids:
            if t == q:
                continue
            lt = cl.get(t)
            if lt is None:
                fp.append(t)
                continue
            same_fam = lt['fam'] == lq['fam']
            same_sf = lt['sfam'] == lq['sfam']
            same_fd = lt['fold'] == lq['fold']
            if same_fam:
                pos['fam'].append(t)
            if same_sf and not same_fam:
                pos['sfam'].append(t)
            if same_fd and not same_sf:
                pos['fold'].append(t)
            if not same_fd:
                fp.append(t)
        out.append((pos, fp, True))
    return out


def roc_k(S, qi, order_idx, pos_set, fp_set, k):
    """Partial AUC to kth FP / (k*npos); order_idx = target indices sorted desc."""
    npos = len(pos_set)
    if npos == 0:
        return np.nan
    pos_arr = np.array(sorted(pos_set))
    is_pos = np.isin(order_idx, pos_arr)
    is_fp = np.isin(order_idx, np.array(sorted(fp_set)))
    cs = np.cumsum(is_pos)
    fps = np.flatnonzero(is_fp)[:k]
    s = float(cs[fps].sum()) if len(fps) else 0.0
    if len(fps) < k:
        s += (k - len(fps)) * float(cs[-1])
    return s / (k * npos)


def metrics_for(S, sids, rel):
    n = len(sids)
    di = {s: i for i, s in enumerate(sids)}
    res = {m: np.full((n, 3), np.nan) for m in
           ('roc5', 'roc1', 'pr_auc', 'recall_at_p', 'top1')}
    for r, q in enumerate(sids):
        pos, fp, ok = rel[r]
        if not ok:
            continue
        qi = di[q]
        scores = S[r].copy()
        scores[qi] = -np.inf  # self exclusion
        eligible = np.isfinite(scores)
        pos_idx = {k: set(di[t] for t in pos[k]) for k in pos}
        fp_idx = set(di[t] for t in fp)
        o = np.flatnonzero(eligible)[np.argsort(-scores[eligible], kind='stable')]
        for k_i, lvl in enumerate(('fam', 'sfam', 'fold')):
            pset = pos_idx[lvl]          # set of target column indices
            npos = len(pset)
            if npos == 0:
                continue
            o_is_pos = np.array([i in pset for i in o])
            o_is_fp = np.array([i in fp_idx for i in o])
            # roc5 / roc1
            for k, key in ((5, 'roc5'), (1, 'roc1')):
                fps = np.flatnonzero(o_is_fp)[:k]
                cs = np.cumsum(o_is_pos)
                s = float(cs[fps].sum()) if len(fps) else 0.0
                if len(fps) < k:
                    s += (k - len(fps)) * float(cs[-1])
                res[key][r, k_i] = s / (k * npos)
            # AP
            relv = o_is_pos.astype(np.float64)
            ctp = np.cumsum(relv)
            prec = ctp / np.arange(1, len(relv) + 1)
            res['pr_auc'][r, k_i] = float((prec * relv).sum() / npos)
            # recall@P = R-precision
            res['recall_at_p'][r, k_i] = float(o_is_pos[:npos].sum() / npos)
            # top1
            res['top1'][r, k_i] = float(o_is_pos[0]) if len(o_is_pos) else np.nan
    return res


def main():
    import time
    lp = LABELS
    for _ in range(720):
        if lp.exists():
            break
        time.sleep(10)
    assert lp.exists(), 'labels.json missing'
    rp = REPORT
    for _ in range(720):
        if rp.exists():
            break
        time.sleep(10)
    assert rp.exists(), f'report missing {rp}'
    labels = json.loads(lp.read_text())
    sids = sorted(labels['complexes'])
    S_q, S_t, S_avg, n_assign = load_matrix(REPORT, sids)
    emit_s('MATRIX', dict(report=str(REPORT), n=len(sids),
                        finite_mean=float(np.isfinite(S_q).mean()),
                        self_qtm_mean=float(np.nanmean([S_q[i, i] for i in range(len(sids)) if np.isfinite(S_q[i, i])]))))
    rel = rel_labels(labels, sids)
    for name, S in (('qTM', S_q), ('tTM', S_t), ('avgTM', S_avg)):
        m = metrics_for(S, sids, rel)
        pent = {}
        for mk, M in m.items():
            pent[mk] = dict(mean=np.nanmean(M, 0).tolist(),
                            n_eligible=(~np.isnan(M)).sum(0).tolist())
            emit_s('RESULT', dict(method='foldseek_multimer', score=name,
                                metric=mk, mean=np.nanmean(M, 0).tolist(),
                                n_eligible=(~np.isnan(M)).sum(0).tolist()))
        save_json(ROOT / 'results' / f'mm_eval_{name}.json',
                  san(dict(score=name, metrics=pent)))
    # also save raw matrices for downstream conformal/SE3 work
    np.save(ROOT / 'results' / 'mm_qtm.npy', S_q)
    np.save(ROOT / 'results' / 'mm_ttm.npy', S_t)
    np.save(ROOT / 'results' / 'mm_avgtm.npy', S_avg)
    np.save(ROOT / 'results' / 'mm_nassign.npy', n_assign)
    # matched test-split eval: identical split + metric code as t365_cplx_eval
    # (rng seed 0, calib_frac 0.5 -> test_idx = perm[100:]) for head-to-head.
    try:
        sys.path.insert(0, str(ROOT / 'scripts'))
        import t365_cplx_eval as CE
        pos = CE.pos_sets(labels, sids)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(sids))
        test_idx = sorted(perm[100:].tolist())
        for name, S in (('qTM', S_q), ('tTM', S_t), ('avgTM', S_avg)):
            met = CE.metrics_for(np.where(np.isfinite(S), S, -1e9), sids, pos,
                                 test_idx)
            emit_s('RESULT', dict(method='foldseek_multimer', score=name,
                                  split='test_matched',
                                  roc5_fam=met['roc5']['fam'][0],
                                  roc5_sfam=met['roc5']['sfam'][0],
                                  roc5_fold=met['roc5']['fold'][0],
                                  n_fam=met['roc5']['fam'][1],
                                  n_sfam=met['roc5']['sfam'][1],
                                  n_fold=met['roc5']['fold'][1]))
    except Exception as e:
        emit_s('TEST_SPLIT_SKIP', dict(error=str(e)[:300]))
    emit_s('MM_EVAL_DONE', dict(sids=len(sids)))


if __name__ == '__main__':
    main()
