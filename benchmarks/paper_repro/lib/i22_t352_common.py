#!/usr/bin/env python3
"""CATH 4.2 S40 sealed metadata, panel splits, and ROC5 / CRC helpers for paper_repro."""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(_P("MPNN_DATA"))
I11 = DATA / 'i11'
T351 = DATA / 'queue_v2/T351'
OUT = DATA / 'queue_v2/T352'


def emit(tag, value):
    print(tag, json.dumps(value, allow_nan=False, sort_keys=True), flush=True)


def sha(p, _bufsize=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(_bufsize), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def read_ids(name):
    return (T351 / 'ids' / name).read_text().split()


class Cath:
    """Benchmark ids, labels and panels, all in sealed manifest order."""
    def __init__(self):
        self.ids = read_ids('db30744.txt')
        self.di = {d: i for i, d in enumerate(self.ids)}
        rows = [l.split('\t') for l in
                (I11 / 'cath42_s40_manifest.tsv').read_text().splitlines()[1:]]
        assert [r[0] for r in rows] == self.ids
        self.labels = np.asarray([[r[3], r[2], r[1]] for r in rows])  # fam, sfam, fold
        self.q1000 = read_ids('q1000.txt')
        self.seqnovel = read_ids('seqnovel155.txt')
        self.calib = read_ids('calib750.txt')
        self.split_A = read_ids('calib_splitA.txt')
        self.split_B = read_ids('calib_splitB.txt')
        assert sorted(self.split_A + self.split_B) == sorted(self.calib)
        self.clean = set(read_ids('gallery_chainclean.txt'))
        self.chain_overlap = set(read_ids('chain_overlap6513.txt'))
        assert not (self.clean & self.chain_overlap)
        assert len(self.clean) + len(self.chain_overlap) == len(self.ids)
        self.queries = self.q1000 + self.split_A + self.split_B  # 1750, Q_ALL
        assert len(set(self.queries)) == 1750
        enc = lambda k: np.array([u.setdefault(x, len(u)) for u in [{}] for x in self.labels[:, k]])
        self.fam_arr, self.sfam_arr, self.fold_arr = enc(0), enc(1), enc(2)
        self.N = len(self.ids)

    def gallery_mask(self, arm):
        """Columns that score as gallery targets for one arm."""
        if arm == 'primary':
            return np.ones(self.N, bool)
        return np.array([d in self.clean for d in self.ids])


def metadata(cath):
    return dict(domains=cath.ids, labels=cath.labels.tolist(), q250=cath.q1000,
                split_A=cath.split_A, split_B=cath.split_B, queries=cath.queries)


def perq_roc5(scores_rows, q_list, cath, gal):
    """(n_q,3) per-query ROC5, NaN where a level has no TP in the gallery columns."""
    out = np.full((len(q_list), 3), np.nan)
    ar = np.arange(cath.N)
    for r, q in enumerate(q_list):
        qi = cath.di[q]
        s = scores_rows[r].astype(np.float64).copy()
        ok = gal.copy()
        ok[qi] = False
        o = ar[ok][np.argsort(-s[ok], kind='stable')]
        qf, qs, qd = cath.fam_arr[qi], cath.sfam_arr[qi], cath.fold_arr[qi]
        is_f = cath.fam_arr[o] == qf
        is_s = (cath.sfam_arr[o] == qs) & ~is_f
        is_d = (cath.fold_arr[o] == qd) & (cath.sfam_arr[o] != qs)
        fp = np.where(cath.fold_arr[o] != qd)[0][:5]
        n_f = int(is_f.sum()); n_s = int(is_s.sum()); n_d = int(is_d.sum())
        for k, (n_tot, m) in enumerate(((n_f, is_f), (n_s, is_s), (n_d, is_d))):
            if n_tot <= 0:
                continue
            cs = np.cumsum(m)
            s_tp = float(cs[fp].sum()) + (5 - len(fp)) * float(cs[-1])
            out[r, k] = s_tp / (5.0 * n_tot)
    return out


def hits_for(q_list, cath, gal):
    """Exclusive hit index lists per level inside the arm gallery (no self)."""
    ar = np.arange(cath.N)
    gi = ar[gal]
    fam, sfam, fold = cath.fam_arr, cath.sfam_arr, cath.fold_arr
    hits = {'Family': [], 'Superfamily': [], 'Fold': []}
    for q in q_list:
        qi = cath.di[q]
        ns = gi != qi
        hits['Family'].append(gi[ns & (fam[gi] == fam[qi])])
        hits['Superfamily'].append(gi[ns & (sfam[gi] == sfam[qi]) & (fam[gi] != fam[qi])])
        hits['Fold'].append(gi[ns & (fold[gi] == fold[qi]) & (sfam[gi] != sfam[qi])])
    return hits


def losses_at_grid(S_mat, hits_dict, level, lam_grid):
    loss_rows, valid = [], []
    for r in range(len(S_mat)):
        if level in ('Family', 'Superfamily', 'Fold'):
            t = hits_dict[level][r]
            if len(t) == 0:
                continue
            valid.append(r)
            loss_rows.append((S_mat[r, t][:, None] < lam_grid[None, :]).mean(axis=0))
        else:
            w_sum, acc = 0.0, np.zeros(len(lam_grid))
            for lv, w in [('Family', 0.50), ('Superfamily', 0.35), ('Fold', 0.15)]:
                t = hits_dict[lv][r]
                if len(t) > 0:
                    acc += w * (S_mat[r, t][:, None] < lam_grid[None, :]).mean(axis=0)
                    w_sum += w
            if w_sum > 0:
                valid.append(r)
                loss_rows.append(acc / w_sum)
    return np.vstack(loss_rows), valid


def crc(L):
    n = len(L)
    return (n / (n + 1.0)) * L.mean(axis=0) + 1.0 / (n + 1.0)


def calib(L, grid, a):
    feas = np.where(crc(L) <= a)[0]
    if len(feas) == 0:
        return None
    i = int(feas[-1])
    assert 0 < i < len(grid) - 1, f'grid boundary {i}'
    return float(grid[i])


def zscores(rows, gal):
    """Per-query z-score over the arm gallery columns; self set to -inf."""
    Z = np.full(rows.shape, -np.inf, np.float32)
    valid = gal[None, :] & (rows > -1e6)
    vals = np.where(valid, rows, np.nan)
    mu = np.nanmean(vals, axis=1, keepdims=True)
    sd = np.nanstd(vals, axis=1, keepdims=True) + 1e-6
    Z = np.where(valid, (rows - mu) / sd, -np.inf).astype(np.float32)
    return Z
