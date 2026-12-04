#!/usr/bin/env python3
"""T547 shared pieces: fold-clean vc77 biophysical ablations + new invariants.

Mother representation (per record, 0 trained weights, no 3Di columns):
  base20_{i,a} = [p_std (10, feat_z cols 10:20, same as vc77), sep_z (|j-i|/L,
                 T470 fold-clean scaler), x_std (9 new raw invariants z-scored
                 by weighted-average stats fitted on valid rows of the same
                 fold-disjoint train_ids as T470)]
  lin20  = [stored_z (10, features20 sentinel convention), sum_a w_a base20[:,10:]]
  quad210= sum_a w_a vech20(base20_a)          (K=4 pre-averaged 2nd moment)
  lift230= [lin20, quad210]                    (raw, unscaled; per-dim train mu/sd
                                              fitted separately on all rows)

vc77 is the exact column subset lin{0..10} + quad{pairs within 0..10}; vc65 is
lin{0..9} + quad{pairs within 0..9}; every ablation/extension is likewise a pure
column subset so the T470 pools are byte-reproduced (parity-asserted in prep).

New per-partner invariants (all geometric, 0 fitted parameters):
  x[0] chir1   = (u1 x u3) . u5               signed helix/strand packing torque
  x[1] chir2   = unit(u1 x u2) . u5           signed CA-frame hemisphere
  x[2] u2.u5   outgoing-step contact cosine (symmetry repair)
  x[3] u4.u5   partner outgoing-step contact cosine
  x[4] u2.u4   self outgoing x partner outgoing cosine
  x[5] hb_ij   Kabsch-Sander E_HB(donor i -> acceptor j), clipped [-4.5,1.0]
  x[6] hb_ji   Kabsch-Sander E_HB(donor j -> acceptor i), clipped [-4.5,1.0]
  x[7] sepsign = sep / L                      signed fractional separation
  x[8] sepclose4 = sign(sep) * 1_{|sep|<=4}

H reconstruction (DSSP): H_i = N_i - 1.0 * unit(unit(O_{i-1} - N_i) +
unit(C_{i-1} - N_i)); donor invalid at segment starts -> E = 0.  Distances are
floored at 1.0 A and E = 27.888 * (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN) is hard-
clamped to [-4.5, 1.0] kcal/mol ("clamped smooth").

Variants (name -> dim):
  parity:      v77 77 (= vc77), v65 65 (= vc65)
  quadratic:   vlin11 11, vdiag22 22, vx66 66, vgg39 39, vgs35 35
  drop p0:     vnop0 65
  seps:        vnop8 65, vnop9 65, vnop89 54, vnop810 54, vsep2 65, vnosep 44
  geom LOGO:   vnop1 65, vnop23 54, vnop45 54, vnop6 65, vnop7 65
  additions:   vchir 104, vsym 119, vhb 104
  node concat: n33<name> / n43<name> = [n33_or_n43, z-scored variant lift]
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import json
import os
import pickle
from pathlib import Path

import numpy as np

import t470_common as C

T425 = C.T425
Q2 = C.Q2
OUT = Q2 / 'T547'
T470 = Q2 / 'T470'

NB = 20
IU20 = np.triu_indices(NB)
NQ = NB * (NB + 1) // 2                     # 210
NL = NB                                     # linear block width = 20
PAIRS = [(r, c) for r in range(NB) for c in range(r, NB)]
PAIR2COL = {p: i for i, p in enumerate(PAIRS)}
NEW_NAMES = ['chir1', 'chir2', 'u2u5', 'u4u5', 'u2u4',
             'hb_ij', 'hb_ji', 'sepsign', 'sepclose4']
NNEW = len(NEW_NAMES)                        # 9

SEP10, SEP9, SEP8 = 9, 8, 10
B_GEOM7 = list(range(7))                    # p[0..6] orientations (no distance)
B_GEOM8 = list(range(8))                    # p[0..7] all local geometry
B_ALL11 = list(range(11))                   # vc77 base
B_NOSEP = B_GEOM8                           # 0..7 (no sequence index)


def _pairs(sub):
    return [PAIR2COL[(r, c)] for r in sub for c in sub if c >= r]


def _diag(sub):
    return [PAIR2COL[(r, r)] for r in sub]


def _cross(a_sub, b_sub):
    return [PAIR2COL[(min(r, c), max(r, c))] for r in a_sub for c in b_sub]


def _off(sub):
    return [PAIR2COL[(r, c)] for r in sub for c in sub if c > r]


VARIANTS = {
    # ---- parity / baselines -------------------------------------------------
    'v77':      dict(lin=B_ALL11, quad=_pairs(B_ALL11)),
    'v65':      dict(lin=list(range(10)), quad=_pairs(list(range(10)))),
    # ---- 1. quadratic structure --------------------------------------------
    'vlin11':   dict(lin=B_ALL11, quad=[]),
    'vdiag22':  dict(lin=B_ALL11, quad=_diag(B_ALL11)),
    'vx66':     dict(lin=B_ALL11, quad=_off(B_ALL11)),
    'vgg39':    dict(lin=B_ALL11, quad=_pairs(B_GEOM7)),
    'vgs35':    dict(lin=B_ALL11, quad=_cross(B_GEOM8, [8, 9, 10])),
    # ---- 2. self-bend p[0] --------------------------------------------------
    'vnop0':    dict(lin=list(range(1, 11)), quad=_pairs(list(range(1, 11)))),
    # ---- 3. sequence-separation encodings -----------------------------------
    'vnop8':    dict(lin=B_GEOM8 + [9, 10], quad=_pairs(B_GEOM8 + [9, 10])),
    'vnop9':    dict(lin=list(range(9)) + [10], quad=_pairs(list(range(9)) + [10])),
    'vnop89':   dict(lin=B_GEOM8 + [10], quad=_pairs(B_GEOM8 + [10])),
    'vnop810':  dict(lin=list(range(9)), quad=_pairs(list(range(9)))),
    'vsep2':    dict(lin=B_GEOM8 + [18, 19], quad=_pairs(B_GEOM8 + [18, 19])),
    'vnosep':   dict(lin=B_NOSEP, quad=_pairs(B_NOSEP)),
    # ---- 4. geometric leave-one-group-out ------------------------------------
    'vnop1':    dict(lin=[0] + list(range(2, 11)), quad=_pairs([0] + list(range(2, 11)))),
    'vnop23':   dict(lin=[0, 1] + list(range(4, 11)), quad=_pairs([0, 1] + list(range(4, 11)))),
    'vnop45':   dict(lin=list(range(4)) + list(range(6, 11)), quad=_pairs(list(range(4)) + list(range(6, 11)))),
    'vnop6':    dict(lin=list(range(6)) + list(range(7, 11)), quad=_pairs(list(range(6)) + list(range(7, 11)))),
    'vnop7':    dict(lin=B_GEOM7 + [8, 9, 10], quad=_pairs(B_GEOM7 + [8, 9, 10])),
    # ---- 5. principled additions ---------------------------------------------
    'vchir':    dict(lin=B_ALL11 + [11, 12], quad=_pairs(B_ALL11 + [11, 12])),
    'vsym':     dict(lin=B_ALL11 + [13, 14, 15], quad=_pairs(B_ALL11 + [13, 14, 15])),
    'vhb':      dict(lin=B_ALL11 + [16, 17], quad=_pairs(B_ALL11 + [16, 17])),
    # ---- 6. combined best clean lift: vnop23 pruned base + chir + sym ---------
    'vcbio':    dict(lin=[0, 1] + list(range(4, 11)) + [11, 12, 13, 14, 15],
                     quad=_pairs([0, 1] + list(range(4, 11)) + [11, 12, 13, 14, 15])),
}
# node-concat wraps: n33 / n43 of every pure variant
for _v in list(VARIANTS):
    VARIANTS['n33' + _v] = dict(concat='n33', **VARIANTS[_v])
for _v in ('vnop0', 'vchir', 'vsym', 'vhb', 'vcbio'):
    VARIANTS['n43' + _v] = dict(concat='n43', **VARIANTS[_v])

PURE_ARMS = [v for v in VARIANTS if 'concat' not in VARIANTS[v]]
N33_ARMS = [v for v in VARIANTS if VARIANTS[v].get('concat') == 'n33']
N43_ARMS = [v for v in VARIANTS if VARIANTS[v].get('concat') == 'n43']
ARMS = list(VARIANTS)
DIM = {a: (33 if VARIANTS[a].get('concat') == 'n33' else
           43 if VARIANTS[a].get('concat') == 'n43' else 0) +
          len(VARIANTS[a]['lin']) + len(VARIANTS[a]['quad']) for a in ARMS}


def _blocks(arm):
    """t466 BLOCKS entry: (name, start, end, quota) summing to <= 32."""
    spec = VARIANTS[arm]
    nlin, nq, D = len(spec['lin']), len(spec['quad']), DIM[arm]
    out, off = [], 0
    if spec.get('concat'):
        nn = 33 if spec['concat'] == 'n33' else 43
        out.append((spec['concat'], 0, nn, 11)); off = nn
    lq = min(nlin, 11 if spec.get('concat') else nlin if not nq else 11)
    used = sum(b[3] for b in out)
    if nq:
        out += [('linear', off, off + nlin, lq), ('quadratic', off + nlin, D, max(32 - used - lq, 0))]
    else:
        out.append(('linear', off, off + nlin, max(32 - used, 0)))
    return out


BLOCKS = {a: _blocks(a) for a in ARMS}


def emit(tag, value):
    C.emit(tag, value)


# ---------------------------------------------------------------------------
# new per-partner invariants
# ---------------------------------------------------------------------------
def new_partner_feats(atoms, seg, part):
    """(L,K,9) raw new per-partner invariant columns (all finite)."""
    bb = np.asarray(atoms[:, :3], np.float64)
    ca, n_, c_ = bb[:, 1], bb[:, 0], bb[:, 2]
    O = np.asarray(atoms[:, 5], np.float64)
    L = len(bb)
    u = T425._unit
    idx = np.arange(L)
    prev = np.maximum(idx - 1, 0)
    nxt = np.minimum(idx + 1, L - 1)
    safej = np.minimum(np.clip(part['j'], 1, max(L - 2, 1)), max(L - 1, 0))
    u1 = u(ca - ca[prev])
    u2 = u(ca[nxt] - ca)
    u3 = u1[safej]
    u4 = u2[safej]
    u5 = u(ca[safej] - ca[:, None])
    d = lambda a, b: (a * b).sum(-1)
    chir1 = d(np.cross(np.broadcast_to(u1[:, None, :], u3.shape), u3), u5)
    chir2 = d(u(np.cross(u1, u2))[:, None, :], u5)
    s_u2u5 = d(np.broadcast_to(u2[:, None, :], u5.shape), u5)
    s_u4u5 = d(u4, u5)
    s_u2u4 = d(np.broadcast_to(u2[:, None, :], u4.shape), u4)
    # DSSP amide-H reconstruction from previous same-segment carbonyl
    same_prev = np.zeros(L, bool)
    same_prev[1:] = seg[1:] == seg[:-1]
    bis = u(O[prev] - n_) + u(c_[prev] - n_)
    bn = np.linalg.norm(bis, axis=-1, keepdims=True)
    H = n_ - np.where(bn > 1e-8, bis / np.maximum(bn, 1e-30), 0.0)
    donor_ok = same_prev & (bn[:, 0] > 1e-8)

    def dist(a, b):
        return np.maximum(np.linalg.norm(a - b, axis=-1), 1.0)

    def e_hb(don_n, don_h, acc_c, acc_o, ok):
        E = 27.888 * (1.0 / dist(don_n, acc_o)
                      + 1.0 / dist(don_h, acc_c)
                      - 1.0 / dist(don_h, acc_o)
                      - 1.0 / dist(don_n, acc_c))
        return np.where(ok, np.clip(E, -4.5, 1.0), 0.0)

    # donor i -> acceptor j_a (acc indexed by partner)
    hb_ij = e_hb(np.broadcast_to(n_[:, None, :], u3.shape),
                 np.broadcast_to(H[:, None, :], u3.shape),
                 c_[safej], O[safej], donor_ok[:, None])
    # donor j_a -> acceptor i (acc indexed by self)
    hb_ji = e_hb(n_[safej], H[safej],
                 np.broadcast_to(c_[:, None, :], u3.shape),
                 np.broadcast_to(O[:, None, :], u3.shape), donor_ok[safej])
    sep = part['sep'].astype(np.float64)
    sepsign = sep / max(L, 1)
    sepclose4 = np.sign(sep) * (np.abs(sep) <= 4)
    return np.stack([chir1, chir2, s_u2u5, s_u4u5, s_u2u4,
                     hb_ij, hb_ji, sepsign, sepclose4], axis=-1)


# ---------------------------------------------------------------------------
# mother lift
# ---------------------------------------------------------------------------
def mother_block(r, st):
    """dict lift (L,230) float64 + n43 (L,43) f32 for one record."""
    fz_mu, fz_sd = st['fz_mu'], st['fz_sd']
    T425._FZ['mu'], T425._FZ['sd'] = fz_mu[10:20], fz_sd[10:20]
    nd = C.node_new(r['node'], fz_mu, fz_sd)
    stored_z = nd[:, T425.F10]
    part = T425.vc_partners(r['atoms'], r['segments'])
    p_std = T425.std_partners(part)
    sep_z = (T425.sep_values(part) - st['sep_mu']) / st['sep_sd']
    x_std = (new_partner_feats(r['atoms'], r['segments'], part) - st['x_mu']) / st['x_sd']
    base = np.concatenate([p_std, sep_z[:, :, None], x_std], axis=-1)   # (L,K,20)
    w = part['w']
    quad = (w[:, :, None] * (base[:, :, IU20[0]] * base[:, :, IU20[1]])).sum(1)
    lin = np.concatenate([stored_z, (w[:, :, None] * base[:, :, 10:]).sum(1)], axis=-1)
    lift = np.concatenate([lin, quad], axis=-1)
    n43 = T425.n43_features(nd, st['node_mu'], st['node_sd'])
    return dict(lift=lift, n43=n43, valid=part['valid'])


def arm_feats(lift, n43, arm, mom_mu, mom_sd):
    """variant feature matrix (L,D) float32 from the mother blocks."""
    spec = VARIANTS[arm]
    lc = np.asarray(spec['lin'], np.int64)
    qc = np.asarray(spec['quad'], np.int64)
    if spec.get('concat'):
        node = n43[:, C.KEEP33] if spec['concat'] == 'n33' else n43
        sel = np.concatenate([lc, NL + qc]) if len(qc) else lc
        z = (lift[:, sel] - mom_mu[sel]) / mom_sd[sel]
        out = np.concatenate([node, z], axis=1)
    else:
        parts = [lift[:, lc] / np.sqrt(len(lc))]
        if len(qc):
            parts.append((lift[:, NL + qc] - mom_mu[NL + qc]) / mom_sd[NL + qc] / np.sqrt(len(qc)))
        out = np.concatenate(parts, axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# fold-clean scaler fit (two passes; fz/sep/node stats reused from T470)
# ---------------------------------------------------------------------------
def pass_a_new(path, train):
    """Weighted-average sums for the 9 new features on valid rows of train records."""
    with open(path, 'rb') as f:
        recs = pickle.load(f)
    s = np.zeros(NNEW); q = np.zeros(NNEW); n = 0
    sep_s = sep_q = sep_n = 0.0
    nrec = 0
    for r in recs:
        if r['sid'] not in train:
            continue
        part = T425.vc_partners(r['atoms'], r['segments'])
        v = part['valid']
        if v.any():
            x = new_partner_feats(r['atoms'], r['segments'], part)
            xb = (part['w'][:, :, None] * x).sum(1)
            s += xb[v].sum(0); q += (xb[v] ** 2).sum(0); n += int(v.sum())
        sp = T425.sep_values(part)
        sep_s += float(sp.sum()); sep_q += float((sp * sp).sum()); sep_n += sp.size
        nrec += 1
    return dict(s=s, q=q, n=n, sep_s=sep_s, sep_q=sep_q, sep_n=sep_n, nrec=nrec)


def pass_b_mom(path, train, st):
    """Mother lift230 sums over all rows of train records."""
    with open(path, 'rb') as f:
        recs = pickle.load(f)
    sm = np.zeros(NL + NQ); sq = np.zeros(NL + NQ); n = 0
    for r in recs:
        if r['sid'] not in train:
            continue
        x = mother_block(r, st)['lift']
        sm += x.sum(0); sq += (x * x).sum(0)
        n += len(x)
    return dict(sm=sm, sq=sq, n=n)


def fit_stats547(bench, pool, workers):
    """Fit x_mu/x_sd (pass A) + mom_mu/mom_sd (pass B); reuse T470 fz/sep/node."""
    train = set(C.split_ids(bench)[0])
    files = C.shard_files(bench)
    t470 = C.load_stats(T470 / bench / 'fc_stats.npz')
    ra = pool.starmap(pass_a_new, [(str(p), train) for p in files])
    n = sum(r['n'] for r in ra)
    s = sum(r['s'] for r in ra); q = sum(r['q'] for r in ra)
    x_mu = s / n
    x_sd = np.sqrt(np.maximum((q - n * x_mu * x_mu) / (n - 1.0), 0.0)) + 1e-6
    sep_n = sum(r['sep_n'] for r in ra)
    sep_mu = sum(r['sep_s'] for r in ra) / sep_n
    sep_sd = float(np.sqrt(max(sum(r['sep_q'] for r in ra) / sep_n - sep_mu ** 2, 0.0)) + 1e-6)
    emit('T547_PASS_A', dict(bench=bench, valid_residues=n, x_mu=x_mu.tolist(), x_sd=x_sd.tolist(),
                           sep_mu=sep_mu, sep_sd=sep_sd,
                           t470_sep_mu=t470['sep_mu'], t470_sep_sd=t470['sep_sd'],
                           sep_mu_abs_diff=abs(sep_mu - t470['sep_mu']),
                           sep_sd_rel_diff=abs(sep_sd - t470['sep_sd']) / t470['sep_sd']))
    st = dict(fz_mu=t470['fz_mu'], fz_sd=t470['fz_sd'],
              sep_mu=t470['sep_mu'], sep_sd=t470['sep_sd'],
              node_mu=t470['node_mu'], node_sd=t470['node_sd'],
              x_mu=x_mu, x_sd=x_sd)
    rb = pool.starmap(pass_b_mom, [(str(p), train, st) for p in files])
    nb = sum(r['n'] for r in rb)
    mom_mu = sum(r['sm'] for r in rb) / nb
    var = np.maximum((sum(r['sq'] for r in rb) - nb * mom_mu * mom_mu) / (nb - 1.0), 0.0)
    mom_sd = np.sqrt(var) + 1e-6
    st.update(mom_mu=mom_mu, mom_sd=mom_sd,
              meta=json.dumps(dict(bench=bench, train_records=sum(r['nrec'] for r in ra),
                                   train_residues_all=int(nb), xfit_valid_residues=int(n),
                                   scaler_source='fold-disjoint train only (T470 split)',
                                   new_feat_convention='per-partner raw, scaler fit on Gaussian-weighted average over valid residues (feat_z convention)',
                                   hbond='Kabsch-Sander E=27.888*(1/rON+1/rCH-1/rOH-1/rCN) kcal/mol, r>=1.0A, clip [-4.5,1.0], DSSP H reconstruction, donor invalid at segment start -> 0')))
    return st


def load_stats547(path):
    z = np.load(path)
    st = {k: z[k] for k in z.files if k != 'meta'}
    for k in ('sep_mu', 'sep_sd'):
        st[k] = float(st[k])
    st['meta'] = json.loads(str(z['meta']))
    return st


# ---------------------------------------------------------------------------
# pool helpers
# ---------------------------------------------------------------------------
def mother_pool_path(bench):
    return OUT / bench / 'pools' / 'mother.pkl'


def load_mother(bench):
    from t466_common import load_pool
    return load_pool(mother_pool_path(bench))


def arm_pool_view(hv, arm, st):
    """mother pool {sid:(lift,n43,seg)} -> {sid:(variant f32 (L,D), seg)}."""
    return {sid: (arm_feats(lift, n43, arm, st['mom_mu'], st['mom_sd']), seg)
            for sid, (lift, n43, seg) in hv.items()}


def export_arm_bin(hv, bench, arm, st, out_path):
    """mother pool view -> raw float32 feat bin in coop coords order."""
    order = T425.read_coords_bin(C.COORDS[bench])
    missing, bad = [], []
    dim = DIM[arm]
    tmp = Path(str(out_path) + f'.{os.getpid()}.tmp')
    n_res = 0
    with open(tmp, 'wb') as f:
        for name, L in order:
            ent = hv.get(name)
            if ent is None:
                missing.append(name)
                a = np.zeros((L, dim), np.float32)
            else:
                a = arm_feats(ent[0], ent[1], arm, st['mom_mu'], st['mom_sd'])
                if a.shape[0] != L:
                    bad.append((name, L, a.shape[0]))
                    a = np.zeros((L, dim), np.float32)
            f.write(np.ascontiguousarray(a, np.float32).tobytes())
            n_res += L
    os.replace(tmp, out_path)
    return dict(order=len(order), written=n_res, missing=missing[:10],
                n_missing=len(missing), length_mismatch=bad[:10],
                n_length_mismatch=len(bad))


# ---------------------------------------------------------------------------
# baseline perq references (vc77 same-method, for paired deltas)
# ---------------------------------------------------------------------------
def baseline_perq(bench, method, name):
    """perq (nq,3) of the audited vc77/vc65/n33vc77/n43vc77 baseline for a method."""
    if method == 'stage1':
        policy, arm = name.rsplit('/', 1)
        p = T470 / 'stage1' / bench / arm / f'{policy}_perq.npz'
    elif method == 'sw':
        arm, csls = name.rsplit('/', 1)
        p = Q2 / 'T526/sw' / bench / f'{arm}_csls{csls}_perq.npz'
    else:
        raise ValueError(method)
    z = np.load(p)
    return z['perq']
