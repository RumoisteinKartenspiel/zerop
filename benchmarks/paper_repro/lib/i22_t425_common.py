#!/usr/bin/env python3
"""T425 shared pieces: exact 0-parameter K=4 pre-averaged Taylor model on the
virtual-centre (vc) partner descriptors + Minkowski-v8 Stage-1 helpers.

Quote 1 (Jensen cross-term fix): the historical f10lift arm
(scripts/i22_t401_tiny_export.py) computes the degree-2 Taylor lift of the
K=4-Gaussian-AVERAGED partner descriptor z = sum_a w_a p_a, i.e.
    f10lift = [z/sqrt(10), vech(z z^T)/sqrt(55)]
so its quadratic block is vech(E[p] E[p]^T) -- the second moment of the MEAN,
which drops every within-partner second moment (Jensen's inequality:
E[vech(p p^T)] != vech(E[p] E[p]^T)).  The corrected pre-averaged lift computes
the 2nd-order Taylor lift of EACH of the K=4 partners first,
    lift_i = sum_{a=1..K} w_{i,a} [p_{i,a}, vech(p_{i,a} p_{i,a}^T)],
then takes the Gaussian-weighted expectation, exactly as specified.

`vc_partners` below re-derives the per-partner descriptors p_{i,a} (L,K,10)
plus weights w_{i,a} (L,K) and separation sep_{i,a} = j_a - i from the record
backbone atoms (N, CA, C) + segments, replicating
dualhead_pilot_20261023/backbone_features.py::features20 cols 10:20 verbatim
(same virtual_centers, same top-K-by-vc-distance partner rule, excl=1).
Each partner is then standardized with the inherited feat_z cols 10:20
mu/sd, so sum_a w_a p_std_a == stored node[:,10:20] (verified to ~1e-6).

Arms exported (all 0 trained weights; scaler numbers fitted on the T341
train split only, same protocol as f10lift's lift_stats):
  f10raw    node[:,10:20]                                   (10D, sanity)
  f10lift   [z/sqrt10, (vech(z z^T)-mu)/sd/sqrt55]           (65D, buggy baseline)
  vc65      [z/sqrt10, (quadfix-mu)/sd/sqrt55]               (65D, Jensen-fixed)
  vc77      [paug/sqrt11, (q66-mu)/sd/sqrt66]                (77D, + |j-i|/L in p)
  n43       standardized 43D node features (COLS 0:29+39:53) (43D)
  n43vc65   concat[n43, vc65z]                               (108D, fair-combined)
  n43vc77   concat[n43, vc77z]                               (120D, fair-combined)
where vc65z/vc77z are the corrected lifts with every dimension z-scored on the
train split (unit variance per dim) so the 43D block is not drowned ~10-50:1
(the same scale-asymmetry bug Quote 2 describes for v8).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

DATA = Path(_P("MPNN_DATA"))
Q2 = DATA / 'queue_v2'
OUT = Q2 / 'T425'
STATS = Q2 / 'T039/arms/stats_sig0.1_k32.pt'
FEATZ = Path(os.environ.get('DUALHEAD_DATA_CACHE',
                           (_P("DATA_ROOT") + '/dualhead_benchmark_20261023/training/data_cache.pkl')))
# Portable copy of the feat_z scaler under the mapped data root so remote lanes
# (path_map only covers $ZEROP_MPNN_DATA) can load it. Holds full mu/sd (20,)
# plus the partner block mu/sd (10,) used by feat_z_partner_stats.
FEATZ_PORTABLE = OUT / 'feat_z_partner_stats.npz'
# Frozen inherited SCOPe40 feat_z scaler (features20 output, 20 dims), embedded
# verbatim so remote lanes need no file.  Source:
# $ZEROP_DATA_ROOT/dualhead_benchmark_20261023/training/data_cache.pkl ['meta']['scaler'].
FEATZ_MU = np.array([2.4883487224578857, 6.314728736877441, 13.736896514892578,
                     24.254222869873047, 0.0331125482916832, 0.06229159235954285,
                     0.013516624458134174, 2.30055570602417, 3.5627243518829346,
                     0.8223655819892883, 0.27494075894355774, 0.28391233086586,
                     0.20527896285057068, -0.2970812916755676, -0.030911976471543312,
                     -0.030917316675186157, 0.12113241106271744, 6.563534259796143,
                     -0.1292359083890915, -0.07551981508731842], np.float64)
FEATZ_SD = np.array([1.3401157855987549, 2.8018484115600586, 5.424751281738281,
                     9.399110794067383, 0.23062582314014435, 0.2629760801792145,
                     0.29235243797302246, 0.4960056245326996, 1.122229814529419,
                     0.9074676632881165, 0.27201199531555176, 0.200066938996315,
                     0.3613604009151459, 0.26913779973983765, 0.36704525351524353,
                     0.37568148970603943, 0.44677940011024475, 0.8186624646186829,
                     2.5609004497528076, 2.2572357654571533], np.float64)
COLS = list(range(29)) + list(range(39, 53))
assert len(COLS) == 43
F10 = slice(10, 20)
IU10 = np.triu_indices(10)
IU11 = np.triu_indices(11)
ARMS = ['f10raw', 'f10lift', 'vc65', 'vc77', 'n43', 'n43vc65', 'n43vc77']


def vech10(z):
    """z (...,10) -> vech(z z^T) (...,55); same triu order as i22_t399_common.iu."""
    return z[..., IU10[0]] * z[..., IU10[1]]


def emit(tag, value):
    print(tag, json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def sha(path, _bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(_bufsize), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def wait_for_paths(paths, timeout=8 * 3600, poll=30):
    """Block until every path exists (export outputs land asynchronously)."""
    import time
    paths = [Path(p) for p in paths]
    t0 = time.time()
    while True:
        missing = [str(p) for p in paths if not p.exists()]
        if not missing:
            return
        if time.time() - t0 > timeout:
            raise RuntimeError(f'wait_for_paths timeout; missing={missing}')
        emit('WAIT_PATHS', dict(missing=missing, seconds=round(time.time() - t0, 1)))
        time.sleep(poll)


def records(kind):
    """Yield records of the SCOPe (T246 gallery) or CATH (T352) record shards."""
    root = Q2 / ('T246/gallery' if kind == 'scope' else 'T352/records')
    for p in sorted(root.glob('sh*.pkl')):
        with p.open('rb') as f:
            for r in pickle.load(f):
                yield r


def read_coords_bin(path):
    """(name, L) in coop_bench coords order."""
    import struct
    out = []
    with open(path, 'rb') as f:
        n, = struct.unpack('<i', f.read(4))
        for _ in range(n):
            k, = struct.unpack('<i', f.read(4))
            name = f.read(k).decode()
            L, = struct.unpack('<i', f.read(4))
            f.seek(12 * L + 2 * L, 1)
            out.append((name, L))
    return out


def splits():
    out = {n: set((Q2 / f'T341/ids/{n}.txt').read_text().split()) for n in ('train', 'val', 'test')}
    for a in out:
        for b in out:
            assert a == b or not (out[a] & out[b]), (a, b)
    return out


# ---------------------------------------------------------------------------
# K=4 virtual-centre partner descriptors (backbone_features.features20 cols 10:20)
# ---------------------------------------------------------------------------
def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def virtual_centers(bb):
    """backbone_features.virtual_centers verbatim: bb (L,3,3)=[N,CA,C] -> (L,3)."""
    n, ca, c = bb[:, 0], bb[:, 1], bb[:, 2]
    v1 = _unit(c - ca)
    v2 = _unit(n - ca)
    b1 = v2 + v1 / 3
    u1 = _unit(b1)
    u2 = _unit(np.cross(v1, b1))
    v4 = -v1 / 3 + (-u1 / 2 - u2 * np.sqrt(3) / 2) * np.sqrt(8) / 3
    v = v4 * 1.5336
    axis = _unit(np.cross(v, n - ca))
    rot = -np.cross(axis, v) + axis * (axis * v).sum(-1, keepdims=True)
    return ca + 2 * rot


def vc_partners(atoms, seg, excl=1):
    """Per-partner K=4 virtual-centre descriptors.

    atoms: (L,6,3) record atoms [N,CA,C,CB,O_old,O_new]; seg: (L,) segment ids.
    Returns dict with
      p     (L,K,10) float64 partner descriptors (features20 cols 10:20, raw)
      w     (L,K)    float64 Gaussian weights exp(-jd^2/(2*4^2)) normalized
      sep   (L,K)    int32 j_a - i (safej - idx)
      jd    (L,K)    float64 vc distances of the selected partners
      j     (L,K)    int32 selected partner row indices
      valid (L,)     bool  same validity mask features20 applies to feat[:,10:]
    """
    bb = np.asarray(atoms[:, :3], dtype=np.float64)      # (L,3,3) = N,CA,C
    seg = np.asarray(seg)
    L = len(bb)
    ca, n, c = bb[:, 1], bb[:, 0], bb[:, 2]
    K = min(4, max(L - 1, 1))
    if L < 3:
        return dict(p=np.zeros((L, K, 10)), w=np.zeros((L, K)),
                    sep=np.zeros((L, K), np.int32), jd=np.full((L, K), np.inf),
                    j=np.zeros((L, K), np.int32), valid=np.zeros(L, bool))

    # features20 frame validity (e2raw norm) -- part of the stored feat mask
    e1 = _unit(c - ca)
    e2raw = n - ca - e1 * ((n - ca) * e1).sum(-1, keepdims=True)
    frame_ok = np.linalg.norm(e2raw, axis=-1) > 1e-4

    idx = np.arange(L)
    same = seg[:, None] == seg[None, :]
    inside = np.zeros(L, dtype=bool)
    inside[1:-1] = (seg[:-2] == seg[1:-1]) & (seg[1:-1] == seg[2:])

    vc = virtual_centers(bb)
    vd = np.linalg.norm(vc[None] - vc[:, None], axis=-1)
    adj = same & (np.abs(idx[:, None] - idx[None, :]) <= excl)
    good = np.broadcast_to(inside[None], (L, L)).copy() & (~adj)
    no_good = ~good.any(1)
    if no_good.any():
        fallback = np.broadcast_to(inside[None], (L, L)).copy()
        np.fill_diagonal(fallback, False)
        good[no_good] = fallback[no_good]
    vd = vd.astype(np.float64)
    vd[~good] = np.inf
    j = np.argsort(vd, axis=1)[:, :K]
    jd = np.take_along_axis(vd, j, 1)
    safej = np.clip(j, 1, L - 2)
    prev = np.maximum(idx - 1, 0)
    nxt = np.minimum(idx + 1, L - 1)
    u1 = _unit(ca - ca[prev])
    u2 = _unit(ca[nxt] - ca)
    u3 = u1[safej]
    u4 = u2[safej]
    u5 = _unit(ca[safej] - ca[:, None])
    sep = safej - idx[:, None]
    dot = lambda a, b: (a * b).sum(-1)
    partner = np.stack([
        np.broadcast_to(dot(u1, u2)[:, None], j.shape),
        dot(u3, u4),
        dot(u1[:, None], u5),
        dot(u3, u5),
        dot(u1[:, None], u4),
        dot(u2[:, None], u3),
        dot(u1[:, None], u3),
        np.linalg.norm(ca[safej] - ca[:, None], axis=-1),
        np.sign(sep) * np.minimum(np.abs(sep), 4),
        np.sign(sep) * np.log1p(np.abs(sep)),
    ], axis=-1).astype(np.float64)                     # (L,K,10)
    wt = np.exp(-jd ** 2 / (2 * 4 ** 2))
    wt /= np.maximum(wt.sum(1, keepdims=True), 1e-30)
    valid = frame_ok & inside & np.isfinite(jd).any(1)
    return dict(p=partner, w=wt, sep=sep.astype(np.int32),
                jd=jd, j=j.astype(np.int32), valid=valid)


# ---------------------------------------------------------------------------
# Standardizers
# ---------------------------------------------------------------------------
def load_node_stats():
    import torch
    st = torch.load(STATS, map_location='cpu', weights_only=False)
    mu = st['NODE_MU'].numpy().astype(np.float64)
    sd = st['NODE_SD'].numpy().astype(np.float64)
    return mu, sd


def load_feat_z_scaler():
    """Inherited SCOPe40 feat_z scaler (20,) used to build node[:,0:20].

    Returns the embedded frozen constants (portable to every lane).  The npz /
    data_cache.pkl paths remain as provenance fallbacks for local checks.
    """
    return FEATZ_MU.copy(), FEATZ_SD.copy()


_FZ = {}


def feat_z_partner_stats():
    """mu/sd applied to features20 cols 10:20 (the partner block)."""
    if 'mu' not in _FZ:
        mu, sd = load_feat_z_scaler()
        _FZ['mu'] = mu[10:20]
        _FZ['sd'] = sd[10:20] + 1e-6
    return _FZ['mu'], _FZ['sd']


def n43_features(node, mu, sd):
    """Standardized 43D node features: (x - mu)/sd on COLS, nan->0."""
    x = node[:, COLS].astype(np.float64)
    h = (x - mu[COLS]) / sd[COLS]
    return np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def std_partners(part):
    """Standardize each K=4 partner descriptor with feat_z cols 10:20 stats.

    Because the weights sum to 1, sum_a w_a p_std_a == (sum_a w_a p_a - mu)/sd
    == stored node[:,10:20]; the lift's linear block therefore matches f10lift.
    """
    mu, sd = feat_z_partner_stats()
    return (part['p'] - mu) / sd                                # (L,K,10) float64


def partner_lifts(p_std, w, sep_z, stored_z):
    """Corrected pre-averaged 2nd-order Taylor lifts in standardized space.

    p_std    (L,K,10) feat_z-standardized partner descriptors
    w        (L,K)    Gaussian weights (each row sums to 1)
    sep_z    (L,K)    z-scored |j_a - i|/L per partner
    stored_z (L,10)   node[:,10:20] (== sum_a w_a p_std_a)
    Returns dict of float64 arrays:
      quad    (L,55)  sum_a w_a vech(p_std_a p_std_a^T)      Jensen-fixed 2nd moment
      paug    (L,11)  [stored_z, sum_a w_a sep_z_a]
      q66     (L,66)  sum_a w_a vech(paug_a paug_a^T)
      lift65  (L,65)  [stored_z, quad]
      lift77  (L,77)  [paug, q66]
    """
    vp = p_std[:, :, IU10[0]] * p_std[:, :, IU10[1]]          # (L,K,55)
    quad = (w[:, :, None] * vp).sum(1)                        # (L,55)
    paug_k = np.concatenate([p_std, sep_z[:, :, None]], axis=-1)   # (L,K,11)
    paug = (w[:, :, None] * paug_k).sum(1)                    # (L,11)
    paug[:, :10] = stored_z                                   # exact stored z
    vp11 = paug_k[:, :, IU11[0]] * paug_k[:, :, IU11[1]]      # (L,K,66)
    q66 = (w[:, :, None] * vp11).sum(1)                       # (L,66)
    lift65 = np.concatenate([stored_z, quad], 1)
    lift77 = np.concatenate([paug, q66], 1)
    return dict(quad=quad, paug=paug, q66=q66, lift65=lift65, lift77=lift77)


def sep_values(part):
    """Raw |j_a - i|/L for every partner entry (L rows)."""
    L = part['sep'].shape[0]
    return np.abs(part['sep']).astype(np.float64) / float(L)  # (L,K)


def sep_zscores(part, sep_mu, sep_sd):
    return (sep_values(part) - sep_mu) / sep_sd


# ---------------------------------------------------------------------------
# Train-fitted lift stats (0 trained weights; T341 train split only)
# ---------------------------------------------------------------------------
class LiftStats:
    """Scaler numbers for the corrected lifts + f10lift baseline reproduction."""

    DIMS = dict(l10=65, l11=77, fq=55)

    def __init__(self, path):
        z = np.load(path)
        self.mu_l10 = z['mu_l10']; self.sd_l10 = z['sd_l10']    # lift65 all dims
        self.mu_l11 = z['mu_l11']; self.sd_l11 = z['sd_l11']    # lift77 all dims
        self.mu_fq = z['mu_fq']; self.sd_fq = z['sd_fq']        # f10lift vech(zz^T)
        self.sep_mu = float(z['sep_mu']); self.sep_sd = float(z['sep_sd'])
        self.meta = json.loads(str(z['meta']))
        # slices: lift65 = [z(10), quadfix(55)] ; lift77 = [paug(11), q66(66)]
        self.mu_q10, self.sd_q10 = self.mu_l10[10:], self.sd_l10[10:]
        self.mu_q11, self.sd_q11 = self.mu_l11[11:], self.sd_l11[11:]

    @classmethod
    def fit(cls, out_path=OUT / 'lift_stats.npz'):
        """Two passes over T341-train SCOPe records (streaming sums).

        Pass A fits sep_mu/sep_sd (z-scored |j-i|/L). Pass B fits the lift
        blocks and f10lift's own vech(z z^T) stats so the baseline arm
        reproduces T401's lift_stats exactly (torch.std is unbiased, ddof=1).
        """
        tr = splits()['train']
        # ---- pass A: separation stats ----
        sep_sum = sep_sq = sep_n = 0.0
        n_rec = 0
        for r in records('scope'):
            if r['sid'] not in tr:
                continue
            part = vc_partners(r['atoms'], r['segments'])
            sp = sep_values(part)
            sep_sum += float(sp.sum()); sep_sq += float((sp * sp).sum()); sep_n += sp.size
            n_rec += 1
            if n_rec % 2000 == 0:
                emit('STATS_PROGRESS', dict(stage='sep', records=n_rec))
        sep_mu = sep_sum / sep_n
        sep_sd = float(np.sqrt(max(sep_sq / sep_n - sep_mu * sep_mu, 0.0)) + 1e-6)
        emit('SEP_STATS', dict(mu=sep_mu, sd=sep_sd, entries=sep_n, records=n_rec))

        # ---- pass B: lift + f10lift stats ----
        sum_ = {k: np.zeros(d, np.float64) for k, d in cls.DIMS.items()}
        sq_ = {k: np.zeros(d, np.float64) for k, d in cls.DIMS.items()}
        n_res = 0
        n_rec = 0
        for r in records('scope'):
            if r['sid'] not in tr:
                continue
            node = np.asarray(r['node'], dtype=np.float64)
            stored_z = node[:, F10]
            part = vc_partners(r['atoms'], r['segments'])
            p_std = std_partners(part)
            sep_z = (sep_values(part) - sep_mu) / sep_sd
            lf = partner_lifts(p_std, part['w'], sep_z, stored_z)
            for key, arr in (('l10', lf['lift65']), ('l11', lf['lift77']),
                             ('fq', vech10(stored_z))):
                x = np.asarray(arr, np.float64).reshape(-1, cls.DIMS[key])
                sum_[key] += x.sum(0); sq_[key] += (x * x).sum(0)
            n_res += len(stored_z); n_rec += 1
            if n_rec % 1000 == 0:
                emit('STATS_PROGRESS', dict(stage='lift', records=n_rec, residues=n_res))

        def ms(key):
            n = float(n_res)
            mu = sum_[key] / n
            var = np.maximum((sq_[key] - n * mu * mu) / (n - 1.0), 0.0)
            return mu, np.sqrt(var) + 1e-6
        stats = dict(
            mu_l10=ms('l10')[0], sd_l10=ms('l10')[1],
            mu_l11=ms('l11')[0], sd_l11=ms('l11')[1],
            mu_fq=ms('fq')[0], sd_fq=ms('fq')[1],
            sep_mu=sep_mu, sep_sd=sep_sd,
            meta=json.dumps(dict(train_records=n_rec, train_residues=n_res,
                                 split='T341 train', scope='scope train residues only',
                                 std='unbiased (ddof=1) + 1e-6; sep population + 1e-6')),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **stats)
        emit('STATS_FIT', dict(path=str(out_path), sha256=sha(out_path), records=n_rec,
                               residues=n_res))
        return cls(out_path)

    @classmethod
    def load(cls, path=OUT / 'lift_stats.npz'):
        return cls(path)


# ---------------------------------------------------------------------------
# Arm builders (per record)
# ---------------------------------------------------------------------------
def arm_features(r, node_stats, lift_stats):
    """Return dict arm -> (L,d) float32 for one record."""
    node = np.asarray(r['node'], dtype=np.float32)
    L = node.shape[0]
    out = {}
    z = node[:, F10].astype(np.float64)                     # (L,10) stored f10
    out['f10raw'] = z.astype(np.float32)
    # f10lift baseline: [z/sqrt10, (vech(zz^T)-mu)/sd/sqrt55]  (T401 recipe)
    zq = vech10(z)
    qn = (zq - lift_stats.mu_fq) / lift_stats.sd_fq
    out['f10lift'] = np.concatenate([z / np.sqrt(10.0), qn / np.sqrt(55.0)], 1).astype(np.float32)
    # corrected partner lifts (partners standardized -> linear block == z)
    part = vc_partners(r['atoms'], r['segments'])
    p_std = std_partners(part)
    sep_z = sep_zscores(part, lift_stats.sep_mu, lift_stats.sep_sd)
    lf = partner_lifts(p_std, part['w'], sep_z, z)
    # vc65: same recipe shape as f10lift, quad block = Jensen-fixed 2nd moment
    q10n = (lf['quad'] - lift_stats.mu_q10) / lift_stats.sd_q10
    out['vc65'] = np.concatenate([z / np.sqrt(10.0), q10n / np.sqrt(55.0)], 1).astype(np.float32)
    # vc77: p augmented with z-scored |j-i|/L, 66-dim quad
    q11n = (lf['q66'] - lift_stats.mu_q11) / lift_stats.sd_q11
    out['vc77'] = np.concatenate([lf['paug'] / np.sqrt(11.0), q11n / np.sqrt(66.0)], 1).astype(np.float32)
    # n43 standardized node features
    n43 = n43_features(node, node_stats[0], node_stats[1])
    out['n43'] = n43
    # combined arms: n43 + per-dim z-scored corrected lift (unit variance)
    vc65z = (lf['lift65'] - lift_stats.mu_l10) / lift_stats.sd_l10
    vc77z = (lf['lift77'] - lift_stats.mu_l11) / lift_stats.sd_l11
    out['n43vc65'] = np.concatenate([n43, vc65z.astype(np.float32)], 1)
    out['n43vc77'] = np.concatenate([n43, vc77z.astype(np.float32)], 1)
    # partner sanity on VALID rows: sum_a w_a p_std_a must reproduce stored z.
    # (invalid rows have w=0 while stored z=-mu/sd, so they are excluded.)
    v = part['valid']
    zchk = (part['w'][:, :, None] * p_std).sum(1)
    err = float(np.abs(zchk[v] - z[v]).max()) if v.any() else 0.0
    out['_partner_check'] = np.array([err], np.float32)
    out['_valid'] = v
    out['_n_invalid'] = np.array([int((~v).sum())], np.int32)
    return out


# ---------------------------------------------------------------------------
# Pool / bin writers
# ---------------------------------------------------------------------------
def write_feat_bin(path, order, get_feat):
    """Write raw float32[L][D] feature bin in coords order; returns (dim, residues)."""
    tmp = Path(str(path) + '.tmp')
    dim = residues = 0
    with tmp.open('wb') as f:
        for d, L in order:
            a = get_feat(d)
            assert a.shape[0] == L, (d, a.shape, L)
            if dim == 0:
                dim = a.shape[1]
            assert a.shape[1] == dim, (d, a.shape)
            f.write(np.ascontiguousarray(a, np.float32).tobytes())
            residues += L
    tmp.replace(path)
    return dim, residues
