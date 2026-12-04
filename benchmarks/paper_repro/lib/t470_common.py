#!/usr/bin/env python3
"""T470 shared pieces: fold-clean 0-parameter descriptors and paired cluster-bootstrap reporting.

Everything that T425 fitted on inherited or leaky data is refit here on a
fold-disjoint training set (see split_ids): the feat_z scaler (node cols 0:20),
the NODE_MU/NODE_SD scaler (43 cols), the |j-i|/L separation stats and every
lift scaler.  No weights are trained.  No Foldseek 3Di column (node 29:39) is used.

Arms (dims): f10lift 65, vc65 65, vc77 77, n43vc77 120, n33vc77 110.
n33vc77 = [x43 without 10 columns, vc77z].  The 10 dropped columns are
x43[0:4] (soft contact counts at 6/8/10/12 A: they grow with domain size, the
"global length" columns; measured domain-level corr with log L 0.49-0.82) and
x43[37:43] (raw sin/cos of phi, psi, omega).  This reading of "10 noisy/leaky
global length and raw sin/cos features" is an executor interpretation: the task
text does not list the columns.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('ZEROP_MPNN_REPO') or HERE.parent)
DATA = Path(_P("MPNN_DATA"))
Q2 = DATA / 'queue_v2'
OUT = Q2 / 'T470'
sys.path.insert(0, str(HERE))
import i22_t425_common as T425  # noqa: E402

COLS = T425.COLS
F10 = T425.F10
ARMS = ['f10lift', 'vc65', 'vc77', 'n43vc77', 'n33vc77']
DIM = {'f10lift': 65, 'vc65': 65, 'vc77': 77, 'n43vc77': 120, 'n33vc77': 110}
DROP10 = list(range(0, 4)) + list(range(37, 43))
KEEP33 = [k for k in range(43) if k not in DROP10]
assert len(KEEP33) == 33
BOOT_SEED = 20261107
COORDS = {'scope': Q2 / 'T370/scope/coords_scope_t370.bin',
          'cath': Q2 / 'T352/coords_cath.bin'}
REC_ROOT = {'scope': Q2 / 'T246/gallery', 'cath': Q2 / 'T352/records'}


def emit(tag, value):
    print(tag, json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# fold-disjoint splits
# --------------------------------------------------------------------------
def split_ids(bench):
    """(train_ids, forbidden_ids) for the benchmark.

    scope: T005 foldclean_train_ids / q250_fold_forbidden_ids.  The forbidden set is
           every SCOPe40 domain whose SCOP fold contains a q250 query (verified equal to
           the fold set recomputed from T341 metadata); train is disjoint from it.
    cath : the T352 'chainclean' arm fit mask: CATH domains that are not queries
           (q1000 + calibration splits), have no PDB chain shared with the SCOPe
           training pool (gallery_chainclean) and whose CATH fold (topology label)
           holds no q1000 query.  Forbidden = every domain in a q1000 fold.
    """
    if bench == 'scope':
        tr = (Q2 / 'T005/split/foldclean_train_ids.txt').read_text().split()
        fb = (Q2 / 'T005/split/q250_fold_forbidden_ids.txt').read_text().split()
        return tr, fb
    sys.path.insert(0, str(HERE))
    import i22_t352_common as C352
    C352.DATA = DATA
    C352.I11 = DATA / 'i11'
    C352.T351 = Q2 / 'T351'
    cath = C352.Cath()
    qset = set(cath.queries)
    folds_q = set(cath.labels[[cath.di[d] for d in cath.q1000], 2])
    lab = cath.labels[:, 2]
    tr = [d for d, f in zip(cath.ids, lab) if d not in qset and d in cath.clean and f not in folds_q]
    fb = [d for d, f in zip(cath.ids, lab) if f in folds_q]
    return tr, fb


def shard_files(bench):
    return sorted(REC_ROOT[bench].glob('sh*.pkl'))


# --------------------------------------------------------------------------
# fold-clean scaler fit (two passes over TRAIN records only)
# --------------------------------------------------------------------------
def _old_raw20(node):
    """Invert the inherited feat_z scaler on node[:, 0:20] (exact; checked to 5e-7)."""
    return node[:, :20].astype(np.float64) * (T425.FEATZ_SD + 1e-6) + T425.FEATZ_MU


def pass_a(path, train):
    """Raw feat20 sums over valid rows + separation sums, on train records of one shard."""
    import pickle
    with open(path, 'rb') as f:
        recs = pickle.load(f)
    s = np.zeros(20); q = np.zeros(20); n = 0
    sep_s = sep_q = sep_n = 0.0
    nrec = 0
    for r in recs:
        if r['sid'] not in train:
            continue
        node = np.asarray(r['node'], np.float64)
        part = T425.vc_partners(r['atoms'], r['segments'])
        v = part['valid']
        raw = _old_raw20(node)
        s += raw[v].sum(0); q += (raw[v] ** 2).sum(0); n += int(v.sum())
        sp = T425.sep_values(part)
        sep_s += float(sp.sum()); sep_q += float((sp * sp).sum()); sep_n += sp.size
        nrec += 1
    return dict(s=s, q=q, n=n, sep_s=sep_s, sep_q=sep_q, sep_n=sep_n, nrec=nrec)


def node_new(node, fz_mu, fz_sd):
    """node with cols 0:20 re-standardized by the fold-clean feat_z scaler."""
    out = np.asarray(node, np.float64).copy()
    out[:, :20] = (_old_raw20(node) - fz_mu) / fz_sd
    return out


def pass_b(path, train, st):
    """Lift, f10lift and NODE sums using the pass-A scalers (all rows, as T425)."""
    import pickle
    with open(path, 'rb') as f:
        recs = pickle.load(f)
    dims = dict(l10=65, l11=77, fq=55, nd=43)
    sm = {k: np.zeros(d) for k, d in dims.items()}
    sq = {k: np.zeros(d) for k, d in dims.items()}
    n = 0
    fz_mu, fz_sd = st['fz_mu'], st['fz_sd']
    T425._FZ['mu'], T425._FZ['sd'] = fz_mu[10:20], fz_sd[10:20]
    for r in recs:
        if r['sid'] not in train:
            continue
        nd = node_new(r['node'], fz_mu, fz_sd)
        z = nd[:, F10]
        part = T425.vc_partners(r['atoms'], r['segments'])
        p_std = T425.std_partners(part)
        sep_z = (T425.sep_values(part) - st['sep_mu']) / st['sep_sd']
        lf = T425.partner_lifts(p_std, part['w'], sep_z, z)
        for key, arr in (('l10', lf['lift65']), ('l11', lf['lift77']),
                         ('fq', T425.vech10(z)), ('nd', nd[:, COLS])):
            x = np.asarray(arr, np.float64).reshape(-1, dims[key])
            sm[key] += x.sum(0); sq[key] += (x * x).sum(0)
        n += len(z)
    return dict(sm=sm, sq=sq, n=n)


def fit_stats(bench, pool, workers):
    train = set(split_ids(bench)[0])
    files = shard_files(bench)
    args = [(str(p), train) for p in files]
    ra = pool.starmap(pass_a, args)
    n = sum(r['n'] for r in ra)
    s = sum(r['s'] for r in ra); q = sum(r['q'] for r in ra)
    mu = s / n
    sd = np.sqrt(np.maximum((q - n * mu * mu) / (n - 1.0), 0.0))
    sep_n = sum(r['sep_n'] for r in ra)
    sep_mu = sum(r['sep_s'] for r in ra) / sep_n
    sep_sd = float(np.sqrt(max(sum(r['sep_q'] for r in ra) / sep_n - sep_mu ** 2, 0.0)) + 1e-6)
    st = dict(fz_mu=mu, fz_sd=sd + 1e-6, sep_mu=float(sep_mu), sep_sd=sep_sd)
    nrec = sum(r['nrec'] for r in ra)
    emit('T470_PASS_A', dict(bench=bench, train_records=nrec, valid_residues=n, sep_mu=sep_mu, sep_sd=sep_sd))
    rb = pool.starmap(pass_b, [(str(p), train, st) for p in files])
    nb = sum(r['n'] for r in rb)

    def ms(key):
        m = sum(r['sm'][key] for r in rb) / nb
        v = np.maximum((sum(r['sq'][key] for r in rb) - nb * m * m) / (nb - 1.0), 0.0)
        return m, np.sqrt(v) + 1e-6
    mu_l10, sd_l10 = ms('l10'); mu_l11, sd_l11 = ms('l11'); mu_fq, sd_fq = ms('fq')
    nd_m, nd_s = ms('nd')
    node_mu = np.zeros(53); node_sd = np.ones(53)
    node_mu[COLS] = nd_m; node_sd[COLS] = np.maximum(nd_s - 1e-6, 1e-5)
    st.update(mu_l10=mu_l10, sd_l10=sd_l10, mu_l11=mu_l11, sd_l11=sd_l11, mu_fq=mu_fq, sd_fq=sd_fq,
              node_mu=node_mu, node_sd=node_sd,
              meta=json.dumps(dict(bench=bench, train_records=nrec, train_residues_all=nb,
                                   feat_z_valid_residues=n, scaler_source='fold-disjoint train only',
                                   split_train=len(train))))
    return st


def save_stats(st, path):
    np.savez(path, **st)


def load_stats(path):
    z = np.load(path)
    st = {k: z[k] for k in z.files if k != 'meta'}
    st['sep_mu'] = float(st['sep_mu']); st['sep_sd'] = float(st['sep_sd'])
    st['meta'] = json.loads(str(z['meta']))
    return st


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------
def arm_features_fc(r, st):
    """dict arm -> (L,d) float32 for one record, every scaler from `st`."""
    fz_mu, fz_sd = st['fz_mu'], st['fz_sd']
    T425._FZ['mu'], T425._FZ['sd'] = fz_mu[10:20], fz_sd[10:20]
    nd = node_new(r['node'], fz_mu, fz_sd)
    z = nd[:, F10]
    out = {}
    qn = (T425.vech10(z) - st['mu_fq']) / st['sd_fq']
    out['f10lift'] = np.concatenate([z / np.sqrt(10.0), qn / np.sqrt(55.0)], 1).astype(np.float32)
    part = T425.vc_partners(r['atoms'], r['segments'])
    p_std = T425.std_partners(part)
    sep_z = (T425.sep_values(part) - st['sep_mu']) / st['sep_sd']
    lf = T425.partner_lifts(p_std, part['w'], sep_z, z)
    q10n = (lf['quad'] - st['mu_l10'][10:]) / st['sd_l10'][10:]
    out['vc65'] = np.concatenate([z / np.sqrt(10.0), q10n / np.sqrt(55.0)], 1).astype(np.float32)
    q11n = (lf['q66'] - st['mu_l11'][11:]) / st['sd_l11'][11:]
    out['vc77'] = np.concatenate([lf['paug'] / np.sqrt(11.0), q11n / np.sqrt(66.0)], 1).astype(np.float32)
    n43 = T425.n43_features(nd, st['node_mu'], st['node_sd'])
    vc77z = ((lf['lift77'] - st['mu_l11']) / st['sd_l11']).astype(np.float32)
    out['n43vc77'] = np.concatenate([n43, vc77z], 1)
    out['n33vc77'] = np.concatenate([n43[:, KEEP33], vc77z], 1)
    for a in ARMS:
        assert out[a].shape[1] == DIM[a] and np.isfinite(out[a]).all(), (r['sid'], a)
    return out


# --------------------------------------------------------------------------
# paired cluster bootstrap
# --------------------------------------------------------------------------
def cluster_draws(cluster_ids, n_draw=10000, seed=BOOT_SEED):
    """Resample whole clusters (query fold / topology) with replacement.

    Returns an (n_draw, n_q) index matrix: for each draw pick n_clusters clusters
    uniformly with replacement and concatenate their member query indices."""
    cid = np.asarray(cluster_ids)
    uniq, inv = np.unique(cid, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), (n_draw, len(uniq)))
    mat = np.zeros((n_draw, len(cid)), np.float32)   # per-draw query multiplicity
    for k, m in enumerate(members):
        cnt = (pick == k).sum(1).astype(np.float32)
        mat[:, m] = cnt[:, None]
    return mat, len(uniq)


def boot_mean(pq, mult):
    """Per-draw mean of pq (n_q,3) under query multiplicity `mult` (n_draw,n_q); NaN-aware."""
    ok = np.isfinite(pq)
    v = np.where(ok, pq, 0.0)
    num = mult @ v
    den = mult @ ok.astype(np.float32)
    return num / np.maximum(den, 1e-9)


def cluster_ci(pq, mult):
    b = boot_mean(pq, mult)
    return np.quantile(b, [.025, .975], axis=0).tolist()


def cluster_delta(a, b, mult):
    d = a - b
    out = []
    bm = boot_mean(d, mult)
    for k in range(3):
        out.append(dict(mean=float(np.nanmean(d[:, k])), lo=float(np.quantile(bm[:, k], .025)),
                        hi=float(np.quantile(bm[:, k], .975)), n=int(np.isfinite(d[:, k]).sum())))
    return out


# --------------------------------------------------------------------------
# evaluation sets (SCOPe40 q250, CATH20 q1000) and frozen references
# --------------------------------------------------------------------------
class EvalSet:
    """Ids, labels, queries, ROC5 and cluster ids in the sealed manifest order."""

    def __init__(self, bench):
        self.bench = bench
        if bench == 'scope':
            meta = json.loads((Q2 / 'T341/prepared.json').read_text())['metadata']
            self.meta = meta
            self.ids = meta['domains']
            self.labels = np.asarray(meta['labels'])
            self.queries = meta['q250']
            self.panels = {'q250': np.ones(250, bool)}
            self.ref_names = ['fs_exh', 'fs_pref', 'lol_exh', 'lol_exh_md0', 'lol_pref', 'lol_pref_md0']
        else:
            import i22_t352_common as C352
            C352.DATA = DATA
            C352.I11 = DATA / 'i11'
            C352.T351 = Q2 / 'T351'
            self.cath = C352.Cath()
            self.ids = self.cath.ids
            self.labels = self.cath.labels
            self.queries = self.cath.q1000
            nov = set(self.cath.seqnovel)
            self.panels = {'all': np.ones(1000, bool),
                           'seqnovel': np.array([q in nov for q in self.queries])}
            self.ref_names = ['fs_exh', 'fs_pref', 'lol_exh', 'lol_exh_md0', 'lol_pref', 'lol_pref_md0']
        self.N = len(self.ids)
        self.di = {d: i for i, d in enumerate(self.ids)}
        enc = lambda k: np.array([u.setdefault(x, len(u)) for u in [{}] for x in self.labels[:, k]])
        self.fam_arr, self.sfam_arr, self.fold_arr = enc(0), enc(1), enc(2)
        self.qi = np.array([self.di[q] for q in self.queries])
        self.cluster = self.fold_arr[self.qi]   # SCOP fold / CATH topology of each query

    def gallery_mask(self, arm='primary'):
        return np.ones(self.N, bool)

    def perq(self, rows):
        from i22_t352_common import perq_roc5
        return perq_roc5(rows, self.queries, self, self.gallery_mask())

    def references(self):
        out = {}
        for k in self.ref_names:
            p = Q2 / 'T370/perq_stock' / f'{self.bench}_{k}.npz'
            if p.exists():
                z = np.load(p)
                assert list(z['queries']) == self.queries, (k,)
                out[k] = z['perq']
        return out

    def panel_draws(self, n_draw=10000):
        """cluster-bootstrap multiplicity matrices per panel (clusters = query fold/topology)."""
        res = {}
        for name, m in self.panels.items():
            idx = np.where(m)[0]
            mult, ncl = cluster_draws(self.cluster[idx], n_draw)
            res[name] = (idx, mult, ncl)
        return res


def report_cells(tag, pq, es, draws, refs, extra, emit_fn=emit):
    """One result record per panel: ROC5, cluster-bootstrap CI and paired deltas vs refs."""
    results = {}
    for pname, (idx, mult, ncl) in draws.items():
        res = dict(bench=f'{es.bench}_{pname}', roc5=np.nanmean(pq[idx], 0).tolist(),
                   ci95_cluster=cluster_ci(pq[idx], mult), n_queries=int(len(idx)), n_clusters=int(ncl),
                   eligible=np.isfinite(pq[idx]).sum(0).tolist(),
                   bootstrap='paired fold-cluster bootstrap (resample query folds), 10000 draws, seed %d' % BOOT_SEED,
                   **extra)
        for name, ref in refs.items():
            res['delta_vs_' + name] = cluster_delta(pq[idx], ref[idx], mult)
        emit_fn(tag, res)
        results[pname] = res
    return results
