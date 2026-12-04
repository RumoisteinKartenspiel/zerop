#!/usr/bin/env python3
"""T548 sealed panels, coverage accounting, paired fold-cluster inference, LoL driver.

Extends t546_common: same EvalSet (fold-clean gallery = coords-bin domains only),
plus LoL ctypes driver for the md0/md1-capable liblol_var_lorentz_t548_bdw.so,
candidate-set builders (exhaustive / 0p Stage-1 block32 top-k / Foldseek prefilter),
and the full cell registry for the T548 alignment matrix.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import ctypes
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import t470_common as C

REPO = Path(os.environ.get('ZEROP_MPNN_REPO') or Path(__file__).resolve().parents[1])
DATA = Path(_P("MPNN_DATA"))
OUT = DATA / 'queue_v2/T548'
T536 = DATA / 'queue_v2/T536'
FS_SHA = 'a647ba1e30c4c3ab4aa78fdb03d8b019cc0912f8082b44d85218f8a9028bbdcd'
ARMS = ('vc77', 'n33vc77', 'n43vc77')
EXPECTED_PAIRS = {'scope': 2800250, 'cath': 30743000}
LIB = REPO / 'bin' / 'liblol_var_lorentz_t548_bdw.so'
B62_ORDER = 'ARNDCQEGHILKMFPSTWYV'
THREEDI_ORDER = 'ACDEFGHIKLMNPQRSTVWY'
KS = (300, 400, 1000)


class EvalSet(C.EvalSet):
    """Verify actual CATH S35/H/T against the primary domain list before scoring.

    Existing references may be paired only after their label arrays have been
    verified against the same authoritative labels. No silent relabeling.
    """
    def __init__(self, bench):
        super().__init__(bench)
        coord_ids = [sid for sid, length in C.T425.read_coords_bin(C.COORDS[bench])]
        assert len(set(coord_ids)) == len(coord_ids)
        coord_set = set(coord_ids)
        self.alignable = np.asarray([sid in coord_set for sid in self.ids])
        self.excluded_ids = [sid for sid, ok in zip(self.ids, self.alignable) if not ok]
        assert self.alignable[self.qi].all()
        if bench == 'cath':
            raw = DATA / 'i11/raw_cath42/cath-domain-list-v4_2_0.txt'
            labels = {}
            for line in raw.read_text().splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                p = line.split()
                labels[p[0]] = ('.'.join(p[1:6]), '.'.join(p[1:5]), '.'.join(p[1:4]))
            actual = np.asarray([labels[d] for d in self.ids])
            assert np.array_equal(actual, self.labels), 'legacy CATH labels differ from true S35/H/T'
            assert int(self.panels['seqnovel'].sum()) == 155
            self.panels = {'q1000': self.panels['all'], 'seqnovel155': self.panels['seqnovel']}
            self.label_receipt = dict(path=str(raw), sha256=C.sha(raw),
                                      levels=['S35', 'H', 'T'], verified=True)
        else:
            p = DATA / 'queue_v2/T341/prepared.json'
            self.label_receipt = dict(path=str(p), sha256=C.sha(p),
                                      levels=['Fam', 'SFam', 'Fold'], verified=True)
        self.Ng = int(self.alignable.sum())
        self.gi = np.where(self.alignable)[0]
        assert len(self.queries) * (self.Ng - 1) == EXPECTED_PAIRS[bench]

    def gallery_mask(self, arm='primary'):
        return self.alignable.copy()

    def references(self):
        # Historical T370 per-query arrays include nine extra SCOPe targets.
        # Re-evaluate their raw scores on this gallery before pairing them.
        return {}


def report(pq, es, tag, extra, refs=None):
    """Save per-query values and full precision log receipts, one record per panel."""
    dest = OUT / 'perq' / es.bench
    dest.mkdir(parents=True, exist_ok=True)
    p = dest / f'{tag}.npz'
    np.savez(p, perq=pq, queries=np.asarray(es.queries), labels=es.labels)
    records = C.report_cells('T548_RESULT', pq, es, es.panel_draws(),
                             es.references() if refs is None else refs,
                             dict(tag=tag, perq=str(p), label_receipt=es.label_receipt,
                                  gallery_domains=es.Ng,
                                  excluded_no_coords_ids=es.excluded_ids, **extra))
    C.save_json(OUT / 'results' / es.bench / f'{tag}.json', records)
    return records


def coverage(es, scores):
    seen = np.isfinite(scores)
    nonself = seen.copy()
    nonself[np.arange(len(es.queries)), es.qi] = False
    diff_fold = es.fold_arr[None, :] != es.fold_arr[es.qi, None]
    return dict(listed_nonself_pairs=int(nonself.sum()),
                expected_exhaustive_nonself_pairs=EXPECTED_PAIRS[es.bench],
                queries_with_hits=int(nonself.any(1).sum()),
                queries_with_lt5_diff_fold_listed=int(((nonself & diff_fold).sum(1) < 5).sum()))


# ---------------------------------------------------------------------------
# cell registry
# ---------------------------------------------------------------------------
def stock_cells():
    """Every requested stock control, including both native ranking statistics."""
    cells = []
    for bench in ('scope', 'cath'):
        for at in (0, 2):
            for bits in (0, 1):
                for bias in ((1, 0) if bench == 'scope' else (1,)):
                    for search in ('exh', 'pref'):
                        cells.append(dict(bench=bench, alignment_type=at, structure_bits=bits,
                                          comp_bias=bias, search=search))
        cells.append(dict(bench=bench, alignment_type=1, structure_bits=1, comp_bias=1, search='exh'))
    return cells


def stock_tag(cell):
    return ('fs_type{alignment_type}_sb{structure_bits}_cb{comp_bias}_{search}').format(**cell)


def sw_cells():
    """0p Gotoh-SW cells: variant x arm x candset x aa.

    variant sw     : unsuperposed 1-pass Gotoh SW (csls)
    variant swrev  : Foldseek-matched fwd-rev + window-W comp-bias (unsuperposed)
    variant swrev3d: Foldseek-matched fwd-rev * sqrt(alnLDDT * alnTMscore)
    """
    cells = []
    for bench in ('scope', 'cath'):
        for arm in ARMS:
            for cand in ('exh', 'sl1000'):
                for aa in (0.0, 1.4):
                    for var in ('sw', 'swrev', 'swrev3d'):
                        cells.append(dict(bench=bench, arm=arm, candset=cand, aa=aa,
                                          variant=var, csls=0.0, cb_window=40))
    return cells


def sw_tag(c):
    tag = f"sw_{c['variant']}_{c['arm']}_{c['candset']}_aa{int(round(c['aa']*10)):02d}"
    if c['variant'] == 'sw' and c.get('csls', 0.0):
        tag += f"_csls{int(round(c['csls']*10)):02d}"
    if c['variant'] == 'swrev' and c.get('cb_window', 40) != 40:
        tag += f"_w{c['cb_window']}"
    return tag


def lol_cells():
    """Stock-LoLAlign (.so) cells.

    arm 3di  : exact stock unary 2.1*M3Di[q][t] (mode5) + stock-scaled AA matrix
               (aa=1.4 stock-equivalent; aa=0.0 no-AA), candset exh or fspref (k=1000).
    arm 0p   : normalized cosine unary 55cos-22 via p_pos=D,q_neg=1 + sqrt(22) coord,
               aa term = aa_weight * BLOSUM62.inc integers, candset exh or sl{300,400,1000}.
    md 0/1   : --lolalign-multidomain semantics.
    """
    cells = []
    for bench in ('scope', 'cath'):
        for md in (0, 1):
            for aa in (0.0, 1.4):
                cells.append(dict(bench=bench, arm='3di', md=md, aa=aa, candset='exh', k=0))
                cells.append(dict(bench=bench, arm='3di', md=md, aa=aa, candset='fspref', k=1000))
                for arm in ARMS:
                    cells.append(dict(bench=bench, arm=arm, md=md, aa=aa, candset='exh', k=0))
                    for k in KS:
                        cells.append(dict(bench=bench, arm=arm, md=md, aa=aa,
                                          candset=f'sl{k}', k=k))
    return cells


def lol_tag(c):
    aa = int(round(c['aa'] * 10))
    return f"lol_{c['arm']}_md{c['md']}_aa{aa:02d}_{c['candset']}"


def all_cells():
    return (['stock'] * len(stock_cells()), ['sw'] * len(sw_cells()), ['lol'] * len(lol_cells()))


# ---------------------------------------------------------------------------
# coords / features
# ---------------------------------------------------------------------------
def read_coords_full(path):
    """coords bin -> names, x, y, z, aa (str), s3di (str), in file order."""
    names, xs, ys, zs, aas, s3s = [], [], [], [], [], []
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<i', f.read(4))
        for _ in range(n):
            (k,) = struct.unpack('<i', f.read(4))
            names.append(f.read(k).decode())
            (L,) = struct.unpack('<i', f.read(4))
            xs.append(np.frombuffer(f.read(4 * L), np.float32).copy())
            ys.append(np.frombuffer(f.read(4 * L), np.float32).copy())
            zs.append(np.frombuffer(f.read(4 * L), np.float32).copy())
            aas.append(f.read(L).decode())
            s3s.append(f.read(L).decode())
    return names, xs, ys, zs, aas, s3s


def b62_matrix():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blosum62_shared import load_b62_raw
    src = Path(os.environ.get('T548_B62_INC', str(OUT / 'prep/blosum62.inc')))
    if not src.exists():
        src = Path(os.environ.get('FOLDSEEK_B62_INC', str(REPO / 'src/blosum62.inc')))
    return np.ascontiguousarray(load_b62_raw(src), np.float32)


def stock_scaled_b62(with_x=False):
    """Stock Foldseek subMatAA: round(1.4 * (lambda / ln 2) * s_halfbit).

    blosum62.out stores 1/2-bit log-odds scores `s`, `# Background`, and `# Lambda: 0.34657`.
    MMseqs2 SubstitutionMatrix.cpp:414 converts `P_ij = exp(lambda * s_ij) * p_i * p_j`,
    so `BaseMatrix::generateSubMatrix` computes `bitFactor * (lambda / ln 2) * s_ij` rounded +-0.5.
    Returned in our B62_ORDER row/col indexing; with_x appends the stock X row/col
    at index 20 (stock blosum62.out is a 21-letter alphabet and mapSequence sends
    unknown residues to the X slot).
    """
    path = Path(os.environ.get('FOLDSEEK_B62', str(OUT / 'prep/blosum62_stock.out')))
    if not path.exists():
        path = Path((_P("FOLDSEEK") + '/lib/mmseqs/data/blosum62.out'))
    letters, rows, pback, lam = None, [], None, 0.34657
    for line in Path(path).read_text().splitlines():
        if line.startswith('# Background'):
            pback = np.array([float(x) for x in line.split(':')[1].split()], np.float64)
        elif line.startswith('# Lambda'):
            lam = float(line.split(':')[1].strip())
        elif line.startswith('#'):
            continue
        elif letters is None:
            letters = line.split()
        else:
            p = line.split()
            if len(p) > 1:
                rows.append([float(x) for x in p[1:]])
    M = np.asarray(rows, np.float64)
    assert M.shape == (21, 21) and pback is not None and len(pback) == 21
    sm = (lam / np.log(2.0)) * M
    sub = 1.4 * sm
    sub = np.where(sub < 0, sub - 0.5, sub + 0.5).astype(np.int32).astype(np.float32)
    idx = [letters.index(c) if c in letters else letters.index('X') for c in B62_ORDER]
    if with_x:
        idx.append(letters.index('X'))
    return np.ascontiguousarray(sub[np.ix_(idx, idx)], np.float32)


def _db_entries(base):
    idx = {}
    for line in open(str(base) + '.index'):
        k, o, l = line.split()
        idx[int(k)] = (int(o), int(l))
    dat = open(str(base), 'rb').read()
    return {k: dat[o:o + l] for k, (o, l) in idx.items()}


def _ca_read(entry, L):
    """Decode one foldseek `_ca` entry (Coordinate16): int32 start + int16
    cumulative diffs per axis at milli-Angstrom, raw float32 on overflow."""
    if len(entry) >= 12 * L:
        a = np.frombuffer(entry[:12 * L], np.float32)
        return a[:L].copy(), a[L:2 * L].copy(), a[2 * L:3 * L].copy()
    out = np.empty(3 * L, np.float32)
    off = 0
    for ax in range(3):
        start = int(np.frombuffer(entry[off:off + 4], np.int32)[0]); off += 4
        d = np.frombuffer(entry[off:off + 2 * (L - 1)], np.int16).astype(np.int64); off += 2 * (L - 1)
        v = np.empty(L, np.int64); v[0] = start
        v[1:] = start + np.cumsum(d, dtype=np.int64)
        out[ax * L:(ax + 1) * L] = v / 1000.0
    return out[:L], out[L:2 * L], out[2 * L:3 * L]


def db_bench(bench, names=None):
    """Stock-db-derived bench arrays for mode5 LoLAlign parity/scoring.

    The frozen binary's `lolalign` reads sequences/coords from its own db, whose
    residue sets resolve modified residues (HYP->P, PCA->E, ...) and differ from
    our prep bins on ~18% of domains. Exact stock reproduction therefore needs
    the db's own inputs. Returns (bench_namespace, s3di_feats).
    """
    from types import SimpleNamespace
    base = str(OUT / 'prep/db' / f'{bench}_target')
    hdr = {k: v.rstrip(b'\x00').split()[0].decode() for k, v in _db_entries(base + '_h').items()}
    aa_d = _db_entries(base)
    ss_d = _db_entries(base + '_ss')
    ca_d = _db_entries(base + '_ca')
    name2key = {v: k for k, v in hdr.items()}
    if names is None:
        # _h can carry more keys than the sequence db (foldseek stores per-file
        # headers); the canonical entry set is the aa db's key list.
        names = [hdr[k] for k in sorted(aa_d) if k in hdr]
    b62m = {c: i for i, c in enumerate(B62_ORDER)}
    s3m = {c: i for i, c in enumerate(THREEDI_ORDER)}
    xs, ys, zs, aas, sss, lens = [], [], [], [], [], []
    for nm in names:
        k = name2key[nm]
        a = aa_d[k].rstrip(b'\x00').rstrip(b'\n').decode()
        s = ss_d[k].rstrip(b'\x00').rstrip(b'\n').decode()
        L = len(a)
        assert L == len(s), (bench, nm, L, len(s))
        x, y, z = _ca_read(ca_d[k], L)
        xs.append(x); ys.append(y); zs.append(z)
        aas.append(np.array([b62m.get(c, 20) for c in a], np.int32))
        sss.append(np.array([s3m.get(c, 0) for c in s], np.float32).reshape(-1, 1))
        lens.append(L)
    bd = SimpleNamespace(names=list(names), di={n: i for i, n in enumerate(names)},
                         x=xs, y=ys, z=zs, aa=aas,
                         lengths=np.asarray(lens, np.int32), N=len(names))
    return bd, sss


def feat_matrix(bench, arm, normalize=True, csls_bias=None):
    """Per-domain (L, D) float32 arrays from the T526 feature bin.

    normalize=True scales each residue row to unit L2 norm (for 55*cos unary).
    """
    bin_path = DATA / f'queue_v2/T526/bins/{bench}/feat_{arm}_d{C.DIM[arm]}.bin'
    raw = np.frombuffer(bin_path.read_bytes(), np.float32)
    D = C.DIM[arm]
    assert raw.size % D == 0
    feats = []
    off = 0
    for sid, L in C.T425.read_coords_bin(C.COORDS[bench]):
        L = int(L)
        a = np.ascontiguousarray(raw[off * D:(off + L) * D].reshape(L, D))
        off += L
        if normalize:
            nrm = np.sqrt((a * a).sum(1, keepdims=True))
            a = a / np.maximum(nrm, 1e-8)
        feats.append(np.ascontiguousarray(a, np.float32))
    assert off * D == raw.size
    return feats


def lol_feats(bench, arm, aa_mode):
    """Feature arrays + (p_pos, q_neg) + b62 matrix + desc for the .so.

    0p arms: (L, D+1) float32; first D cols = unit-normalized feats * sqrt(55),
             last col = sqrt(22); p_pos=D, q_neg=1  ->  pos.pos - neg.neg = 55cos - 22.
    arm 3di: (L, 1) float32 = 3Di letter id (mode5 exact 2.1*M3Di), p_pos=1, q_neg=0.
    """
    if arm == '3di':
        sq = np.load(T536 / 'prep' / f'{bench}_seqs.npz')
        s3_full, off = sq['s3di'], sq['offsets']
        feats = [np.ascontiguousarray(s3_full[off[i]:off[i + 1]].reshape(-1, 1), np.float32)
                 for i in range(len(off) - 1)]
        return feats, 1, 0, '3di_mode5(2.1*M3Di asym)'
    feats = feat_matrix(bench, arm, normalize=True)
    D = C.DIM[arm]
    s55, s22 = np.float32(np.sqrt(55.0)), np.float32(np.sqrt(22.0))
    out = []
    for a in feats:
        g = np.empty((a.shape[0], D + 1), np.float32)
        g[:, :D] = a * s55
        g[:, D] = s22
        out.append(np.ascontiguousarray(g))
    return out, D, 1, f'{arm}_norm*sqrt55+sqrt22(p{D},q1)'


class BenchData:
    """coords bin xyz + AA (int) + names for the alignable gallery of one bench."""
    def __init__(self, bench, three_di=False):
        self.bench = bench
        prep = OUT / 'prep'
        path = prep / f'coords_{bench}_{"3di" if three_di else "0p"}.bin'
        names, xs, ys, zs, aas, s3s = read_coords_full(path)
        aa_map = np.full(256, 19, np.int32)   # unknown -> X slot
        for i in range(20):
            aa_map[ord(B62_ORDER[i])] = i
        self.names = names
        self.di = {nm: i for i, nm in enumerate(names)}
        self.x, self.y, self.z = xs, ys, zs
        self.aa = [aa_map[np.frombuffer(a.encode(), np.uint8)] for a in aas]
        self.lengths = np.array([len(a) for a in xs], np.int32)
        assert (self.lengths <= 2048).all(), 'LoLWorker(2048) would overflow'
        self.N = len(names)


class LolRunner:
    """ctypes wrapper over run_lol_var_lorentz_t548_omp (md0/md1 + mode5)."""
    def __init__(self, bench_data, feats, threads, lib=LIB):
        os.environ['OMP_NUM_THREADS'] = str(threads)
        self.lib = ctypes.CDLL(str(lib))
        self.b = bench_data
        self.feats = feats
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int)
        n = len(bench_data.names)
        ptr = lambda arrs, t: (ctypes.c_void_p * n)(*[a.ctypes.data for a in arrs])
        self.xp, self.yp, self.zp = ptr(self.b.x, fp), ptr(self.b.y, fp), ptr(self.b.z, fp)
        self.aap, self.vp = ptr(self.b.aa, ip), ptr(self.feats, fp)
        fn = self.lib.run_lol_var_lorentz_t548_omp
        fn.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_void_p]
        fn.restype = None

    def score(self, q_ids, cand_lists, p_pos, q_neg, aa_weight, b62,
              cand_seeds=10, refine_seeds=3, multi_domain=0, mode=0):
        q = np.ascontiguousarray(q_ids, np.int32)
        off = np.zeros(len(q) + 1, np.int32)
        off[1:] = np.cumsum([len(c) for c in cand_lists])
        cand = np.ascontiguousarray(np.concatenate(cand_lists) if len(cand_lists) else [], np.int32)
        out = np.zeros(int(off[-1]), np.float32)
        self.lib.run_lol_var_lorentz_t548_omp(
            len(q), q.ctypes.data, off.ctypes.data, cand.ctypes.data,
            ctypes.addressof(self.xp), ctypes.addressof(self.yp), ctypes.addressof(self.zp),
            ctypes.addressof(self.aap), ctypes.addressof(self.vp),
            self.b.lengths.ctypes.data, b62.ctypes.data,
            int(p_pos), int(q_neg), int(mode), 0.0, 0.0, 0.0,
            int(cand_seeds), int(refine_seeds), 0.0, 0.0, float(aa_weight),
            int(multi_domain), out.ctypes.data)
        return out, off


# ---------------------------------------------------------------------------
# candidate sets
# ---------------------------------------------------------------------------
def gallery_index(es):
    """BenchData row index (0..Ng-1) for every alignable domain, in EvalSet order."""
    bd_names = [sid for sid in C.T425.read_coords_bin(C.COORDS[es.bench])]
    return np.asarray([i for i, sid in enumerate(es.ids) if sid in set(bd_names)]), bd_names


def exhaustive_cands(bd, q_names):
    """All gallery domains except self, per query (bd index space)."""
    all_idx = np.arange(bd.N, dtype=np.int32)
    return [np.delete(all_idx, bd.di[q]) for q in q_names]


def block32_cands(bd, es, arm, k):
    """Top-k of the 0p Stage-1 block32 score matrix per query (bd index space).

    block32_scores.npy is (n_queries, N_manifest) in EvalSet ids order; restrict
    to alignable gallery, drop self, take the top-k by score.
    """
    path = DATA / f'queue_v2/T470/stage1/{es.bench}/{arm}/block32_scores.npy'
    S = np.load(path, mmap_mode='r')
    lists = []
    for r, q in enumerate(es.queries):
        row = np.array(S[r][es.alignable], dtype=np.float32)
        qi = np.where(es.gi == es.di[q])[0][0]
        row[qi] = -np.inf
        k_ = min(k, len(row) - 1)
        top = np.argpartition(-row, k_)[:k_]
        lists.append(top[np.argsort(-row[top])].astype(np.int32))
    return lists


def fspref_cands(bd, es, bench):
    """Foldseek prefilter (-s 9.5 --max-seqs 1000) candidate lists (bd index space).

    The npz's `targets` array gives its own index space's domain names; remap
    into the caller's bd.di space (coords-bin vs stock-db orders differ on
    cath though identical on scope).
    """
    p = OUT / 'prep' / f'fspref_{bench}.npz'
    z = np.load(p)
    flat, off = z['cand'], z['offsets']
    queries = [x.decode() if isinstance(x, bytes) else str(x) for x in z['queries']]
    assert queries == list(es.queries)
    tgt = [x.decode() if isinstance(x, bytes) else str(x) for x in z['targets']]
    perm = np.asarray([bd.di[nm] for nm in tgt], np.int32)
    return [perm[flat[off[r]:off[r + 1]]].astype(np.int32) for r in range(len(queries))]
