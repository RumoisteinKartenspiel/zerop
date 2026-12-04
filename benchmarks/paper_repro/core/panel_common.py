#!/usr/bin/env python3
"""Shared helpers for the 0p Paper Panel A & Panel B apples-to-apples benchmark (csls=0.0)."""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import ctypes
import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(_P("MPNN_REPO"))
DATA = Path(_P("MPNN_DATA"))
sys.path.insert(0, str(REPO / "scripts"))

import t470_common as C  # noqa: E402
import t547_common as T547  # noqa: E402
import t548_common as T548  # noqa: E402

PANEL_ROOT = Path(os.environ.get("PANEL_ROOT", _P("PANEL")))
PREP_DIR = PANEL_ROOT / "prep"

DIMS = {
    "vc_clean55": 55,
    "vc_clean55_cathstats": 55,
    "vc_clean55_domz": 55,
    "vc_clean55_scopestats": 55,
    "n33_clean55": 88,
    "n33_clean55_domz": 88,
    # zero-corpus / cross-corpus / quantization control arms (export_vc55_extra2)
    "vc_clean55_raw_angstrom": 55,
    "vc_clean55_unitless": 55,
    "vc_clean55_null": 55,
    "vc_clean55_polymer_null": 55,
    "vc_clean55_polymer_exact": 55,
    "vc_clean55_domz_fixed": 55,
    "vc_clean55_cathstats_e2e": 55,
    "vc_clean55_int8": 55,
}
ARMS_0P = tuple(DIMS.keys())

# scope_q1000 is a second query panel over the SAME scope gallery:
# its coords, feature .bin files, foldseek dbs, and BenchData all resolve
# to the underlying "scope" data bench, while queries/candsets/results are
# namespaced under scope_q1000. scope_all is the full 11,202-query
# all-vs-all panel over the same gallery.
DATA_BENCH = {"scope_q1000": "scope", "scope_all": "scope"}


def data_bench(bench):
    return DATA_BENCH.get(bench, bench)

BIN_SW = REPO / "bin" / "sw_gotoh_t548_bdw"
LIB_LOL = REPO / "bin" / "liblol_var_lorentz_t548_bdw.so"
BIN_FS = PREP_DIR / "foldseek"

SHA_SW = "0a69506031b8a2c6b844398ca0080c495817d2e9f3eb12c00c6faa46cccffcab"
SHA_LOL = "3dcbcef46b3687eb29ea36c3250168ff4e8710ee3f29b06fadb348f570d9c31f"
SHA_FS = "a647ba1e30c4c3ab4aa78fdb03d8b019cc0912f8082b44d85218f8a9028bbdcd"

B62_ORDER = T548.B62_ORDER
THREEDI_ORDER = T548.THREEDI_ORDER
EXPECTED_PAIRS = T548.EXPECTED_PAIRS


def fs_argv(fs, *args):
    """foldseek argv with optional custom-loader prefix (FS_WRAP env).

    The prebuilt binary requires a newer glibc; on hosts with older glibc (e.g. 2.35) jobs set
    FS_WRAP='<syslibs>/ld-linux-x86-64.so.2 --library-path <syslibs>' so the
    same sha-pinned binary runs under a shipped loader. argv[0] stays the real
    binary so subprocess re-execs inherit the wrapper via /proc/self/exe.
    """
    wrap = os.environ.get("FS_WRAP", "").strip()
    return (wrap.split() if wrap else []) + [str(fs)] + [str(a) for a in args]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def save_json(path, obj):
    C.save_json(path, obj)


def emit(tag, obj):
    C.emit(tag, obj)


def l2n(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def coords_0p_path(bench):
    bench = data_bench(bench)
    p = PREP_DIR / f"coords_{bench}_0p.bin"
    if p.exists():
        return p
    return T548.OUT / "prep" / f"coords_{bench}_0p.bin"


def feat_bin_path(bench, arm):
    return PANEL_ROOT / f"feat_{arm}_{data_bench(bench)}.bin"


def b62_matrix_local():
    from blosum62_shared import load_b62_raw
    p = PREP_DIR / "blosum62.inc"
    if not p.exists():
        p = T548.OUT / "prep" / "blosum62.inc"
    if not p.exists():
        p = REPO / "src" / "blosum62.inc"
    return np.ascontiguousarray(load_b62_raw(p), np.float32)


def stock_scaled_b62_local(with_x=False):
    p = PREP_DIR / "blosum62_stock.out"
    if p.exists():
        os.environ["FOLDSEEK_B62"] = str(p)
    return T548.stock_scaled_b62(with_x=with_x)


class BenchDataLocal:
    """Alignable gallery coords + AA + names from coords_{bench}_0p.bin."""
    def __init__(self, bench):
        self.bench = bench
        path = coords_0p_path(bench)
        names, xs, ys, zs, aas, s3s = T548.read_coords_full(path)
        aa_map = np.full(256, 19, np.int32)
        for i in range(20):
            aa_map[ord(B62_ORDER[i])] = i
        self.names = names
        self.di = {nm: i for i, nm in enumerate(names)}
        self.x, self.y, self.z = xs, ys, zs
        self.aa = [aa_map[np.frombuffer(a.encode(), np.uint8)].copy() for a in aas]
        self.lengths = np.array([len(a) for a in xs], np.int32)
        assert (self.lengths <= 2048).all(), "LoLWorker(2048) overflow"
        self.N = len(names)


def _db_entries(base):
    idx = {}
    with open(str(base) + ".index") as f:
        for line in f:
            k, o, ln = line.split()
            idx[int(k)] = (int(o), int(ln))
    dat = open(str(base), "rb").read()
    return {k: dat[o:o + ln] for k, (o, ln) in idx.items()}


def db_bench_local(bench, names=None):
    """Stock-db-derived bench arrays from PREP_DIR/db/{bench}_target (dereferenced)."""
    bench = data_bench(bench)
    base = PREP_DIR / "db" / f"{bench}_target"
    if not Path(str(base) + "_h").exists():
        base = T548.OUT / "prep" / "db" / f"{bench}_target"
    base = str(base)
    hdr = {k: v.rstrip(b"\x00").split()[0].decode() for k, v in _db_entries(base + "_h").items()}
    aa_d = _db_entries(base)
    ss_d = _db_entries(base + "_ss")
    ca_d = _db_entries(base + "_ca")
    name2key = {v: k for k, v in hdr.items()}
    if names is None:
        names = [hdr[k] for k in sorted(aa_d) if k in hdr]
    b62m = {c: i for i, c in enumerate(B62_ORDER)}
    s3m = {c: i for i, c in enumerate(THREEDI_ORDER)}
    xs, ys, zs, aas, sss, lens = [], [], [], [], [], []
    for nm in names:
        k = name2key[nm]
        a = aa_d[k].rstrip(b"\x00").rstrip(b"\n").decode()
        s = ss_d[k].rstrip(b"\x00").rstrip(b"\n").decode()
        L = len(a)
        assert L == len(s), (bench, nm, L, len(s))
        x, y, z = T548._ca_read(ca_d[k], L)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        aas.append(np.array([b62m.get(c, 20) for c in a], np.int32))
        sss.append(np.array([s3m.get(c, 0) for c in s], np.float32).reshape(-1, 1))
        lens.append(L)
    bd = SimpleNamespace(
        names=list(names),
        di={n: i for i, n in enumerate(names)},
        x=xs, y=ys, z=zs, aa=aas,
        lengths=np.asarray(lens, np.int32),
        N=len(names),
    )
    return bd, sss


def feat_matrix_local(bench, arm, normalize=True):
    p = feat_bin_path(bench, arm)
    D = DIMS[arm]
    raw = np.frombuffer(p.read_bytes(), np.float32)
    assert raw.size % D == 0, (p, raw.size, D)
    feats = []
    off = 0
    for sid, L in C.T425.read_coords_bin(C.COORDS[data_bench(bench)]):
        L = int(L)
        a = np.array(raw[off * D:(off + L) * D].reshape(L, D), dtype=np.float32, copy=True)
        off += L
        if normalize:
            nrm = np.sqrt((a * a).sum(1, keepdims=True))
            a = a / np.maximum(nrm, 1e-8)
        feats.append(np.ascontiguousarray(a, np.float32))
    assert off * D == raw.size, (off * D, raw.size)
    return feats


def lol_feats_local(bench, arm):
    feats = feat_matrix_local(bench, arm, normalize=True)
    D = DIMS[arm]
    s55, s22 = np.float32(np.sqrt(55.0)), np.float32(np.sqrt(22.0))
    out = []
    for a in feats:
        g = np.empty((a.shape[0], D + 1), np.float32)
        g[:, :D] = a * s55
        g[:, D] = s22
        out.append(np.ascontiguousarray(g))
    return out, D, 1, f"{arm}_norm*sqrt55+sqrt22(p{D},q1,csls0)"


def candset_npz_path(bench, candset):
    sfx = {"scope_q1000": "_q1000", "scope_all": "_all"}.get(bench, "")
    if candset == "fspref":
        if bench == "scope_q1000":
            return PANEL_ROOT / "fspref_3di_scope_q1000.npz"
        if bench == "scope_all":
            return PANEL_ROOT / "fspref_3di_scope_all.npz"
        p_true = PANEL_ROOT / f"fspref_3di_{bench}.npz"
        if p_true.exists():
            return p_true
        p = PREP_DIR / f"fspref_{bench}.npz"
        return p if p.exists() else (T548.OUT / "prep" / f"fspref_{bench}.npz")
    if candset == "tier0_matched_kq":
        return PANEL_ROOT / f"tier0_matched_kq_{data_bench(bench)}{sfx}.npz"
    if candset == "tier0_k1000":
        return PANEL_ROOT / f"tier0_k1000_{data_bench(bench)}{sfx}.npz"
    raise ValueError(f"Unknown shortlist candset: {candset}")


EXPECTED_PAIRS["scope_q1000"] = 999 * 11201
EXPECTED_PAIRS["scope_all"] = 11202 * 11201  # 125,473,602 non-self pairs


def make_evalset(bench):
    """EvalSet factory: 'scope_q1000'/'scope_all' custom; else T548.EvalSet."""
    if bench == "scope_q1000":
        return EvalSetScopeQ1000()
    if bench == "scope_all":
        return EvalSetScopeAll()
    return T548.EvalSet(bench)


class EvalSetScopeAll(T548.EvalSet):
    """SCOPe40 all-vs-all panel: every alignable domain is a query against the
    full 11,202-domain alignable gallery (125,473,602 non-self pairs, csls=0.0).

    Gallery/labels alignable mask are identical to the scope EvalSet; the query
    set is all alignable gallery domains in gallery (coords_0p) order.
    """

    def __init__(self):
        super().__init__("scope")
        self.queries = [self.ids[i] for i in self.gi]
        self.qi = self.gi.copy()
        self.cluster = self.fold_arr[self.qi]
        self.panels = {"all": np.ones(len(self.queries), bool)}
        self.bench = "scope_all"
        rec_p = DATA / "queue_v2" / "T341" / "prepared.json"
        self.label_receipt = dict(
            path=str(rec_p),
            sha256=C.sha(rec_p),
            levels=["Fam", "SFam", "Fold"],
            verified=True,
            n_queries_requested=len(self.queries),
            n_queries_alignable=len(self.queries),
            excluded_query_ids=[],
        )


class EvalSetScopeQ1000(T548.EvalSet):
    """SCOPe40 q1000 panel: T097's sealed 1,000-query list minus the single
    non-alignable query (d2mysb_, no 3D coords in coords_scope_t370.bin).

    Gallery/labels/excluded ids are identical to the q250 scope EvalSet;
    only the query set (999) and panel mask change.
    """

    def __init__(self):
        super().__init__("scope")
        import json as _json
        rec_p = DATA / "queue_v2" / "T097" / "scores" / "receipt.json"
        rec = _json.loads(rec_p.read_text())
        qs = rec["metadata"]["queries"]
        assert len(qs) == 1000
        keep = [q for q in qs if self.alignable[self.di[q]]]
        dropped = [q for q in qs if not self.alignable[self.di[q]]]
        assert len(keep) == 999 and dropped == ["d2mysb_"], (len(keep), dropped)
        self.queries_requested = qs
        self.excluded_query_ids = dropped
        self.queries = keep
        self.qi = np.array([self.di[q] for q in keep], dtype=np.int64)
        self.cluster = self.fold_arr[self.qi]
        self.panels = {"q1000": np.ones(len(keep), bool)}
        self.bench = "scope_q1000"
        self.label_receipt = dict(
            path=str(DATA / "queue_v2/T341/prepared.json"),
            sha256=C.sha(DATA / "queue_v2/T341/prepared.json"),
            levels=["Fam", "SFam", "Fold"],
            verified=True,
            query_list_receipt=dict(
                path=str(rec_p),
                sha256=C.sha(rec_p),
                source="T097 scores receipt metadata.queries (q250 + split_A 325 + split_B 425)",
            ),
            n_queries_requested=1000,
            n_queries_alignable=999,
            excluded_query_ids=dropped,
        )


def load_candset(bench, candset, bd, es):
    if candset == "exh":
        all_idx = np.arange(bd.N, dtype=np.int32)
        return [np.delete(all_idx, bd.di[q]) for q in es.queries]
    p = candset_npz_path(bench, candset)
    z = np.load(p)
    flat = np.array(z["cand"], dtype=np.int32, copy=True)
    off = np.array(z["offsets"], dtype=np.int64, copy=True)
    queries = [x.decode() if isinstance(x, bytes) else str(x) for x in z["queries"]]
    assert queries == list(es.queries), (candset, bench, "query mismatch")
    tgt = [x.decode() if isinstance(x, bytes) else str(x) for x in z["targets"]]
    perm = np.asarray([bd.di[nm] for nm in tgt], np.int32)
    return [perm[flat[off[r]:off[r + 1]]].astype(np.int32, copy=True) for r in range(len(queries))]


def coverage_stats(es, scores):
    return T548.coverage(es, scores)


def save_result(pq, es, tag, extra):
    dest_pq = PANEL_ROOT / "perq" / es.bench
    dest_pq.mkdir(parents=True, exist_ok=True)
    pq_path = dest_pq / f"{tag}.npz"
    np.savez(pq_path, perq=pq, queries=np.asarray(es.queries), labels=es.labels)
    records = C.report_cells(
        "PANEL_AB_RESULT",
        pq,
        es,
        es.panel_draws(),
        {},
        dict(
            tag=tag,
            perq=str(pq_path),
            label_receipt=es.label_receipt,
            gallery_domains=es.Ng,
            excluded_no_coords_ids=es.excluded_ids,
            csls=0.0,
            **extra,
        ),
    )
    save_json(PANEL_ROOT / "results" / es.bench / f"{tag}.json", records)
    return records
