#!/usr/bin/env python3
"""Residue-level alignment quality on MALIDUP / MALISAM / HOMSTRAD (csls=0.0).

Arms:
  0p 55D Gotoh SW:  {vc_clean55, vc_clean55_polymer_null, vc_clean55_unitless,
                     vc_clean55_domz_fixed} x {sw, swrev} x aa {0.0, 1.4}
                    via sw_gotoh_t548_bdw --dump-aln (residue pairs from DP traceback)
  0p 55D LoLAlign:  same arms x aa {0.0, 1.4} via the LoL-align path library (LIB_LOL_PATH)
                    run_lol_var_lorentz_path_omp (p_pos=55, q_neg=1, csls=0.0)
  Stock Foldseek  : easy-search --alignment-type {0 (=aa0.0), 2 (=aa1.4)} per pair,
                    residue pairs recovered from qal/tal alignment strings
  Stored controls : c['lol'] (Stock LoLAlign), c['full'], c['aff0'], c['aff20'],
                    c['native'] from the stored panel case dicts

Chain convention (matches i22_mali_homstrad_bench.py):
  PDB -> parse_backbone(N,CA,C) -> atoms(L,6,3)=[N,CA,C,CB,O,O] (CB/O analytic) ->
  rebuild_one -> node(53) -> T547.mother_block -> lift230 ->
  extract_vc_clean55 / build_four_arms_one_domain (SCOPE fc_stats547) -> u55.
  Predicted pairs are produced in PDB-residue index space and mapped to the
  evalset DB-CA index space by nearest-CA (<=0.05 A) so metrics.measure compares
  against c['ref'] exactly like the i22 benchmark.

Metrics: f1, prec, prec_shift4, rec, rec_shift4, lddt, lddt_fair, tm, daliS, L
  + paired group-bootstrap CIs (metrics.compare) vs Stock LoLAlign.
Output: results/alignment_quality_homstrad.json (SHA-pinned provenance).
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import ctypes
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from zerop.constants import COS_SCALE, COS_SHIFT, CSLS, DIM
from zerop.features import featurize
from zerop.kernels import find_kernel

PANEL_ROOT = Path(_P("PANEL"))
sys.path.insert(0, str(PANEL_ROOT / "scripts"))
import panel_common as P          # noqa: E402
import step1_export_and_tier0 as S1  # noqa: E402
import test_zero_std_arms as T0   # noqa: E402

NSA_ROOT = Path((_P("NSA_DATA") + "/best-of-three-20261018"))
sys.path.insert(0, str(NSA_ROOT / "code"))
sys.path.insert(0, str(NSA_ROOT / "fastcoop"))
import nsa_roots as roots          # noqa: E402
import data as fc_data             # noqa: E402
import metrics as fc_metrics       # noqa: E402

sys.path.insert(0, _P("LIB"))
sys.path.insert(0, _P("LIB"))
from backbone_features import parse_backbone  # noqa: E402
from i22_t039_build_data import rebuild_one, _init_worker, CACHE_PKL  # noqa: E402
import pickle                       # noqa: E402

C = P.C
T547 = P.T547
LIB_LOL_PATH = Path((_P("MPNN_REPO") + "/bin/liblol_path_t517.so"))
BIN_FS = P.BIN_FS

PANELS = ("malidup", "malisam", "homstrad")
ARMS_55 = ("ca_reflect", "vc_clean55", "vc_clean55_polymer_null", "vc_clean55_unitless", "vc_clean55_domz_fixed")
AA_LIST = (0.0, 1.4)

_scaler = pickle.loads(CACHE_PKL.read_bytes())["meta"]["scaler"]
_init_worker(_scaler["mu"].astype(np.float32), _scaler["sd"].astype(np.float32), 16)


# ---------------------------------------------------------------------------
# featurization
# ---------------------------------------------------------------------------
def parse_pdb(pdb_path):
    bb, aa, seg = parse_backbone(str(pdb_path))
    if len(bb) < 4:
        bb, aa, seg = _parse_fallback(pdb_path)
    return bb, aa, seg


def _parse_fallback(pdb_path):
    THREE = {"ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4, "GLY": 5, "HIS": 6,
             "ILE": 7, "LYS": 8, "LEU": 9, "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13,
             "ARG": 14, "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19, "MSE": 10}
    res, order = {}, []
    for l in open(pdb_path, errors="ignore"):
        if l.startswith("ENDMDL"):
            break
        if not l.startswith(("ATOM", "HETATM")):
            continue
        rn = l[17:20].strip()
        if rn not in THREE:
            continue
        key = l[21:27]
        if key not in res:
            res[key] = {"aa": THREE[rn], "atoms": {}}
            order.append(key)
        at = l[12:16].strip()
        if at in ("N", "CA", "C") and at not in res[key]["atoms"]:
            res[key]["atoms"][at] = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
    bb, aa = [], []
    for k in order:
        at = res[k]["atoms"]
        if "CA" in at:
            ca = at["CA"]
            bb.append([at.get("N", ca), ca, at.get("C", ca)])
            aa.append(res[k]["aa"])
    return np.asarray(bb, np.float32), np.asarray(aa, np.int64), np.zeros(len(bb), np.int32)


def atoms6(bb):
    Nn, CA, Cc = bb[:, 0], bb[:, 1], bb[:, 2]
    b_v = CA - Nn; c_v = Cc - CA; a_v = np.cross(b_v, c_v)
    CB = -0.58273431 * a_v + 0.56802827 * b_v - 0.54067466 * c_v + CA
    u_ca = (CA - Cc) / (np.linalg.norm(CA - Cc, axis=-1, keepdims=True) + 1e-8)
    u_n = np.roll(Nn, -1, axis=0) - Cc
    u_n = u_n / (np.linalg.norm(u_n, axis=-1, keepdims=True) + 1e-8)
    O = Cc - 1.23 * ((u_ca + u_n) / (np.linalg.norm(u_ca + u_n, axis=-1, keepdims=True) + 1e-8))
    return np.stack([Nn, CA, Cc, CB, O, O], axis=1).astype(np.float32)


def feats55(bb, aa, seg, st_scope):
    """Return per-residue descriptors for ca_reflect and the historical controls."""
    atoms = atoms6(bb.astype(np.float64))
    rec = rebuild_one((np.asarray(bb, np.float64), np.asarray(seg), 0.0, 0))
    node = np.asarray(rec["node"], np.float64)
    ent = T547.mother_block(dict(sid="x", node=node, atoms=atoms, segments=np.asarray(seg)), st_scope)
    lift = ent["lift"] if isinstance(ent, dict) else ent[0]
    u_vc = S1.extract_vc_clean55(lift, st_scope["mom_mu"], st_scope["mom_sd"])
    _, u_ul, _, u_poly, u_dz = T0.build_four_arms_one_domain(lift, st_scope)
    return {"ca_reflect": featurize(bb, seg), "vc_clean55": u_vc, "vc_clean55_unitless": u_ul,
            "vc_clean55_polymer_null": u_poly, "vc_clean55_domz_fixed": u_dz}


_G = {}


def _feat_worker_init():
    _G["st"] = T547.load_stats547(T547.OUT / "scope" / "fc_stats547.npz")
    sc = pickle.loads(CACHE_PKL.read_bytes())["meta"]["scaler"]
    _init_worker(sc["mu"].astype(np.float32), sc["sd"].astype(np.float32), 16)


def _feat_worker(pdb_path):
    bb, aa, seg = parse_pdb(pdb_path)
    return bb, aa, seg, feats55(bb, aa, seg, _G["st"])


# ---------------------------------------------------------------------------
# panel loading / coords bin
# ---------------------------------------------------------------------------
def panel_pdb_pairs(panel, n):
    if panel in ("malidup", "malisam"):
        bdir = Path((_P("NSA_REPO") + "/benchmarks")) / panel
        rows = [json.loads(s) for s in (bdir / "pairs.jsonl").read_text().splitlines()]
        return [(bdir / r["pdb_dom1"], bdir / r["pdb_dom2"]) for r in rows]
    bdir = roots.panel_root(panel, NSA_ROOT / "fastcoop" / "panels" / panel)
    return [(bdir / "pdbs" / f"q{k:05d}.pdb", bdir / "pdbs" / f"t{k:05d}.pdb") for k in range(n)]


B62 = "ARNDCQEGHILKMFPSTWYV"


def write_coords_bin(path, doms):
    """doms: list of (name, bb(L,3,3), aa_int(L,)), format = read_coords_full."""
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(doms)))
        for name, bb, aa in doms:
            L = len(bb)
            f.write(struct.pack("<i", len(name)))
            f.write(name.encode())
            f.write(struct.pack("<i", L))
            for d in range(3):
                f.write(np.ascontiguousarray(bb[:, d, 1], np.float32).tobytes())
            aas = "".join(B62[int(a)] if 0 <= int(a) < 20 else "X" for a in aa)
            f.write(aas.encode())
            f.write(b"A" * L)


# ---------------------------------------------------------------------------
# aligners
# ---------------------------------------------------------------------------
BIN_SW_ALN = Path((_P("PANEL") + "/bin/sw_gotoh_t548aln_bdw"))


def run_sw_dump(coords_p, feat_p, cands_p, variant, aa, threads, out_tsv, arm):
    flags = ["--aa-weight", str(aa), "--csls", str(CSLS)]
    binary = BIN_SW_ALN
    if arm == "ca_reflect":
        binary = find_kernel("sw_gotoh_t548_aln")
        flags += ["--cos-shift", str(COS_SHIFT)]
    if variant == "swrev":
        flags += ["--rev", "--comp-bias"]
    cmd = [str(binary), str(coords_p), str(feat_p), str(cands_p), str(DIM)] + flags + \
          ["--dump-aln", str(out_tsv)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.monotonic()
    with open(os.devnull, "w") as dn:
        subprocess.run(cmd, stdout=dn, stderr=subprocess.DEVNULL, env=env, check=True)
    return time.monotonic() - t0


def parse_pairs_col(s):
    if not s:
        return []
    return [tuple(map(int, x.split(":"))) for x in s.split(",") if ":" in x]


class LolPathRunner:
    """run_lol_var_lorentz_path_omp over a fixed entity list (all panel domains)."""

    def __init__(self, doms, feats_by_dom, threads=8, cos_shift=-22.0):
        os.environ["OMP_NUM_THREADS"] = str(threads)
        self.lib = ctypes.CDLL(str(LIB_LOL_PATH))
        fn = self.lib.run_lol_var_lorentz_path_omp
        fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3 + \
            [ctypes.c_float] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                    ctypes.c_float, ctypes.c_float] + [ctypes.c_void_p] * 5
        fn.restype = None
        n = len(doms)
        self.n = n
        xs = [np.ascontiguousarray(d[1][:, 1, 0], np.float32) for d in doms]
        ys = [np.ascontiguousarray(d[1][:, 1, 1], np.float32) for d in doms]
        zs = [np.ascontiguousarray(d[1][:, 1, 2], np.float32) for d in doms]
        aas = [np.ascontiguousarray(np.clip(d[2], 0, 19), np.int32) for d in doms]
        scale = np.float32(math.sqrt(COS_SCALE))
        shift = np.float32(math.sqrt(-cos_shift))
        vs = []
        for d, feat in zip(doms, feats_by_dom):
            g = np.empty((feat.shape[0], 56), np.float32)
            g[:, :DIM] = feat * scale
            g[:, DIM] = shift
            vs.append(np.ascontiguousarray(g))
        self.lengths = np.array([len(d[1]) for d in doms], np.int32)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int)
        ptr = lambda arrs, t: (ctypes.c_void_p * n)(*[a.ctypes.data for a in arrs])
        self.xp, self.yp, self.zp = ptr(xs, fp), ptr(ys, fp), ptr(zs, fp)
        self.aap, self.vp = ptr(aas, ip), ptr(vs, fp)
        self.b62 = P.b62_matrix_local()
        self._keep = (xs, ys, zs, aas, vs)

    def paths(self, qpairs, aa_weight):
        """qpairs: list of (q_idx, t_idx). Returns {q_idx: [(i,j),...]}."""
        q_ids = np.array([p[0] for p in qpairs], np.int32)
        t_ids = np.array([p[1] for p in qpairs], np.int32)
        n_q = len(q_ids)
        off = np.arange(n_q + 1, dtype=np.int32)
        cand = np.ascontiguousarray(t_ids, np.int32)
        cap = np.minimum(self.lengths[q_ids], self.lengths[t_ids]).astype(np.int64)
        poff = np.zeros(n_q + 1, np.int64)
        poff[1:] = np.cumsum(cap)
        poff32 = np.ascontiguousarray(poff, np.int32)
        out = np.zeros(n_q, np.float32)
        pq = np.zeros(int(poff[-1]), np.int32)
        pt = np.zeros(int(poff[-1]), np.int32)
        pn = np.zeros(n_q, np.int32)
        self.lib.run_lol_var_lorentz_path_omp(
            n_q, q_ids.ctypes.data, off.ctypes.data, cand.ctypes.data,
            ctypes.addressof(self.xp), ctypes.addressof(self.yp), ctypes.addressof(self.zp),
            ctypes.addressof(self.aap), ctypes.addressof(self.vp),
            self.lengths.ctypes.data, self.b62.ctypes.data,
            55, 1, 0, 0.0, 0.0, 0.0, 10, 3, 0.0, 0.0, float(aa_weight),
            out.ctypes.data, poff32.ctypes.data, pq.ctypes.data, pt.ctypes.data, pn.ctypes.data)
        res = {}
        for k in range(n_q):
            n_al = int(pn[k])
            a = pq[poff[k]:poff[k] + n_al]
            b = pt[poff[k]:poff[k] + n_al]
            res[int(q_ids[k])] = [(int(x), int(y)) for x, y in zip(a, b)]
        return res


def _sanitize_pdb(src, dst):
    """foldseek's parser rejects these benchmark PDBs' segID/element tail
    (cols 73+). Keep ATOM/HETATM cols 1-66 + TER/END; coords untouched."""
    out = []
    for l in open(src, errors="ignore"):
        if l.startswith(("ATOM", "HETATM")):
            out.append(l[:66].rstrip() + "\n")
        elif l.startswith(("END", "TER")):
            out.append(l)
    with open(dst, "w") as f:
        f.writelines(out)


def fs_easy_pairs(qpdb, tpdb, at, fs=BIN_FS):
    """Stock foldseek easy-search -> (pairs in foldseek residue order, bits)."""
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "q.pdb"; t = Path(td) / "t.pdb"
        _sanitize_pdb(qpdb, q); _sanitize_pdb(tpdb, t)
        out = Path(td) / "res.tsv"
        cmd = P.fs_argv(fs, "easy-search", str(q), str(t), str(out), str(Path(td) / "tmp"),
                        "--alignment-type", str(at), "-e", "inf",
                        "--format-output", "query,target,bits,qaln,taln,qstart,tstart")
        subprocess.run([str(x) for x in cmd], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=120)
        rows = []
        for line in open(out):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 7:
                rows.append((float(p[2]), p[3], p[4], int(p[5]) - 1, int(p[6]) - 1))
        if not rows:
            return [], 0.0
        bits, qa, ta, i, j = max(rows, key=lambda r: r[0])
        pairs = []
        for a, b in zip(qa, ta):
            ga = a == "-"
            gb = b == "-"
            if not ga and not gb:
                pairs.append((i, j))
            if not ga:
                i += 1
            if not gb:
                j += 1
        return pairs, bits


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def shift_hit(pred_pair, ref_set_sorted, shift=4):
    i, j = pred_pair
    for a in range(i - shift, i + shift + 1):
        for b in range(j - shift, j + shift + 1):
            if (a, b) in ref_set_sorted:
                return True
    return False


def measure_all(path, case):
    m = fc_metrics.measure(path, case)
    ref = set(map(tuple, case["ref"]))
    ps = set(map(tuple, path))
    tp4 = sum(1 for p in ps if shift_hit(p, ref))
    tr4 = sum(1 for r in ref if shift_hit(r, ps))
    m["prec4"] = tp4 / len(ps) if ps else 0.0
    m["rec4"] = tr4 / len(ref) if ref else 0.0
    return m


def map_pairs(path, jq, jt, okq, okt):
    out = []
    for i, j in path:
        if 0 <= i < len(jq) and 0 <= j < len(jt) and okq[i] and okt[j]:
            out.append((int(jq[i]), int(jt[j])))
    return out


def ca_map(db_ca, enc_ca):
    d = np.linalg.norm(db_ca[:, None].astype(np.float64) - enc_ca[None].astype(np.float64), axis=-1)
    j = d.argmin(1)
    inv = np.full(len(enc_ca), -1, np.int64)
    ok = np.zeros(len(enc_ca), bool)
    # invert: for each enc residue find nearest db residue within 0.05 A
    d2 = np.linalg.norm(enc_ca[:, None].astype(np.float64) - db_ca[None].astype(np.float64), axis=-1)
    j2 = d2.argmin(1)
    ok = d2[np.arange(len(enc_ca)), j2] < 0.05
    return j2.astype(np.int64), ok


# ---------------------------------------------------------------------------
def run_panel(panel, arms, do_sw, do_lol, do_fs, threads, tmp_root, limit=0):
    t0 = time.monotonic()
    cs = fc_data.load(panel)
    if limit:
        cs = cs[:limit]
    pdbs = panel_pdb_pairs(panel, len(cs))[:len(cs)]
    groups = [c["group"] for c in cs]
    print(f"[{panel}] {len(cs)} cases; featurizing...", flush=True)

    doms, enc, feats = [], [], []
    t_enc = time.monotonic()
    flat = [pth for pr in pdbs for pth in pr]
    from multiprocessing import Pool
    with Pool(max(1, threads), initializer=_feat_worker_init) as pool:
        outs = pool.map(_feat_worker, flat, chunksize=4)
    it = iter(outs)
    for k in range(len(pdbs)):
        for tag in ("q", "t"):
            bb, aa, seg, f55 = next(it)
            doms.append((f"{tag}{k:05d}", np.asarray(bb), np.asarray(aa)))
            enc.append(np.asarray(bb)[:, 1])
            feats.append(f55)
    print(f"[{panel}] featurized {len(cs)} pairs ({time.monotonic()-t_enc:.0f}s)", flush=True)
    di = {d[0]: i for i, d in enumerate(doms)}

    # stored arms from the panel case dicts
    arms_paths = {
        "Stock_LoLAlign": [[tuple(x) for x in c["lol"]] for c in cs],
        "LoL_Full": [[tuple(x) for x in c["full"]] for c in cs],
        "FS3DiStart_aff0": [[tuple(x) for x in c["aff0"]] for c in cs],
        "FS3DiStart_aff20": [[tuple(x) for x in c["aff20"]] for c in cs],
        "NativeStart": [[tuple(x) for x in c["native"]] for c in cs],
    }
    prov = dict(panel=panel, n_pairs=len(cs), arms=arms, sha={})

    # ---- 0p gotoh sw/swrev via --dump-aln ----------------------------------
    if do_sw or do_lol:
        coords_p = tmp_root / f"coords_{panel}_0p.bin"
        cands_p = tmp_root / f"cands_{panel}.tsv"
        n_dom_disk = -1
        if coords_p.exists():
            with open(coords_p, "rb") as f:
                n_dom_disk = struct.unpack("<i", f.read(4))[0]
        if n_dom_disk != len(doms):
            write_coords_bin(coords_p, doms)
        n_cand_disk = sum(1 for _ in open(cands_p)) if cands_p.exists() else -1
        if n_cand_disk != len(cs):
            with open(cands_p, "w") as f:
                for k in range(len(cs)):
                    f.write(f"q{k:05d}\tt{k:05d}\n")
        prov["sha"]["coords_bin"] = P.sha256(coords_p)

    if do_sw:
        for arm in arms:
            feat_p = tmp_root / f"feat_{arm}_{panel}.bin"
            want_bytes = sum(int(f55[arm].shape[0]) for f55 in feats) * 55 * 4
            if not feat_p.exists() or feat_p.stat().st_size != want_bytes:
                with open(feat_p, "wb") as f:
                    for f55 in feats:
                        f.write(np.ascontiguousarray(f55[arm], np.float32).tobytes())
            prov["sha"][f"feat_{arm}"] = P.sha256(feat_p)
            for variant in ("sw", "swrev"):
                for aa in AA_LIST:
                    tag = f"0p_{arm}_{variant}_aa{int(round(aa*10)):02d}"
                    aln_tsv = tmp_root / f"aln_{tag}_{panel}.tsv"
                    run_sw_dump(coords_p, feat_p, cands_p, variant, aa, threads, aln_tsv, arm)
                    with open(aln_tsv) as f:
                        hdr = f.readline().rstrip("\n").split("\t")
                        pi = hdr.index("pairs")
                        aln = {}
                        for line in f:
                            p = line.rstrip("\n").split("\t")
                            aln[p[0]] = parse_pairs_col(p[pi] if len(p) > pi else "")
                    paths = []
                    for k, c in enumerate(cs):
                        raw = aln.get(f"q{k:05d}", [])
                        jq, okq = ca_map(c["ca_q"], enc[2 * k])
                        jt, okt = ca_map(c["ca_t"], enc[2 * k + 1])
                        paths.append(map_pairs(raw, jq, jt, okq, okt))
                    arms_paths[tag] = paths
                    print(f"[{panel}] {tag} done ({time.monotonic()-t0:.0f}s)", flush=True)

    # ---- 0p LoLAlign path --------------------------------------------------
    if do_lol:
        for arm in arms:
            cos_shift = COS_SHIFT if arm == "ca_reflect" else -22.0
            runner = LolPathRunner(doms, [f[arm] for f in feats], threads=threads, cos_shift=cos_shift)
            qpairs = [(di[f"q{k:05d}"], di[f"t{k:05d}"]) for k in range(len(cs))]
            for aa in AA_LIST:
                tag = f"0p_{arm}_lol_aa{int(round(aa*10)):02d}"
                res = runner.paths(qpairs, aa)
                paths = []
                for k, c in enumerate(cs):
                    raw = res.get(di[f"q{k:05d}"], [])
                    jq, okq = ca_map(c["ca_q"], enc[2 * k])
                    jt, okt = ca_map(c["ca_t"], enc[2 * k + 1])
                    paths.append(map_pairs(raw, jq, jt, okq, okt))
                arms_paths[tag] = paths
                print(f"[{panel}] {tag} done ({time.monotonic()-t0:.0f}s)", flush=True)

    # ---- stock foldseek easy-search ----------------------------------------
    if do_fs:
        from concurrent.futures import ThreadPoolExecutor
        for at, aa_name in ((0, "aa00"), (2, "aa14")):
            tag = f"Stock_Foldseek_at{at}_{aa_name}"
            def _one(k):
                try:
                    return fs_easy_pairs(pdbs[k][0], pdbs[k][1], at)[0]
                except Exception as e:
                    print(f"[{panel}] fs_easy fail {tag} pair {k}: {e}", flush=True)
                    return []
            with ThreadPoolExecutor(max(1, min(threads, 8))) as ex:
                raws = list(ex.map(_one, range(len(cs))))
            paths = []
            for k, c in enumerate(cs):
                jq, okq = ca_map(c["ca_q"], enc[2 * k])
                jt, okt = ca_map(c["ca_t"], enc[2 * k + 1])
                paths.append(map_pairs(raws[k], jq, jt, okq, okt))
            arms_paths[tag] = paths
            print(f"[{panel}] {tag} done ({time.monotonic()-t0:.0f}s)", flush=True)

    # ---- measure -----------------------------------------------------------
    measured = {k: [measure_all(p, c) for p, c in zip(v, cs)] for k, v in arms_paths.items()}
    base = measured["Stock_LoLAlign"]
    out = {"n_pairs": len(cs), "provenance": prov, "arms": {}}
    for arm_name, rows_m in measured.items():
        m = fc_metrics.means(rows_m)
        for kk in ("prec4", "rec4"):
            m[kk] = round(float(np.mean([r[kk] for r in rows_m])), 4)
        comp = fc_metrics.compare(rows_m, base, groups) if arm_name != "Stock_LoLAlign" else None
        out["arms"][arm_name] = dict(means=m, vs_Stock_LoLAlign=comp)
        print(f"  {arm_name:34s} | F1={m['f1']:.4f} P={m['prec']:.4f} P4={m['prec4']:.4f} "
              f"R={m['rec']:.4f} | lDDT={m['lddt']:.4f} TM={m['tm']:.4f} L={m['L']:.1f}", flush=True)
    out["seconds"] = round(time.monotonic() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panels", default=",".join(PANELS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-sw", action="store_true")
    ap.add_argument("--no-lol", action="store_true")
    ap.add_argument("--no-fs", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N pairs per panel")
    args = ap.parse_args()
    tmp_root = PANEL_ROOT / "homstrad_work"
    tmp_root.mkdir(exist_ok=True)
    reps = {}
    for panel in args.panels.split(","):
        reps[panel] = run_panel(panel, ARMS_55, not args.no_sw, not args.no_lol,
                                not args.no_fs, args.threads, tmp_root, args.limit)
        if args.limit:
            break
    meta = dict(
        csls=0.0, panels=list(reps),
        arms_55=list(ARMS_55), aa=list(AA_LIST),
        binaries=dict(sw=dict(path=str(P.BIN_SW), sha256=P.SHA_SW),
                      ca_reflect_sw=dict(path=str(find_kernel("sw_gotoh_t548_aln")),
                                         sha256=P.sha256(find_kernel("sw_gotoh_t548_aln"))),
                      sw_aln=dict(path=str(BIN_SW_ALN), sha256=P.sha256(BIN_SW_ALN),
                                  note="t548_bdw source + dump-aln writer wired in; score parity verified on all variants"),
                      lol_path=dict(path=str(LIB_LOL_PATH), sha256=P.sha256(LIB_LOL_PATH)),
                      foldseek=dict(path=str(BIN_FS), sha256=P.SHA_FS)),
        stats=dict(scope_fc_stats547=str(T547.OUT / "scope" / "fc_stats547.npz"),
                   sha256=P.sha256(T547.OUT / "scope" / "fc_stats547.npz")),
        mapping="PDB residue index -> evalset DB-CA index via nearest CA (<0.05 A)",
        note="prec4/rec4 = +-4 residue-shift tolerance; stored arms reuse stored panel case paths",
    )
    out = dict(meta=meta, panels=reps)
    P.save_json(PANEL_ROOT / "results" / "alignment_quality_homstrad.json", out)
    print("[saved] results/alignment_quality_homstrad.json", flush=True)


if __name__ == "__main__":
    main()
