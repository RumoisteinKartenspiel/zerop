#!/usr/bin/env python3
"""Shared zero-parameter featurization, batch aligners (csls=0.0), Kabsch TM/RMSD,
ROC5/AUROC, and cluster-bootstrap inference for the Multi-Domain Benchmark.

Strict rules enforced:
  - csls = 0.0 everywhere
  - 0 neural weights
  - 0 fitted dataset scalars for ca_reflect and the legacy unitless control
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import ctypes
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from zerop.constants import COS_SCALE, COS_SHIFT, CSLS, DIM
from zerop.features import featurize
from zerop.kernels import find_kernel, has_tmalign

REPO = Path(_P("MPNN_REPO"))
DATA = Path(_P("MPNN_DATA"))
PANEL_ROOT = Path(_P("PANEL"))
BENCH_DIR = PANEL_ROOT / "multidomain_bench"
CA_REFLECT_DATA = Path(os.environ.get("ZEROP_PARITY_DATA", PANEL_ROOT / "v2_ca_reflect"))

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(PANEL_ROOT / "scripts"))
import panel_common as P          # noqa: E402
import step1_export_and_tier0 as S1  # noqa: E402
import test_zero_std_arms as T0    # noqa: E402

SW_KERNEL = "sw_gotoh_t548_aln"
ITER2_KERNEL = "sw_gotoh_iter2"
LIB_LOL_ORIG = P.LIB_LOL
LIB_LOL_PATH = BENCH_DIR / "liblol_t548_path.so"
BIN_FS = P.BIN_FS

B62_ORDER = P.B62_ORDER  # "ARNDCQEGHILKMFPSTWYV"
THREEDI_ORDER = P.THREEDI_ORDER  # "ACDEFGHIKLMNPQRSTVWY"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "X": "ALA",
}
AA1_TO_B62 = {c: i for i, c in enumerate(B62_ORDER)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_binaries():
    for kernel in (SW_KERNEL, ITER2_KERNEL):
        if not has_tmalign(kernel):
            raise RuntimeError(f"{kernel} requires built-in 3D TM-score rescoring support")
    assert sha256(LIB_LOL_ORIG) == P.SHA_LOL, f"LoL sha mismatch: {LIB_LOL_ORIG}"
    assert sha256(BIN_FS) == P.SHA_FS, f"Foldseek sha mismatch: {BIN_FS}"
    assert LIB_LOL_PATH.exists(), f"Missing {LIB_LOL_PATH}"


# ---------------------------------------------------------------------------
# PDB parsing, writing, and strict 0-scalar 55D featurization
# ---------------------------------------------------------------------------
def parse_pdb_residues(path):
    """Parse observed standard backbone residues (N, CA, C all present) in file order.
    Returns list of dicts: {'key': (chain, resseq_int, icode), 'aa1': char, 'bb': (3,3) float64}.
    """
    order, tab, names = [], {}, {}
    seen_model = False
    for line in open(path, errors="replace"):
        if line.startswith("MODEL") and seen_model:
            break
        if line.startswith("ENDMDL"):
            break
        if line.startswith("MODEL"):
            seen_model = True
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        rn = line[17:20].strip()
        if line.startswith("HETATM") and rn != "MSE":
            continue
        if rn not in AA3_TO_1 and line.startswith("HETATM"):
            continue
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C"):
            continue
        try:
            rs_i = int(line[22:26])
        except ValueError:
            continue
        key = (line[21], rs_i, line[26])
        if key not in tab:
            tab[key] = {}
            names[key] = rn
            order.append(key)
        if atom not in tab[key]:
            tab[key][atom] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    out = []
    for k in order:
        if all(a in tab[k] for a in ("N", "CA", "C")):
            bb = np.array([tab[k]["N"], tab[k]["CA"], tab[k]["C"]], dtype=np.float64)
            aa1 = AA3_TO_1.get(names[k], "A")
            out.append({"key": k, "aa1": aa1, "bb": bb})
    return out


def compute_segments_covalent(bb, res_keys=None):
    """Segment IDs incrementing at physical backbone breaks (CA-CA not in (2.5, 4.5) A)
    or chain changes. If res_keys is provided with strict PDB numbering Mode='cath_t352',
    uses resSeq continuity when requested; physical CA-CA covalent check is universal.
    """
    L = len(bb)
    seg = np.ones(L, dtype=np.int32)
    ca = bb[:, 1]
    for i in range(1, L):
        d = float(np.linalg.norm(ca[i] - ca[i - 1]))
        ch_break = (res_keys is not None and res_keys[i][0] != res_keys[i - 1][0])
        if ch_break or not (2.4 <= d <= 4.5):
            seg[i:] += 1
    return seg


def atoms6(bb):
    """Analytic [N, CA, C, CB_virtual, O, O] from (L, 3, 3) backbone, 0 parameters."""
    Nn, CA, Cc = bb[:, 0], bb[:, 1], bb[:, 2]
    b_v = CA - Nn
    c_v = Cc - CA
    a_v = np.cross(b_v, c_v)
    CB = -0.58273431 * a_v + 0.56802827 * b_v - 0.54067466 * c_v + CA
    u_ca = (CA - Cc) / (np.linalg.norm(CA - Cc, axis=-1, keepdims=True) + 1e-8)
    u_n = np.roll(Nn, -1, axis=0) - Cc
    u_n = u_n / (np.linalg.norm(u_n, axis=-1, keepdims=True) + 1e-8)
    O = Cc - 1.23 * ((u_ca + u_n) / (np.linalg.norm(u_ca + u_n, axis=-1, keepdims=True) + 1e-8))
    return np.stack([Nn, CA, Cc, CB, O, O], axis=1).astype(np.float32)


def _legacy_partner_moments(bb, seg):
    atoms = atoms6(np.asarray(bb, dtype=np.float64))
    seg_i32 = np.asarray(seg, dtype=np.int32)
    part = P.C.T425.vc_partners(atoms, seg_i32)
    sep_f = P.C.T425.sep_values(part)[:, :, None]
    x_new = P.T547.new_partner_feats(atoms, seg_i32, part)
    raw20 = np.concatenate([part["p"], sep_f, x_new], axis=-1)[:, :, S1.SUB_CLEAN10]
    w = part["w"]
    p_bar = (w[:, :, None] * raw20).sum(1)
    p_rc = (w[:, :, None] * (raw20[:, :, S1.OFF_LP] * raw20[:, :, S1.OFF_CP])).sum(1)
    return p_bar, p_rc, part["valid"][:, None]


def _legacy_polymer_features(bb, seg):
    """Reproduce the pre-ca_reflect LoL-align calibration arm."""
    p_bar, p_rc, vmask = _legacy_partner_moments(bb, seg)
    mu, sd = T0.polymer_null_moments(len(bb))
    mu_r, mu_c = mu[S1.OFF_LP], mu[S1.OFF_CP]
    sd_r, sd_c = sd[S1.OFF_LP], sd[S1.OFF_CP]
    pr, pc = p_bar[:, S1.OFF_LP], p_bar[:, S1.OFF_CP]
    lin = np.where(vmask, (p_bar - mu) / sd / math.sqrt(10.0), 0.0)
    quad = np.where(vmask, (p_rc - mu_r * pc - mu_c * pr + mu_r * mu_c) / (sd_r * sd_c) / math.sqrt(45.0), 0.0)
    return S1.l2n(np.nan_to_num(np.concatenate([lin, quad], axis=1)).astype(np.float32))


def featurize_zero_scalar_55(bb, seg):
    """Return the ca_reflect descriptor and the legacy N/C unitless control."""
    u_poly = featurize(bb, seg)
    L = len(bb)
    p_bar, p_rc, vmask = _legacy_partner_moments(bb, seg)
    s10, s45 = math.sqrt(10.0), math.sqrt(45.0)
    # Legacy unitless control with pure geometric bounds.
    scale = np.array([1.0, 1.0, 1.0, 1.0, 8.0, 4.0, math.log1p(max(L, 2)), 1.0, 1.0, 1.0], dtype=np.float64)
    sc_r, sc_c = scale[S1.OFF_LP], scale[S1.OFF_CP]
    ul_lin = np.where(vmask, (p_bar / scale) / s10, 0.0)
    ul_quad = np.where(vmask, (p_rc / (sc_r * sc_c)) / s45, 0.0)
    u_ul = S1.l2n(np.nan_to_num(np.concatenate([ul_lin, ul_quad], axis=1)).astype(np.float32))
    return u_poly, u_ul


def _feat_one_job(item):
    name, bb, seg = item
    u_poly, u_ul = featurize_zero_scalar_55(bb, seg)
    return name, u_poly, u_ul


def featurize_entities_parallel(entities, workers=16):
    """entities: list of dict with keys 'name', 'bb' (L,3,3), 'seg' (L,), 'aa_str' (str).
    Adds 'u_poly' and 'u_ul' in-place and returns elapsed seconds.
    """
    t0 = time.monotonic()
    jobs = [(e["name"], e["bb"], e["seg"]) for e in entities]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(_feat_one_job, jobs, chunksize=8))
    for e, (nm, u_poly, u_ul) in zip(entities, outs):
        assert e["name"] == nm
        e["u_poly"] = u_poly
        e["u_ul"] = u_ul
    return time.monotonic() - t0


def write_clean_pdb(path, bb, aa_str, chain_id="A"):
    """Write standard N, CA, C, O (analytic O so DSSP/Foldseek see full backbone) PDB with resSeq 1..L."""
    at6 = atoms6(bb)  # [N, CA, C, CB, O, O]
    atom_names = (" N  ", " CA ", " C  ", " CB ", " O  ")
    atom_idxs = (0, 1, 2, 3, 4)
    lines = []
    serial = 1
    for i in range(len(bb)):
        aa1 = aa_str[i] if i < len(aa_str) else "A"
        rn = AA1_TO_3.get(aa1, "ALA")
        resseq = i + 1
        for anm, aidx in zip(atom_names, atom_idxs):
            if rn == "GLY" and anm == " CB ":
                continue
            x, y, z = float(at6[i, aidx, 0]), float(at6[i, aidx, 1]), float(at6[i, aidx, 2])
            el = anm.strip()[0]
            lines.append(
                f"ATOM  {serial:5d} {anm} {rn} {chain_id}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el:>2s}\n"
            )
            serial = (serial % 99999) + 1
    lines.append("TER\nEND\n")
    Path(path).write_text("".join(lines))


def write_coords_and_feats_bin(work_dir, entities):
    """Write coords.bin and feat_{polymer_null,unitless}.bin for sw_gotoh binaries."""
    coords_p = work_dir / "coords_0p.bin"
    feat_poly_p = work_dir / "feat_polymer_null.bin"
    feat_ul_p = work_dir / "feat_unitless.bin"
    with open(coords_p, "wb") as fc, open(feat_poly_p, "wb") as fp, open(feat_ul_p, "wb") as fu:
        fc.write(struct.pack("<i", len(entities)))
        for e in entities:
            nm = e["name"]
            bb = e["bb"]
            aa_s = e["aa_str"]
            L = len(bb)
            assert len(aa_s) == L
            fc.write(struct.pack("<i", len(nm)))
            fc.write(nm.encode("ascii"))
            fc.write(struct.pack("<i", L))
            ca = np.ascontiguousarray(bb[:, 1, :], dtype=np.float32)
            fc.write(np.ascontiguousarray(ca[:, 0]).tobytes())
            fc.write(np.ascontiguousarray(ca[:, 1]).tobytes())
            fc.write(np.ascontiguousarray(ca[:, 2]).tobytes())
            clean_aa = "".join(c if c in AA1_TO_B62 else "A" for c in aa_s)
            fc.write(clean_aa.encode("ascii"))
            fc.write(b"A" * L)  # placeholder slot ignored by 0p
            fp.write(np.ascontiguousarray(e["u_poly"], dtype=np.float32).tobytes())
            fu.write(np.ascontiguousarray(e["u_ul"], dtype=np.float32).tobytes())
    return coords_p, feat_poly_p, feat_ul_p


# ---------------------------------------------------------------------------
# Batch Aligners: 0p Gotoh SW, 0p/3Di LoLAlign, Stock Foldseek
# ---------------------------------------------------------------------------
def parse_pairs_str(s):
    if not s:
        return []
    return [tuple(map(int, x.split(":"))) for x in s.split(",") if ":" in x]


def run_0p_sw_cell(coords_p, feat_p, all_pairs_tsv, aln_pairs_tsv, variant, aa, threads, work_dir, tag):
    """Run 0p Gotoh SW (csls = 0.0 strictly enforced!).
    variant in {'sw', 'swrev3d', 'swrev3d_iter2'}.
    Returns (scores_dict[(q,t)->float], paths_dict[(q,t)->list[(i,j)]], elapsed_s).
    """
    flags = ["--aa-weight", str(aa), "--csls", str(CSLS), "--cos-shift", str(COS_SHIFT)]
    if variant in ("swrev", "swrev_iter2", "swrev3d", "swrev3d_iter2"):
        flags += ["--rev", "--comp-bias"]
    if variant in ("swrev3d", "swrev3d_iter2"):
        flags += ["--rescore3d"]
    if variant in ("swrev_iter2", "swrev3d_iter2"):
        kernel = ITER2_KERNEL
        flags += ["--iter2"]
    else:
        kernel = SW_KERNEL

    binary = find_kernel(kernel)
    tag = f"{tag}_ca_reflect"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    scores_out = work_dir / f"scores_{tag}.tsv"
    t0 = time.monotonic()
    if not (scores_out.exists() and scores_out.stat().st_size > 100):
        with open(scores_out, "w") as fout:
            subprocess.run(
                [str(binary), str(coords_p), str(feat_p), str(all_pairs_tsv), str(DIM), *flags],
                stdout=fout, stderr=subprocess.DEVNULL, env=env, check=True
            )
    scores = {}
    with open(scores_out) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            scores[(p[0], p[1])] = float(p[2])

    paths = {}
    if aln_pairs_tsv is not None:
        aln_out = work_dir / f"aln_{tag}.tsv"
        if not (aln_out.exists() and aln_out.stat().st_size > 100):
            with open(os.devnull, "w") as dn:
                subprocess.run(
                    [str(binary), str(coords_p), str(feat_p), str(aln_pairs_tsv), str(DIM), *flags,
                     "--dump-aln", str(aln_out)],
                    stdout=dn, stderr=subprocess.DEVNULL, env=env, check=True
                )
        with open(aln_out) as f:
            hdr = f.readline().rstrip("\n").split("\t")
            pi = hdr.index("pairs")
            si = hdr.index("sw_gotoh_dp")
            for line in f:
                p = line.rstrip("\n").split("\t")
                qn, tn = p[0], p[1]
                sc_aln = float(p[si])
                if (qn, tn) in scores:
                    assert abs(scores[(qn, tn)] - sc_aln) < 1e-3, (tag, qn, tn, scores[(qn, tn)], sc_aln)
                else:
                    scores[(qn, tn)] = sc_aln
                paths[(qn, tn)] = parse_pairs_str(p[pi] if len(p) > pi else "")
    return scores, paths, time.monotonic() - t0


def build_foldseek_db(pdb_dir, db_base, entities, threads=16):
    """Build Foldseek DB from clean PDBs and verify exact 1-to-1 residue count & <0.01 A CA parity."""
    subprocess.run(
        P.fs_argv(BIN_FS, "createdb", str(pdb_dir), str(db_base), "--threads", str(threads)),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    hdr = {k: v.rstrip(b"\x00").split()[0].decode().replace(".pdb", "")
           for k, v in P._db_entries(str(db_base) + "_h").items()}
    aa_d = P._db_entries(str(db_base))
    ss_d = P._db_entries(str(db_base) + "_ss")
    ca_d = P._db_entries(str(db_base) + "_ca")
    name2key = {v: k for k, v in hdr.items()}
    s3m = {c: i for i, c in enumerate(THREEDI_ORDER)}
    b62m = {c: i for i, c in enumerate(B62_ORDER)}

    fs_entries = {}
    max_ca_err = 0.0
    for e in entities:
        nm = e["name"]
        assert nm in name2key, f"Missing {nm} in Foldseek DB"
        k = name2key[nm]
        a_seq = aa_d[k].rstrip(b"\x00").rstrip(b"\n").decode()
        s_seq = ss_d[k].rstrip(b"\x00").rstrip(b"\n").decode()
        L = len(e["bb"])
        assert len(a_seq) == L and len(s_seq) == L, (nm, L, len(a_seq), len(s_seq))
        x, y, z = P.T548._ca_read(ca_d[k], L)
        ca_fs = np.stack([x, y, z], axis=1)
        ca_err = float(np.max(np.abs(ca_fs - e["bb"][:, 1, :])))
        max_ca_err = max(max_ca_err, ca_err)
        # PDB has %.3f formatting (0.0005 A) + Coordinate16 milli-Angstrom (0.001 A) -> <= 0.005 A
        assert ca_err < 0.02, f"CA coordinate mismatch on {nm}: {ca_err}"
        fs_entries[nm] = {
            "dbkey": k,
            "x": np.ascontiguousarray(x, np.float32),
            "y": np.ascontiguousarray(y, np.float32),
            "z": np.ascontiguousarray(z, np.float32),
            "aa": np.array([b62m.get(c, 20) for c in a_seq], dtype=np.int32),
            "s3di": np.array([s3m.get(c, 0) for c in s_seq], dtype=np.float32).reshape(-1, 1),
        }
    return name2key, fs_entries, max_ca_err


def write_mmseqs_pref_from_pairs(db_name2key, query_to_targets, out_pref):
    """Write MMseqs2 DBTYPE_PREFILTER_RES (7) for an explicit dict {qname: [tname, ...]}."""
    q_items = sorted((db_name2key[q], q) for q in query_to_targets)
    cur_off = 0
    idx_lines = []
    with open(out_pref, "wb") as fdat:
        for qk, qn in q_items:
            t_list = query_to_targets[qn]
            payload = "".join(f"{db_name2key[tn]}\t100\t0\n" for tn in t_list).encode("ascii") + b"\x00"
            fdat.write(payload)
            idx_lines.append(f"{qk}\t{cur_off}\t{len(payload)}\n")
            cur_off += len(payload)
    Path(str(out_pref) + ".index").write_text("".join(idx_lines))
    Path(str(out_pref) + ".dbtype").write_bytes(struct.pack("<I", 7))


def decode_qaln_taln(qs_1based, ts_1based, qaln, taln):
    i = int(qs_1based) - 1
    j = int(ts_1based) - 1
    pairs = []
    for a, b in zip(qaln, taln):
        ga = (a == "-")
        gb = (b == "-")
        if not ga and not gb:
            pairs.append((i, j))
        if not ga:
            i += 1
        if not gb:
            j += 1
    return pairs


def run_foldseek_structurealign(db_base, pref_db, aln_pairs_set, alignment_type, threads, work_dir, tag):
    """Run Stock Foldseek structurealign (sb=1, cb=1, -a, -e inf) + convertalis.
    Returns (scores_dict[(q,t)->bits], paths_dict[(q,t)->list[(i,j)]], elapsed_s).
    """
    aln_db = work_dir / f"fs_aln_{tag}"
    tsv = work_dir / f"fs_hits_{tag}.tsv"
    t0 = time.monotonic()
    if not (tsv.exists() and tsv.stat().st_size > 100):
        for p in work_dir.glob(f"fs_aln_{tag}*"):
            p.unlink()
        subprocess.run(
            P.fs_argv(
                BIN_FS, "structurealign", str(db_base), str(db_base), str(pref_db), str(aln_db),
                "--sub-mat", "aa:3di.out,nucl:3di.out",
                "--alignment-type", str(alignment_type),
                "--sort-by-structure-bits", "1",
                "--comp-bias-corr", "1",
                "--comp-bias-corr-scale", "0.5",
                "--alignment-mode", "3", "-a",
                "--gap-open", "aa:10,nucl:10",
                "--gap-extend", "aa:1,nucl:1",
                "--zdrop", "40",
                "-e", "inf",
                "--threads", str(threads),
            ),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        subprocess.run(
            P.fs_argv(
                BIN_FS, "convertalis", str(db_base), str(db_base), str(aln_db), str(tsv),
                "--format-output", "query,target,bits,evalue,qstart,qend,tstart,tend,qaln,taln",
                "--threads", str(threads),
            ),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    dt = time.monotonic() - t0
    scores, paths = {}, {}
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10:
                continue
            qn, tn = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
            bits = float(p[2])
            if (qn, tn) in scores and scores[(qn, tn)] >= bits:
                continue
            scores[(qn, tn)] = bits
            if aln_pairs_set is None or (qn, tn) in aln_pairs_set:
                paths[(qn, tn)] = decode_qaln_taln(p[4], p[6], p[8], p[9])
    for p in work_dir.glob(f"fs_aln_{tag}*"):
        p.unlink()
    return scores, paths, dt


def run_foldseek_default_fspref(q_pdb_dir, t_pdb_dir, aln_pairs_set, threads, work_dir, tag):
    """Run end-to-end Stock Foldseek search (native k-mer fspref prefilter, -e inf, --max-seqs 1000, 3Di+AA)."""
    qdb = work_dir / f"fspref_qdb_{tag}"
    tdb = work_dir / f"fspref_tdb_{tag}"
    res = work_dir / f"fspref_res_{tag}"
    tmp = work_dir / f"fspref_tmp_{tag}"
    tsv = work_dir / f"fspref_hits_{tag}.tsv"
    t0 = time.monotonic()
    if not (tsv.exists() and tsv.stat().st_size > 100):
        subprocess.run(P.fs_argv(BIN_FS, "createdb", str(q_pdb_dir), str(qdb), "--threads", str(threads)),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(P.fs_argv(BIN_FS, "createdb", str(t_pdb_dir), str(tdb), "--threads", str(threads)),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(
            P.fs_argv(BIN_FS, "search", str(qdb), str(tdb), str(res), str(tmp),
                      "--alignment-type", "2", "-a", "-e", "inf", "--max-seqs", "1000",
                      "--threads", str(threads)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        subprocess.run(
            P.fs_argv(BIN_FS, "convertalis", str(qdb), str(tdb), str(res), str(tsv),
                      "--format-output", "query,target,bits,evalue,qstart,qend,tstart,tend,qaln,taln",
                      "--threads", str(threads)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    dt = time.monotonic() - t0
    scores, paths = {}, {}
    with open(tsv) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10:
                continue
            qn, tn = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
            bits = float(p[2])
            if (qn, tn) in scores and scores[(qn, tn)] >= bits:
                continue
            scores[(qn, tn)] = bits
            if aln_pairs_set is None or (qn, tn) in aln_pairs_set:
                paths[(qn, tn)] = decode_qaln_taln(p[4], p[6], p[8], p[9])
    return scores, paths, dt


class LolBatchRunner:
    """Unified ctypes driver over multidomain_bench/liblol_t548_path.so (csls = 0.0)."""

    def __init__(self, entities, fs_entries, threads=16, *, legacy_calibrated_arm=False):
        self.threads = threads
        self.lib = ctypes.CDLL(str(LIB_LOL_PATH))
        self.fn = self.lib.run_lol_var_lorentz_t548_path_omp
        self.fn.argtypes = (
            [ctypes.c_int] + [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
            + [ctypes.c_float] * 3
            + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
               ctypes.c_int, ctypes.c_void_p]
            + [ctypes.c_void_p] * 4
        )
        self.fn.restype = None
        self.names = [e["name"] for e in entities]
        self.n2i = {nm: i for i, nm in enumerate(self.names)}
        n = len(entities)
        self.n = n
        self.lengths = np.array([len(e["bb"]) for e in entities], dtype=np.int32)
        assert (self.lengths <= 2048).all()

        # 0p arrays
        xs_0p = [np.ascontiguousarray(e["bb"][:, 1, 0], np.float32) for e in entities]
        ys_0p = [np.ascontiguousarray(e["bb"][:, 1, 1], np.float32) for e in entities]
        zs_0p = [np.ascontiguousarray(e["bb"][:, 1, 2], np.float32) for e in entities]
        aas_0p = [np.array([AA1_TO_B62.get(c, 19) for c in e["aa_str"]], dtype=np.int32) for e in entities]
        scale = np.float32(math.sqrt(COS_SCALE))
        cos_shift = -22.0 if legacy_calibrated_arm else COS_SHIFT
        shift = np.float32(math.sqrt(-cos_shift))
        vs_poly = []
        for e in entities:
            g = np.empty((len(e["bb"]), DIM + 1), dtype=np.float32)
            feat = _legacy_polymer_features(e["bb"], e["seg"]) if legacy_calibrated_arm else e["u_poly"]
            g[:, :DIM] = feat * scale
            g[:, DIM] = shift
            vs_poly.append(np.ascontiguousarray(g))

        # Stock 3Di arrays (DB-derived _ca, aa, _ss)
        xs_3di = [fs_entries[nm]["x"] for nm in self.names]
        ys_3di = [fs_entries[nm]["y"] for nm in self.names]
        zs_3di = [fs_entries[nm]["z"] for nm in self.names]
        aas_3di = [fs_entries[nm]["aa"] for nm in self.names]
        vs_3di = [fs_entries[nm]["s3di"] for nm in self.names]

        ptr = lambda arrs: (ctypes.c_void_p * n)(*[a.ctypes.data for a in arrs])
        self.p0 = (ptr(xs_0p), ptr(ys_0p), ptr(zs_0p), ptr(aas_0p), ptr(vs_poly))
        self.p3 = (ptr(xs_3di), ptr(ys_3di), ptr(zs_3di), ptr(aas_3di), ptr(vs_3di))
        self.b62_0p = P.b62_matrix_local()
        self.b62_3di = P.stock_scaled_b62_local(with_x=True)
        self.b62_zero21 = np.zeros((21, 21), dtype=np.float32)
        self._keep = (xs_0p, ys_0p, zs_0p, aas_0p, vs_poly, xs_3di, ys_3di, zs_3di, aas_3di, vs_3di)

    def run(self, query_to_targets, aln_pairs_set, arm_type, md, aa):
        """arm_type in {'0p_polymer_null', '3di'}. csls = 0.0 strictly enforced."""
        os.environ["OMP_NUM_THREADS"] = str(self.threads)
        try:
            gomp = ctypes.CDLL("libgomp.so.1")
            gomp.omp_set_num_threads.argtypes = [ctypes.c_int]
            gomp.omp_set_num_threads(int(self.threads))
        except Exception:
            pass
        q_names = list(query_to_targets.keys())
        q_ids = np.array([self.n2i[q] for q in q_names], dtype=np.int32)
        cand_lists = [[self.n2i[t] for t in query_to_targets[q]] for q in q_names]
        off = np.zeros(len(q_names) + 1, dtype=np.int32)
        off[1:] = np.cumsum([len(lst) for lst in cand_lists])
        cands = np.array([t for lst in cand_lists for t in lst], dtype=np.int32)
        n_pairs = len(cands)

        caps = np.empty(n_pairs, dtype=np.int64)
        p_idx = 0
        for r, qi in enumerate(q_ids):
            ql = int(self.lengths[qi])
            for ti in cand_lists[r]:
                caps[p_idx] = min(ql, int(self.lengths[ti]))
                p_idx += 1
        poff64 = np.zeros(n_pairs + 1, dtype=np.int64)
        poff64[1:] = np.cumsum(caps)
        assert poff64[-1] < (1 << 31), "poff int32 overflow"
        poff = np.ascontiguousarray(poff64, dtype=np.int32)

        out = np.zeros(n_pairs, dtype=np.float32)
        pq = np.zeros(int(poff64[-1]), dtype=np.int32)
        pt = np.zeros(int(poff64[-1]), dtype=np.int32)
        pn = np.zeros(n_pairs, dtype=np.int32)

        if arm_type == "0p_polymer_null":
            xp, yp, zp, aap, vp = self.p0
            b62 = self.b62_0p
            p_pos, q_neg, mode = 55, 1, 0
            aa_w = float(aa)
        elif arm_type == "3di":
            xp, yp, zp, aap, vp = self.p3
            b62 = self.b62_3di if aa > 0 else self.b62_zero21
            p_pos, q_neg, mode = 1, 0, 5
            aa_w = 1.4 if aa > 0 else 0.0
        else:
            raise ValueError(arm_type)

        t0 = time.monotonic()
        self.fn(
            len(q_ids), q_ids.ctypes.data, off.ctypes.data, cands.ctypes.data,
            ctypes.addressof(xp), ctypes.addressof(yp), ctypes.addressof(zp),
            ctypes.addressof(aap), ctypes.addressof(vp),
            self.lengths.ctypes.data, b62.ctypes.data,
            p_pos, q_neg, mode, 0.0, 0.0, 0.0,
            10, 3, 0.0, 0.0, aa_w, int(md),
            out.ctypes.data, poff.ctypes.data, pq.ctypes.data, pt.ctypes.data, pn.ctypes.data
        )
        dt = time.monotonic() - t0

        scores, paths = {}, {}
        p_idx = 0
        for qn in q_names:
            for tn in query_to_targets[qn]:
                scores[(qn, tn)] = float(out[p_idx])
                if aln_pairs_set is None or (qn, tn) in aln_pairs_set:
                    n_al = int(pn[p_idx])
                    s = int(poff64[p_idx])
                    a = pq[s:s + n_al]
                    b = pt[s:s + n_al]
                    paths[(qn, tn)] = [(int(x), int(y)) for x, y in zip(a, b)]
                p_idx += 1
        return scores, paths, dt


# ---------------------------------------------------------------------------
# Exact Geometry, Ranking, & Cluster-Bootstrap Metrics
# ---------------------------------------------------------------------------
def kabsch_rmsd_tm(ca_q, ca_t, pairs, norm_L=None):
    """Exact double-precision Kabsch superposition RMSD & TM-score on 0-based (i, j) pairs."""
    K = len(pairs)
    if norm_L is None:
        norm_L = min(len(ca_q), len(ca_t))
    if K < 3 or norm_L < 1:
        return float("nan"), 0.0
    idx_q = np.array([p[0] for p in pairs], dtype=np.int64)
    idx_t = np.array([p[1] for p in pairs], dtype=np.int64)
    P_mat = np.asarray(ca_q[idx_q], dtype=np.float64)
    Q_mat = np.asarray(ca_t[idx_t], dtype=np.float64)
    mp = P_mat.mean(axis=0)
    mq = Q_mat.mean(axis=0)
    X = P_mat - mp
    Y = Q_mat - mq
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    X_rot = X @ R.T
    d2 = np.sum((X_rot - Y) ** 2, axis=1)
    rmsd = float(math.sqrt(float(np.mean(d2))))
    d0 = (1.24 * ((float(norm_L) - 15.0) ** (1.0 / 3.0)) - 1.8) if norm_L > 21 else 0.5
    d02 = d0 * d0
    tm = float(np.sum(1.0 / (1.0 + d2 / d02)) / float(norm_L))
    return rmsd, tm


def roc_k(scores_1d, pos_mask, neg_mask, k=5):
    """Exact Foldseek / Panel-AB ROC_k: mean sensitivity up to first k false positives.
    Ties broken pessimistically/neutrally via stable sort after shuffling or midrank;
    uses exact expected TP count across tie blocks for deterministic tie-fairness.
    """
    scores_1d = np.asarray(scores_1d, dtype=np.float64)
    pos_mask = np.asarray(pos_mask, dtype=bool)
    neg_mask = np.asarray(neg_mask, dtype=bool)
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    keep = pos_mask | neg_mask
    s = scores_1d[keep]
    y = pos_mask[keep]
    # Replace -inf with finite floor below min finite
    finite = np.isfinite(s)
    if finite.any():
        floor = float(s[finite].min()) - 1e6
        s = np.where(finite, s, floor)
    else:
        return 0.0
    # Sort descending; handle ties deterministically via average over tie block
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    tp_at_fp = []
    cum_tp = 0.0
    cum_fp = 0
    i = 0
    m = len(s_ord)
    while i < m and len(tp_at_fp) < k:
        j = i + 1
        while j < m and s_ord[j] == s_ord[i]:
            j += 1
        blk_tp = int(y_ord[i:j].sum())
        blk_fp = (j - i) - blk_tp
        if blk_fp > 0:
            # Expected TPs seen before each FP inside this tie block:
            # for the r-th FP (r=1..blk_fp) in a uniform permutation of (blk_tp, blk_fp),
            # E[TP before r-th FP] = r * blk_tp / (blk_fp + 1)
            for r in range(1, blk_fp + 1):
                if len(tp_at_fp) < k:
                    tp_at_fp.append(cum_tp + r * blk_tp / (blk_fp + 1.0))
        cum_tp += blk_tp
        cum_fp += blk_fp
        i = j
    while len(tp_at_fp) < k:
        tp_at_fp.append(cum_tp)
    return float(np.mean(tp_at_fp) / float(n_pos))


def auroc_mw(pos_scores, neg_scores):
    """Exact Mann-Whitney U AUROC (ties = 0.5)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    p = np.where(np.isfinite(p), p, -1e30)
    n = np.where(np.isfinite(n), n, -1e30)
    diff = p[:, None] - n[None, :]
    wins = float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return wins / float(len(p) * len(n))


def cluster_bootstrap_ci(values, clusters, n_boot=10000, seed=20261118):
    """Cluster-bootstrap mean & percentile 95% CI."""
    vals = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(vals)
    vals = vals[mask]
    cls = [c for c, ok in zip(clusters, mask) if ok]
    if len(vals) == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0, "n_clusters": 0}
    uniq = sorted(set(cls))
    c2idx = {c: i for i, c in enumerate(uniq)}
    G = len(uniq)
    grp_sum = np.zeros(G, dtype=np.float64)
    grp_cnt = np.zeros(G, dtype=np.float64)
    for v, c in zip(vals, cls):
        gi = c2idx[c]
        grp_sum[gi] += v
        grp_cnt[gi] += 1.0
    mean_pt = float(vals.mean())
    if G < 2:
        return {"mean": round(mean_pt, 4), "ci95": [round(mean_pt, 4), round(mean_pt, 4)],
                "n": int(len(vals)), "n_clusters": G}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    boot_means = grp_sum[draws].sum(axis=1) / np.maximum(grp_cnt[draws].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(mean_pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(len(vals)),
        "n_clusters": int(G),
    }


def paired_cluster_bootstrap_delta(vals_a, vals_b, clusters, n_boot=10000, seed=20261118):
    """Paired cluster-bootstrap mean difference (A - B) & 95% CI."""
    va = np.asarray(vals_a, dtype=np.float64)
    vb = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(va) & np.isfinite(vb)
    return cluster_bootstrap_ci(va[mask] - vb[mask], [c for c, ok in zip(clusters, mask) if ok],
                                n_boot=n_boot, seed=seed)
